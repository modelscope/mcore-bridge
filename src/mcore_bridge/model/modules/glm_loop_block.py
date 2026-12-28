# Copyright (c) ModelScope Contributors. All rights reserved.
"""GLM LoopLM decoder block: slot scheduling over P+L+C physical layers.

One ``GlmLoopBlock`` holds the physical decoder layers of the stage and executes them as
``P + K*L + C`` effective slots:

    x = run(prelude 0 .. P-1)
    for cycle in range(K):
        beta = sigmoid(loop_gates[cycle](rms_norm(x)))
        z    = run(loop slots of this cycle)   # weights shared across cycles
        x    = x + beta * (z - x)
    x = run(coda slots)

Top-k sharing and the cycle>=1 two-bank attention are driven by the per-slot
:class:`SlotContext` installed around each slot layer call. With
``recompute_granularity='full'`` each slot layer is wrapped in a non-reentrant checkpoint;
its recompute context freezes the MoE router ``expert_bias`` update so replaying a slot never
double-counts routing statistics. ``recompute_method``/``recompute_num_layers``/
``recompute_modules`` do not apply here: every slot is checkpointed as a unit.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from contextlib import nullcontext
from megatron.core import tensor_parallel
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.typed_torch import apply_module
from megatron.core.utils import WrappedTensor, deprecate_inference_params, make_viewless_tensor
from torch.utils.checkpoint import checkpoint
from typing import List, Optional, Set, Union, cast

from mcore_bridge.config.model_config import validate_glm_loop_cp_config

from .glm_loop_attention import SlotContext, glm_loop_dsa_hooks, slot_context
from .glm_loop_layout import GlmLoopLayout, GlmLoopSlot, build_slot_table, resolve_glm_loop_layout
from .topk_router import TopKRouter
from .transformer_block import TransformerBlock


class GlmLoopRMSNorm(nn.Module):
    """Mirrors transformers `GlmLoopTextRMSNorm`: the normalized tensor is cast back to the
    input dtype *before* the weight is applied, so the weight multiplies in param dtype."""

    def __init__(self, hidden_size, eps, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        normalized = hidden_states.float()
        normalized = normalized * torch.rsqrt(normalized.square().mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * normalized.to(input_dtype)


class GlmLoopHybridRMSNorm(GlmLoopRMSNorm):

    def __init__(self, config, hidden_size, eps):
        super().__init__(hidden_size, eps, dtype=config.params_dtype)
        self.weight.sequence_parallel = config.sequence_parallel


class _FreezeExpertBiasContext:
    """Freeze ``TopKRouter.expert_bias`` updates while a checkpointed slot recomputes.

    The router gate in ``TopKRouter._apply_expert_bias`` reads ``frozen_expert_bias``; saving
    and restoring it here keeps the original forward updating the bias once per physical router
    call while the recompute replay leaves it untouched.
    """

    def __init__(self, layer: nn.Module):
        self.layer = layer
        self._saved: List[tuple] = []

    def __enter__(self):
        for module in self.layer.modules():
            if isinstance(module, TopKRouter):
                had_attr = hasattr(module, 'frozen_expert_bias')
                old_value = getattr(module, 'frozen_expert_bias', False)
                self._saved.append((module, had_attr, old_value))
                module.frozen_expert_bias = True
        return None

    def __exit__(self, exc_type, exc, tb):
        for module, had_attr, old_value in self._saved:
            if had_attr:
                module.frozen_expert_bias = old_value
            else:
                delattr(module, 'frozen_expert_bias')
        self._saved.clear()
        return False


class GlmLoopBlock(TransformerBlock):
    """Decoder block that runs the GLM LoopLM slot schedule over its physical layers."""

    def __init__(self,
                 config,
                 spec=None,
                 post_layer_norm=True,
                 pre_process=True,
                 post_process=True,
                 pg_collection=None,
                 vp_stage=None,
                 name=None,
                 **kwargs):
        if spec is None:
            raise ValueError('GlmLoopBlock requires a decoder layer spec.')
        super().__init__(config, spec, post_layer_norm, pre_process, post_process, pg_collection, vp_stage, name)
        self.glm_loop_layout: GlmLoopLayout = resolve_glm_loop_layout(config)
        self.glm_loop_slots = build_slot_table(config.glm_loop_indexer_types, self.glm_loop_layout)
        self._validate_loop_setup()
        self.paired_sources = frozenset(slot.prefix_source for slot in self.glm_loop_slots
                                        if slot.prefix_source is not None)
        device = 'cpu' if config.use_cpu_initialization else torch.cuda.current_device()
        self.loop_gates = nn.ModuleList([
            nn.Linear(config.hidden_size, 1, bias=True, dtype=config.params_dtype, device=device)
            for _ in range(self.glm_loop_layout.cycles)
        ])
        gate_bias = -math.log(self.glm_loop_layout.cycles - 1)
        for gate in self.loop_gates:
            # HF GlmLoopDampGate init: zero weight, beta = sigmoid(-log(K-1)).
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, gate_bias)
            # Replicated parameter in region B: its grad sums the partially accumulated tokens.
            for param in gate.parameters():
                param.sequence_parallel = config.sequence_parallel

    def _validate_loop_setup(self):
        config = self.config
        layout = self.glm_loop_layout
        slots = self.glm_loop_slots
        if getattr(config, 'enable_hyper_connections', False) or (getattr(config, 'hc_count', 0) or 0) > 1 \
                or getattr(config, 'enable_mhc_connections', False) or getattr(config, 'runtime_generic_hc', False):
            raise NotImplementedError('GLM-5.4 loop does not support hyper-connections / mHC.')
        if config.pipeline_model_parallel_size > 1:
            raise NotImplementedError('GLM-5.4 loop requires pipeline_model_parallel_size=1: region boundaries and '
                                      'cross-cycle KV banks do not cross pipeline stages.')
        validate_glm_loop_cp_config(config)
        if len(self.layers) != layout.physical_layers:
            raise ValueError(f'GLM-5.4 loop layout expects {layout.physical_layers} physical layers '
                             f'(P={layout.prelude_layers}+L={layout.loop_layers}+C={layout.coda_layers}), '
                             f'got {len(self.layers)}.')
        if len(slots) != layout.effective_layers:
            raise ValueError(f'GLM-5.4 loop slot table has {len(slots)} slots, expected {layout.effective_layers}.')
        indexer_types = config.glm_loop_indexer_types
        for slot in slots:
            if not 0 <= slot.physical < len(self.layers):
                raise ValueError(f'GLM-5.4 loop slot {slot.index} maps to missing physical layer {slot.physical}.')
            if slot.runs_indexer and indexer_types[slot.physical] != 'full':
                raise ValueError(f'GLM-5.4 loop slot {slot.index} runs the indexer, but physical layer '
                                 f'{slot.physical} has indexer type {indexer_types[slot.physical]!r}.')
            if slot.prefix_source is not None:
                source = slots[slot.prefix_source]
                if source.cycle != 0 or source.physical != slot.physical:
                    raise ValueError(f'GLM-5.4 loop slot {slot.index} must pair with the cycle-0 slot of '
                                     f'physical layer {slot.physical}, got slot {source.index}.')

    def _run_slot(self, slot: GlmLoopSlot, hidden_states: torch.Tensor, shared_topk: Optional[torch.Tensor],
                  bank_key: Optional[torch.Tensor], layer_kwargs: dict):
        layer = self.layers[slot.physical]
        ctx = SlotContext(
            slot_index=slot.index,
            physical=slot.physical,
            cycle=slot.cycle,
            runs_indexer=slot.runs_indexer,
            group=slot.group,
            prefix_source=slot.prefix_source,
            window=self.config.glm_loop_swa_window,
            shared_topk=shared_topk,
            bank_key=bank_key,
            mrope_rotary_pos_emb=layer_kwargs.get('rotary_pos_emb'),
        )

        def run(hidden):
            with slot_context(ctx), glm_loop_dsa_hooks():
                output = self._layer_forward(layer, hidden, **layer_kwargs)
                return output[0] if isinstance(output, tuple) else output

        if self.training and torch.is_grad_enabled() and self.config.recompute_granularity == 'full':
            # Non-reentrant checkpoint with `early_stop=False` is the only supported mode:
            # `early_stop=True` truncates the recompute of a slot whose bank feed is reused,
            # and proper recompute replay must not update the MoE expert bias again.
            if hidden_states.dtype == torch.float32:
                raise RuntimeError('fp32 attention cannot be recomputed with early_stop=False; run the fp32 '
                                   'audit without recompute (recompute_granularity=none).')
            output = checkpoint(
                run,
                hidden_states,
                use_reentrant=False,
                debug=False,
                early_stop=False,
                context_fn=lambda: (nullcontext(), _FreezeExpertBiasContext(layer)),
            )
        else:
            output = run(hidden_states)
        return output, ctx.local_key, ctx.attended_topk

    def forward(self,
                hidden_states: Union[torch.Tensor, WrappedTensor],
                attention_mask: Optional[torch.Tensor],
                context: Optional[torch.Tensor] = None,
                context_mask: Optional[torch.Tensor] = None,
                rotary_pos_emb: Optional[torch.Tensor] = None,
                rotary_pos_cos: Optional[torch.Tensor] = None,
                rotary_pos_sin: Optional[torch.Tensor] = None,
                rotary_pos_cos_sin: Optional[torch.Tensor] = None,
                attention_bias: Optional[torch.Tensor] = None,
                inference_context: Optional[BaseInferenceContext] = None,
                packed_seq_params: Optional[PackedSeqParams] = None,
                sequence_len_offset: Optional[torch.Tensor] = None,
                padding_mask: Optional[torch.Tensor] = None,
                extract_layer_indices: Optional[Set[int]] = None,
                *,
                inference_params: Optional[BaseInferenceContext] = None,
                dynamic_inference_decode_only: Optional[bool] = None,
                **kwargs):
        inference_context = deprecate_inference_params(inference_context, inference_params)
        if inference_context is not None:
            raise NotImplementedError('GLM-5.4 loop supports the training path only; export the model to HF '
                                      'for KV-cache inference.')
        if context is not None or context_mask is not None:
            raise NotImplementedError('GLM-5.4 loop does not support cross-attention context.')
        if extract_layer_indices:
            raise NotImplementedError('GLM-5.4 loop does not support extract_layer_indices: repeated slots have no '
                                      '1:1 mapping to physical layer indices.')
        if self.config.fp8 or self.config.fp4:
            raise NotImplementedError('GLM-5.4 loop is validated for BF16/FP32 only; fp8/fp4 are not supported.')
        if getattr(self.config, 'cpu_offloading', False):
            raise NotImplementedError('GLM-5.4 loop does not support cpu_offloading.')
        if self.config.recompute_granularity == 'selective':
            raise NotImplementedError("GLM-5.4 loop supports recompute_granularity in ('full', None) only; "
                                      'selective recompute is not wired to the slot scheduler.')
        if padding_mask is None:
            padding_mask = kwargs.pop('padding_mask', None)
        else:
            kwargs.pop('padding_mask', None)
        position_ids = kwargs.pop('position_ids', None)
        if position_ids is not None and position_ids.ndim == 3:
            # 3-D MRoPE coordinates drive rotary positions only; loop masks and the two-bank
            # window use sequence-token offsets derived from packed/CP layouts.
            raise NotImplementedError('GLM-5.4 loop passes MRoPE positions only as rotary_pos_emb; do not forward 3D '
                                      'position_ids to the decoder block.')
        if position_ids is not None:
            kwargs['position_ids'] = position_ids

        if isinstance(hidden_states, WrappedTensor):
            hidden_states = hidden_states.unwrap()
        if not self.pre_process:
            hidden_states = self.input_tensor
        # Make the tensor viewless: pipeline schedules require non-view outputs.
        hidden_states = make_viewless_tensor(inp=hidden_states, requires_grad=True, keep_graph=True)
        if self.config.sequence_parallel:
            rng_context = tensor_parallel.get_cuda_rng_tracker().fork()
        else:
            rng_context = nullcontext()
        layer_kwargs = dict(
            attention_mask=attention_mask,
            context=None,
            context_mask=None,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            rotary_pos_cos_sin=rotary_pos_cos_sin,
            attention_bias=attention_bias,
            inference_context=None,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
            padding_mask=padding_mask,
            **kwargs)

        layout = self.glm_loop_layout
        slots = self.glm_loop_slots
        group_topk = {}
        bank_outputs = {}

        def run_slot(slot: GlmLoopSlot, value: torch.Tensor) -> torch.Tensor:
            if slot.prefix_source is not None:
                if slot.prefix_source not in bank_outputs:
                    raise RuntimeError(f'GLM-5.4 loop slot {slot.index} needs the cycle-0 output of slot '
                                       f'{slot.prefix_source}, which has not run yet.')
                bank_key, shared_topk = bank_outputs[slot.prefix_source]
            elif slot.runs_indexer:
                bank_key, shared_topk = None, None
            else:
                if slot.group not in group_topk:
                    raise RuntimeError(f'GLM-5.4 loop shared slot {slot.index} has no top-k for '
                                       f'group {slot.group}.')
                bank_key, shared_topk = None, group_topk[slot.group]
            output, local_key, attended_topk = self._run_slot(slot, value, shared_topk, bank_key, layer_kwargs)
            if slot.runs_indexer:
                if attended_topk is None:
                    raise RuntimeError(f'GLM-5.4 loop indexer slot {slot.index} did not produce a top-k.')
                group_topk[slot.group] = attended_topk
            if slot.index in self.paired_sources:
                if local_key is None or attended_topk is None:
                    raise RuntimeError(f'GLM-5.4 loop slot {slot.index} must publish its key and top-k for the '
                                       'later cycle.')
                bank_outputs[slot.index] = (local_key, attended_topk)
            return output

        with rng_context:
            for slot in slots[:layout.prelude_layers]:
                hidden_states = run_slot(slot, hidden_states)
            for cycle in range(layout.cycles):
                # Weightless RMSNorm + one linear, outside the per-slot checkpoint. HF
                # GlmLoopDampGate also calls F.rms_norm without eps (dtype-dependent default);
                # keep that exact semantics instead of config.layernorm_epsilon.
                gate_input = F.rms_norm(hidden_states, (hidden_states.size(-1), ))
                beta = torch.sigmoid(self.loop_gates[cycle](gate_input))
                start = layout.cycle_starts[cycle]
                cycle_output = hidden_states
                for slot in slots[start:start + layout.loop_layers]:
                    cycle_output = run_slot(slot, cycle_output)
                hidden_states = hidden_states + beta * (cycle_output - hidden_states)
            for slot in slots[layout.first_coda_slot:]:
                hidden_states = run_slot(slot, hidden_states)

            if self.final_layernorm is not None:
                hidden_states = apply_module(self.final_layernorm)(cast(torch.Tensor, hidden_states))
                # TENorm/RMSNorm may produce a viewed tensor; keep the schedule deallocate contract.
                hidden_states = make_viewless_tensor(inp=hidden_states, requires_grad=True, keep_graph=True)

        if not self.pre_process and len(self.layers) == 0 and not self.final_layernorm:
            hidden_states = hidden_states.clone()
        return hidden_states
