# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import copy
import inspect
import torch
import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from megatron.core.transformer import multi_token_prediction as _mtp_mod
from megatron.core.transformer.multi_token_prediction import MultiTokenPredictionBlock as McoreMultiTokenPredictionBlock
from megatron.core.transformer.multi_token_prediction import MultiTokenPredictionLayer as McoreMultiTokenPredictionLayer
from megatron.core.transformer.multi_token_prediction import get_mtp_layer_offset
from megatron.core.transformer.multi_token_prediction import process_mtp_loss as _upstream_process_mtp_loss
from megatron.core.transformer.multi_token_prediction import roll_tensor as _upstream_roll_tensor
from typing import Any, Callable, Dict, List, Optional, Tuple

from mcore_bridge.utils import get_logger

logger = get_logger()

# Divergence markers: COMPAT(dev) = dev-only need; SEMANTICS = deliberate legacy-parity behavior;
# UPSTREAM = upstream-defect workaround, drop once fixed.

# `process_mtp_loss` gained `tp_group`/`input_ids` in 0.19 and more on dev. The bridge's
# single call site passes them unconditionally, so the accepted set is probed once here.
_PROCESS_MTP_LOSS_PARAMS = tuple(inspect.signature(_upstream_process_mtp_loss).parameters)


@dataclass(frozen=True)
class MtpCapabilities:
    """Signatures of the installed upstream MTP layer/block.

    Releases (0.18-0.20) and dev disagree on what the layer forward accepts and
    returns, so the bridge probes the installed code instead of branching on a
    version number.
    """

    has_detach_heads: bool = False

    # Knobs that differ across releases (0.18-0.20) and dev; gate on these, not on version numbers.
    has_mtp_hybrid_override_pattern: bool = False
    has_freeze_base_model_for_mtp: bool = False
    has_mtp_loss_early_backward: bool = False
    has_keep_mtp_in_bf16: bool = False

    # `_get_embeddings` gained a trailing `mtp_input_mask`; 0.18/0.19 still return five values.
    has_layer_input_mask: bool = False

    layer_forward_params: Tuple[str, ...] = ()
    layer_returns_padding_mask: bool = False

    checkpointed_forward_accepts_padding_mask: bool = False

    block_forward_params: Tuple[str, ...] = ()

    has_roll_context: bool = False
    has_mhc_multistream: bool = False

    # 0.20 selects the split e_proj/h_proj from `enable_mhc_connections`, and its layer __init__
    # accepts that flag only together with the HybridModel MTP contract the GPT path never passes.
    mhc_needs_hybrid_contract: bool = False

    fingerprint: str = ''

    @property
    def needs_padding_recompute_fix(self) -> bool:
        # 0.18.x _checkpointed_forward has no padding_mask parameter.
        return (self.layer_returns_padding_mask and not self.checkpointed_forward_accepts_padding_mask)


def _params(fn) -> Tuple[str, ...]:
    if fn is None:
        return ()
    try:
        return tuple(inspect.signature(fn).parameters)
    except (ValueError, TypeError):
        return ()


def _accepts_var_keywords(fn) -> bool:
    try:
        return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in inspect.signature(fn).parameters.values())
    except (ValueError, TypeError):
        return False


@lru_cache(maxsize=1)
def get_mtp_capabilities() -> MtpCapabilities:
    from megatron.core.transformer.transformer_config import TransformerConfig
    tc = TransformerConfig.__dataclass_fields__

    layer_fwd = _params(McoreMultiTokenPredictionLayer.forward)
    emb_fwd = _params(getattr(McoreMultiTokenPredictionLayer, '_get_embeddings', None))
    ckpt = _params(getattr(McoreMultiTokenPredictionLayer, '_checkpointed_forward', None))
    block_fwd = _params(McoreMultiTokenPredictionBlock.forward)
    has_roll_context = hasattr(_mtp_mod, 'MTPSequenceRollContext')
    layer_init = _params(McoreMultiTokenPredictionLayer.__init__)
    mhc_needs_hybrid_contract = ('enable_mhc_connections' in tc and 'mtp_layer_pattern' in layer_init
                                 and 'hybrid_submodules' in layer_init)

    caps = MtpCapabilities(
        has_detach_heads='mtp_detach_heads' in tc,
        has_mtp_hybrid_override_pattern='mtp_hybrid_override_pattern' in tc,
        has_freeze_base_model_for_mtp='freeze_base_model_for_mtp' in tc,
        has_mtp_loss_early_backward='mtp_loss_early_backward' in tc,
        has_keep_mtp_in_bf16='keep_mtp_in_bf16' in tc,
        has_layer_input_mask='mtp_input_mask' in emb_fwd,
        layer_forward_params=layer_fwd,
        layer_returns_padding_mask='padding_mask' in layer_fwd,
        checkpointed_forward_accepts_padding_mask='padding_mask' in ckpt,
        block_forward_params=block_fwd,
        has_roll_context=has_roll_context,
        has_mhc_multistream='mhc_multistream' in block_fwd,
        mhc_needs_hybrid_contract=mhc_needs_hybrid_contract,
        fingerprint=(f'pm={"padding_mask" in layer_fwd} ckpt_pm={"padding_mask" in ckpt} '
                     f'roll_ctx={has_roll_context} mhc={"mhc_multistream" in block_fwd} '
                     f'hybrid_pat={"mtp_hybrid_override_pattern" in tc} '
                     f'early_bwd={"mtp_loss_early_backward" in tc} '
                     f'keep_bf16={"keep_mtp_in_bf16" in tc} '
                     f'layer_input_mask={"mtp_input_mask" in emb_fwd} '
                     f'mhc_contract={mhc_needs_hybrid_contract}'),
    )
    logger.debug(f'MTP capabilities: {caps.fingerprint}')
    return caps


def roll_single(tensor: torch.Tensor,
                shifts: int = -1,
                dims: int = -1,
                cp_group=None,
                packed_seq_params=None) -> torch.Tensor:
    """Roll one tensor via whichever upstream API is installed.

    COMPAT(dev): MTPSequenceRollContext returns a list; releases return
    ``(tensor, ntok)``.
    """
    if get_mtp_capabilities().has_roll_context:
        out = _upstream_roll_tensor([tensor],
                                    shifts=shifts,
                                    dims=dims,
                                    cp_group=cp_group,
                                    packed_seq_params=packed_seq_params)
        return out[0] if isinstance(out, (list, tuple)) else out
    out, _ = _upstream_roll_tensor(
        tensor, shifts=shifts, dims=dims, cp_group=cp_group, packed_seq_params=packed_seq_params)
    return out


def get_physical_mtp_count(model) -> int:
    """Physical MTP layers: 1 under repeated/shared weights, else the logical depth."""
    mtp = getattr(model, 'mtp', None)
    return len(mtp.layers) if mtp is not None else 0


def get_physical_mtp_depth(config) -> int:
    """Physical MTP layers implied by a config, before the model is built."""
    depth = getattr(config, 'mtp_num_layers', None) or 0
    repeated = getattr(config, 'mtp_use_repeated_layer', False) or getattr(config, 'mtp_shared_weights', False)
    return 1 if depth and repeated else depth


class _PrecomputedEmbeddingStub:
    """Stand-in embedding when the bridge already holds a precomputed (multimodal)
    decoder input: skips the vocab lookup (placeholder ids may be negative) while
    keeping the module protocol upstream relies on -- callable returning a shaped
    Tensor, plus attribute delegation (dev probes ``add_position_embedding``).
    """

    def __init__(self, embedding, placeholder):
        self._embedding = embedding
        self._placeholder = placeholder

    def __call__(self, *args, **kwargs):
        return self._placeholder

    def __getattr__(self, name):
        return getattr(self._embedding, name)


class _TensorIdx:
    """Schema marker: position of a tensor in the flattened positional list."""

    __slots__ = ('idx', )

    def __init__(self, idx):
        self.idx = idx


def _flatten(obj, tensors):
    """Replace Tensor leaves with :class:`_TensorIdx` markers, appending the
    tensors to *tensors*.  Returns a new schema (the input is never mutated)."""
    if torch.is_tensor(obj):
        tensors.append(obj)
        return _TensorIdx(len(tensors) - 1)
    if isinstance(obj, dict):
        return {k: _flatten(v, tensors) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return type(obj)(_flatten(v, tensors) for v in obj)
    return obj


def _unflatten(schema, tensors):
    """Rebuild the structure from a schema and the staged tensor list (fresh
    containers; the tensors differ between forward and the recompute replay)."""
    if isinstance(schema, _TensorIdx):
        return tensors[schema.idx]
    if isinstance(schema, dict):
        return {k: _unflatten(v, tensors) for k, v in schema.items()}
    if isinstance(schema, (tuple, list)):
        return type(schema)(_unflatten(v, tensors) for v in schema)
    return schema


def _replace_config_references(module, old_config, new_config) -> None:
    for child in module.modules():
        if getattr(child, 'config', None) is old_config:
            child.config = new_config


class MultiTokenPredictionLayer(McoreMultiTokenPredictionLayer):
    """Upstream MTP layer + bridge input semantics.

    Overrides ``__init__`` (mHC contract adaptation, eh_proj FP8 exclusion, fused-RoPE disable,
    extras wrapper), ``_get_embeddings`` (precomputed decoder input), ``forward``
    (depth-shifted RoPE, kwargs filtering) and ``_checkpointed_forward``
    (bridge-owned only where the upstream contract is broken).
    """

    # Per-forward bridge state; _pending_extras is re-set from the checkpoint
    # closure during recompute.
    _pending_decoder_input: Optional[torch.Tensor] = None
    _pending_depth: int = 0
    _pending_extras: Optional[Dict[str, Any]] = None
    _bridge_block: Optional['MultiTokenPredictionBlock'] = None

    def __init__(self, config, submodules, *args, **kwargs):
        # 0.20 selects the split e_proj/h_proj branch from `enable_mhc_connections`, then demands
        # the HybridModel MTP contract the GPT path never passes. Build a split head through the
        # fused branch with a placeholder, then rebuild the two projections below.
        split_head = getattr(submodules, 'e_proj', None) is not None
        eh_spec = getattr(submodules, 'eh_proj', None)
        # Any hybrid arg means the caller is on the HybridModel path: leave it to upstream, including
        # its own error when only one of the pair is given.
        hybrid_path = kwargs.get('mtp_layer_pattern') is not None or kwargs.get('hybrid_submodules') is not None
        adapt_mhc = get_mtp_capabilities().mhc_needs_hybrid_contract and not hybrid_path and split_head
        runtime_config = config
        build_config = config
        if adapt_mhc:
            build_config = copy.copy(config)
            build_config.enable_mhc_connections = False
            from megatron.core.transformer.identity_op import IdentityOp
            submodules = copy.copy(submodules)
            # Placeholder only: keeps the fused branch from calling build_module(None).
            submodules.eh_proj = IdentityOp

        # SEMANTICS: keep eh_proj out of fp8 init and autocast (legacy parity); rebuilt outside
        # fp8_model_init so its weights stay BF16.
        need_eh_fix = (eh_spec is not None and getattr(build_config, 'fp8_param', False))
        if need_eh_fix:
            saved_eh = submodules.eh_proj
            from megatron.core.transformer.identity_op import IdentityOp
            submodules.eh_proj = IdentityOp
        try:
            super().__init__(build_config, submodules, *args, **kwargs)
        finally:
            if need_eh_fix:
                submodules.eh_proj = saved_eh

        if adapt_mhc:
            _replace_config_references(self, build_config, runtime_config)
            self.config = runtime_config

        if adapt_mhc:
            self.eh_proj = None
            self.e_proj = self._build_split_projection(submodules.e_proj, 'e_proj', kwargs)
            self.h_proj = self._build_split_projection(submodules.h_proj, 'h_proj', kwargs)
            # 0.20 postprocesses in the layer and again in the block; dev only does the latter.
            self.mhc_enabled = True

        if need_eh_fix:
            import transformer_engine
            from megatron.core.transformer.spec_utils import build_module
            tp_grp = getattr(self, 'tp_group', None)
            extra = {'tp_group': tp_grp} if tp_grp is not None else {}
            with transformer_engine.pytorch.fp8_model_init(enabled=False):
                self.eh_proj = build_module(
                    saved_eh,
                    self.config.hidden_size * 2,
                    self.config.hidden_size,
                    config=self.config,
                    init_method=self.config.init_method,
                    gather_output=False,
                    bias=False,
                    skip_bias_add=False,
                    is_expert=False,
                    tp_comm_buffer_name='mtp_eh_proj',
                    **extra)
            # SEMANTICS: wrap the forward (not just init) so the recompute replay also stays
            # BF16, matching the parameter copy built above.
            eh_orig_forward = self.eh_proj.forward

            def _eh_forward_no_fp8(*a, **kw):
                with transformer_engine.pytorch.fp8_autocast(enabled=False):
                    return eh_orig_forward(*a, **kw)

            self.eh_proj.forward = _eh_forward_no_fp8

        # Disable rope fusion on a config copy: fused paths derive cos/sin from the sequence
        # length and would ignore the depth-shifted table (_shift_rope).
        inner = self.mtp_model_layer
        attn = getattr(inner, 'self_attention', None) if inner else None
        if attn is not None and hasattr(attn, 'config'):
            attn.config = copy.copy(attn.config)
            attn.config.apply_rope_fusion = False

        # Inject bridge extras here (the upstream signature would drop them); _pending_extras is
        # read at call time so recompute restores the per-microbatch value.
        if inner is not None:
            inner_orig_forward = inner.forward
            layer_ref = self

            def _inner_forward_with_extras(*a, **kw):
                extras = layer_ref._pending_extras
                if extras:
                    # Model-declared inputs win over values the upstream forward passes
                    # positionally by default (e.g. qwen4_exp's per-depth input_ids).
                    kw = {**kw, **extras}
                return inner_orig_forward(*a, **kw)

            inner.forward = _inner_forward_with_extras

    def _build_split_projection(self, spec, suffix, init_kwargs):
        """Build one H->H column-parallel projection the way upstream's mHC branch does."""
        from megatron.core.transformer.spec_utils import build_module
        pg_collection = init_kwargs.get('pg_collection')
        name = init_kwargs.get('name')
        return build_module(
            spec,
            self.config.hidden_size,
            self.config.hidden_size,
            tp_comm_buffer_name=f'mtp_{suffix}',
            name=(name + '.' + suffix) if name is not None else None,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_group=pg_collection.tp if pg_collection is not None else None,
            pg_collection=pg_collection)

    def _get_inner_layer_kwargs(self, input_ids, position_ids):
        """Model-specific rolled inputs the inner transformer layer needs per depth."""
        return {}

    def forward(self, *args, **kwargs):
        caps = get_mtp_capabilities()

        # _bridge_depth (1-based) and roll_depth (0-based look-ahead) both mean how many tokens
        # this depth looks ahead = the number of single-step rolls to apply.
        depth = kwargs.pop('_bridge_depth', None)
        if depth is None:
            roll_depth = kwargs.get('roll_depth')
            depth = (roll_depth + 1) if roll_depth is not None else 0

        block = self._bridge_block
        self._pending_decoder_input = getattr(block, '_bridge_decoder_input', None)
        self._pending_extras = getattr(block, '_bridge_extras', None)
        self._pending_depth = depth

        # Depth-shifted RoPE from the ORIGINAL block-entry position_ids: composing depth
        # single-step rolls is correct regardless of upstream pre-rolling.
        rope = kwargs.get('rotary_pos_emb')
        if rope is not None and depth > 0:
            orig_pos = getattr(block, '_bridge_position_ids', None)
            if orig_pos is None:
                orig_pos = kwargs.get('position_ids')
            kwargs['rotary_pos_emb'] = self._shift_rope(rope, depth, orig_pos, kwargs.get('packed_seq_params'))

        # Filter to upstream-accepted params; the rest become bridge extras for
        # the inner TransformerLayer -- never silently dropped.
        allowed = set(caps.layer_forward_params)
        filtered = {k: v for k, v in kwargs.items() if k in allowed}
        unexpected = {k: v for k, v in kwargs.items() if k not in allowed}
        if unexpected:
            self._pending_extras = {**(self._pending_extras or {}), **unexpected}
        # Model-specific per-depth inputs for the inner layer go through the extras
        # channel: it is staged for the recompute replay and set per microbatch.
        inner_kwargs = self._get_inner_layer_kwargs(kwargs.get('input_ids'), kwargs.get('position_ids'))
        if inner_kwargs:
            self._pending_extras = {**(self._pending_extras or {}), **inner_kwargs}

        try:
            return McoreMultiTokenPredictionLayer.forward(self, *args, **filtered)
        finally:
            self._pending_decoder_input = None
            self._pending_extras = None
            self._pending_depth = 0

    def _get_embeddings(self, *args, **kwargs):
        caps = get_mtp_capabilities()
        pre = self._pending_decoder_input
        if pre is not None and 'embedding' in kwargs:
            # Skip the vocab lookup (placeholder ids may be negative) while keeping
            # the upstream embedding protocol: shaped placeholder + attribute probes.
            hs = kwargs.get('hidden_states')
            placeholder = hs.detach() if torch.is_tensor(hs) else None
            kwargs['embedding'] = _PrecomputedEmbeddingStub(kwargs['embedding'], placeholder)
        result = McoreMultiTokenPredictionLayer._get_embeddings(self, *args, **kwargs)

        # Upstream returns 5 values on releases and 6 on dev (mtp_input_mask at
        # index 3). Keep the tuple shape intact so the caller's unpacking matches.
        values = list(result)
        if len(values) not in (5, 6):
            raise ValueError(f'Unexpected _get_embeddings result length: {len(values)}')
        mtp_input_mask = values[3] if len(values) == 6 else None
        dec = values[-2]

        if pre is not None:
            from megatron.core.tensor_parallel.mappings import (gather_from_sequence_parallel_region,
                                                                scatter_to_sequence_parallel_region)
            sp = (self.config.sequence_parallel and self.config.tensor_model_parallel_size > 1)
            rolled = pre
            if sp:
                rolled = gather_from_sequence_parallel_region(rolled, tensor_parallel_output_grad=False)
            packed = kwargs.get('packed_seq_params')
            depth = max(self._pending_depth, 1)
            # Composed single-step rolls: upstream packed/CP helpers only support
            # shifts == -1; composition reproduces the legacy per-layer semantics.
            for _ in range(depth):
                rolled = roll_single(
                    rolled.transpose(0, 2), shifts=-1, dims=-1, cp_group=self.cp_group,
                    packed_seq_params=packed).transpose(0, 2)
            rolled = rolled.contiguous()
            if sp:
                rolled = scatter_to_sequence_parallel_region(rolled)
            dec = rolled
            if mtp_input_mask is not None:
                valid_decoder_input = mtp_input_mask.transpose(0, 1).unsqueeze(-1)
                dec = torch.where(valid_decoder_input, dec, dec.detach())
            # Upstream detaches the embedding-derived decoder input before this
            # replacement; mirror it so the flag is not bypassed on this path.
            if caps.has_detach_heads and getattr(self.config, 'mtp_detach_heads', False):
                dec = dec.detach()

        # Selective detach
        if getattr(self.config, 'mtp_decoder_input_detach', False):
            dec = dec.detach()

        values[-2] = dec
        return tuple(values)

    def _shift_rope(self, rope, depth: int, position_ids=None, packed_seq_params=None):
        """Shift RoPE by cumulative logical depth (matching the legacy per-layer
        semantics, independent of the upstream position-rolling protocol):

        * packed + rope: compose ``depth`` single-step rolls of the ORIGINAL
          block-entry position_ids -- the only shift upstream packed/CP helpers
          support -- and index the ORIGINAL rope table;
        * mrope / non-packed: roll the table cyclically along the sequence dim.
        """
        packed = (packed_seq_params is not None and getattr(packed_seq_params, 'qkv_format', None) == 'thd')
        is_rope = getattr(self.config, 'position_embedding_type', 'rope') == 'rope'

        if packed and is_rope and position_ids is not None:
            rolled = position_ids
            for _ in range(depth):
                rolled = roll_single(
                    rolled, shifts=-1, dims=-1, cp_group=self.cp_group, packed_seq_params=packed_seq_params)
            assert rolled.shape[0] == 1, (f'packed rope expects batch-1 position_ids, got {tuple(position_ids.shape)}')
            if isinstance(rope, dict):
                return {k: v[rolled[0]] for k, v in rope.items()}
            return rope[rolled[0]]

        if isinstance(rope, dict):
            return {k: torch.roll(v, shifts=-depth, dims=0) for k, v in rope.items()}
        return torch.roll(rope, shifts=-depth, dims=0)

    def _checkpointed_forward(self, *args, **kwargs):
        caps = get_mtp_capabilities()
        has_containers = any(isinstance(v, (dict, list, tuple)) for v in kwargs.values())
        if self._pending_extras or caps.needs_padding_recompute_fix or has_containers:
            # Bridge-owned when extras need a graph boundary, 0.18.x lacks padding_mask, or a
            # container (dict RoPE) cannot go positionally into save_for_backward.
            return self._bridge_checkpoint(self._proj_and_transformer_layer, kwargs, self._pending_extras)
        return McoreMultiTokenPredictionLayer._checkpointed_forward(self, *args, **kwargs)

    def _bridge_checkpoint(self, forward_func, kwargs: dict, extras: Optional[dict]):
        """Bridge-owned activation checkpoint (mirrors ``transformer_block``):

        * Tensor leaves -- including those nested in dict/list kwargs (dict RoPE)
          and in extras -- are flattened into the POSITIONAL checkpoint inputs,
          the only channel that stages values, giving a differentiable extra a
          proper graph boundary instead of dragging its producer through recompute;
        * schemas and non-tensor objects (``PackedSeqParams``, ``InferenceParams``,
          dev roll context, ``None``) stay closure-captured, bound to THIS
          microbatch when the replay runs during backward;
        * fp8/fp4 route through ``te_checkpoint``.
        """
        from megatron.core import parallel_state, tensor_parallel
        from megatron.core.enums import Fp8Recipe
        from megatron.core.fp8_utils import get_fp8_context

        flat_tensors: List[torch.Tensor] = []
        kwargs_schema = _flatten(kwargs, flat_tensors)
        has_extras = bool(extras)
        extras_schema = _flatten(dict(extras), flat_tensors) if has_extras else None
        accepts_var_kw = _accepts_var_keywords(forward_func)
        accepted = set(_params(forward_func))

        def custom_forward(*staged):
            # Rebuild from `staged`: live tensors on forward, detached copies on
            # replay -- that is what keeps producer graphs out of the recompute.
            call_kw = _unflatten(kwargs_schema, staged)
            if not accepts_var_kw:
                call_kw = {k: v for k, v in call_kw.items() if k in accepted}
            saved_extras = self._pending_extras
            if has_extras:
                self._pending_extras = _unflatten(extras_schema, staged)
            try:
                return forward_func(**call_kw)
            finally:
                self._pending_extras = saved_extras

        # Only fp8 + delayed scaling needs the context active at te_checkpoint
        # entry (TE samples is_fp8_enabled() to gate the phase-1 amax stash).
        if self.config.fp8 and self.config.fp8_recipe == Fp8Recipe.delayed:
            outer_quantization_context = get_fp8_context(self.config)
        else:
            outer_quantization_context = nullcontext()

        def checkpoint_handler():
            # fp4 rides TE's fp8_autocast, so fp8/fp4 recompute both use te_checkpoint.
            if self.config.fp8 or getattr(self.config, 'fp4', False):
                from megatron.core.extensions.transformer_engine import te_checkpoint
                return te_checkpoint(
                    custom_forward,
                    self.config.distribute_saved_activations,
                    tensor_parallel.random.get_cuda_rng_tracker,
                    parallel_state.get_tensor_model_parallel_group(),
                    *flat_tensors,
                )
            return tensor_parallel.checkpoint(custom_forward, self.config.distribute_saved_activations, *flat_tensors)

        if self.config.recompute_method == 'uniform':
            assert self.config.recompute_num_layers == 1, 'recompute_num_layers must be 1 for MTP recompute'
            with outer_quantization_context:
                return checkpoint_handler()
        elif self.config.recompute_method == 'block':
            # TODO: implement block-based recompute for MTP
            warnings.warn("recompute_method == 'block' is not supported for MTP yet. Skipping recompute.", stacklevel=2)
            return custom_forward(*flat_tensors)
        raise ValueError('Invalid activation recompute method.')


class MultiTokenPredictionBlock(McoreMultiTokenPredictionBlock):
    """Upstream MTP block + per-depth bridge parameter injection.

    Per-forward bridge state lives on block attributes (no upstream block/layer
    forward takes ``**kwargs``) and is read by :class:`MultiTokenPredictionLayer` through a
    back-reference. 0.18/0.19 get the bridge's manual per-depth loop; 0.20+ and dev
    (native ``roll_depth`` / ``mhc_multistream``) delegate the loop to upstream.
    """

    # Per-forward bridge state, consumed by MultiTokenPredictionLayer via _bridge_block.
    _bridge_decoder_input: Optional[torch.Tensor] = None
    _bridge_extras: Optional[Dict[str, Any]] = None
    _bridge_position_ids: Optional[torch.Tensor] = None

    def __init__(self, config, spec, *args, **kwargs):
        super().__init__(config, spec, *args, **kwargs)
        for layer in self.layers:
            # Bypass nn.Module.__setattr__: a child registration would create a
            # block<->layer cycle that breaks children()/_apply/state_dict.
            layer.__dict__['_bridge_block'] = self

    def forward(self, input_ids, position_ids, hidden_states, attention_mask, **kwargs):
        if kwargs.get('inference_params') is not None:
            raise NotImplementedError('MTP inference is not supported by mcore-bridge')
        caps = get_mtp_capabilities()

        decoder_input = kwargs.pop('decoder_input', None)
        mhc = kwargs.pop('mhc_multistream', None)
        self._bridge_decoder_input = decoder_input
        # Block-entry position_ids for the RoPE shift (see MultiTokenPredictionLayer.forward).
        self._bridge_position_ids = position_ids
        try:
            # dev with native mhc + roll_depth: upstream drives the loop.
            if caps.has_roll_context and caps.has_mhc_multistream:
                return super().forward(input_ids, position_ids, hidden_states, attention_mask,
                                       **self._split_dev_kwargs(kwargs, mhc))

            # All other versions: manual depth tracking
            return self._forward_tracked(
                input_ids, position_ids, hidden_states, attention_mask, mhc_multistream=mhc, **kwargs)
        finally:
            self._bridge_decoder_input = None
            self._bridge_extras = None
            self._bridge_position_ids = None

    def _split_dev_kwargs(self, kwargs: dict, mhc) -> dict:
        """COMPAT(dev): route kwargs for the dev block forward. Keys the dev layer does not
        declare (bridge extras such as ``shared_kv_states``) are moved to the
        extras channel instead of being splatted, which would raise TypeError.
        """
        caps = get_mtp_capabilities()
        block_ok = set(caps.block_forward_params)
        layer_ok = set(caps.layer_forward_params)
        passed = {}
        extras = {}
        for k, v in kwargs.items():
            if k in block_ok:
                passed[k] = v
            else:
                extras[k] = v
        ebk = dict(passed.pop('extra_block_kwargs', None) or {})
        layer_ebk = {k: v for k, v in ebk.items() if k in layer_ok}
        extras.update({k: v for k, v in ebk.items() if k not in layer_ok})
        if layer_ebk:
            passed['extra_block_kwargs'] = layer_ebk
        if mhc is not None:
            passed['mhc_multistream'] = mhc
        self._bridge_extras = extras or None
        return passed

    def _forward_tracked(self, input_ids, position_ids, hidden_states, attention_mask, mhc_multistream=None, **kwargs):
        """Manual per-depth loop: releases' block forward accepts no per-depth hooks."""
        caps = get_mtp_capabilities()
        extra = dict(kwargs.pop('extra_block_kwargs', None) or {})
        kwargs = {**kwargs, **extra}

        offset = get_mtp_layer_offset(self.config, self.vp_stage)
        assert offset == 0, (f'MTP does not support a pipeline offset (got {offset}): process_mtp_loss chunks the '
                             'output by 1 + mtp_num_layers, which only matches when no offset chunks are prepended.')
        hs_list = list(torch.chunk(hidden_states, 1 + offset, dim=0))
        hs = hs_list[offset]

        if mhc_multistream is not None:
            mhc_chunks = list(torch.chunk(mhc_multistream, 1 + offset, dim=0))
            depth_in = mhc_chunks[offset]
        else:
            depth_in = hs

        # COMPAT(dev): mtp_detach_heads is dev-only.
        if caps.has_detach_heads and getattr(self.config, 'mtp_detach_heads', False):
            depth_in = depth_in.detach()

        # Unroll count = logical depth (mtp_unroll_steps mirrors mtp_num_layers); accept the
        # v5 mtp_shared_weights spelling of the repeated flag too.
        n = self.config.mtp_unroll_steps or self.config.mtp_num_layers or 0
        repeated = (
            getattr(self.config, 'mtp_use_repeated_layer', False) or getattr(self.config, 'mtp_shared_weights', False))

        # Keys the upstream layer forward declares go through verbatim;
        # everything else is a bridge extra for the inner TransformerLayer.
        allowed = set(caps.layer_forward_params)
        base_kw = {k: v for k, v in kwargs.items() if k in allowed}
        self._bridge_extras = {k: v for k, v in kwargs.items() if k not in allowed} or None

        for it in range(n):
            idx = 0 if repeated else it
            layer = self.layers[idx]

            lk = dict(base_kw)
            lk['_bridge_depth'] = it + 1

            res = layer(
                input_ids=input_ids,
                position_ids=position_ids,
                hidden_states=depth_in,
                attention_mask=attention_mask,
                **lk)

            values = tuple(res)
            if len(values) == 5:
                hs_out, input_ids, position_ids, pmask, mtp_input_mask = values
                base_kw['padding_mask'] = pmask
                if 'mtp_input_mask' not in allowed:
                    raise RuntimeError('Upstream MTP layer returns mtp_input_mask but does not accept it')
                base_kw['mtp_input_mask'] = mtp_input_mask
            elif len(values) == 4:
                hs_out, input_ids, position_ids, pmask = values
                base_kw['padding_mask'] = pmask
            elif len(values) == 3:
                hs_out, input_ids, position_ids = values
            else:
                raise ValueError(f'Unexpected MTP layer result length: {len(values)}')

            if mhc_multistream is not None:
                mhc_chunks.append(hs_out)
                hs_list.append(layer._postprocess(hs_out))
                depth_in = hs_out
            else:
                hs_list.append(hs_out)
                depth_in = hs_out

        return torch.cat(hs_list, dim=0)


def prepare_mtp_loss_mask(labels: Optional[torch.Tensor], loss_mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Merge ``labels == -100`` into *loss_mask* so upstream
    ``process_mtp_loss`` sees a clean mask.

    Callers hand in either a long mask (Megatron) or a float one (twinkle's
    ``MtpTrainingState.loss_mask`` casts to float32 before the shift); normalize to bool so
    ``&`` does not hit ``bitwise_and_cuda`` for floating dtypes. Upstream multiplies/sums the
    mask, where bool promotes to the loss dtype as before.
    """
    if labels is None:
        return None if loss_mask is None else loss_mask.to(torch.bool)
    valid = labels != -100
    if loss_mask is None:
        return valid
    return loss_mask.to(torch.bool) & valid


def _call_roll_tensor(
    tensor: torch.Tensor,
    *,
    shifts: int = -1,
    dims: int = -1,
    cp_group=None,
    packed_seq_params=None,
    return_sum: Optional[bool] = None,
    cp_layout: Optional[str] = None,
):
    """Call upstream ``roll_tensor`` forwarding 0.20+ kwargs only when supported.

    Megatron 0.18/0.19 ``roll_tensor`` only accepts
    ``(tensor, shifts=-1, dims=-1, cp_group=None, packed_seq_params=None)``,
    whereas 0.20+ added ``return_sum`` and ``cp_layout``.
    """
    roll_fn = _mtp_mod.roll_tensor
    params = _params(roll_fn)
    kwargs = {'shifts': shifts, 'dims': dims, 'cp_group': cp_group, 'packed_seq_params': packed_seq_params}
    if return_sum is not None and 'return_sum' in params:
        kwargs['return_sum'] = return_sum
    if cp_layout is not None and 'cp_layout' in params:
        kwargs['cp_layout'] = cp_layout
    return roll_fn(tensor, **kwargs)


def _process_mtp_loss_chunked(
    hidden_states: torch.Tensor,
    labels: Optional[torch.Tensor],
    loss_mask: Optional[torch.Tensor],
    output_layer,
    output_weight: Optional[torch.Tensor],
    is_training: bool,
    compute_language_model_loss: Callable,
    config,
    cp_group=None,
    tp_group=None,
    packed_seq_params=None,
    scale_logits_fn=None,
    input_ids=None,
    mtp_input_mask=None,
    metric_avg_group=None,
    main_hidden_states=None,
    runtime_gather_output: Optional[bool] = False,
) -> torch.Tensor:
    from megatron.core import parallel_state

    from .modules.chunked_lm_head_ce import chunked_lm_head_cross_entropy

    MTPLossAutoScaler = _mtp_mod.MTPLossAutoScaler
    MTPLossLoggingHelper = _mtp_mod.MTPLossLoggingHelper

    hidden_states_list = torch.chunk(hidden_states, 1 + config.mtp_num_layers, dim=0)
    hidden_states = hidden_states_list[0] if main_hidden_states is None else main_hidden_states

    derived_labels_from_input_ids = False
    if labels is None:
        if input_ids is None:
            return hidden_states
        labels, _ = _call_roll_tensor(
            input_ids,
            shifts=-1,
            dims=-1,
            cp_group=cp_group,
            packed_seq_params=packed_seq_params,
            return_sum=False,
            cp_layout=getattr(config, 'attention_cp_layout', 'zigzag'),
        )
        derived_labels_from_input_ids = True

    if getattr(config, 'mtp_detach_heads', False):
        if output_weight is not None:
            output_weight = output_weight.detach()
        else:
            output_weight = output_layer.weight.detach()

    mtp_labels = labels.clone()
    if loss_mask is None:
        loss_mask = torch.ones_like(mtp_labels)
    if derived_labels_from_input_ids:
        loss_mask, _ = _call_roll_tensor(
            loss_mask,
            shifts=-1,
            dims=-1,
            cp_group=cp_group,
            packed_seq_params=packed_seq_params,
            return_sum=False,
            cp_layout=getattr(config, 'attention_cp_layout', 'zigzag'),
        )

    original_num_tokens = loss_mask.sum()
    cumulative_mtp_input_mask = None
    if mtp_input_mask is not None:
        mtp_input_mask = mtp_input_mask.to(dtype=torch.bool)

    roll_contiguous_fn = getattr(_mtp_mod, 'roll_contiguous_fields', None)
    for mtp_layer_number in range(config.mtp_num_layers):
        if getattr(config, 'attention_cp_layout', 'zigzag') == 'contiguous' and roll_contiguous_fn is not None:
            mtp_labels, loss_mask, mtp_input_mask = roll_contiguous_fn((mtp_labels, loss_mask, mtp_input_mask),
                                                                       cp_group, packed_seq_params)
            layer_loss_mask = loss_mask
            if mtp_input_mask is not None:
                cumulative_mtp_input_mask = (
                    mtp_input_mask if cumulative_mtp_input_mask is None else
                    (cumulative_mtp_input_mask & mtp_input_mask))
                layer_loss_mask = loss_mask * cumulative_mtp_input_mask
            num_tokens = layer_loss_mask.sum()
        else:
            mtp_labels, _ = _call_roll_tensor(
                mtp_labels,
                shifts=-1,
                dims=-1,
                cp_group=cp_group,
                packed_seq_params=packed_seq_params,
                return_sum=False,
            )
            if mtp_input_mask is not None:
                mask_metadata = torch.cat((loss_mask, mtp_input_mask.to(dtype=loss_mask.dtype)), dim=0)
                mask_metadata, _ = _call_roll_tensor(
                    mask_metadata,
                    shifts=-1,
                    dims=-1,
                    cp_group=cp_group,
                    packed_seq_params=packed_seq_params,
                    return_sum=False,
                )
                loss_mask, mtp_input_mask = mask_metadata.chunk(2, dim=0)
                mtp_input_mask = mtp_input_mask.to(dtype=torch.bool)
                cumulative_mtp_input_mask = (
                    mtp_input_mask if cumulative_mtp_input_mask is None else
                    (cumulative_mtp_input_mask & mtp_input_mask))
                layer_loss_mask = loss_mask * cumulative_mtp_input_mask
                num_tokens = layer_loss_mask.sum()
            else:
                loss_mask, rolled_num_tokens = _call_roll_tensor(
                    loss_mask,
                    shifts=-1,
                    dims=-1,
                    cp_group=cp_group,
                    packed_seq_params=packed_seq_params,
                )
                layer_loss_mask = loss_mask
                num_tokens = rolled_num_tokens

        if is_training:
            mtp_loss, correct, total = chunked_lm_head_cross_entropy(
                hidden_states_list[mtp_layer_number + 1],
                mtp_labels,
                output_layer,
                compute_language_model_loss,
                output_weight=output_weight,
                tp_group=tp_group,
                scale_logits_fn=scale_logits_fn,
                acc_mask=layer_loss_mask,
                runtime_gather_output=runtime_gather_output,
            )
        else:
            mtp_loss = chunked_lm_head_cross_entropy(
                hidden_states_list[mtp_layer_number + 1],
                mtp_labels,
                output_layer,
                compute_language_model_loss,
                output_weight=output_weight,
                tp_group=tp_group,
                scale_logits_fn=scale_logits_fn,
                runtime_gather_output=runtime_gather_output,
            )

        mtp_loss = layer_loss_mask * mtp_loss
        if is_training:
            mtp_loss_for_log = (torch.sum(mtp_loss) * (num_tokens > 0).to(mtp_loss.dtype)) / num_tokens.clamp(min=1)
            avg_grp = metric_avg_group
            if avg_grp is None:
                avg_grp = parallel_state.get_data_parallel_group(with_context_parallel=True)
            if (hasattr(MTPLossLoggingHelper, 'save_metrics_to_tracker') and correct is not None and total is not None):
                MTPLossLoggingHelper.save_metrics_to_tracker(
                    mtp_loss_for_log,
                    correct,
                    total,
                    mtp_layer_number,
                    config.mtp_num_layers,
                    avg_group=avg_grp,
                )
            elif hasattr(MTPLossLoggingHelper, 'save_loss_to_tracker'):
                MTPLossLoggingHelper.save_loss_to_tracker(
                    mtp_loss_for_log,
                    mtp_layer_number,
                    config.mtp_num_layers,
                    avg_group=avg_grp,
                )
        mtp_loss_scale = config.mtp_loss_scaling_factor / config.mtp_num_layers
        if config.calculate_per_token_loss:
            num_tokens_safe = torch.clamp(num_tokens, min=1)
            mtp_loss_normalized = mtp_loss_scale * mtp_loss * (original_num_tokens / num_tokens_safe)
            hidden_states = MTPLossAutoScaler.apply(hidden_states, mtp_loss_normalized)
        else:
            safe_num_tokens = num_tokens.clamp(min=1)
            hidden_states = MTPLossAutoScaler.apply(hidden_states, mtp_loss_scale * mtp_loss / safe_num_tokens)

    return hidden_states


def process_mtp_loss(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: Optional[torch.Tensor],
    output_layer: Callable,
    output_weight: Optional[torch.Tensor],
    runtime_gather_output: Optional[bool],
    is_training: bool,
    compute_language_model_loss: Callable,
    config,
    cp_group=None,
    packed_seq_params=None,
    **extra,
) -> torch.Tensor:
    from .modules.chunked_lm_head_ce import can_use_chunked_lm_head_ce
    has_custom_transform = False
    has_custom_loss = False
    if hasattr(output_layer, '_model'):
        from .gpt_model import GPTModel
        model_cls = type(output_layer._model)
        has_custom_transform = model_cls._forward_output_layer is not GPTModel._forward_output_layer
        has_custom_loss = model_cls.compute_language_model_loss is not GPTModel.compute_language_model_loss
    check_labels = labels if labels is not None else extra.get('input_ids')
    num_chunks = 1 + int(getattr(config, 'mtp_num_layers', 0))
    if hidden_states.dim() == 3 and num_chunks > 0 and hidden_states.shape[0] % num_chunks == 0:
        per_head_shape = (hidden_states.shape[0] // num_chunks, hidden_states.shape[1], hidden_states.shape[2])
    else:
        per_head_shape = ()
    fp8_or_fp4_on_lm_head = (
        bool(getattr(config, 'fp8', None) or getattr(config, 'fp4', None))
        and not getattr(config, 'first_last_layers_bf16', False))
    use_chunked = (not getattr(config, 'fp16_lm_cross_entropy', False) and not fp8_or_fp4_on_lm_head
                   and not getattr(config, 'output_cross_entropy_loss', False) and can_use_chunked_lm_head_ce(
                       output_layer,
                       check_labels,
                       output_weight=output_weight,
                       runtime_gather_output=runtime_gather_output,
                       has_custom_output_transform=has_custom_transform,
                       has_custom_loss=has_custom_loss,
                       hidden_states_shape=per_head_shape,
                       tp_group=extra.get('tp_group'),
                   ))
    if use_chunked:
        return _process_mtp_loss_chunked(
            hidden_states=hidden_states,
            labels=labels,
            loss_mask=loss_mask,
            output_layer=output_layer,
            output_weight=output_weight,
            is_training=is_training,
            compute_language_model_loss=compute_language_model_loss,
            config=config,
            cp_group=cp_group,
            tp_group=extra.get('tp_group'),
            packed_seq_params=packed_seq_params,
            scale_logits_fn=extra.get('scale_logits_fn'),
            input_ids=extra.get('input_ids'),
            mtp_input_mask=extra.get('mtp_input_mask'),
            metric_avg_group=extra.get('metric_avg_group'),
            main_hidden_states=extra.get('main_hidden_states'),
            runtime_gather_output=runtime_gather_output,
        )
    accepted_kwargs = set(_PROCESS_MTP_LOSS_PARAMS)
    optional_kwargs = {'runtime_gather_output': runtime_gather_output, **extra}
    return _upstream_process_mtp_loss(
        hidden_states=hidden_states,
        labels=labels,
        loss_mask=loss_mask,
        output_layer=output_layer,
        output_weight=output_weight,
        is_training=is_training,
        compute_language_model_loss=compute_language_model_loss,
        config=config,
        cp_group=cp_group,
        packed_seq_params=packed_seq_params,
        **{
            k: v
            for k, v in optional_kwargs.items() if k in accepted_kwargs
        })


def adapt_mtp_block_spec(config, mtp_block_spec):
    """Swap the upstream layer class for :class:`MultiTokenPredictionLayer`.

    A spec that already carries a model-specific layer subclass is left untouched:
    those layers own semantics the bridge adapter must not replace.
    """
    if mtp_block_spec is None:
        return None
    for ls in mtp_block_spec.layer_specs:
        module = getattr(ls, 'module', None)
        if module is None or module is McoreMultiTokenPredictionLayer:
            ls.module = MultiTokenPredictionLayer
    return mtp_block_spec


def get_mtp_block_cls(config):
    """Block class for MTP construction (used by ModelLoader patch ctx)."""
    return MultiTokenPredictionBlock
