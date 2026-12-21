# Copyright (c) ModelScope Contributors. All rights reserved.

import copy
import dataclasses
import torch
from torch import Tensor

from ...utils import gc_collect, get_current_device, get_logger, use_ngram_embedding_cpu_offload
from ...utils.megatron_utils import split_cp_inputs
from ..v41_fake_quant import fake_mxfp8_activation, v41_fake_qat_enabled
from .engram_fp8 import CpuFp8EngramEmbedding, Fp8EngramEmbedding, fp8_quant_declared

# Per-row scale block of the released V4.1 tables (32x32 quantize_config, row-scaled table).
DEEPSEEK_V41_ENGRAM_BLOCK_SIZE = 32

logger = get_logger()

try:
    from megatron.core import mpu
    from megatron.core.models.engram.config import EngramConfig
    from megatron.core.models.engram.engram import Engram
    from megatron.core.models.engram.hashing import (compress_token_ids, shift_right_reset_at_eos,
                                                     slice_hashes_for_sequence_parallel)
    from megatron.core.transformer.transformer_layer import HyperConnectionTransformerLayer, TransformerLayer
    from megatron.core.utils import get_pg_size, nvtx_range_pop, nvtx_range_push
except ImportError:
    EngramConfig = None
    Engram = torch.nn.Module
    HyperConnectionTransformerLayer = None
    TransformerLayer = None


def has_native_engram() -> bool:
    """Return whether the installed Megatron-Core includes the official Engram extension."""
    return EngramConfig is not None


class _RelaxedParallelismView:
    """Read-only config view hiding the CP and VPP guards from Engram's validators.

    CP is safe because V4.1 hashes the full sequence locally then slices its own interval; VPP
    is safe because Engram.forward is self-contained and block-aligned stages never split a
    layer. The shared transformer config is never mutated.
    """

    context_parallel_size = 1
    virtual_pipeline_model_parallel_size = None

    def __init__(self, transformer_config):
        self._transformer_config = transformer_config

    def __getattr__(self, name):
        return getattr(self._transformer_config, name)


class _RecomputeDeferredView:
    """Read-only view hiding ``recompute_granularity`` from Engram's blanket reject.

    The V4.1 hybrid backbone owns the recompute policy and threads ``input_ids`` through the
    replayed Engram forward; every other unsupported-feature check stays live.
    """

    recompute_granularity = None

    def __init__(self, transformer_config):
        self._transformer_config = transformer_config

    def __getattr__(self, name):
        return getattr(self._transformer_config, name)


if EngramConfig is not None:

    class DeepseekV41EngramConfig(EngramConfig):
        """Translate 0-based checkpoint hash IDs to 1-based Megatron placement IDs."""

        def __init__(self, *, placement_layer_ids, hash_layer_ids, excluded_token_ids=(), **kwargs):
            self.hash_layer_ids = tuple(hash_layer_ids)
            placement_layer_ids = tuple(placement_layer_ids)
            if len(placement_layer_ids) != len(self.hash_layer_ids):
                raise ValueError('Engram placement and hash layer IDs must have the same length.')
            self.excluded_token_ids = tuple(excluded_token_ids)
            super().__init__(layer_ids=placement_layer_ids, **kwargs)
            hash_multipliers = self.layer_multipliers
            self.layer_multipliers = {
                placement: hash_multipliers[source]
                for placement, source in zip(placement_layer_ids, self.hash_layer_ids)
            }

        def _load_tokenizer_map(self):
            # The artifact and hash multipliers use checkpoint-native 0-based IDs, while the
            # TransformerLayer composition point validates and selects 1-based layer numbers.
            placement_layer_ids = self.layer_ids
            self.layer_ids = self.hash_layer_ids
            try:
                return super()._load_tokenizer_map()
            finally:
                self.layer_ids = placement_layer_ids

        def _validate_parallelism(self, transformer_config, sequence_length):
            # Drop only the CP and VPP rejections (safe on the V4.1 hybrid path); apply CP to the
            # rank-local slice before delegating the remaining checks.
            context_parallel_size = transformer_config.context_parallel_size
            if sequence_length is not None:
                # The SP checks compare against a rank-local slice, which CP shortens first.
                sequence_length = sequence_length // context_parallel_size
            super()._validate_parallelism(_RelaxedParallelismView(transformer_config), sequence_length)

        def _validate_packed_sequences(self, transformer_config, packed_sequences):
            # V4.1 restarts n-gram windows at cu_seqlens document boundaries, so packed THD rows
            # are safe; keep the remaining packed checks from super().
            variant_spec = self.variant_spec
            self.variant_spec = dataclasses.replace(variant_spec, resets_windows_at_boundary_token=True)
            try:
                super()._validate_packed_sequences(transformer_config, packed_sequences)
            finally:
                self.variant_spec = variant_spec

        def _validate_unsupported_features(self, transformer_config, use_fsdp):
            # Defer the activation-recomputation decision to the V4.1 hybrid backbone (see
            # _RecomputeDeferredView); keep every other Engram unsupported-feature check live.
            super()._validate_unsupported_features(_RecomputeDeferredView(transformer_config), use_fsdp)
else:
    DeepseekV41EngramConfig = None


def build_deepseek_v41_engram_config(**kwargs):
    """Build the DeepSeek adapter over NVIDIA's official Engram configuration."""
    if DeepseekV41EngramConfig is None:
        raise RuntimeError('DeepSeek-V4.1 Engram requires NVIDIA Megatron-LM Engram support. '
                           'Install the official Engram extension or disable Engram.')
    return DeepseekV41EngramConfig(**kwargs)


def _hash_token_windows(
    token_windows: Tensor,
    tokenizer_remap: Tensor | None,
    multipliers: Tensor,
    table_sizes: Tensor,
    max_ngram_order: int,
    num_hash_heads: int,
    boundary_token_id: int,
    invalid_token_id: int | None = None,
) -> Tensor:
    if token_windows.ndim != 3 or token_windows.shape[-1] != max_ngram_order:
        raise ValueError('Engram token windows must have shape [batch, sequence, max_ngram_order], '
                         f'got {token_windows.shape}.')
    tokens = token_windows.to(torch.int64)
    compressed = tokens if tokenizer_remap is None else compress_token_ids(tokens, tokenizer_remap)
    suffixes = []
    blocked = torch.zeros_like(compressed[..., 0], dtype=torch.bool)
    for shift in range(max_ngram_order):
        source = compressed[..., shift]
        if invalid_token_id is not None:
            blocked = blocked | (source == invalid_token_id)
            source = torch.where(blocked, source.new_full((), boundary_token_id), source)
        suffixes.append(source)

    hashes = []
    table_index = 0
    for order in range(2, max_ngram_order + 1):
        mixed = suffixes[0] * multipliers[0]
        for suffix_index in range(1, order):
            mixed = torch.bitwise_xor(mixed, suffixes[suffix_index] * multipliers[suffix_index])
        for _ in range(num_hash_heads):
            hashes.append(torch.remainder(mixed, table_sizes[table_index]))
            table_index += 1
    return torch.stack(hashes, dim=-1)


def _positions_in_segment(cu_seqlens: Tensor | None, sequence_length: int, device) -> Tensor:
    """Distance from each position to the start of the document that contains it.

    Without ``cu_seqlens`` the whole row is one document, so this is just the position
    index and the window is only padded at the row start.
    """
    positions = torch.arange(sequence_length, device=device, dtype=torch.int64)
    if cu_seqlens is None:
        return positions
    boundaries = cu_seqlens.reshape(-1).to(device=device, dtype=torch.int64)
    if int(boundaries[-1]) != sequence_length:
        raise ValueError(f'Engram cu_seqlens ends at {int(boundaries[-1])} but the hashed sequence has '
                         f'{sequence_length} tokens; cu_seqlens must describe the full packed row.')
    segment_index = torch.searchsorted(boundaries, positions, right=True) - 1
    return positions - boundaries[segment_index]


def to_sequence_major(embedded: Tensor) -> Tensor:
    """Reorder ``[B, S, D]`` embedding output to ``[S, B, D]`` with canonical strides.

    ``embedded.transpose(0, 1).contiguous()`` looks equivalent, but for ``B == 1`` the size-1
    dimension is ignored by the contiguity check, so ``.contiguous()`` (and a same-shape
    ``.reshape``) is a no-op and the stale ``(D, S * D, 1)`` stride survives. Feeding that into
    ``nn.Linear`` makes some backends take a broadcasting path and allocate ``S x out_features x
    in_features`` per call (observed 53-217 GiB on MUSA for DeepSeek-V4.1 Engram). Going through
    the 2-D view forces a real copy whenever the layout is not canonical.
    """
    batch, seq, dim = embedded.shape
    return embedded.movedim(0, 1).reshape(-1, dim).view(seq, batch, dim)


def _build_ngram_hashes(
    input_ids: Tensor,
    tokenizer_remap: Tensor | None,
    multipliers: Tensor,
    table_sizes: Tensor,
    max_ngram_order: int,
    num_hash_heads: int,
    boundary_token_id: int,
    reset_at_boundary: bool,
    cu_seqlens: Tensor | None = None,
) -> Tensor:
    tokens = input_ids.to(torch.int64)
    compressed = tokens if tokenizer_remap is None else compress_token_ids(tokens, tokenizer_remap)
    sequence_length = compressed.shape[1]
    if reset_at_boundary:
        suffixes = [shift_right_reset_at_eos(compressed, shift, boundary_token_id) for shift in range(max_ngram_order)]
    else:
        # Packed rows need document starts from cu_seqlens to keep n-grams inside one document;
        # with cu_seqlens=None this reduces to padding the window at the row start.
        if cu_seqlens is not None and compressed.shape[0] != 1:
            raise ValueError('Engram cu_seqlens-based window reset expects a single packed row, got '
                             f'batch size {compressed.shape[0]}.')
        position_in_segment = _positions_in_segment(cu_seqlens, sequence_length, compressed.device).unsqueeze(0)
        suffixes = [compressed]
        for shift in range(1, max_ngram_order):
            shifted = torch.nn.functional.pad(compressed, (shift, 0), value=boundary_token_id)[:, :sequence_length]
            suffixes.append(torch.where(position_in_segment >= shift, shifted, shifted.new_full((), boundary_token_id)))
    return _hash_token_windows(
        torch.stack(suffixes, dim=-1),
        tokenizer_remap=None,
        multipliers=multipliers,
        table_sizes=table_sizes,
        max_ngram_order=max_ngram_order,
        num_hash_heads=num_hash_heads,
        boundary_token_id=boundary_token_id,
        invalid_token_id=-1,
    )


class DeepseekV41Engram(Engram):
    """DeepSeek V4.1 Engram without projection bias or the Qwen short-conv branch."""

    def __init__(self, config, *args, **kwargs):
        if EngramConfig is None:
            raise RuntimeError('The installed Megatron-Core does not provide Engram.')
        cpu_offload = use_ngram_embedding_cpu_offload()
        init_config = copy.copy(config) if cpu_offload else config
        if cpu_offload:
            init_config.use_cpu_initialization = True
        super().__init__(init_config, *args, **kwargs)
        if cpu_offload:
            from .engram_cpu import retain_tables_on_cpu
            retain_tables_on_cpu(self.embedding)
            get_logger().warning_once('DeepSeek-V4.1 Engram embedding tables are frozen on CPU; '
                                      'only requested rows are transferred to the accelerator.')
            self.config = self.embedding.config = config
            for table in self.embedding.tables:
                table.config = config
            if not config.use_cpu_initialization:
                self.to(device=get_current_device())
        # PR #7231's DeepSeek variant predates the released V4.1 checkpoint layout.
        # Keep its initialized weights but remove parameters absent from that checkpoint.
        self.value_projection.register_parameter('bias', None)
        self.key_projection.register_parameter('bias', None)
        self.conv_norm = None
        self.short_conv = None
        self._maybe_use_fp8_tables()

    def _maybe_use_fp8_tables(self) -> None:
        """Swap the bf16 row shards for the fp8-resident store when the checkpoint declares them."""
        cpu_offload = use_ngram_embedding_cpu_offload()
        emb_cls = CpuFp8EngramEmbedding if cpu_offload else Fp8EngramEmbedding
        if emb_cls is None or isinstance(self.embedding, emb_cls):
            return
        if not fp8_quant_declared(getattr(self, 'config', None)):
            return
        source = self.embedding
        first = source.tables[0]
        spec = dict(
            table_sizes=source.table_sizes,
            embedding_dim=source.embedding_dim,
            ep_group=source.ep_group,
            tp_group=first.tp_group,
            expt_dp_group=first.expt_dp_group)
        # Free the bf16 shards first; holding both peaks at 3x the checkpoint bytes.
        self.embedding = None
        del source, first
        gc_collect()
        if cpu_offload:
            init_config = copy.copy(self.config)
            init_config.use_cpu_initialization = True
            embedding = emb_cls(config=init_config, block_size=DEEPSEEK_V41_ENGRAM_BLOCK_SIZE, **spec)
            embedding.config = self.config
            for table in embedding.tables:
                table.config = self.config
            if not self.config.use_cpu_initialization:
                embedding.to(device=get_current_device())
            self.embedding = embedding
            logger.info('DeepSeek-V4.1 Engram tables are fp8-resident on CPU and not trained.')
            return
        self.embedding = emb_cls(config=self.config, block_size=DEEPSEEK_V41_ENGRAM_BLOCK_SIZE, **spec)
        logger.info('DeepSeek-V4.1 Engram tables are fp8-resident and not trained.')

    def _mask_excluded_tokens(self, input_ids: Tensor) -> tuple[Tensor, Tensor]:
        live = torch.ones_like(input_ids, dtype=torch.bool)
        for token_id in self.engram_config.excluded_token_ids:
            live = live & (input_ids != token_id)
        return torch.where(live, input_ids, input_ids.new_full((), -1)), live

    def _build_hash_ids(self, input_ids: Tensor, cu_seqlens: Tensor | None = None) -> tuple[Tensor, Tensor]:
        masked_ids, live = self._mask_excluded_tokens(input_ids)
        hashes = _build_ngram_hashes(
            masked_ids,
            self.tokenizer_remap,
            self.hash_multipliers,
            self.table_sizes,
            self.engram_config.max_ngram_order,
            self.engram_config.num_hash_heads,
            self.engram_config.hash_boundary_token_id,
            self.engram_config.variant_spec.resets_windows_at_boundary_token,
            cu_seqlens=cu_seqlens,
        )
        return hashes, live

    def _cp_local_sequence_length(self, hidden_states: Tensor) -> int:
        """Length of this rank's CP slice, undoing the innermost SP split first."""
        length = hidden_states.shape[0]
        if self.config.sequence_parallel:
            length *= get_pg_size(self.tp_group)
        return length

    def _gather_input_ids_for_context_parallel(self, input_ids: Tensor, local_sequence_length: int) -> Tensor:
        """Restore the full token sequence so every rank hashes identical n-gram windows.

        input_ids may arrive CP-sharded (text models) or full (multimodal models); re-align
        only when the lengths disagree.
        """
        cp_size = self.config.context_parallel_size
        present = input_ids.shape[1]
        if present == local_sequence_length * cp_size:
            return input_ids
        if present != local_sequence_length:
            raise ValueError(f'Engram input_ids length {present} matches neither this CP rank slice '
                             f'({local_sequence_length}) nor the full sequence '
                             f'({local_sequence_length * cp_size}).')
        shards = [torch.empty_like(input_ids) for _ in range(cp_size)]
        torch.distributed.all_gather(shards, input_ids.contiguous(), group=mpu.get_context_parallel_group())
        # Contiguous partitioning gives rank r the block [r * local, (r + 1) * local), so
        # concatenating the gathered shards in rank order rebuilds the original token order.
        return torch.cat(shards, dim=1)

    def _slice_for_context_parallel(self, hashes: Tensor) -> Tensor:
        """Select this rank's CP interval after the hashes were computed globally."""
        if self.config.context_parallel_size == 1:
            return hashes
        return split_cp_inputs(hashes, None, 1, cp_partition_mode='contiguous')

    def _forward_v41_fake_qat(self, hidden_states, streams, memory, live, full_output):
        memory = fake_mxfp8_activation(memory)
        key_raw = self.key_projection(memory).view_as(streams).float()
        value = self.value_projection(memory).float()
        hidden = streams.float()
        q_weight = self.query_norm.weight.float().view(1, 1, self.num_streams, self.hidden_size)
        k_weight = self.key_norm.weight.float().view(1, 1, self.num_streams, self.hidden_size)
        if getattr(self.query_norm, 'zero_centered', False):
            q_weight = q_weight + 1.0
        if getattr(self.key_norm, 'zero_centered', False):
            k_weight = k_weight + 1.0
        eps = self.query_norm.eps
        hidden_rms = torch.rsqrt(hidden.square().mean(dim=-1, keepdim=True) + eps)
        key_rms = torch.rsqrt(key_raw.square().mean(dim=-1, keepdim=True) + eps)
        dot = (hidden * q_weight * k_weight * key_raw).sum(dim=-1)
        dot = dot * hidden_rms.squeeze(-1) * key_rms.squeeze(-1) / self.hidden_size**0.5
        gate_input = dot.abs().clamp_min(1e-6).sqrt() * dot.sign()
        gate = torch.sigmoid(gate_input)
        gate = torch.where(live.unsqueeze(-1), gate, torch.zeros_like(gate))
        delta = gate.unsqueeze(-1) * value.unsqueeze(2)
        output = (hidden + delta) if full_output else delta
        return output.to(hidden_states.dtype).reshape(hidden_states.shape)

    def forward(self,
                hidden_states: Tensor,
                input_ids: Tensor,
                inference_context=None,
                *,
                full_output: bool = False) -> Tensor:
        if inference_context is None:
            inference_context = getattr(self, '_bridge_inference_context', None)
        if inference_context is not None:
            raise RuntimeError('DeepSeek-V4.1 Engram inference is not wired into this integration; rollout runs '
                               'through vLLM, so the Engram module supports the training forward only.')
        packed_seq_params = getattr(self, '_bridge_packed_seq_params', None)
        if hidden_states.ndim != 3:
            raise ValueError(f'Engram hidden_states must be [S,B,H], got {hidden_states.shape}.')
        expected_hidden = self.num_streams * self.hidden_size
        if hidden_states.shape[-1] != expected_hidden:
            raise ValueError(f'Engram expected hidden width {expected_hidden}, got {hidden_states.shape[-1]}.')
        context_parallel = self.config.context_parallel_size > 1

        cu_seqlens = None
        if packed_seq_params is not None and getattr(packed_seq_params, 'qkv_format', None) == 'thd':
            # cu_seqlens_q stays global: the data pipeline builds it before the CP split.
            cu_seqlens = getattr(packed_seq_params, 'cu_seqlens_q', None)
            cp_partition_mode = getattr(packed_seq_params, 'cp_partition_mode', 'zigzag')
        else:
            # Non-packed CP carries the partition layout on the transformer config instead of on
            # packed_seq_params (see mm_gpt_model's CP data path).
            cp_partition_mode = getattr(self.config, 'cp_partition_mode', 'zigzag')
        if context_parallel and cp_partition_mode != 'contiguous':
            # Gather/slice assume contiguous CP blocks; a zigzag layout would mis-align the
            # hashes with the local hidden states, so fail loud on every CP path.
            raise ValueError("Engram with context parallelism requires cp_partition_mode='contiguous', "
                             'matching the DSv4 THD CP forward.')

        nvtx_range_push('engram.hash')
        try:
            if context_parallel:
                input_ids = self._gather_input_ids_for_context_parallel(input_ids,
                                                                        self._cp_local_sequence_length(hidden_states))
            hash_ids, live_tokens = self._build_hash_ids(input_ids, cu_seqlens)
            live_tokens = live_tokens.unsqueeze(-1)
            # CP is the outer split and SP the inner one, so undo them in that order.
            hash_ids = self._slice_for_context_parallel(hash_ids)
            live_tokens = self._slice_for_context_parallel(live_tokens)
            hash_ids = slice_hashes_for_sequence_parallel(hash_ids, hidden_states.shape[0], self.tp_group)
            live_tokens = slice_hashes_for_sequence_parallel(live_tokens, hidden_states.shape[0],
                                                             self.tp_group).squeeze(-1)
        finally:
            nvtx_range_pop('engram.hash')

        nvtx_range_push('engram.lookup')
        try:
            memory = to_sequence_major(self.embedding(hash_ids).flatten(start_dim=-2))
        finally:
            nvtx_range_pop('engram.lookup')
        streams = hidden_states.view(hidden_states.shape[0], hidden_states.shape[1], self.num_streams, self.hidden_size)
        live = live_tokens.transpose(0, 1)
        if v41_fake_qat_enabled(self.config):
            # vLLM feeds FP8 table rows into MXFP8 WKV and evaluates the gate in FP32.
            return self._forward_v41_fake_qat(hidden_states, streams, memory, live, full_output)
        shared_value = self.value_projection(memory)
        key = self.key_norm(self.key_projection(memory)).view_as(streams)
        query = self.query_norm(hidden_states).view_as(streams)
        score = (key * query).sum(dim=-1) / self.hidden_size**0.5
        score = score.abs().clamp_min(1e-6).sqrt() * score.sign()
        output = score.sigmoid().unsqueeze(-1) * shared_value.unsqueeze(2)
        output = output * live.unsqueeze(-1).unsqueeze(-1)
        output = output.reshape(hidden_states.shape)
        if full_output:
            output = hidden_states + output
        return output


class _DeepseekV41EngramLayerMixin:

    def _forward_attention(self, *args, **kwargs):
        engram = getattr(self, 'engram', None)
        if engram is None:
            return super()._forward_attention(*args, **kwargs)
        # _maybe_apply_engram only forwards hidden_states/input_ids; stash the inference context
        # and THD cu_seqlens on the module for the duration of this attention call.
        previous = getattr(engram, '_bridge_inference_context', None)
        previous_packed = getattr(engram, '_bridge_packed_seq_params', None)
        engram._bridge_inference_context = kwargs.get('inference_context')
        engram._bridge_packed_seq_params = kwargs.get('packed_seq_params')
        try:
            return super()._forward_attention(*args, **kwargs)
        finally:
            engram._bridge_inference_context = previous
            engram._bridge_packed_seq_params = previous_packed


if TransformerLayer is not None:

    class DeepseekV41TransformerLayer(_DeepseekV41EngramLayerMixin, TransformerLayer):
        pass

    class DeepseekV41HyperConnectionTransformerLayer(_DeepseekV41EngramLayerMixin, HyperConnectionTransformerLayer):
        pass
else:
    DeepseekV41TransformerLayer = None
    DeepseekV41HyperConnectionTransformerLayer = None
