# Copyright (c) ModelScope Contributors. All rights reserved.
"""GLM LoopLM sparse attention: per-slot top-k sharing and the cycle-1 two-bank attention.

A loop slot runs inside a :class:`SlotContext` (installed by ``GlmLoopBlock``). The context
carries the top-k the slot needs and receives the local key/top-k the slot attended:

* anchor slots run their indexer as usual and expose the attended top-k;
* shared slots skip the indexer and reuse their group's anchor top-k;
* later-cycle slots skip the indexer, reuse the paired cycle-0 slot's top-k, and replace
  Megatron's sparse attention with :func:`two_bank_attention`: one softmax over cycle 0's
  latent KV at that top-k plus the slot's own latent KV in the last ``window`` positions.
"""
from __future__ import annotations

import contextlib
import contextvars
import torch
from dataclasses import dataclass, field
from megatron.core.transformer.experimental_attention_variant import dsa
from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexer as McoreDSAIndexer
from megatron.core.transformer.experimental_attention_variant.dsa import DSAttention as McoreDSAttention
from typing import Optional

try:  # dsa_masking landed in megatron-core 0.19; 0.18 must still be able to import other families.
    from megatron.core.transformer.experimental_attention_variant import dsa_masking
except ImportError:
    dsa_masking = None


def _require_dsa_masking():
    if dsa_masking is None:
        raise RuntimeError('GLM-5.4 loop requires megatron-core >= 0.21 (DSA dsa_masking); upgrade megatron-core.')
    return dsa_masking


# Query-row chunk budget for the PyTorch sparse fallback (gathered keys + fp32 scores).
_BANK_CHUNK_BUDGET_BYTES = 256 << 20
# SparseMLA takes top-k in multiples of this.
_SPARSE_TOPK_ALIGNMENT = 64


@dataclass
class SlotContext:
    """Per-slot state shared between ``GlmLoopBlock``'s scheduler and the attention layer."""
    slot_index: int
    physical: int
    cycle: int  # -1 prelude/coda
    runs_indexer: bool
    group: int
    prefix_source: Optional[int]
    window: int
    shared_topk: Optional[torch.Tensor] = None  # top-k to attend with (anchor: None -> compute)
    bank_key: Optional[torch.Tensor] = None  # paired cycle-0 local key (later cycles only)
    local_key: Optional[torch.Tensor] = None  # this slot's local key before bank stacking
    attended_topk: Optional[torch.Tensor] = None  # top-k this slot's sparse attention attended
    used_two_bank: bool = False
    mrope_rotary_pos_emb: Optional[torch.Tensor] = None  # GLM MRoPE table for the layer's indexer
    topk_holder: dict = field(default_factory=dict)
    topk_length_holder: dict = field(default_factory=dict)


_CURRENT_SLOT_CTX: contextvars.ContextVar[Optional[SlotContext]] = contextvars.ContextVar(
    'glm_loop_slot_context', default=None)
# The MTP head is a plain DSA layer outside the slot scheduler; it receives the main model's
# MRoPE rotary table and exposes it to its indexer through this context.
_CURRENT_MTP_MROPE: contextvars.ContextVar[Optional[torch.Tensor]] = contextvars.ContextVar(
    'glm_loop_mtp_mrope', default=None)


def current_slot_context() -> Optional[SlotContext]:
    return _CURRENT_SLOT_CTX.get()


def current_mtp_mrope() -> Optional[torch.Tensor]:
    return _CURRENT_MTP_MROPE.get()


@contextlib.contextmanager
def mtp_mrope_context(mrope_rotary_pos_emb: Optional[torch.Tensor]):
    token = _CURRENT_MTP_MROPE.set(mrope_rotary_pos_emb)
    try:
        yield
    finally:
        _CURRENT_MTP_MROPE.reset(token)


class GlmLoopDSAIndexer(McoreDSAIndexer):
    """Megatron-Core DSA indexer using the layer's GLM MRoPE rotary table.

    Megatron-Core's indexer builds its own 1-D RoPE from the sequence length. GLM-5.4's indexer
    rotates Q/K with the same 3-D MRoPE position embeddings as attention (image/video tokens have
    T/H/W coordinates), so the slot scheduler passes the layer's rotary table in ``SlotContext``
    and the MTP head passes its table through :func:`mtp_mrope_context`.
    """

    def _apply_rope(self, x, rotary_pos_emb, mscale, cu_seqlens=None, cp_group=None):
        ctx = current_slot_context()
        mrope = None if ctx is None else ctx.mrope_rotary_pos_emb
        if mrope is None:
            mrope = _CURRENT_MTP_MROPE.get()
        if mrope is not None:
            if mrope.shape[0] != x.shape[0]:
                raise RuntimeError(f'GLM-5.4 MRoPE rotary table has {mrope.shape[0]} rows but indexer input has '
                                   f'{x.shape[0]} tokens.')
            rotary_pos_emb = mrope
        return super()._apply_rope(x, rotary_pos_emb, mscale, cu_seqlens=cu_seqlens, cp_group=cp_group)


@contextlib.contextmanager
def slot_context(ctx: SlotContext):
    token = _CURRENT_SLOT_CTX.set(ctx)
    try:
        yield ctx
    finally:
        _CURRENT_SLOT_CTX.reset(token)


def stack_banks(key1: torch.Tensor, key0: torch.Tensor) -> torch.Tensor:
    """Stack this cycle's local key with cycle 0's along the batch dim, so DSA's CP gather and
    zigzag reorder move both."""
    as_sbhd = [key if key.ndim == 4 else key.unsqueeze(1) for key in (key1, key0)]
    return torch.cat(as_sbhd, dim=1)


def split_banks(stacked: torch.Tensor, batch: int):
    """:func:`stack_banks` undone after DSA's gather: (this cycle's key, cycle 0's key)."""
    return stacked[:, :batch], stacked[:, batch:]


def window_positions(starts: torch.Tensor, ends: torch.Tensor, window: int) -> torch.Tensor:
    """For each query row with keys ``[start, end)``, the positions ``end - 1, end - 2, ...``,
    ``window`` of them, -1 before the start. ``[..., window]`` int64."""
    positions = ends.unsqueeze(-1).to(torch.int64) - 1 - torch.arange(window, device=ends.device)
    return positions.masked_fill(positions < starts.unsqueeze(-1).to(torch.int64), -1)


def own_bank_rows(own_keys: torch.Tensor, first_bank_rows: int) -> torch.Tensor:
    """Turn this slot's own key indices (-1: none) into rows of the stacked two-bank key."""
    return torch.where(own_keys >= 0, own_keys + first_bank_rows, -1)


def _mask_valid_by_key(mask: torch.Tensor, sq: int, skv: int, b: int) -> torch.Tensor:
    """[b, sq, skv] bool, True where key ``k`` is visible to query ``(b, s)``."""
    if mask.ndim == 4:
        if mask.size(1) != 1:
            raise ValueError(f'attention mask batch dim must be 1, got shape {tuple(mask.shape)}')
        mask = mask[:, 0]
    elif mask.ndim == 2:
        mask = mask.unsqueeze(0)
    elif mask.ndim != 3:
        raise ValueError(f'attention mask must be 2D/3D/4D, got shape {tuple(mask.shape)}')
    if mask.size(1) != sq or mask.size(2) != skv or mask.size(0) not in (1, b):
        raise ValueError(f'attention mask shape {tuple(mask.shape)} incompatible with b={b}, sq={sq}, skv={skv}')
    valid = ~mask if mask.dtype == torch.bool else torch.isfinite(mask)
    if valid.size(0) == 1 and b > 1:
        valid = valid.expand(b, sq, skv)
    return valid


def _row_bounds(kw: dict, sq: int, skv: int, b: int, device):
    """Each query row's valid key range ``[start, end)`` as ``[b, sq]``, the keys' positions (None:
    key index == position) and an exact per-key validity mask (None when only the range applies)."""
    explicit_positions = kw.get('key_positions') is not None
    starts, ends, positions = _require_dsa_masking().normalize_varlen_bounds(
        mask=kw.get('mask'),
        varlen_starts=kw.get('varlen_starts'),
        varlen_ends=kw.get('varlen_ends'),
        key_positions=kw.get('key_positions'),
        sk=skv,
        device=device,
    )
    valid_by_key = None
    if starts is None:
        mask = kw.get('mask')
        if mask is None:
            if skv != sq:
                # Gathered (context-parallel) keys outnumber the local queries, so row index is no longer position.
                raise RuntimeError(f'cycle-1 attention got {skv} keys for {sq} queries and no mask or varlen bounds')
            starts = torch.zeros(sq, dtype=torch.int64, device=device)
            ends = torch.arange(1, sq + 1, dtype=torch.int64, device=device).clamp_max(skv)
        else:
            valid_by_key = _mask_valid_by_key(mask, sq, skv, b)
            ids = torch.arange(skv, dtype=torch.int64, device=device)
            ends = torch.where(valid_by_key, ids + 1, 0).amax(-1)
            starts = torch.where(valid_by_key, ids, skv).amin(-1).clamp_max(ends)
        if explicit_positions:
            positions = kw['key_positions'].to(device=device, dtype=torch.int64)
    if starts.ndim == 1:
        starts, ends = starts.unsqueeze(0), ends.unsqueeze(0)
    if starts.size(0) != b:
        if starts.size(0) != 1:
            raise RuntimeError(f'attention row bounds batch {starts.size(0)} does not match batch {b}')
        starts, ends = starts.expand(b, sq), ends.expand(b, sq)
    return starts, ends, positions if explicit_positions else None, valid_by_key


def _filter_by_valid_mask(indices: torch.Tensor, valid_by_key: torch.Tensor) -> torch.Tensor:
    skv = valid_by_key.size(-1)
    in_range = (indices >= 0) & (indices < skv)
    valid = torch.gather(valid_by_key, -1, indices.clamp(0, skv - 1))
    return indices.masked_fill(~(in_range & valid), -1)


def _bank_chunk_rows(b, heads, d, v_channels, key_bytes, width):
    """Query rows per chunk for the sparse fallback under the temporary-memory budget."""
    bytes_per_row = b * (
        width * d * (key_bytes + 4)  # gathered key + fp32 copy
        + width * v_channels * key_bytes  # gathered value
        + heads * width * (16 + key_bytes)  # fp32 scores/mask/probs + cast probs
        + heads * v_channels * key_bytes)  # chunk output
    return max(1, _BANK_CHUNK_BUDGET_BYTES // max(bytes_per_row, 1))


def _sparse_bank_attention(query, key, indices, scale, v_channels):
    """Absorbed sparse attention over explicit indices (-1 skipped); output ``[sq, b, np, v]``.

    Chunks over query rows so memory is O(b * chunk * K * d), never the O(sq * skv) score matrix.
    Indices must be unique per row (two-bank top-k and window are disjoint bank ranges).
    """
    if key.size(2) != 1:
        raise RuntimeError(f'cycle-1 absorbed attention expects MQA key head dim 1, got {tuple(key.shape)}')
    if key.size(-1) < v_channels:
        raise RuntimeError(f'cycle-1 key dim {key.size(-1)} is smaller than kv_lora_rank {v_channels}')
    sq, b, heads, d = query.shape
    if sq == 0:
        return torch.empty(0, b, heads, v_channels, dtype=key.dtype, device=query.device)
    masking = _require_dsa_masking()
    K = indices.size(-1)
    chunk = min(sq, _bank_chunk_rows(b, heads, d, v_channels, key.element_size(), K))
    key_b = key[:, :, 0].permute(1, 0, 2)  # [b, skv, d]
    value_b = key[:, :, 0, :v_channels].permute(1, 0, 2)  # [b, skv, v]
    batch_ids = torch.arange(b, device=query.device)[:, None, None]
    out = torch.empty(sq, b, heads, v_channels, dtype=key.dtype, device=query.device)
    for s0 in range(0, sq, chunk):
        s1 = min(s0 + chunk, sq)
        idx_chunk = indices[:, s0:s1].to(torch.int64)  # [b, c, K]
        valid = idx_chunk >= 0
        safe_idx = idx_chunk.clamp_min(0)
        k_g = key_b[batch_ids, safe_idx]  # [b, c, K, d]
        v_g = value_b[batch_ids, safe_idx]  # [b, c, K, v]
        q_c = query[s0:s1].permute(1, 2, 0, 3).float()  # [b, np, c, d]
        scores = torch.einsum('bhqd,bqkd->bhqk', q_c, k_g.float()) * scale
        probs = masking.masked_softmax(scores, valid.unsqueeze(1).expand(b, heads, s1 - s0, K), dim=-1)
        chunk_out = torch.einsum('bhqk,bqkd->bhqd', probs.to(v_g.dtype), v_g)
        out[s0:s1] = chunk_out.permute(2, 0, 1, 3)
    return out


def two_bank_attention(kw: dict, key0: torch.Tensor, topk0: torch.Tensor, window: int) -> torch.Tensor:
    """Cycle-1 sparse attention: one softmax over [cycle-0 key at its top-k] ++ [own key, last
    ``window`` positions], then a single latent-to-value projection."""
    config, query, key1 = kw['config'], kw['query'], kw['key']
    if not kw['absorbed_mla']:
        raise NotImplementedError("GLM LoopLM's cycle-1 attention runs on the absorbed MLA path only")
    if window is None or window <= 0:
        raise RuntimeError(f'GLM LoopLM cycle-1 attention needs a positive window, got {window!r}')
    sq, b = query.shape[:2]
    skv = key1.size(0)
    if key0.shape != key1.shape:
        raise RuntimeError(f'cycle-0 key {tuple(key0.shape)} != cycle-1 key {tuple(key1.shape)}')
    if topk0.shape[:2] != (b, sq):
        raise RuntimeError(f'cycle-0 top-k shape {tuple(topk0.shape)} does not match (b={b}, sq={sq}, *)')
    v_channels = int(config.kv_lora_rank)
    return_latent = bool(kw.get('return_latent', False))
    up_v_weight = None if return_latent else kw['up_v_weight']
    out_dtype = key1.dtype if return_latent else torch.promote_types(key1.dtype, up_v_weight.dtype)
    out_width = v_channels if return_latent else up_v_weight.size(1)
    if sq == 0:
        return torch.empty(0, b, query.size(2) * out_width, dtype=out_dtype, device=query.device)
    starts, ends, positions, valid_by_key = _row_bounds(kw, sq, skv, b, query.device)
    index_of = None
    if positions is not None:
        if positions.ndim != 1 or positions.numel() != skv:
            raise RuntimeError(f'cycle-1 key positions must have one entry per key ({skv}), '
                               f'got shape {tuple(positions.shape)}')
        valid_pos = (positions >= 0) & (positions < skv)
        index_of = torch.full((skv, ), -1, dtype=torch.int64, device=positions.device)
        index_of[positions.clamp(0, skv - 1)[valid_pos]] = torch.arange(
            skv, dtype=torch.int64, device=positions.device)[valid_pos]
    padded_width = ((topk0.size(-1) + window + _SPARSE_TOPK_ALIGNMENT - 1) // _SPARSE_TOPK_ALIGNMENT
                    * _SPARSE_TOPK_ALIGNMENT)
    chunk = min(sq, _bank_chunk_rows(b, query.size(2), query.size(3), v_channels, key1.element_size(), padded_width))
    key = torch.cat([key0, key1], dim=0)
    out = torch.empty(sq, b, query.size(2), out_width, dtype=out_dtype, device=query.device)
    for s0 in range(0, sq, chunk):
        s1 = min(s0 + chunk, sq)
        starts_c, ends_c = starts[:, s0:s1], ends[:, s0:s1]
        topk_c = topk0[:, s0:s1].to(torch.int64)
        valid = (topk_c >= 0) & (topk_c < skv)
        if positions is not None:
            pos0 = positions[topk_c.clamp(0, skv - 1)]
            valid = valid & (pos0 >= starts_c.unsqueeze(-1)) & (pos0 < ends_c.unsqueeze(-1))
        else:
            valid = valid & (topk_c >= starts_c.unsqueeze(-1)) & (topk_c < ends_c.unsqueeze(-1))
        topk_c = topk_c.masked_fill(~valid, -1)
        if valid_by_key is not None:
            topk_c = _filter_by_valid_mask(topk_c, valid_by_key[:, s0:s1])
        own = window_positions(starts_c, ends_c, window)
        if positions is not None:
            in_range = (own >= 0) & (own < skv)
            own = torch.where(in_range, index_of[own.clamp(0, skv - 1)], torch.full_like(own, -1))
        if valid_by_key is not None:
            own = _filter_by_valid_mask(own, valid_by_key[:, s0:s1])
        indices = torch.cat([topk_c, own_bank_rows(own, skv)], dim=-1).to(torch.int32)
        pad = (-indices.size(-1)) % _SPARSE_TOPK_ALIGNMENT
        if pad:
            indices = torch.nn.functional.pad(indices, (0, pad), value=-1)
        chunk_out = _sparse_bank_attention(query[s0:s1], key, indices, kw['softmax_scale'], v_channels)
        if not return_latent:
            chunk_out = torch.einsum('sbhc,hdc->sbhd', chunk_out, up_v_weight).contiguous()
        out[s0:s1] = chunk_out
    return out.view(out.size(0), out.size(1), -1)


class GlmLoopDSAttention(McoreDSAttention):
    """DSA attention whose top-k sharing is driven by the slot context (static per-layer fallback)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        indexer_types = getattr(self.config, 'glm_loop_indexer_types', None)
        if not indexer_types or not 1 <= self.layer_number <= len(indexer_types):
            raise ValueError(f'GlmLoopDSAttention requires a checkpoint decoder layer_number in '
                             f'1..{len(indexer_types or ())}, got {self.layer_number}.')
        kind = indexer_types[self.layer_number - 1]
        if kind not in ('full', 'shared'):
            raise ValueError(f'invalid indexer type {kind!r} for layer {self.layer_number}')
        self.index_share = True
        self.skip_topk = kind != 'full'
        self.source_layer = self._nearest_full_layer(indexer_types, self.layer_number)
        if self.skip_topk:
            # Shared layers own no indexer weights in the checkpoint; drop the unused module so it
            # neither appears in the exported state dict nor stays random-initialized.
            self.indexer = None

    @staticmethod
    def _nearest_full_layer(indexer_types, layer_number: int) -> int:
        for number in range(layer_number, 0, -1):
            if indexer_types[number - 1] == 'full':
                return number
        raise ValueError(f'layer {layer_number} has no full-indexer layer before it')

    def _get_index_share_carrier(self, packed_seq_params, attention_mask):
        if packed_seq_params is not None and packed_seq_params.qkv_format is not None:
            return packed_seq_params
        return attention_mask if attention_mask is not None else self.config

    def _get_index_share_topk_holder(self, packed_seq_params, attention_mask=None):
        ctx = current_slot_context()
        if ctx is not None:
            return ctx.topk_holder
        return super()._get_index_share_topk_holder(packed_seq_params, attention_mask)

    def _get_index_share_topk_length_holder(self, packed_seq_params, attention_mask=None):
        ctx = current_slot_context()
        if ctx is not None:
            return ctx.topk_length_holder
        return super()._get_index_share_topk_length_holder(packed_seq_params, attention_mask)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: Optional[torch.Tensor],
        attention_mask: torch.Tensor,
        x: torch.Tensor,
        qr: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        attn_mask_type=None,
        attention_bias: torch.Tensor = None,
        packed_seq_params=None,
        up_v_weight: Optional[torch.Tensor] = None,
    ):
        ctx = current_slot_context()
        if ctx is None:
            return super().forward(
                query,
                key,
                value,
                attention_mask,
                x,
                qr,
                position_ids=position_ids,
                attn_mask_type=attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                up_v_weight=up_v_weight)
        ctx.local_key = key
        key_arg = key
        if ctx.bank_key is not None:
            # Later cycle: skip the indexer, reuse the paired cycle-0 top-k, attend over two banks.
            if ctx.runs_indexer or ctx.shared_topk is None:
                raise RuntimeError(f'GLM LoopLM later-cycle slot {ctx.slot_index} lacks its cycle-0 top-k')
            if ctx.bank_key.shape != key.shape:
                raise RuntimeError(
                    f'GLM LoopLM cycle-0 key {tuple(ctx.bank_key.shape)} != cycle-1 key {tuple(key.shape)}')
            key_arg = stack_banks(key, ctx.bank_key)
            use_topk = ctx.shared_topk
        elif ctx.runs_indexer:
            if ctx.shared_topk is not None:
                raise RuntimeError(f'GLM LoopLM anchor slot {ctx.slot_index} got an unexpected shared top-k')
            if self.indexer is None:
                raise RuntimeError(f'GLM LoopLM anchor layer {self.layer_number} has no DSA indexer')
            use_topk = None
        else:
            if ctx.shared_topk is None:
                raise RuntimeError(f'GLM LoopLM shared slot {ctx.slot_index} has no anchor top-k')
            use_topk = ctx.shared_topk
        saved = self.skip_topk, self.source_layer, self.index_share
        try:
            self.index_share = True
            self.source_layer = self.layer_number
            self.skip_topk = use_topk is not None
            if use_topk is not None:
                ctx.topk_holder[self.layer_number] = use_topk
            return super().forward(
                query,
                key_arg,
                value,
                attention_mask,
                x,
                qr,
                position_ids=position_ids,
                attn_mask_type=attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                up_v_weight=up_v_weight)
        finally:
            self.skip_topk, self.source_layer, self.index_share = saved


def _run_sparse_attention_hook(original):

    def run(**kw):
        ctx = current_slot_context()
        if ctx is None:
            return original(**kw)
        if ctx.bank_key is None:
            ctx.attended_topk = kw['topk_indices']
            return original(**kw)
        query, key = kw['query'], kw['key']
        batch = query.size(1)
        if key.ndim != 4 or key.size(1) != 2 * batch:
            raise RuntimeError(f'GLM LoopLM cycle-1 sparse attention expects stacked banks along dim 1, '
                               f'got key shape {tuple(key.shape)} for query shape {tuple(query.shape)}')
        key1, key0 = split_banks(key, batch)
        topk0 = kw['topk_indices']
        if topk0 is None:
            topk0 = ctx.shared_topk
        ctx.used_two_bank = True
        return two_bank_attention({**kw, 'key': key1}, key0, topk0, ctx.window)

    run._glm_loop_wrapped = True
    return run


def _normalized_hadamard(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Hadamard transform over the last dim (FP32 butterflies, input dtype out).

    Mirrors the reference ``normalized_hadamard`` so the indexer's Q/K rotation still runs when
    ``fast_hadamard_transform`` is not installed (Megatron's ``rotate_activation`` requires it).
    """
    width = x.size(-1)
    if width <= 0 or width & (width - 1):
        raise ValueError(f'Hadamard rotation requires a power-of-two head dim, got {width}')
    dtype = x.dtype
    values = x.float()
    stride = 1
    while stride < width:
        pairs = values.reshape(*values.shape[:-1], -1, 2, stride)
        left, right = pairs.unbind(-2)
        values = torch.stack((left + right, left - right), dim=-2).reshape_as(values)
        stride *= 2
    return (values * width**-0.5).to(dtype)


_DSA_HOOK_DEPTH = 0
_DSA_HOOK_SAVED = None


@contextlib.contextmanager
def glm_loop_dsa_hooks():
    """Scope GLM LoopLM's DSA monkeypatches to one slot execution.

    The hooks stay transparent outside a :class:`SlotContext`, so other DSA model families in
    the same process keep Megatron's original behavior. Entering around ``_run_slot``'s layer
    call also re-installs them during non-reentrant activation-recompute replay.
    """
    global _DSA_HOOK_DEPTH, _DSA_HOOK_SAVED
    if _DSA_HOOK_DEPTH == 0:
        if not hasattr(dsa, '_run_sparse_attention'):
            raise RuntimeError('GLM-5.4 loop requires megatron-core >= 0.21 (DSA _run_sparse_attention); '
                               'upgrade megatron-core.')
        original_rotate = dsa.rotate_activation
        original_sparse = dsa._run_sparse_attention
        native = original_rotate if getattr(dsa, 'hadamard_transform', None) is not None else None

        def rotate_activation(x):
            if current_slot_context() is None and _CURRENT_MTP_MROPE.get() is None:
                return original_rotate(x)
            # Fast kernel only accepts bf16 (Megatron asserts); FP32 audits use the torch butterflies.
            if native is not None and x.dtype == torch.bfloat16:
                return native(x)
            return _normalized_hadamard(x)

        wrapped_sparse = _run_sparse_attention_hook(original_sparse)
        _DSA_HOOK_SAVED = (original_rotate, original_sparse, rotate_activation, wrapped_sparse)
        dsa.rotate_activation = rotate_activation
        dsa._run_sparse_attention = wrapped_sparse
    _DSA_HOOK_DEPTH += 1
    try:
        yield
    finally:
        _DSA_HOOK_DEPTH -= 1
        if _DSA_HOOK_DEPTH == 0:
            original_rotate, original_sparse, wrapped_rotate, wrapped_sparse = _DSA_HOOK_SAVED
            if dsa.rotate_activation is wrapped_rotate:
                dsa.rotate_activation = original_rotate
            if dsa._run_sparse_attention is wrapped_sparse:
                dsa._run_sparse_attention = original_sparse
            _DSA_HOOK_SAVED = None
