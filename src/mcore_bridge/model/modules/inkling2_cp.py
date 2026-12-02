# Copyright (c) ModelScope Contributors. All rights reserved.
import math
import torch
from collections import OrderedDict
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
from torch.nn.attention.flex_attention import AuxRequest, create_block_mask, flex_attention

from .inkling2_loop_block import Inkling2DynamicShortConvolution, Inkling2ShortConvolution

_layout_cache = OrderedDict()
_flex = None
_static_conv = None
_dynamic_conv = None


def _flex_forward(query, key, value, score_mod, block_mask):
    return flex_attention(
        query,
        key,
        value,
        score_mod=score_mod,
        block_mask=block_mask,
        scale=1.,
        enable_gqa=True,
        return_aux=AuxRequest(lse=True),
        kernel_options={'BACKEND': 'TRITON'})


class Inkling2CPLayout:

    def __init__(self, group, indices, chunk_lengths, documents, valid, width, attention_mask=None):
        self.group = group
        self.indices = indices
        self.local_index = indices[group.rank()]
        self.documents = documents
        self.valid = valid
        self.local_valid = valid[:, self.local_index]
        self.attention_mask = attention_mask
        self.total_tokens = indices.numel()
        self.gather_order = torch.argsort(indices.flatten())
        self.block_masks = {}
        self.scales = {}
        ends = chunk_lengths.cumsum(0)
        tails = chunk_lengths.clamp(max=width - 1)
        rows = [torch.arange(end - tail, end, device=indices.device) for end, tail in zip(ends, tails)]
        self.halo_rows = torch.cat(rows)
        halo_indices = indices[:, self.halo_rows].flatten()
        row_of = torch.full((self.total_tokens, ), -1, dtype=torch.long, device=indices.device)
        row_of[halo_indices] = self.local_index.numel() + torch.arange(halo_indices.numel(), device=indices.device)
        row_of[self.local_index] = torch.arange(self.local_index.numel(), device=indices.device)
        self.halo_sources = []
        for lag in range(width):
            previous = (self.local_index - lag).clamp_min(0)
            same_document = documents[self.local_index] == documents[previous]
            available = (self.local_index >= lag) & same_document
            sources = row_of[previous]
            if (available & (sources < 0)).any():
                raise ValueError('Inkling CP halo does not cover the convolution history.')
            self.halo_sources.append(torch.where(available, sources, -1))

    def gather(self, tensor, dim=1):
        gathered = gather_from_sequence_parallel_region(
            tensor.movedim(dim, 0).contiguous(), tensor_parallel_output_grad=True, group=self.group)
        return gathered[self.gather_order].movedim(0, dim).contiguous()

    @property
    def positions(self):
        """Global position of each local query (the native attention scores read it)."""
        return self.local_index

    @property
    def identity_positions(self):
        return False

    def additive_mask(self, key_length, window, dtype):
        """Dense `[batch, 1, local_q, total_kv]` mask, only used by the short-sequence reference path."""
        queries = self.local_index
        keys = torch.arange(key_length, device=queries.device)
        distance = queries[:, None] - keys[None, :]
        keep = (distance >= 0) & (self.documents[queries][:, None] == self.documents[keys][None, :])
        keep = keep & self.valid[:, queries][:, :, None] & self.valid[:, keys][:, None, :]
        if window is not None:
            keep = keep & (distance < window)
        if self.attention_mask is not None:
            keep = keep & ~self.attention_mask[:, queries][:, :, keys]
        keep = torch.where(self.valid[:, queries][:, :, None], keep, distance == 0)
        return torch.zeros(
            keep.shape, dtype=dtype, device=queries.device).masked_fill(~keep[:, None],
                                                                        torch.finfo(dtype).min)

    def gather_fp32(self, tensor, dim=1):
        """Gather K/V in FP32 so the reduce-scatter sums FP32 partials.

        Each CP rank accumulates a different shard of the key/value gradient; summing BF16 partials
        gives a different result from one contiguous sum (the mathematical property of CP, not a bug),
        so the backward runs in FP32 and the caller casts the gathered tensor back.
        """
        dtype = tensor.dtype
        if dtype == torch.float32:
            return self.gather(tensor, dim)
        return self.gather(tensor.float(), dim).to(dtype)

    def kernel_view(self):
        """Fields `rounded_sink_attention` expects; the CP layout already matches them."""
        return self

    def windows(self, tensor, width):
        current = tensor.float() * self.local_valid.unsqueeze(-1)
        halos = gather_from_sequence_parallel_region(
            current[:, self.halo_rows].movedim(1, 0).contiguous(), tensor_parallel_output_grad=True,
            group=self.group).movedim(0, 1)
        extended = torch.cat((current, halos), dim=1)
        shifted = []
        for sources in self.halo_sources[:width]:
            values = extended[:, sources.clamp_min(0)]
            shifted.append(values * (sources >= 0)[None, :, None])
        return torch.stack(shifted, dim=-1)

    def scale_tensor(self, scale):
        if scale not in self.scales:
            self.scales[scale] = torch.tensor(scale, dtype=torch.float32, device=self.local_index.device)
        return self.scales[scale]

    def block_mask(self, window):
        cache_key = window
        if cache_key in self.block_masks:
            return self.block_masks[cache_key]
        positions, documents, valid = self.local_index, self.documents, self.valid
        length, query_length = self.total_tokens, positions.numel()
        external = self.attention_mask

        def mask_mod(b, h, q_idx, kv_idx):
            q_safe, k_safe = q_idx.clamp(max=query_length - 1), kv_idx.clamp(max=length - 1)
            query = positions[q_safe]
            distance = query - kv_idx
            keep = (q_idx < query_length) & (kv_idx < length) & (distance >= 0)
            keep = keep & (documents[query] == documents[k_safe]) & valid[b, query] & valid[b, k_safe]
            if window is not None:
                keep = keep & (distance < window)
            if external is not None:
                keep = keep & ~external[b, 0, query, k_safe].bool()
            # Give padding queries one finite normalization row, then discard their output.
            keep = torch.where(valid[b, query], keep, kv_idx == query)
            keep = keep & (kv_idx < length)
            return keep & (q_idx < query_length)

        mask = create_block_mask(
            mask_mod,
            valid.shape[0],
            None,
            query_length,
            length,
            device=positions.device,
            _compile=__import__('os').environ.get('INKLING2_FLEX_MASK_COMPILE') != '0')
        self.block_masks[cache_key] = mask
        return mask


def _packed_document_bounds(packed_seq_params, total, cp, device):
    """Padded document boundaries for CP; documents are padded to a multiple of `2*cp`.

    Length sources in order: `seq_lens`, `cu_seqlens_q_padded`, `cu_seqlens_q` (unless it holds
    one-token segments), else `None` and the caller falls back to a contiguous partition.
    """
    block = 2 * cp
    qu = packed_seq_params.cu_seqlens_q
    if qu is None:
        return None, None, 'single'
    if qu.ndim != 1 or qu.numel() < 2 or qu.dtype not in (torch.int32, torch.int64):
        raise ValueError('Inkling CP offsets must be a one-dimensional integer tensor.')
    seq_lens = getattr(packed_seq_params, 'seq_lens', None)
    padded = getattr(packed_seq_params, 'cu_seqlens_q_padded', None)
    if seq_lens is not None:
        lens = seq_lens.to(device=device, dtype=torch.long)
        padded_lens = ((lens + block - 1) // block) * block
        starts = torch.cat((torch.zeros(1, dtype=torch.long, device=device), padded_lens.cumsum(0)))
        if int(starts[-1]) > total:
            raise ValueError(f'Packed documents claim {int(starts[-1])} tokens but only {total} are '
                             'present; the CP input split does not match the batch.')
        bounds = starts
        actual = lens
        source = 'seq_lens'
    elif padded is not None:
        bounds = padded.to(device=device, dtype=torch.long)
        actual, source = None, 'cu_seqlens_q_padded'
    else:
        lengths = qu.diff()
        if (lengths == 1).any():
            raise ValueError('Inkling CP cannot infer padded document boundaries: `cu_seqlens_q` '
                             'contains one-token segments (pad tail with position_ids == 0). Pass '
                             '`seq_lens` or `cu_seqlens_q_padded`.')
        bounds, actual, source = qu.to(device=device, dtype=torch.long), None, 'cu_seqlens_q'
    if int(bounds[-1]) < total:
        # Batch-level padding after the last document: append it as an invalid segment.
        bounds = torch.cat((bounds, torch.tensor([total], dtype=torch.long, device=device)))
        if actual is not None:
            actual = torch.cat((actual, torch.zeros(1, dtype=torch.long, device=device)))
    if int(bounds[-1]) != total:
        raise ValueError(f'Packed document boundaries end at {int(bounds[-1])}, expected {total}.')
    lengths = bounds.diff()
    if (lengths[lengths > 0] % block).any():
        # Only reachable through the `cu_seqlens_q_padded`/`cu_seqlens_q` paths; `seq_lens` is
        # aligned by construction.
        return None, None, 'unaligned'
    return bounds, actual, source


def check_cp_length_sources(total, cp, length, position_ids_len=None, cu=None, padded=None, seq_lens=None):
    """Validate every length source of one CP forward pass and return the document total.

    The embedding patch is the single owner of the split, so the block only asserts: `total` is the
    physical global length, and each source must be either that or its per-rank variant
    (`total // cp`). Taking a `max` over the sources would let a wrong source win silently.
    """
    paddings = 2 * cp
    local_total = total // cp
    allowed = {total} if local_total == total else {total, local_total}
    sources = {}
    if position_ids_len is not None:
        sources['position_ids'] = int(position_ids_len)
    if cu is not None:
        sources['cu_seqlens_q[-1]'] = int(cu[-1])
    if padded is not None:
        sources['cu_seqlens_q_padded[-1]'] = int(padded[-1])
    if seq_lens is not None:
        padded_sum = int((((seq_lens + paddings - 1) // paddings) * paddings).sum())
        if padded_sum not in allowed:
            raise ValueError(f'packed `seq_lens` padded sum {padded_sum} is neither the global total '
                             f'{total} nor the local one {local_total}.')
        sources['sum(ceil(seq_lens/2cp)*2cp)'] = padded_sum
    if cu is not None and int(cu[-1]) not in allowed:
        raise ValueError(f'`cu_seqlens_q[-1]`={int(cu[-1])} is neither the global total {total} nor '
                         f'the local one {local_total}.')
    wrong = {name: value for name, value in sources.items() if value not in allowed}
    if wrong:
        raise ValueError(f'CP contract violated: physical total {total} (local {local_total}), but '
                         f'{wrong}; every length source must be either the global or the local one.')
    document_total = max((value * cp if value == local_total and local_total != total else value)
                         for value in sources.values()) if sources else total
    if total - document_total >= paddings:
        raise ValueError(f'CP expects at most {paddings - 1} trailing padding tokens, got '
                         f'{total - document_total} (total {total}, documents {document_total}).')
    if length != total // cp:
        raise ValueError(f'CP contract violated: the block expects {total // cp} local tokens '
                         f'(global {total}, cp={cp}) but received {length}.')
    return document_total


def get_cp_layout(group,
                  local_tokens,
                  batch,
                  device,
                  width,
                  packed_seq_params=None,
                  attention_mask=None,
                  partition_mode='zigzag'):
    cp = group.size()
    total = local_tokens * cp
    if total % cp != 0:
        raise ValueError(f'CP layout received {local_tokens} local tokens for cp={cp}.')
    cu = None if packed_seq_params is None else packed_seq_params.cu_seqlens_q
    if cu is not None and (batch != 1 or packed_seq_params.qkv_format != 'thd'):
        raise ValueError('Inkling CP packed sequences require batch=1 and THD layout.')
    if partition_mode not in ('zigzag', 'contiguous'):
        raise ValueError(f'Unknown CP partition mode {partition_mode!r}.')
    bounds, actual_lengths, source = (None, None, 'single') if cu is None else _packed_document_bounds(
        packed_seq_params, total, cp, device)
    if source in ('unaligned', 'single') and cu is not None:
        if total % cp != 0:
            raise ValueError('The contiguous CP fallback needs total % cp == 0.')
        partition_mode = 'contiguous'
        bounds = torch.tensor([0, total], device=device)
        actual_lengths = None
    elif bounds is None:
        bounds = torch.tensor([0, total], device=device)
    key = (id(group), group.rank(), batch, total, str(device), width, partition_mode, source, tuple(bounds.tolist()),
           None if actual_lengths is None else tuple(actual_lengths.tolist()))
    supplied_mask = attention_mask is not None
    if not supplied_mask and key in _layout_cache:
        _layout_cache.move_to_end(key)
        return _layout_cache[key]
    lengths = bounds.diff()
    tokens = torch.arange(total, device=device)
    documents = torch.bucketize(tokens, bounds[1:], right=True)
    valid = torch.ones(batch, total, dtype=torch.bool, device=device)
    if actual_lengths is not None:
        per_document = torch.zeros_like(lengths)
        per_document[:actual_lengths.numel()] = actual_lengths
        valid = ((tokens - bounds[documents]) < per_document[documents]).unsqueeze(0)
    if attention_mask is not None:
        if isinstance(attention_mask, dict):
            attention_mask = attention_mask['full_attention']
        if attention_mask.ndim == 2:
            valid = valid & attention_mask.bool()
            attention_mask = None
        elif attention_mask.ndim == 4:
            valid = valid & (~attention_mask[:, 0].bool()).any(dim=-2)
        else:
            raise ValueError('Inkling CP expects a global padding or attention mask.')
    if partition_mode == 'contiguous':
        indices = tokens.reshape(cp, local_tokens)
        chunks = torch.tensor([local_tokens], device=device)
    else:
        if (lengths % (2 * cp)).any():
            raise ValueError('Inkling zigzag CP requires document lengths divisible by 2*CP.')
        indices = []
        positive = lengths > 0
        starts, sizes = bounds[:-1][positive], lengths[positive] // (2 * cp)
        for rank in range(cp):
            rows = [
                torch.cat(
                    (torch.arange(start + rank * size, start + (rank + 1) * size, device=device),
                     torch.arange(start + (2 * cp - 1 - rank) * size, start + (2 * cp - rank) * size, device=device)))
                for start, size in zip(starts, sizes)
            ]
            indices.append(torch.cat(rows))
        indices = torch.stack(indices)
        chunks = sizes.repeat_interleave(2)
    # Hard invariant: every global token must appear exactly once across the ranks.
    if not torch.equal(torch.sort(indices.flatten()).values, torch.arange(total, device=indices.device)):
        raise ValueError(f'CP layout indices are not a permutation of 0..{total - 1}; the input was most likely '
                         'split twice (once by the caller and once here).')
    layout = Inkling2CPLayout(group, indices, chunks, documents, valid, width, attention_mask)
    layout.source = source
    if not supplied_mask:
        _layout_cache[key] = layout
        while len(_layout_cache) > 4:
            _layout_cache.popitem(last=False)
    return layout


def _static_forward(hidden, windows, weight):
    result = torch.zeros_like(hidden, dtype=torch.float32)
    taps = weight.squeeze(1).float()
    for tap in range(taps.shape[-1]):
        result = result + windows[..., taps.shape[-1] - 1 - tap] * taps[:, tap]
    return ((result + hidden.float()) / math.sqrt(taps.shape[-1] + 1)).to(hidden.dtype)


def _dynamic_forward(hidden, windows, static, dynamic, heads):
    batch, length, channels = hidden.shape
    width = static.shape[0]
    weights = static.float().T.reshape(heads, -1, width)
    weights = weights + dynamic.float().reshape(batch, length, heads, 1, width)
    result = (windows.reshape(batch, length, heads, -1, width) * weights).sum(-1).reshape_as(hidden)
    return ((result + hidden.float()) / math.sqrt(2 * width + 1)).to(hidden.dtype)


class _StaticHaloConvolution(torch.autograd.Function):

    @staticmethod
    def forward(ctx, hidden, windows, weight):
        global _static_conv
        ctx.save_for_backward(windows, weight)
        ctx.input_dtype = hidden.dtype
        if _static_conv is None:
            _static_conv = torch.compile(_static_forward, dynamic=True, fullgraph=True)
        hidden = hidden.reshape(-1, hidden.shape[-1]).contiguous().view(hidden.shape)
        return _static_conv(hidden.detach(), windows.detach(), weight.detach())

    @staticmethod
    def backward(ctx, gradient):
        windows, weight = ctx.saved_tensors
        g = gradient.float() / math.sqrt(weight.shape[-1] + 1)
        taps = weight.squeeze(1).float().flip(-1)
        windows_gradient = g.unsqueeze(-1) * taps
        weight_gradient = (g.unsqueeze(-1) * windows.flip(-1)).sum((0, 1)).unsqueeze(1)
        return g.to(ctx.input_dtype), windows_gradient, weight_gradient.to(weight.dtype)


class _DynamicHaloConvolution(torch.autograd.Function):

    @staticmethod
    def forward(ctx, hidden, windows, static, dynamic, heads):
        global _dynamic_conv
        ctx.save_for_backward(windows, static, dynamic)
        ctx.input_dtype, ctx.heads = hidden.dtype, heads
        if _dynamic_conv is None:
            _dynamic_conv = torch.compile(_dynamic_forward, dynamic=True, fullgraph=True)
        hidden = hidden.reshape(-1, hidden.shape[-1]).contiguous().view(hidden.shape)
        return _dynamic_conv(hidden.detach(), windows.detach(), static.detach(), dynamic.detach(), heads)

    @staticmethod
    def backward(ctx, gradient):
        windows, static, dynamic = ctx.saved_tensors
        batch, length, channels, width = windows.shape
        g = gradient.float() / math.sqrt(2 * width + 1)
        weights = static.float().T.reshape(ctx.heads, -1, width)
        weights = weights + dynamic.float().reshape(batch, length, ctx.heads, 1, width)
        expanded = windows.reshape(batch, length, ctx.heads, -1, width)
        window_gradient = (g.reshape(batch, length, ctx.heads, -1, 1) * weights).reshape_as(windows)
        products = g.unsqueeze(-1) * windows
        static_gradient = products.sum((0, 1)).T.to(static.dtype)
        dynamic_gradient = (g.reshape(batch, length, ctx.heads, -1, 1) * expanded).sum(-2).reshape_as(dynamic)
        return g.to(ctx.input_dtype), window_gradient, static_gradient, dynamic_gradient.to(dynamic.dtype), None


class Inkling2CPShortConvolution(Inkling2ShortConvolution):
    """Static depthwise convolution that reads its taps from the CP halo instead of the local shard."""

    def forward(self, hidden_states, cp_layout=None, conv_mask=None, seq_idx=None, **kwargs):
        if cp_layout is None or getattr(self, 'halo_disabled', False):
            return super().forward(hidden_states, conv_mask=conv_mask, seq_idx=seq_idx)
        hidden_fp32 = hidden_states.float()
        windows = cp_layout.windows(hidden_fp32, self.conv_kernel_size)
        output = _StaticHaloConvolution.apply(hidden_fp32, windows, self.conv1d.weight)
        return output.to(hidden_states.dtype)


class Inkling2CPDynamicShortConvolution(Inkling2DynamicShortConvolution):
    """Dynamic short convolution with halo windows (full-attention layers)."""

    def forward(self, hidden_states, dynamic_input, cp_layout=None, conv_mask=None, seq_idx=None, **kwargs):
        if cp_layout is None or getattr(self, 'halo_disabled', False):
            return super().forward(hidden_states, dynamic_input, conv_mask=conv_mask, seq_idx=seq_idx)
        hidden_fp32 = hidden_states.float()
        windows = cp_layout.windows(hidden_fp32, self.conv_kernel_size)
        dynamic = self.weight_proj(dynamic_input)
        output = _DynamicHaloConvolution.apply(hidden_fp32, windows, self.static_weight, dynamic, self.num_heads)
        return output.to(hidden_states.dtype)


def prepare_cp_layer(layer):
    """Swap every short convolution of a native layer for its halo-aware counterpart."""
    for path, convolution in list(layer.named_modules()):
        if isinstance(convolution, Inkling2DynamicShortConvolution):
            replacement = Inkling2CPDynamicShortConvolution(convolution.static_weight.shape[-1],
                                                            convolution.weight_proj.in_features, convolution.num_heads,
                                                            convolution.conv_kernel_size, layer.config)
        elif isinstance(convolution, Inkling2ShortConvolution):
            replacement = Inkling2CPShortConvolution(convolution.conv1d.in_channels, convolution.conv_kernel_size,
                                                     layer.config)
        else:
            continue
        replacement.load_state_dict(convolution.state_dict())
        if path.count('.') == 0:
            setattr(layer, path, replacement)
        else:
            parent, name = path.rsplit('.', 1)
            setattr(layer.get_submodule(parent), name, replacement)
