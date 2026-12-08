# Copyright (c) ModelScope Contributors. All rights reserved.
"""CUDA grouped GEMM acceleration for MoE LoRA (grouped_mm + Triton FP32 Split-K wgrad).

On datacenter Hopper/Blackwell GPUs (``SM9.x`` / ``SM10.x``, e.g. H100/H800 ``sm_90`` and B200/B300
``sm_100``/``sm_103``), TransformerEngine's ``TEGroupedLinear`` dispatches ``te_general_grouped_gemm``
by looping over all local experts on the CPU host to launch individual cuBLASLt GEMMs. Under MoE
LoRA, each MoE MLP layer executes 6 grouped linear modules (frozen ``base_layer`` + trainable
``lora_A`` / ``lora_B`` for ``linear_fc1`` and ``linear_fc2``), multiplying that host launch
bottleneck by 3x.

This module replaces eligible BF16 ``TEGroupedLinear`` calls inside ``LoraParallelLinear`` with:
1. Single-launch ``torch.nn.functional.grouped_mm`` (or ``torch._grouped_mm`` on PyTorch 2.8/2.9)
   for forward and activation-gradient (``dgrad``) passes across frozen base experts and trainable
   low-rank LoRA adapters. Frozen base experts stored as ``single_grouped_weight=True``
   ``GroupedTensor`` buffers (or contiguous expert slices) are viewed as 3D tensors with zero copy,
   whereas trainable LoRA adapter parameters (which Megatron DDP typically remaps in reverse order
   inside ``ParamAndGradBuffer``) take an inexpensive low-rank ``torch.stack``.
2. A single-launch arbitrary-rank Triton Split-K FP32 ``wgrad`` kernel for trainable low-rank
   LoRA adapters, preserving full FP32 accumulation precision directly into Megatron's FP32
   ``main_grad`` buffer when ``fuse_wgrad_accumulation=True`` (without BF16 truncation), avoiding
   dynamic-routing Triton recompilations, and handling zero-token experts natively.
"""
import inspect
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import lru_cache
from transformers.utils import is_torch_npu_available
from typing import Dict, Optional, Sequence, Tuple

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAVE_TRITON = False

try:
    from megatron.core.extensions.transformer_engine import TEGroupedLinear as _MCoreTEGroupedLinear
except ImportError:
    _MCoreTEGroupedLinear = ()

try:
    from transformer_engine.debug.pytorch.debug_state import TEDebugState
    from transformer_engine.pytorch.cpu_offload import is_cpu_offload_enabled
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager
    from transformer_engine.pytorch.quantized_tensor import QuantizedTensorStorage
    _HAVE_TE_STATE = True
except ImportError:
    _HAVE_TE_STATE = False
    QuantizedTensorStorage = ()

_GROUPED_MM = getattr(F, 'grouped_mm', getattr(torch, '_grouped_mm', None))
# PyTorch < 2.10 (exposing only private `torch._grouped_mm`) asserts `m_splits[i] % 8 == 0`
# inside `GroupMMCommon.cuh` even for 2D x 3D BF16 grouped GEMMs.
_NEEDS_GROUPED_MM_ROW_ALIGN = not hasattr(F, 'grouped_mm')
# Read environment toggles once at import time to avoid per-forward `os.getenv` overhead.
_DISABLE_CUDA_GROUPED_LORA_MM = os.getenv('MCORE_BRIDGE_DISABLE_CUDA_GROUPED_LORA_MM', '0') == '1'
_FORCE_GROUPED_MM_ROW_ALIGN = os.getenv('MCORE_BRIDGE_FORCE_GROUPED_MM_ROW_ALIGN', '0') == '1'
# Cap Split-K FP32 temporary buffer to ~640 MiB (160M float32 elements).
_MAX_WGRAD_SCRATCH_ELEMS = 160 * 1024 * 1024
# Restrict Split-K wgrad strictly to low-rank adapters; full-rank trainable experts fall back to TE.
_MAX_SPLITK_ADAPTER_RANK = 256
# Per-(shape, dtype, device) dummy wgrad tensors returned to satisfy Megatron DDP post-grad hooks
# when FP32 gradients have already been accumulated directly into `param.main_grad`.
# Mirrors `transformer_engine.pytorch.module.base.get_dummy_wgrad`: multiple parameters of the same
# shape safely share one dummy buffer within backward because Megatron DDP's `param_hook` checks
# `param.grad_added_to_main_grad == True`, skips `main_grad.add_(param.grad)` (unless
# `zero_out_wgrad=True`, in which case the dummy buffer is zero-filled), and clears `param.grad = None`.
_DUMMY_WGRADS: Dict[Tuple, torch.Tensor] = {}


@lru_cache(maxsize=16)
def _probe_native_grouped_mm(device_index: int) -> bool:
    try:
        dev = torch.device('cuda', device_index)
        a = torch.zeros((8, 16), device=dev, dtype=torch.bfloat16)
        b = torch.zeros((1, 16, 16), device=dev, dtype=torch.bfloat16).transpose(1, 2)
        offs = torch.tensor([8], device=dev, dtype=torch.int32)
        _GROUPED_MM(a, b, offs=offs)
        return True
    except RuntimeError:
        return False


def _supports_native_grouped_mm(device_index: Optional[int]) -> bool:
    """Return True only when PyTorch dispatches ``grouped_mm`` to native CUTLASS grouped kernels.

    PyTorch's ``scaled_mm_arch_allowed(sm90_only=True, sm100_only=True)`` only admits datacenter
    Hopper (``SM9.x``, ``wgmma``) and datacenter Blackwell (``SM10.x`` such as B200 ``sm_100`` /
    B300 ``sm_103``, ``tcgen05`` + ``TMEM``). Consumer/workstation Blackwell ``SM12.x``
    (``sm_120`` / ``sm_121``, e.g. RTX 5090 / RTX PRO 6000 / DGX Spark) and ``SM11.x`` lack those
    instructions: older ``torch._grouped_mm`` raises ``RuntimeError``, while newer ``F.grouped_mm``
    silently drops into ``_grouped_mm_fallback`` with a blocking ``offs.cpu()`` sync and host loop.
    """
    if _GROUPED_MM is None or not torch.cuda.is_available():
        return False
    idx = torch.cuda.current_device() if device_index is None else int(device_index)
    major, _ = torch.cuda.get_device_capability(idx)
    if major not in (9, 10):
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    return _probe_native_grouped_mm(idx)


@lru_cache(maxsize=32)
def _offsets_for(device: torch.device, splits: Tuple[int, ...]) -> torch.Tensor:
    return torch.tensor(splits, device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)


def _is_low_rank_adapter_shape(in_features: int, out_features: int) -> bool:
    rank_dim = min(in_features, out_features)
    wide_dim = max(in_features, out_features)
    return 0 < rank_dim <= _MAX_SPLITK_ADAPTER_RANK and rank_dim * 2 <= wide_dim


def _get_dummy_wgrad(
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    zero: bool = False,
) -> torch.Tensor:
    key = (*shape, dtype, device)
    buf = _DUMMY_WGRADS.get(key)
    if buf is None:
        buf = torch.empty(shape, dtype=dtype, device=device, requires_grad=False)
        if len(_DUMMY_WGRADS) < 64:
            _DUMMY_WGRADS[key] = buf
    if zero:
        buf.zero_()
    return buf.detach()


def _resolve_param_main_grad(param: torch.Tensor) -> Optional[torch.Tensor]:
    if hasattr(param, '__fsdp_param__') and hasattr(param, 'get_main_grad'):
        return param.get_main_grad()
    return getattr(param, 'main_grad', None)


def _try_contiguous_3d_view(weights: Sequence[torch.Tensor]) -> Optional[torch.Tensor]:
    """Return a zero-copy `(E, out_features, in_features)` view if `weights` slice one contiguous buffer."""
    num_experts = len(weights)
    if num_experts == 0:
        return None
    w0 = weights[0]
    if w0.ndim != 2 or not w0.is_contiguous():
        return None
    if num_experts == 1:
        return w0.unsqueeze(0)
    out_f, in_f = w0.shape
    expert_numel = out_f * in_f
    expert_bytes = expert_numel * w0.element_size()
    if expert_bytes == 0:
        return None
    storage_ptr = w0.untyped_storage().data_ptr()
    base_ptr = w0.data_ptr()
    for idx in range(1, num_experts):
        wi = weights[idx]
        if (wi.shape != (out_f, in_f) or not wi.is_contiguous() or wi.untyped_storage().data_ptr() != storage_ptr
                or (wi.data_ptr() - base_ptr) != idx * expert_bytes):
            return None
    return w0.as_strided((num_experts, out_f, in_f), (expert_numel, in_f, 1))


def _stack_or_view_3d(weights: Sequence[torch.Tensor]) -> torch.Tensor:
    view = _try_contiguous_3d_view(weights)
    if view is not None:
        return view
    return torch.stack(tuple(weights), dim=0)


def _extract_frozen_single_grouped_weight_3d(module: nn.Module, num_gemms: int) -> Optional[torch.Tensor]:
    """Extract a zero-copy 3D BF16 view from a frozen `TEGroupedLinear(..., single_grouped_weight=True)`."""
    grouped_weight = getattr(module, 'weight', None)
    if grouped_weight is None or grouped_weight.requires_grad:
        return None
    if (isinstance(grouped_weight, QuantizedTensorStorage) or getattr(grouped_weight, 'quantizer', None) is not None
            or getattr(grouped_weight, 'columnwise_data', None) is not None):
        return None
    raw = getattr(grouped_weight, 'rowwise_data', None)
    if raw is None:
        if isinstance(grouped_weight, torch.Tensor) and grouped_weight.is_cuda and grouped_weight.data_ptr() != 0:
            raw = grouped_weight
        else:
            return None
    expected_numel = num_gemms * module.out_features * module.in_features
    if (not raw.is_cuda or raw.dtype != torch.bfloat16 or not raw.is_contiguous() or raw.numel() != expected_numel):
        return None
    return raw.view(num_gemms, module.out_features, module.in_features)


if _HAVE_TRITON:

    @triton.jit
    def _pad_grouped_rows_kernel(
        src_ptr,
        dst_ptr,
        src_ends_ptr,
        dst_ends_ptr,
        D: tl.constexpr,
        CHUNK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        expert = tl.program_id(0)
        m_blk = tl.program_id(1)
        d_blk = tl.program_id(2)

        src_start = tl.load(src_ends_ptr + expert - 1, mask=expert > 0, other=0)
        src_end = tl.load(src_ends_ptr + expert)
        dst_start = tl.load(dst_ends_ptr + expert - 1, mask=expert > 0, other=0)
        dst_end = tl.load(dst_ends_ptr + expert)

        len_e = src_end - src_start
        pad_len_e = dst_end - dst_start
        if m_blk * CHUNK_M >= pad_len_e:
            return

        m_off = m_blk * CHUNK_M + tl.arange(0, CHUNK_M)
        cols = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        col_mask = cols < D

        vals = tl.load(
            src_ptr + (src_start + m_off)[:, None].to(tl.int64) * D + cols[None, :].to(tl.int64),
            mask=(m_off[:, None] < len_e) & col_mask[None, :],
            other=0.0,
        )
        tl.store(
            dst_ptr + (dst_start + m_off)[:, None].to(tl.int64) * D + cols[None, :].to(tl.int64),
            vals,
            mask=(m_off[:, None] < pad_len_e) & col_mask[None, :],
        )

    @triton.jit
    def _unpad_grouped_rows_kernel(
        src_ptr,
        dst_ptr,
        src_ends_ptr,
        dst_ends_ptr,
        D: tl.constexpr,
        CHUNK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        expert = tl.program_id(0)
        m_blk = tl.program_id(1)
        d_blk = tl.program_id(2)

        src_start = tl.load(src_ends_ptr + expert - 1, mask=expert > 0, other=0)
        src_end = tl.load(src_ends_ptr + expert)
        dst_start = tl.load(dst_ends_ptr + expert - 1, mask=expert > 0, other=0)

        len_e = src_end - src_start
        if m_blk * CHUNK_M >= len_e:
            return

        m_off = m_blk * CHUNK_M + tl.arange(0, CHUNK_M)
        cols = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = (m_off[:, None] < len_e) & (cols[None, :] < D)

        vals = tl.load(
            src_ptr + (dst_start + m_off)[:, None].to(tl.int64) * D + cols[None, :].to(tl.int64),
            mask=mask,
            other=0.0,
        )
        tl.store(
            dst_ptr + (src_start + m_off)[:, None].to(tl.int64) * D + cols[None, :].to(tl.int64),
            vals,
            mask=mask,
        )

    _SPLIT_WGRAD_JIT_KWARGS = ({
        'do_not_specialize': ['S', 'CHUNK']
    } if 'do_not_specialize' in inspect.signature(triton.jit).parameters else {})

    @triton.jit(**_SPLIT_WGRAD_JIT_KWARGS)
    def _split_wgrad_kernel(
        small_ptr,
        large_ptr,
        ends_ptr,
        partial_ptr,
        S,
        CHUNK,
        R: tl.constexpr,
        D: tl.constexpr,
        NUM_D_BLOCKS: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        expert = tl.program_id(0)
        part = tl.program_id(1)
        tile = tl.program_id(2)
        r_blk = tile // NUM_D_BLOCKS
        d_blk = tile % NUM_D_BLOCKS

        start = tl.load(ends_ptr + expert - 1, mask=expert > 0, other=0).to(tl.int64) + part.to(tl.int64) * CHUNK
        end = tl.load(ends_ptr + expert).to(tl.int64)

        rows = r_blk * BLOCK_R + tl.arange(0, BLOCK_R)
        cols = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        row_mask = rows < R
        col_mask = cols < D

        acc = tl.zeros((BLOCK_R, BLOCK_D), dtype=tl.float32)
        rem = tl.minimum(CHUNK.to(tl.int64), tl.maximum(end - start, 0))
        num_iters = tl.cdiv(rem, BLOCK_K).to(tl.int32)
        ks = tl.arange(0, BLOCK_K).to(tl.int64)
        for step in range(num_iters):
            k = start + step.to(tl.int64) * BLOCK_K + ks
            k_mask = k < end
            a = tl.load(
                small_ptr + k[None, :] * R + rows[:, None].to(tl.int64),
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                large_ptr + k[:, None] * D + cols[None, :].to(tl.int64),
                mask=k_mask[:, None] & col_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b, acc)

        out_offset = (((expert.to(tl.int64) * S + part.to(tl.int64)) * R + rows[:, None].to(tl.int64)) * D
                      + cols[None, :].to(tl.int64))
        tl.store(partial_ptr + out_offset, acc, mask=row_mask[:, None] & col_mask[None, :])


def _pad_grouped_rows(
    x_2d: torch.Tensor,
    splits: Tuple[int, ...],
    src_offsets: torch.Tensor,
) -> Tuple[torch.Tensor, Tuple[int, ...], torch.Tensor]:
    padded_splits = tuple(((s + 7) // 8) * 8 for s in splits)
    total_padded = sum(padded_splits)
    width = x_2d.shape[1]
    dst_offsets = _offsets_for(x_2d.device, padded_splits)
    out = torch.empty((total_padded, width), dtype=x_2d.dtype, device=x_2d.device)
    chunk_m = 64
    block_d = 64
    grid = (len(splits), triton.cdiv(max(padded_splits), chunk_m), triton.cdiv(width, block_d))
    _pad_grouped_rows_kernel[grid](x_2d, out, src_offsets, dst_offsets, width, chunk_m, block_d, num_warps=4)
    return out, padded_splits, dst_offsets


def _unpad_grouped_rows(
    padded_2d: torch.Tensor,
    splits: Tuple[int, ...],
    src_offsets: torch.Tensor,
    dst_offsets: torch.Tensor,
    total_rows: int,
) -> torch.Tensor:
    width = padded_2d.shape[1]
    out = torch.empty((total_rows, width), dtype=padded_2d.dtype, device=padded_2d.device)
    max_split = max(splits)
    if max_split == 0:
        return out
    chunk_m = 64
    block_d = 64
    grid = (len(splits), triton.cdiv(max_split, chunk_m), triton.cdiv(width, block_d))
    _unpad_grouped_rows_kernel[grid](padded_2d, out, src_offsets, dst_offsets, width, chunk_m, block_d, num_warps=4)
    return out


def _call_grouped_mm_2d_3d(
    a_2d: torch.Tensor,
    b_3d: torch.Tensor,
    splits: Tuple[int, ...],
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Run ``grouped_mm(a_2d, b_3d, offs=offsets)`` handling TMA 16-byte alignment edge cases."""
    orig_m, orig_k = a_2d.shape
    orig_n = b_3d.shape[2]
    if orig_m == 0:
        return a_2d.new_empty((0, orig_n))

    a_2d = a_2d.contiguous()
    pad_k = (8 - (orig_k % 8)) % 8
    pad_n = (8 - (orig_n % 8)) % 8
    if pad_k:
        a_2d = F.pad(a_2d, (0, pad_k))
    if pad_k or pad_n:
        b_3d = F.pad(b_3d.contiguous(), (0, pad_n, 0, pad_k))

    if (_NEEDS_GROUPED_MM_ROW_ALIGN or _FORCE_GROUPED_MM_ROW_ALIGN) and any(s & 7 for s in splits):
        a_pad, _, offs_pad = _pad_grouped_rows(a_2d, splits, offsets)
        out_pad = _GROUPED_MM(a_pad, b_3d, offs=offs_pad)
        out = _unpad_grouped_rows(out_pad, splits, offsets, offs_pad, orig_m)
    else:
        out = _GROUPED_MM(a_2d, b_3d, offs=offsets)

    if pad_n:
        out = out[:, :orig_n].contiguous()
    return out


def triton_grouped_wgrad(
    x_2d: torch.Tensor,
    dy_2d: torch.Tensor,
    splits: Sequence[int],
    offsets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute per-expert FP32 weight gradients ``dw[e] = dy_e.T @ x_e`` via Split-K Triton GEMM.

    ``S`` (``parts``) and ``CHUNK`` are passed as runtime scalars rather than ``tl.constexpr`` so
    dynamic per-step MoE token routing never triggers Triton JIT recompilations.
    """
    if not _HAVE_TRITON:
        raise RuntimeError('Triton is required for triton_grouped_wgrad')
    splits_tuple = tuple(int(s) for s in splits)
    num_experts = len(splits_tuple)
    in_features = x_2d.shape[1]
    out_features = dy_2d.shape[1]
    if num_experts == 0 or x_2d.shape[0] == 0 or max(splits_tuple) == 0:
        return torch.zeros((num_experts, out_features, in_features), dtype=torch.float32, device=x_2d.device)

    x_2d = x_2d.contiguous()
    dy_2d = dy_2d.contiguous()
    if offsets is None:
        offsets = _offsets_for(x_2d.device, splits_tuple)

    if out_features <= in_features:
        small, large, transposed = dy_2d, x_2d, False
    else:
        small, large, transposed = x_2d, dy_2d, True
    rank_dim = small.shape[1]
    wide_dim = large.shape[1]

    block_r = max(16, min(64, triton.next_power_of_2(rank_dim)))
    block_d = 64
    block_k = 64
    max_split = max(splits_tuple)
    max_parts = max(1, min(32, _MAX_WGRAD_SCRATCH_ELEMS // max(1, num_experts * rank_dim * wide_dim)))
    chunk = max(1024, triton.cdiv(max_split, max_parts * block_k) * block_k)
    parts = triton.cdiv(max_split, chunk)
    num_r_blocks = triton.cdiv(rank_dim, block_r)
    num_d_blocks = triton.cdiv(wide_dim, block_d)

    partial = torch.empty((num_experts, parts, rank_dim, wide_dim), dtype=torch.float32, device=x_2d.device)
    grid = (num_experts, parts, num_r_blocks * num_d_blocks)
    _split_wgrad_kernel[grid](
        small,
        large,
        offsets,
        partial,
        parts,
        chunk,
        rank_dim,
        wide_dim,
        num_d_blocks,
        block_r,
        block_d,
        block_k,
        num_warps=4,
    )
    result = partial.sum(dim=1)
    return result.transpose(1, 2) if transposed else result


class _FrozenGroupedLinearMM3D(torch.autograd.Function):
    """Zero-copy frozen grouped GEMM when weights already reside in one contiguous 3D buffer."""

    @staticmethod
    def forward(ctx, x_2d: torch.Tensor, w_3d: torch.Tensor, splits: Tuple[int, ...], offsets: torch.Tensor):
        ctx.splits = splits
        ctx.save_for_backward(w_3d, offsets)
        return _call_grouped_mm_2d_3d(x_2d, w_3d.transpose(1, 2), splits, offsets)

    @staticmethod
    def backward(ctx, dy_2d: torch.Tensor):
        w_3d, offsets = ctx.saved_tensors
        dx_2d = None
        if ctx.needs_input_grad[0]:
            dx_2d = _call_grouped_mm_2d_3d(dy_2d, w_3d, ctx.splits, offsets)
        return dx_2d, None, None, None


class _FrozenGroupedLinearMM(torch.autograd.Function):
    """Frozen grouped GEMM when per-expert `weight{i}` parameters occupy separate allocations."""

    @staticmethod
    def forward(ctx, x_2d: torch.Tensor, splits: Tuple[int, ...], offsets: torch.Tensor, *weights: torch.Tensor):
        ctx.splits = splits
        ctx.save_for_backward(offsets, *weights)
        w_3d = _stack_or_view_3d(weights)
        return _call_grouped_mm_2d_3d(x_2d, w_3d.transpose(1, 2), splits, offsets)

    @staticmethod
    def backward(ctx, dy_2d: torch.Tensor):
        offsets, *weights = ctx.saved_tensors
        dx_2d = None
        if ctx.needs_input_grad[0]:
            w_3d = _stack_or_view_3d(weights)
            dx_2d = _call_grouped_mm_2d_3d(dy_2d, w_3d, ctx.splits, offsets)
        return dx_2d, None, None, *(None for _ in weights)


class _LoraGroupedLinearMM(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        splits: Tuple[int, ...],
        offsets: torch.Tensor,
        fuse_wgrad_accumulation: bool,
        *weights: torch.Tensor,
    ):
        ctx.splits = splits
        ctx.fuse_wgrad_accumulation = fuse_wgrad_accumulation
        # Preserve `nn.Parameter` references so backward can accumulate FP32 gradients directly
        # into `param.main_grad` and set `param.grad_added_to_main_grad = True` (`save_for_backward`
        # unwraps `nn.Parameter` attributes on `ctx.saved_tensors`).
        ctx.weight_params = weights
        ctx.save_for_backward(x_2d, offsets, *weights)
        w_3d = _stack_or_view_3d(weights)
        return _call_grouped_mm_2d_3d(x_2d, w_3d.transpose(1, 2), splits, offsets)

    @staticmethod
    def backward(ctx, dy_2d: torch.Tensor):
        x_2d, offsets, *saved_weights = ctx.saved_tensors
        dy_2d = dy_2d.contiguous()
        dx_2d = None
        if ctx.needs_input_grad[0]:
            w_3d = _stack_or_view_3d(saved_weights)
            dx_2d = _call_grouped_mm_2d_3d(dy_2d, w_3d, ctx.splits, offsets)

        wgrads_fp32 = triton_grouped_wgrad(x_2d, dy_2d, ctx.splits, offsets)

        if ctx.fuse_wgrad_accumulation:
            grad_outputs = []
            for idx, param in enumerate(ctx.weight_params):
                main_grad = _resolve_param_main_grad(param)
                wg_fp32 = wgrads_fp32[idx]
                if main_grad is not None:
                    wg_target = wg_fp32 if main_grad.dtype == torch.float32 else wg_fp32.to(main_grad.dtype)
                    # Follow TE's `main_grad` contract: `is_first_microbatch` only governs FP8 weight
                    # caching, never whether `main_grad` is overwritten (`main_grad` is zeroed by DDP
                    # at step start). Overwriting on `is_first_microbatch=True` would clobber earlier
                    # backward accumulations when a shared/MTP module is invoked multiple times within
                    # one microbatch or when microbatch backward order is reordered.
                    if getattr(param, 'overwrite_main_grad', False):
                        main_grad.copy_(wg_target)
                    else:
                        main_grad.add_(wg_target)
                    if hasattr(param, 'grad_added_to_main_grad'):
                        param.grad_added_to_main_grad = True
                        grad_outputs.append(
                            _get_dummy_wgrad(
                                tuple(main_grad.shape),
                                param.dtype,
                                param.device,
                                zero=getattr(param, 'zero_out_wgrad', False),
                            ))
                    else:
                        grad_outputs.append(None)
                else:
                    grad_outputs.append(wg_fp32.to(param.dtype))
            return dx_2d, None, None, None, *grad_outputs

        wgrads_out = wgrads_fp32.to(saved_weights[0].dtype)
        return dx_2d, None, None, None, *wgrads_out.unbind(0)


def _normalize_m_splits(m_splits, expected_num_gemms: int, total_rows: int) -> Optional[Tuple[int, ...]]:
    if isinstance(m_splits, torch.Tensor):
        if m_splits.ndim != 1 or m_splits.is_cuda or m_splits.dtype.is_floating_point:
            return None
        splits = tuple(int(v) for v in m_splits.tolist())
    elif isinstance(m_splits, (list, tuple)):
        splits = tuple(int(v) for v in m_splits)
    else:
        return None
    if len(splits) != expected_num_gemms or any(s < 0 for s in splits) or sum(splits) != total_rows:
        return None
    return splits


def _is_te_special_mode_active(module) -> bool:
    if (getattr(module, 'fp8', False) or getattr(module, 'fp8_calibration', False)
            or getattr(module, 'primary_weights_in_fp8', False)):
        return True
    config = getattr(module, 'config', None)
    if getattr(config, 'fp4', None) or getattr(config, 'fp4_param', False):
        return True
    if _HAVE_TE_STATE:
        if FP8GlobalStateManager.is_fp8_enabled():
            return True
        if is_cpu_offload_enabled() or getattr(TEDebugState, 'debug_enabled', False):
            return True
    return False


def forward_te_grouped_linear(
    module: nn.Module,
    x: torch.Tensor,
    *args,
    allow_trainable_wgrad: bool = False,
    **kwargs,
):
    """Execute a ``TEGroupedLinear`` via ``grouped_mm`` + Split-K FP32 ``wgrad`` when eligible.

    ``allow_trainable_wgrad`` is enabled only for low-rank LoRA adapters (``lora_A`` / ``lora_B``);
    trainable full-rank base layers fall back to TransformerEngine so Split-K never allocates an
    FP32 scratch buffer sized like full expert weights.
    """
    if (_DISABLE_CUDA_GROUPED_LORA_MM or _GROUPED_MM is None or not _HAVE_TRITON or is_torch_npu_available()
            or not isinstance(x, torch.Tensor) or not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim < 2
            or torch.cuda.is_current_stream_capturing() or not _supports_native_grouped_mm(x.device.index)
            or getattr(module, 'use_bias', False) or getattr(module, 'tp_size', 1) != 1
            or getattr(module, 'num_virtual_experts', 0) != 0 or getattr(module, 'delay_wgrad_compute', False)
            or _is_te_special_mode_active(module)):
        return module(x, *args, **kwargs)

    if len(args) == 1 and not kwargs:
        m_splits_arg = args[0]
    elif len(args) == 2 and not kwargs and (args[1] is None or isinstance(args[1], bool)):
        m_splits_arg = args[0]
    elif len(args) == 1 and set(kwargs.keys()) == {
            'is_first_microbatch'
    } and (kwargs['is_first_microbatch'] is None or isinstance(kwargs['is_first_microbatch'], bool)):
        m_splits_arg = args[0]
    else:
        return module(x, *args, **kwargs)

    num_gemms = getattr(module, 'num_gemms', 0)
    if num_gemms <= 0 or x.shape[-1] != module.in_features:
        return module(x, *args, **kwargs)

    x_2d = x.reshape(-1, module.in_features)
    splits = _normalize_m_splits(m_splits_arg, num_gemms, x_2d.shape[0])
    if splits is None:
        return module(x, *args, **kwargs)

    grad_enabled = torch.is_grad_enabled()
    single_grouped_weight = getattr(module, 'single_grouped_weight', False)
    if single_grouped_weight:
        w_3d = _extract_frozen_single_grouped_weight_3d(module, num_gemms)
        if w_3d is None:
            return module(x, *args, **kwargs)
        offsets = _offsets_for(x.device, splits)
        if not grad_enabled or not x_2d.requires_grad:
            y_2d = _call_grouped_mm_2d_3d(x_2d, w_3d.transpose(1, 2), splits, offsets)
        else:
            y_2d = _FrozenGroupedLinearMM3D.apply(x_2d, w_3d, splits, offsets)
    else:
        if getattr(module, 'weight', None) is not None:
            return module(x, *args, **kwargs)
        weights = tuple(getattr(module, f'weight{i}', None) for i in range(num_gemms))
        if any(w is None or not w.is_cuda or w.dtype != torch.bfloat16 or isinstance(w, QuantizedTensorStorage)
               for w in weights):
            return module(x, *args, **kwargs)

        req_grads = [w.requires_grad for w in weights]
        all_trainable = all(req_grads)
        all_frozen = not any(req_grads)
        if not (all_trainable or all_frozen):
            return module(x, *args, **kwargs)
        if all_trainable and (not allow_trainable_wgrad
                              or not _is_low_rank_adapter_shape(module.in_features, module.out_features)):
            return module(x, *args, **kwargs)

        offsets = _offsets_for(x.device, splits)
        if all_frozen:
            contiguous_view = _try_contiguous_3d_view(weights)
            if not grad_enabled or not x_2d.requires_grad:
                w_3d = contiguous_view if contiguous_view is not None else torch.stack(weights, dim=0)
                y_2d = _call_grouped_mm_2d_3d(x_2d, w_3d.transpose(1, 2), splits, offsets)
            elif contiguous_view is not None:
                y_2d = _FrozenGroupedLinearMM3D.apply(x_2d, contiguous_view, splits, offsets)
            else:
                y_2d = _FrozenGroupedLinearMM.apply(x_2d, splits, offsets, *weights)
        elif not grad_enabled:
            w_3d = _stack_or_view_3d(weights)
            y_2d = _call_grouped_mm_2d_3d(x_2d, w_3d.transpose(1, 2), splits, offsets)
        else:
            fuse_wgrad = bool(getattr(module, 'fuse_wgrad_accumulation', False))
            y_2d = _LoraGroupedLinearMM.apply(x_2d, splits, offsets, fuse_wgrad, *weights)

    # Megatron-Core's `TEGroupedLinear.forward` resets `self.is_first_microbatch = False` on
    # every forward call (used by TE for FP8 weight workspace caching). Keep that state flag
    # synchronized when bypassing `module.forward` in case a later call falls back to TE.
    if hasattr(module, 'is_first_microbatch'):
        module.is_first_microbatch = False
    y_out = y_2d.view(-1, *x.shape[1:-1], module.out_features)
    if isinstance(module, _MCoreTEGroupedLinear) or hasattr(module, 'config'):
        return y_out, None
    if getattr(module, 'return_bias', False):
        return y_out, []
    return y_out
