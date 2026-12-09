# Copyright (c) ModelScope Contributors. All rights reserved.
"""Fused Triton kernels for QSA indexer block scoring and bit-packed selection."""
import math
import torch

from mcore_bridge.utils import get_env_args

QSA_TRITON_SCORER_ENV = 'QSA_TRITON_SCORER'

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # pragma: no cover
    HAVE_TRITON = False

if HAVE_TRITON:

    @triton.jit
    def _qsa_score_blocks_kernel(
        Q_ptr,
        K_ptr,
        VIS_ptr,
        OUT_ptr,
        stride_qm,
        stride_qh,
        stride_qd,
        stride_kn,
        stride_kd,
        stride_om,
        stride_on,
        M,
        N,
        inv_scale,
        H: tl.constexpr,
        D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        m_mask = offs_m < M
        n_mask = offs_n < N

        vis = tl.load(VIS_ptr + offs_m, mask=m_mask, other=0)
        max_vis = tl.max(vis, axis=0)
        # Skip strictly upper-triangular (completely invisible) tiles
        if pid_n * BN >= max_vis:
            neg_inf = tl.full((BM, BN), float('-inf'), dtype=tl.float32)
            tl.store(
                OUT_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
                neg_inf,
                mask=m_mask[:, None] & n_mask[None, :],
            )
            return

        offs_d = tl.arange(0, D)
        k_tile = tl.load(
            K_ptr + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=n_mask[:, None],
            other=0.0,
        )
        k_t = tl.trans(k_tile)

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for h in tl.static_range(0, H):
            q_tile = tl.load(
                Q_ptr + offs_m[:, None] * stride_qm + h * stride_qh + offs_d[None, :] * stride_qd,
                mask=m_mask[:, None],
                other=0.0,
            )
            dot = tl.dot(q_tile, k_t)
            acc += tl.maximum(dot, 0.0)

        acc = acc * inv_scale
        valid = offs_n[None, :] < vis[:, None]
        acc = tl.where(valid, acc, float('-inf'))
        tl.store(
            OUT_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
        )


def use_qsa_triton_scorer() -> bool:
    return get_env_args(QSA_TRITON_SCORER_ENV, bool, True)


def can_use_triton_scorer(q: torch.Tensor, keys: torch.Tensor) -> bool:
    """Use fused Triton Tensor-Core scorer for CUDA half/bf16 power-of-two head_dim."""
    if not use_qsa_triton_scorer() or not HAVE_TRITON or not q.is_cuda or not keys.is_cuda:
        return False
    if q.dtype not in (torch.bfloat16, torch.float16) or keys.dtype != q.dtype:
        return False
    dim = q.shape[-1]
    heads = q.shape[1]
    if dim < 16 or (dim & (dim - 1)) != 0 or dim > 256:
        return False
    if heads < 1 or heads > 16:
        return False
    return True


def qsa_score_blocks_triton(q: torch.Tensor, keys: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
    """Compute ``sum_h relu(q @ keys.T) / sqrt(d)`` with causal mask ``block_id < visible``.

    Args:
        q: ``[M, H, D]`` bf16/fp16 CUDA tensor.
        keys: ``[N, D]`` bf16/fp16 CUDA tensor (same dtype as ``q``).
        visible: ``[M]`` int32/int64 CUDA tensor of visible block counts per query.

    Returns:
        ``[M, N]`` fp32 scores with ``-inf`` for invisible blocks.
    """
    q = q.contiguous()
    keys = keys.contiguous()
    vis = visible.to(torch.int32).contiguous()
    M, H, D = q.shape
    N = keys.shape[0]
    out = torch.empty((M, N), dtype=torch.float32, device=q.device)
    BM, BN = 64, 64
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _qsa_score_blocks_kernel[grid](
        q,
        keys,
        vis,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        keys.stride(0),
        keys.stride(1),
        out.stride(0),
        out.stride(1),
        M,
        N,
        1.0 / math.sqrt(D),
        H=H,
        D=D,
        BM=BM,
        BN=BN,
        num_warps=4,
        num_stages=2,
    )
    return out
