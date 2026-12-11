# Vendored from radixark/miles: miles/kernels/attention/qsa/block_sparse_attention.py (24bd5fb716).
# Local change only: int64 tile addressing in the kernels (256K bitmaps exceed 2 GiB).
"""Tensor-core QSA sparse attention for training: forward + backward.

Same semantics as ``qsa_sparse_attn.py`` -- each query attends exactly the tokens in
its selection row -- but it walks key tiles with ``tl.dot`` and masks each (query, key)
pair to the query's selection, skipping tiles no query in the tile selected. The result
is exact: block-granular membership is a superset of the row, and ``lo``/``hi`` (the
inclusive key range, sequence start .. query position) removes the extra tokens.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _qsa_bs_fwd_kernel(
    Q,
    K,
    V,
    SEL,
    LO,
    HI,
    BLKBASE,
    TOKBASE,
    KLIST,
    KCNT,
    OUT,
    LSE,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_st,
    stride_kl,
    stride_ot,
    stride_oh,
    T,
    NB,
    scale,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BLK: tl.constexpr,
    BITPACKED: tl.constexpr = False,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    kv_head = pid_h // GROUP

    offs_q = pid_t * BQ + tl.arange(0, BQ)
    offs_d = tl.arange(0, D)
    q_mask = offs_q < T

    q = tl.load(
        Q + offs_q[:, None] * stride_qt + pid_h * stride_qh + offs_d[None, :],
        mask=q_mask[:, None],
        other=0.0,
    )
    lo = tl.load(LO + offs_q, mask=q_mask, other=0)
    hi = tl.load(HI + offs_q, mask=q_mask, other=-1)
    blk_base = tl.load(BLKBASE + offs_q, mask=q_mask, other=0)
    tok_base = tl.load(TOKBASE + offs_q, mask=q_mask, other=0)

    m_i = tl.full((BQ, ), float('-inf'), tl.float32)
    l_i = tl.zeros((BQ, ), tl.float32)
    acc = tl.zeros((BQ, D), tl.float32)

    # the tile list is the union over the tile's queries; per-query exactness comes from the mask
    n_tiles = tl.load(KCNT + pid_t)
    for i in range(0, n_tiles):
        kt = tl.load(KLIST + pid_t * stride_kl + i).to(tl.int64)
        offs_k = kt * BK + tl.arange(0, BK)
        k_in = offs_k < T

        # per-token block lookup: a packed sequence's blocks start at its own first token,
        # which need not be a multiple of BLK
        blk = blk_base[:, None] + (offs_k[None, :] - tok_base[:, None]) // BLK
        if BITPACKED:
            sel_word = tl.load(
                SEL + offs_q[:, None] * stride_st + (blk >> 5),
                mask=q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB),
                other=0,
            )
            sel = (sel_word >> (blk & 31)) & 1
        else:
            sel = tl.load(
                SEL + offs_q[:, None] * stride_st + blk,
                mask=q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB),
                other=0,
            )
        ok = (sel != 0) & (offs_k[None, :] <= hi[:, None]) & (offs_k[None, :] >= lo[:, None]) & k_in[None, :]

        k_tile = tl.load(
            K + offs_k[:, None] * stride_kt + kv_head * stride_kh + offs_d[None, :],
            mask=k_in[:, None],
            other=0.0,
        )
        s = tl.dot(q, tl.trans(k_tile)) * scale
        s = tl.where(ok, s, float('-inf'))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_use = tl.where(m_new == float('-inf'), 0.0, m_new)
        p = tl.exp(s - m_use[:, None])
        p = tl.where(ok, p, 0.0)
        alpha = tl.where(m_i == float('-inf'), 0.0, tl.exp(m_i - m_use))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_tile = tl.load(
            V + offs_k[:, None] * stride_vt + kv_head * stride_vh + offs_d[None, :],
            mask=k_in[:, None],
            other=0.0,
        )
        acc += tl.dot(p.to(v_tile.dtype), v_tile)
        m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    out = acc / l_safe[:, None]
    tl.store(
        OUT + offs_q[:, None] * stride_ot + pid_h * stride_oh + offs_d[None, :],
        out,
        mask=q_mask[:, None],
    )
    lse = tl.where(m_i == float('-inf'), float('-inf'), m_i + tl.log(l_safe))
    tl.store(LSE + pid_h * T + offs_q, lse, mask=q_mask)


@triton.jit
def _qsa_bs_dq_kernel(
    Q,
    K,
    V,
    SEL,
    LO,
    HI,
    BLKBASE,
    TOKBASE,
    KLIST,
    KCNT,
    OUT,
    LSE,
    DO,
    DQ,
    DELTA,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_st,
    stride_kl,
    stride_ot,
    stride_oh,
    T,
    NB,
    scale,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BLK: tl.constexpr,
    BITPACKED: tl.constexpr = False,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    kv_head = pid_h // GROUP

    offs_q = pid_t * BQ + tl.arange(0, BQ)
    offs_d = tl.arange(0, D)
    q_mask = offs_q < T

    q = tl.load(Q + offs_q[:, None] * stride_qt + pid_h * stride_qh + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    do = tl.load(
        DO + offs_q[:, None] * stride_ot + pid_h * stride_oh + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    lse = tl.load(LSE + pid_h * T + offs_q, mask=q_mask, other=0.0)
    delta = tl.load(DELTA + pid_h * T + offs_q, mask=q_mask, other=0.0)
    lse_safe = tl.where(lse == float('-inf'), 0.0, lse)
    alive = lse != float('-inf')

    lo = tl.load(LO + offs_q, mask=q_mask, other=0)
    hi = tl.load(HI + offs_q, mask=q_mask, other=-1)
    blk_base = tl.load(BLKBASE + offs_q, mask=q_mask, other=0)
    tok_base = tl.load(TOKBASE + offs_q, mask=q_mask, other=0)

    dq = tl.zeros((BQ, D), tl.float32)
    n_tiles = tl.load(KCNT + pid_t)
    for i in range(0, n_tiles):
        kt = tl.load(KLIST + pid_t * stride_kl + i).to(tl.int64)
        offs_k = kt * BK + tl.arange(0, BK)
        k_in = offs_k < T

        # per-token block lookup, as in the forward kernel
        blk = blk_base[:, None] + (offs_k[None, :] - tok_base[:, None]) // BLK
        if BITPACKED:
            sel_word = tl.load(
                SEL + offs_q[:, None] * stride_st + (blk >> 5),
                mask=q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB),
                other=0,
            )
            sel = (sel_word >> (blk & 31)) & 1
        else:
            sel = tl.load(
                SEL + offs_q[:, None] * stride_st + blk,
                mask=q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB),
                other=0,
            )
        ok = ((sel != 0)
              & (offs_k[None, :] <= hi[:, None])
              & (offs_k[None, :] >= lo[:, None])
              & k_in[None, :]
              & alive[:, None])

        k_tile = tl.load(
            K + offs_k[:, None] * stride_kt + kv_head * stride_kh + offs_d[None, :], mask=k_in[:, None], other=0.0)
        v_tile = tl.load(
            V + offs_k[:, None] * stride_vt + kv_head * stride_vh + offs_d[None, :], mask=k_in[:, None], other=0.0)

        s = tl.dot(q, tl.trans(k_tile)) * scale
        p = tl.exp(s - lse_safe[:, None])
        p = tl.where(ok, p, 0.0)

        dp = tl.dot(do, tl.trans(v_tile))
        ds = (p * (dp - delta[:, None]) * scale).to(k_tile.dtype)

        dq += tl.dot(ds, k_tile)

    tl.store(DQ + offs_q[:, None] * stride_qt + pid_h * stride_qh + offs_d[None, :], dq, mask=q_mask[:, None])


@triton.jit
def _qsa_bs_dkdv_kernel(
    Q,
    K,
    V,
    SEL,
    LO,
    HI,
    BLKBASE,
    TOKBASE,
    QLIST,
    QCNT,
    LSE,
    DO,
    DELTA,
    DK,
    DV,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_st,
    stride_ql,
    stride_ot,
    stride_oh,
    T,
    NB,
    scale,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BLK: tl.constexpr,
    BITPACKED: tl.constexpr = False,
):
    """dK/dV keyed on the key tile, so nothing needs atomics.

    Launched per KV head: the ``GROUP`` query heads sharing a KV head are summed here,
    since separate programs would overwrite each other's dK/dV.
    """
    pid_k = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)

    offs_k = pid_k * BK + tl.arange(0, BK)
    offs_d = tl.arange(0, D)
    k_in = offs_k < T

    k_tile = tl.load(
        K + offs_k[:, None] * stride_kt + kv_head * stride_kh + offs_d[None, :], mask=k_in[:, None], other=0.0)
    v_tile = tl.load(
        V + offs_k[:, None] * stride_vt + kv_head * stride_vh + offs_d[None, :], mask=k_in[:, None], other=0.0)
    dk = tl.zeros((BK, D), tl.float32)
    dv = tl.zeros((BK, D), tl.float32)

    n_q = tl.load(QCNT + pid_k)
    for i in range(0, n_q):
        qt = tl.load(QLIST + pid_k * stride_ql + i).to(tl.int64)
        offs_q = qt * BQ + tl.arange(0, BQ)
        q_mask = offs_q < T
        lo = tl.load(LO + offs_q, mask=q_mask, other=0)
        hi = tl.load(HI + offs_q, mask=q_mask, other=-1)
        blk_base = tl.load(BLKBASE + offs_q, mask=q_mask, other=0)
        tok_base = tl.load(TOKBASE + offs_q, mask=q_mask, other=0)

        blk = blk_base[:, None] + (offs_k[None, :] - tok_base[:, None]) // BLK
        if BITPACKED:
            sel_word = tl.load(
                SEL + offs_q[:, None] * stride_st + (blk >> 5),
                mask=q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB),
                other=0,
            )
            sel = (sel_word >> (blk & 31)) & 1
        else:
            sel = tl.load(
                SEL + offs_q[:, None] * stride_st + blk,
                mask=q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB),
                other=0,
            )
        ok = ((sel != 0)
              & (offs_k[None, :] <= hi[:, None])
              & (offs_k[None, :] >= lo[:, None])
              & k_in[None, :]
              & q_mask[:, None])

        for gh in range(0, GROUP):
            qh = kv_head * GROUP + gh
            q = tl.load(
                Q + offs_q[:, None] * stride_qt + qh * stride_qh + offs_d[None, :],
                mask=q_mask[:, None],
                other=0.0,
            )
            do = tl.load(
                DO + offs_q[:, None] * stride_ot + qh * stride_oh + offs_d[None, :],
                mask=q_mask[:, None],
                other=0.0,
            )
            lse = tl.load(LSE + qh * T + offs_q, mask=q_mask, other=0.0)
            delta = tl.load(DELTA + qh * T + offs_q, mask=q_mask, other=0.0)
            okh = ok & (lse[:, None] != float('-inf'))

            lse_safe = tl.where(lse == float('-inf'), 0.0, lse)
            sc = tl.dot(q, tl.trans(k_tile)) * scale
            p = tl.exp(sc - lse_safe[:, None])
            p = tl.where(okh, p, 0.0)

            dp = tl.dot(do, tl.trans(v_tile))
            ds = (p * (dp - delta[:, None]) * scale).to(k_tile.dtype)

            dk += tl.dot(tl.trans(ds), q)
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)

    tl.store(DK + offs_k[:, None] * stride_kt + kv_head * stride_kh + offs_d[None, :], dk, mask=k_in[:, None])
    tl.store(DV + offs_k[:, None] * stride_vt + kv_head * stride_vh + offs_d[None, :], dv, mask=k_in[:, None])


def selection_to_block_bitmap(indices: Tensor, num_tokens: int, block_size: int) -> Tensor:
    """``[T, K]`` token indices (``-1`` pad) -> ``[T, ceil(T / block_size)]`` uint8 flags.

    A block is flagged when any of its tokens appears in the row. Tokens that the caller
    clamped away inside an otherwise selected block are re-excluded by the ``lo``/``hi``
    range test in the kernel, so this stays exact while being ``block_size``x smaller.
    """
    num_blocks = -(-num_tokens // block_size)
    flags = torch.zeros(indices.shape[0], num_blocks, dtype=torch.uint8, device=indices.device)
    valid = indices >= 0
    rows = torch.arange(indices.shape[0], device=indices.device).unsqueeze(1).expand_as(indices)
    blocks = torch.where(valid, indices // block_size, torch.zeros_like(indices))
    flags[rows[valid], blocks[valid].long()] = 1
    return flags


@triton.jit
def _set_sel_bits_kernel(
    INDICES,
    BLKBASE,
    TOKBASE,
    SEL,
    stride_it,
    stride_st,
    T,
    K,
    NB,
    BLK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k_blk = tl.program_id(1)
    offs_k = k_blk * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (row < T) & (offs_k < K)
    idx = tl.load(INDICES + row * stride_it + offs_k, mask=mask, other=-1)
    valid = mask & (idx >= 0)
    bb = tl.load(BLKBASE + row, mask=row < T, other=0)
    tb = tl.load(TOKBASE + row, mask=row < T, other=0)
    b = bb + (idx - tb) // BLK
    b = tl.minimum(tl.maximum(b, 0), NB - 1)
    word = (b >> 5).to(tl.int64)
    bit = tl.full((BLOCK_K, ), 1, tl.int32) << (b & 31).to(tl.int32)
    tl.atomic_or(SEL + row * stride_st + word, bit, mask=valid)


@triton.jit
def _bitpacked_tile_mask_kernel(
    SEL,
    BLOCK_FIRST,
    BLOCK_LAST,
    TILE,
    stride_st,
    stride_tile,
    T,
    NW,
    NB,
    NKT,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    qt = tl.program_id(0).to(tl.int64)
    w_blk = tl.program_id(1).to(tl.int64)
    offs_w = w_blk * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = offs_w < NW
    r0 = qt * BQ
    acc = tl.zeros((BLOCK_W, ), dtype=tl.int32)
    for dr in range(0, BQ):
        r = r0 + dr
        val = tl.load(SEL + r * stride_st + offs_w, mask=(r < T) & w_mask, other=0)
        acc = acc | val
    if tl.sum((acc != 0).to(tl.int32), axis=0) != 0:
        base_b = offs_w * 32
        ones = tl.full((BLOCK_W, ), 1, dtype=tl.uint8)
        for bit_i in range(0, 32):
            b = base_b + bit_i
            active = (((acc >> bit_i) & 1) != 0) & w_mask & (b < NB)
            bf = tl.load(BLOCK_FIRST + b, mask=active, other=0) // BK
            bl = tl.load(BLOCK_LAST + b, mask=active, other=0) // BK
            tl.store(TILE + qt * stride_tile + bf, ones, mask=active & (bf < NKT))
            tl.store(TILE + qt * stride_tile + bl, ones, mask=active & (bl < NKT))


def build_bitpacked_sel(indices: Tensor, blk_base: Tensor, tok_base: Tensor, num_blocks: int,
                        block_size: int) -> Tensor:
    T, K = indices.shape
    nw = (num_blocks + 31) // 32
    sel = torch.zeros(T, nw, dtype=torch.int32, device=indices.device)
    if K == 0 or T == 0 or num_blocks == 0:
        return sel
    if indices.device.type == 'cpu':
        valid = indices >= 0
        if bool(valid.any()):
            rows = torch.arange(T, device=indices.device).unsqueeze(1).expand_as(indices)
            blk = (blk_base.unsqueeze(1).long() +
                   (indices - tok_base.unsqueeze(1)).div(block_size, rounding_mode='floor')).clamp_(0, num_blocks - 1)
            dense = torch.zeros(T, nw * 32, dtype=torch.int64, device=indices.device)
            dense[rows[valid], blk[valid]] = 1
            shifts = torch.arange(32, dtype=torch.int64, device=indices.device)
            sel = (dense.view(T, nw, 32) << shifts).sum(dim=-1).to(torch.int32)
        return sel
    idx_c = indices.contiguous()
    BLOCK_K = 256
    grid = (T, triton.cdiv(K, BLOCK_K))
    _set_sel_bits_kernel[grid](
        idx_c,
        blk_base.contiguous(),
        tok_base.contiguous(),
        sel,
        idx_c.stride(0),
        sel.stride(0),
        T,
        K,
        num_blocks,
        BLK=block_size,
        BLOCK_K=BLOCK_K,
    )
    return sel


def _tile_mask(sel: Tensor, block_first: Tensor, block_last: Tensor, bq: int, bk: int) -> Tensor:
    """``[NQT, NKT]`` bool: some query in query tile ``i`` selected a block with a token in key tile ``j``.

    Key tiles are absolute token ranges ``[j * bk, (j + 1) * bk)``, as the kernels walk them.
    ``block_first`` / ``block_last`` ``[NB]`` are each block's inclusive token span; packed
    block ids drift from ``token // block_size`` once a sequence length is off the grid.
    """
    T = sel.shape[0]
    nqt = -(-T // bq)
    nkt = -(-T // bk)
    if sel.dtype == torch.int32:
        nw = sel.shape[1]
        nb = block_first.shape[0]
        if sel.device.type == 'cpu':
            if nw == 0 or nb == 0:
                return torch.zeros(nqt, nkt, dtype=torch.bool, device=sel.device)
            shifts = torch.arange(32, dtype=torch.int64, device=sel.device)
            sel = ((sel.to(torch.int64).unsqueeze(-1) >> shifts) & 1).view(T, nw * 32)[:, :nb].to(torch.uint8)
        else:
            sel_c = sel.contiguous() if sel.stride(1) != 1 else sel
            tile = torch.zeros(nqt, nkt, dtype=torch.uint8, device=sel.device)
            if nw > 0 and nqt > 0:
                block_w = 128
                grid = (nqt, triton.cdiv(nw, block_w))
                _bitpacked_tile_mask_kernel[grid](
                    sel_c,
                    block_first.contiguous(),
                    block_last.contiguous(),
                    tile,
                    sel_c.stride(0),
                    tile.stride(0),
                    T,
                    nw,
                    nb,
                    nkt,
                    BQ=bq,
                    BK=bk,
                    BLOCK_W=block_w,
                )
            return tile > 0
    nb = sel.shape[1]
    if T == 0 or nb == 0:
        return torch.zeros(nqt, nkt, dtype=torch.bool, device=sel.device)
    full_q = (T // bq) * bq
    if full_q == T:
        picked = sel.view(nqt, bq, nb).amax(dim=1).to(torch.int32)
    elif full_q == 0:
        picked = sel.amax(dim=0, keepdim=True).to(torch.int32)
    else:
        picked = torch.cat(
            [
                sel[:full_q].view(T // bq, bq, nb).amax(dim=1),
                sel[full_q:].amax(dim=0, keepdim=True),
            ],
            dim=0,
        ).to(torch.int32)
    tile = torch.zeros(nqt, nkt, dtype=torch.int32, device=sel.device)
    # block_size <= bk, so a block touches at most the tiles of its first and last token
    tile.index_add_(1, block_first.long() // bk, picked)
    tile.index_add_(1, block_last.long() // bk, picked)
    return tile > 0


def _compact_tile_mask(mat: Tensor) -> tuple[Tensor, Tensor]:
    """``[R, C]`` bool -> (ascending column ids per row ``[R, maxc]`` int32, counts ``[R]`` int32)."""
    cnt = mat.sum(dim=1).to(torch.int32)
    maxc = max(int(cnt.max().item()), 1)
    order = torch.argsort((~mat).to(torch.int8), dim=1, stable=True)
    return order[:, :maxc].contiguous().to(torch.int32), cnt


def build_tile_index(sel: Tensor, block_first: Tensor, block_last: Tensor, bq: int, bk: int) -> tuple[Tensor, Tensor]:
    """``[T, NB]`` block flags -> (``klist`` [NQT, maxc] int32, ``kcnt`` [NQT] int32).

    ``klist[i]`` lists, ascending, the key tiles that at least one query in query-tile
    ``i`` selected. Per-query exactness still comes from the in-kernel mask; this only
    decides which tiles are worth visiting.
    """
    return _compact_tile_mask(_tile_mask(sel, block_first, block_last, bq, bk))


def build_tile_index_pair(sel: Tensor, block_first: Tensor, block_last: Tensor, bq: int, bk: int):
    """Both directions of the tile map: (klist, kcnt) per query tile, (qlist, qcnt) per key tile.

    The transposed half is what lets dK/dV be keyed on the key tile and so avoid atomics.
    """
    tile = _tile_mask(sel, block_first, block_last, bq, bk)
    klist, kcnt = _compact_tile_mask(tile)
    qlist, qcnt = _compact_tile_mask(tile.t().contiguous())
    return klist, kcnt, qlist, qcnt


class _QSABlockSparseAttn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, sel, lo, hi, blk_base, tok_base, block_first, block_last, scale, block_size):
        T, Hq, D = q.shape
        S, Hkv, _ = k.shape
        assert Hq % Hkv == 0
        group = Hq // Hkv
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        selc = sel.contiguous()
        BQ, BK = 64, 64
        klist, kcnt = build_tile_index(selc, block_first, block_last, BQ, BK)
        o = torch.empty(T, Hq, D, device=q.device, dtype=torch.float32)
        lse = torch.empty(Hq, T, device=q.device, dtype=torch.float32)
        grid = (triton.cdiv(T, BQ), Hq)
        _qsa_bs_fwd_kernel[grid](
            qc,
            kc,
            vc,
            selc,
            lo,
            hi,
            blk_base,
            tok_base,
            klist,
            kcnt,
            o,
            lse,
            qc.stride(0),
            qc.stride(1),
            kc.stride(0),
            kc.stride(1),
            vc.stride(0),
            vc.stride(1),
            selc.stride(0),
            klist.stride(0),
            o.stride(0),
            o.stride(1),
            T,
            block_first.shape[0],
            scale,
            GROUP=group,
            D=D,
            BQ=BQ,
            BK=BK,
            BLK=block_size,
            BITPACKED=(selc.dtype == torch.int32),
            num_warps=8,
            num_stages=2,
        )
        ctx.save_for_backward(qc, kc, vc, selc, lo, hi, blk_base, tok_base, block_first, block_last, o, lse)
        ctx.scale = scale
        ctx.group = group
        ctx.block_size = block_size
        return o.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        qc, kc, vc, selc, lo, hi, blk_base, tok_base, block_first, block_last, o, lse = ctx.saved_tensors
        T, Hq, D = qc.shape
        do = grad_out.contiguous().to(qc.dtype)
        # delta once, in torch: both backward kernels need it and neither should redo it
        delta = (do.float() * o.float()).sum(-1).transpose(0, 1).contiguous()
        dq = torch.empty(T, Hq, D, device=qc.device, dtype=torch.float32)
        dk = torch.zeros(kc.shape, device=kc.device, dtype=torch.float32)
        dv = torch.zeros(vc.shape, device=vc.device, dtype=torch.float32)

        BQ, BK = 64, 32
        klist, kcnt, qlist, qcnt = build_tile_index_pair(selc, block_first, block_last, BQ, BK)
        common = (
            qc.stride(0),
            qc.stride(1),
            kc.stride(0),
            kc.stride(1),
            vc.stride(0),
            vc.stride(1),
            selc.stride(0),
        )
        _qsa_bs_dq_kernel[(triton.cdiv(T, BQ), Hq)](
            qc,
            kc,
            vc,
            selc,
            lo,
            hi,
            blk_base,
            tok_base,
            klist,
            kcnt,
            o,
            lse,
            do,
            dq,
            delta,
            *common,
            klist.stride(0),
            do.stride(0),
            do.stride(1),
            T,
            block_first.shape[0],
            ctx.scale,
            GROUP=ctx.group,
            D=D,
            BQ=BQ,
            BK=BK,
            BLK=ctx.block_size,
            BITPACKED=(selc.dtype == torch.int32),
            num_warps=8,
            num_stages=1,
        )
        _qsa_bs_dkdv_kernel[(triton.cdiv(T, BK), kc.shape[1])](
            qc,
            kc,
            vc,
            selc,
            lo,
            hi,
            blk_base,
            tok_base,
            qlist,
            qcnt,
            lse,
            do,
            delta,
            dk,
            dv,
            *common,
            qlist.stride(0),
            do.stride(0),
            do.stride(1),
            T,
            block_first.shape[0],
            ctx.scale,
            GROUP=ctx.group,
            D=D,
            BQ=BQ,
            BK=BK,
            BLK=ctx.block_size,
            BITPACKED=(selc.dtype == torch.int32),
            num_warps=8,
            num_stages=1,
        )
        return dq.to(qc.dtype), dk.to(kc.dtype), dv.to(vc.dtype), None, None, None, None, None, None, None, None, None


def qsa_block_sparse_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sel_blocks: Tensor,
    lo: Tensor,
    hi: Tensor,
    blk_base: Tensor,
    tok_base: Tensor,
    block_first: Tensor,
    block_last: Tensor,
    scale: float,
    block_size: int = 4,
) -> Tensor:
    """``q`` [T, Hq, D], ``k``/``v`` [S, Hkv, D], ``sel_blocks`` [T, NB] uint8.

    ``lo``/``hi`` are the inclusive key range per query; ``blk_base``/``tok_base`` place
    the query's sequence in the packed block grid (both zero for a single sequence);
    ``block_first``/``block_last`` [NB] are each block's inclusive token span.
    """
    return _QSABlockSparseAttn.apply(q, k, v, sel_blocks, lo, hi, blk_base, tok_base, block_first, block_last, scale,
                                     block_size)


def qsa_sparse_attention_from_indices(q: Tensor,
                                      k: Tensor,
                                      v: Tensor,
                                      indices: Tensor,
                                      scale: float,
                                      block_size: int = 4) -> Tensor:
    """Drop-in for the gather kernel: derives the bitmap and range from ``indices``."""
    T = q.shape[0]
    sel = selection_to_block_bitmap(indices, T, block_size)
    valid = indices >= 0
    big = torch.iinfo(torch.int32).max
    lo = torch.where(valid, indices, torch.full_like(indices, big)).min(dim=1).values.to(torch.int32)
    hi = torch.where(valid, indices, torch.full_like(indices, -1)).max(dim=1).values.to(torch.int32)
    zeros = torch.zeros(T, dtype=torch.int32, device=q.device)
    block_first = torch.arange(sel.shape[1], dtype=torch.int32, device=q.device) * block_size
    block_last = (block_first + block_size).clamp_max(T) - 1
    return qsa_block_sparse_attention(q, k, v, sel, lo, hi, zeros, zeros, block_first, block_last, scale, block_size)
