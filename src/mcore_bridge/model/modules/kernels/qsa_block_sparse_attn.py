# Vendored from radixark/miles: miles/kernels/attention/qsa/block_sparse_attention.py (24bd5fb716).
# Local optimizations: int64 tile addressing, 8x bit-packed int32 block bitmap,
# fused Triton tile compaction, exp2 softmax, and unified forward/backward tile index reuse.
"""Tensor-core QSA sparse attention for training: forward + backward.

Same semantics as ``qsa_sparse_attn.py`` -- each query attends exactly the tokens in
its selection row -- but it walks key tiles with ``tl.dot`` and masks each (query, key)
pair to the query's selection, skipping tiles no query in the tile selected. The result
is exact: block-granular membership is a superset of the row, and ``lo``/``hi`` (the
inclusive key range, sequence start .. query position) removes the extra tokens.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor

_LOG2E = 1.4426950408889634


def _qsa_num_stages(device: torch.device) -> int:
    """Enable 2-stage software pipelining on GPUs with >=160 KB opt-in shared memory (A100/H100/H200)."""
    if device.type != 'cuda':
        return 1
    props = torch.cuda.get_device_properties(device)
    return 2 if getattr(props, 'shared_memory_per_block_optin', 0) >= 160 * 1024 else 1


@triton.jit
def _pack_uint8_to_bits_kernel(
    SEL_ptr,
    BITS_ptr,
    stride_st,
    stride_bt,
    T,
    NB,
    NW,
    BT: tl.constexpr,
):
    """Pack ``[T, NB]`` uint8 flags into ``[T, ceil(NB / 32)]`` int32 bitmask."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_w = tl.program_id(1).to(tl.int64)

    offs_t = pid_t * BT + tl.arange(0, BT)
    t_mask = offs_t < T

    bits = tl.arange(0, 32)
    offs_b = pid_w * 32 + bits
    b_mask = offs_b < NB

    vals = tl.load(
        SEL_ptr + offs_t[:, None] * stride_st + offs_b[None, :],
        mask=t_mask[:, None] & b_mask[None, :],
        other=0,
    )
    nonzero = (vals != 0).to(tl.int32)
    packed = tl.sum(nonzero << bits[None, :], axis=1)
    tl.store(BITS_ptr + offs_t * stride_bt + pid_w, packed, mask=t_mask)


@triton.jit
def _pack_indices_to_bits_kernel(
    IDX_ptr,
    BLKBASE_ptr,
    TOKBASE_ptr,
    BITS_ptr,
    stride_it,
    stride_bt,
    T,
    K,
    NB,
    BLK: tl.constexpr,
    BK_IDX: tl.constexpr,
):
    """Scatter ``[T, K]`` token indices directly into ``[T, ceil(NB / 32)]`` int32 bitmask."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1)
    if pid_t >= T:
        return

    blk_base = tl.load(BLKBASE_ptr + pid_t).to(tl.int64)
    tok_base = tl.load(TOKBASE_ptr + pid_t).to(tl.int64)

    offs_k = pid_k * BK_IDX + tl.arange(0, BK_IDX)
    k_mask = offs_k < K
    idx = tl.load(IDX_ptr + pid_t * stride_it + offs_k, mask=k_mask, other=-1).to(tl.int64)
    valid = k_mask & (idx >= 0)
    blk = blk_base + (idx - tok_base) // BLK
    blk = tl.where(blk < 0, 0, tl.where(blk >= NB, NB - 1, blk))
    word = blk >> 5
    bit = (1 << (blk & 31)).to(tl.int32)
    tl.atomic_or(BITS_ptr + pid_t * stride_bt + word, bit, mask=valid)


@triton.jit
def _bitwise_or(a, b):
    return a | b


@triton.jit
def _tile_mask_from_bits_kernel(
    BITS_ptr,
    BFIRST_ptr,
    BLAST_ptr,
    TMASK_ptr,
    stride_bt,
    stride_tm,
    T,
    NB,
    NW,
    NKT,
    BQ: tl.constexpr,
    BK: tl.constexpr,
):
    """Compute ``[NQT, NKT]`` uint8 tile mask directly from ``[T, NW]`` int32 bitmask."""
    pid_qt = tl.program_id(0).to(tl.int64)
    pid_w = tl.program_id(1).to(tl.int64)

    offs_q = pid_qt * BQ + tl.arange(0, BQ)
    q_mask = offs_q < T
    words = tl.load(BITS_ptr + offs_q * stride_bt + pid_w, mask=q_mask, other=0)
    union_word = tl.reduce(words, axis=0, combine_fn=_bitwise_or)
    if union_word == 0:
        return

    bits = tl.arange(0, 32)
    offs_b = pid_w * 32 + bits
    active = (offs_b < NB) & (((union_word >> bits) & 1) != 0)

    bf = tl.load(BFIRST_ptr + offs_b, mask=active, other=0)
    bl = tl.load(BLAST_ptr + offs_b, mask=active, other=0)
    kt0 = bf // BK
    kt1 = bl // BK
    tl.store(TMASK_ptr + pid_qt * stride_tm + kt0, tl.full((32, ), 1, dtype=tl.uint8), mask=active & (kt0 < NKT))
    tl.store(TMASK_ptr + pid_qt * stride_tm + kt1, tl.full((32, ), 1, dtype=tl.uint8), mask=active & (kt1 < NKT))


@triton.jit
def _compact_tile_mask_kernel(
    MAT_ptr,
    OUT_ptr,
    stride_mr,
    stride_or,
    R,
    C,
    BC: tl.constexpr,
):
    """Compact ``[R, C]`` bool/uint8 matrix into ascending column indices per row without sorting."""
    pid_r = tl.program_id(0).to(tl.int64)
    if pid_r >= R:
        return

    offset = 0
    for c0 in range(0, C, BC):
        offs_c = c0 + tl.arange(0, BC)
        c_mask = offs_c < C
        flag = (tl.load(MAT_ptr + pid_r * stride_mr + offs_c, mask=c_mask, other=0) != 0).to(tl.int32)
        pos = offset + tl.cumsum(flag, axis=0) - 1
        tl.store(OUT_ptr + pid_r * stride_or + pos, offs_c.to(tl.int32), mask=c_mask & (flag != 0))
        offset += tl.sum(flag, axis=0)


def pack_uint8_to_bits(sel: Tensor) -> Tensor:
    """Pack ``[T, NB]`` uint8 flags into ``[T, ceil(NB / 32)]`` int32 bitmask."""
    selc = sel.contiguous()
    T, NB = selc.shape
    NW = (NB + 31) // 32
    bits = torch.empty((T, NW), dtype=torch.int32, device=selc.device)
    BT = 32
    _pack_uint8_to_bits_kernel[(triton.cdiv(T, BT), NW)](
        selc, bits, selc.stride(0), bits.stride(0), T, NB, NW, BT=BT, num_warps=4)
    return bits


def pack_indices_to_bits(indices: Tensor, blk_base: Tensor, tok_base: Tensor, num_blocks: int,
                         block_size: int) -> Tensor:
    """Directly pack ``[T, K]`` token indices into ``[T, ceil(NB / 32)]`` int32 bitmask."""
    idxc = indices.contiguous()
    T, K = idxc.shape
    NW = (num_blocks + 31) // 32
    bits = torch.zeros((T, NW), dtype=torch.int32, device=idxc.device)
    if K == 0 or T == 0:
        return bits
    BK_IDX = 256
    _pack_indices_to_bits_kernel[(T, triton.cdiv(K, BK_IDX))](
        idxc,
        blk_base.contiguous(),
        tok_base.contiguous(),
        bits,
        idxc.stride(0),
        bits.stride(0),
        T,
        K,
        num_blocks,
        BLK=block_size,
        BK_IDX=BK_IDX,
        num_warps=4,
    )
    return bits


@triton.jit
def _qsa_bs_fwd_kernel(
    Q,
    K,
    V,
    SEL_BITS,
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
    qk_scale,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BLK: tl.constexpr,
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

    n_tiles = tl.load(KCNT + pid_t)
    for i in range(0, n_tiles):
        kt = tl.load(KLIST + pid_t * stride_kl + i).to(tl.int64)
        offs_k = kt * BK + tl.arange(0, BK)
        k_in = offs_k < T

        blk = blk_base[:, None] + (offs_k[None, :] - tok_base[:, None]) // BLK
        blk_valid = q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB)
        word = tl.load(
            SEL_BITS + offs_q[:, None] * stride_st + (blk >> 5),
            mask=blk_valid,
            other=0,
        )
        sel = (word >> (blk & 31)) & 1
        ok = (sel != 0) & (offs_k[None, :] <= hi[:, None]) & (offs_k[None, :] >= lo[:, None]) & k_in[None, :]

        k_tile = tl.load(
            K + offs_k[:, None] * stride_kt + kv_head * stride_kh + offs_d[None, :],
            mask=k_in[:, None],
            other=0.0,
        )
        s = tl.dot(q, tl.trans(k_tile)) * qk_scale
        s = tl.where(ok, s, float('-inf'))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_use = tl.where(m_new == float('-inf'), 0.0, m_new)
        p = tl.math.exp2(s - m_use[:, None])
        p = tl.where(ok, p, 0.0)
        alpha = tl.where(m_i == float('-inf'), 0.0, tl.math.exp2(m_i - m_use))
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
    # Store LSE in base-2 so backward uses hardware exp2 directly.
    lse = tl.where(m_i == float('-inf'), float('-inf'), m_i + tl.math.log2(l_safe))
    tl.store(LSE + pid_h * T + offs_q, lse, mask=q_mask)


@triton.jit
def _qsa_bs_dq_kernel(
    Q,
    K,
    V,
    SEL_BITS,
    LO,
    HI,
    BLKBASE,
    TOKBASE,
    KLIST,
    KCNT,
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
    qk_scale,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BLK: tl.constexpr,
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

        blk = blk_base[:, None] + (offs_k[None, :] - tok_base[:, None]) // BLK
        blk_valid = q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB)
        word = tl.load(
            SEL_BITS + offs_q[:, None] * stride_st + (blk >> 5),
            mask=blk_valid,
            other=0,
        )
        sel = (word >> (blk & 31)) & 1
        ok = ((sel != 0)
              & (offs_k[None, :] <= hi[:, None])
              & (offs_k[None, :] >= lo[:, None])
              & k_in[None, :]
              & alive[:, None])

        k_tile = tl.load(
            K + offs_k[:, None] * stride_kt + kv_head * stride_kh + offs_d[None, :], mask=k_in[:, None], other=0.0)
        v_tile = tl.load(
            V + offs_k[:, None] * stride_vt + kv_head * stride_vh + offs_d[None, :], mask=k_in[:, None], other=0.0)

        s = tl.dot(q, tl.trans(k_tile)) * qk_scale
        p = tl.math.exp2(s - lse_safe[:, None])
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
    SEL_BITS,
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
    qk_scale,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BLK: tl.constexpr,
):
    """dK/dV keyed on the key tile, so nothing needs atomics."""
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
        blk_valid = q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB)
        word = tl.load(
            SEL_BITS + offs_q[:, None] * stride_st + (blk >> 5),
            mask=blk_valid,
            other=0,
        )
        sel = (word >> (blk & 31)) & 1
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
            sc = tl.dot(q, tl.trans(k_tile)) * qk_scale
            p = tl.math.exp2(sc - lse_safe[:, None])
            p = tl.where(okh, p, 0.0)

            dp = tl.dot(do, tl.trans(v_tile))
            ds = (p * (dp - delta[:, None]) * scale).to(k_tile.dtype)

            dk += tl.dot(tl.trans(ds), q)
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)

    tl.store(DK + offs_k[:, None] * stride_kt + kv_head * stride_kh + offs_d[None, :], dk, mask=k_in[:, None])
    tl.store(DV + offs_k[:, None] * stride_vt + kv_head * stride_vh + offs_d[None, :], dv, mask=k_in[:, None])


def selection_to_block_bitmap(indices: Tensor, num_tokens: int, block_size: int) -> Tensor:
    """``[T, K]`` token indices (``-1`` pad) -> ``[T, ceil(T / block_size)]`` uint8 flags."""
    num_blocks = -(-num_tokens // block_size)
    flags = torch.zeros(indices.shape[0], num_blocks, dtype=torch.uint8, device=indices.device)
    valid = indices >= 0
    rows = torch.arange(indices.shape[0], device=indices.device).unsqueeze(1).expand_as(indices)
    blocks = torch.where(valid, indices // block_size, torch.zeros_like(indices))
    flags[rows[valid], blocks[valid].long()] = 1
    return flags


def _tile_mask_from_bits(sel_bits: Tensor, num_blocks: int, block_first: Tensor, block_last: Tensor, bq: int,
                         bk: int) -> Tensor:
    """``[T, NW]`` int32 bitmask -> ``[NQT, NKT]`` bool tile mask."""
    T, nw = sel_bits.shape
    nqt = -(-T // bq)
    nkt = -(-T // bk)
    tile = torch.zeros((nqt, nkt), dtype=torch.uint8, device=sel_bits.device)
    _tile_mask_from_bits_kernel[(nqt, nw)](
        sel_bits,
        block_first.contiguous(),
        block_last.contiguous(),
        tile,
        sel_bits.stride(0),
        tile.stride(0),
        T,
        num_blocks,
        nw,
        nkt,
        BQ=bq,
        BK=bk,
        num_warps=4,
    )
    return tile != 0


def _tile_mask(sel: Tensor, block_first: Tensor, block_last: Tensor, bq: int, bk: int) -> Tensor:
    """``[NQT, NKT]`` bool: some query in query tile ``i`` selected a block with a token in key tile ``j``."""
    T, nb = sel.shape
    nqt = -(-T // bq)
    nkt = -(-T // bk)
    pad_q = nqt * bq - T
    if pad_q:
        sel = torch.nn.functional.pad(sel, (0, 0, 0, pad_q))
    picked = sel.view(nqt, bq, nb).amax(dim=1).to(torch.int32)
    tile = torch.zeros(nqt, nkt, dtype=torch.int32, device=sel.device)
    tile.index_add_(1, block_first.long() // bk, picked)
    tile.index_add_(1, block_last.long() // bk, picked)
    return tile > 0


def _compact_tile_mask(mat: Tensor) -> tuple[Tensor, Tensor]:
    """``[R, C]`` bool -> (ascending column ids per row ``[R, maxc]`` int32, counts ``[R]`` int32)."""
    cnt = mat.sum(dim=1).to(torch.int32)
    maxc = max(int(cnt.max().item()), 1)
    if mat.is_cuda:
        R, C = mat.shape
        mat_u8 = mat.to(torch.uint8).contiguous()
        out = torch.zeros((R, maxc), dtype=torch.int32, device=mat.device)
        BC = 256
        _compact_tile_mask_kernel[(R, )](mat_u8, out, mat_u8.stride(0), out.stride(0), R, C, BC=BC, num_warps=4)
        return out, cnt
    order = torch.argsort((~mat).to(torch.int8), dim=1, stable=True)
    return order[:, :maxc].contiguous().to(torch.int32), cnt


def build_tile_index(sel: Tensor, block_first: Tensor, block_last: Tensor, bq: int, bk: int) -> tuple[Tensor, Tensor]:
    """``[T, NB]`` block flags -> (``klist`` [NQT, maxc] int32, ``kcnt`` [NQT] int32)."""
    return _compact_tile_mask(_tile_mask(sel, block_first, block_last, bq, bk))


def build_tile_index_pair(sel: Tensor, block_first: Tensor, block_last: Tensor, bq: int, bk: int):
    """Both directions of the tile map: (klist, kcnt) per query tile, (qlist, qcnt) per key tile."""
    tile = _tile_mask(sel, block_first, block_last, bq, bk)
    klist, kcnt = _compact_tile_mask(tile)
    qlist, qcnt = _compact_tile_mask(tile.t().contiguous())
    return klist, kcnt, qlist, qcnt


class _QSABlockSparseAttn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, sel_bits, num_blocks, lo, hi, blk_base, tok_base, block_first, block_last, scale,
                block_size):
        T, Hq, D = q.shape
        S, Hkv, _ = k.shape
        assert Hq % Hkv == 0
        group = Hq // Hkv
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        sel_bits_c = sel_bits.contiguous()
        # Unified BQ=64, BK=64 for forward and backward dQ/dK/dV when shared memory permits,
        # allowing backward to reuse forward's tile_mask and klist/kcnt directly.
        BQ, BK = 64, 32
        tile = _tile_mask_from_bits(sel_bits_c, num_blocks, block_first, block_last, BQ, BK)
        klist, kcnt = _compact_tile_mask(tile)
        o = torch.empty(T, Hq, D, device=q.device, dtype=torch.float32)
        lse = torch.empty(Hq, T, device=q.device, dtype=torch.float32)
        qk_scale = scale * _LOG2E
        stages = _qsa_num_stages(q.device)
        grid = (triton.cdiv(T, BQ), Hq)
        _qsa_bs_fwd_kernel[grid](
            qc,
            kc,
            vc,
            sel_bits_c,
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
            sel_bits_c.stride(0),
            klist.stride(0),
            o.stride(0),
            o.stride(1),
            T,
            num_blocks,
            qk_scale,
            GROUP=group,
            D=D,
            BQ=BQ,
            BK=BK,
            BLK=block_size,
            num_warps=4,
            num_stages=stages,
        )
        ctx.save_for_backward(qc, kc, vc, sel_bits_c, lo, hi, blk_base, tok_base, tile, klist, kcnt, o, lse)
        ctx.scale = scale
        ctx.qk_scale = qk_scale
        ctx.group = group
        ctx.block_size = block_size
        ctx.num_blocks = num_blocks
        ctx.bq = BQ
        ctx.bk = BK
        ctx.stages = stages
        return o.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        qc, kc, vc, sel_bits_c, lo, hi, blk_base, tok_base, tile, klist, kcnt, o, lse = ctx.saved_tensors
        T, Hq, D = qc.shape
        do = grad_out.contiguous().to(qc.dtype)
        delta = (do.float() * o.float()).sum(-1).transpose(0, 1).contiguous()
        dq = torch.empty(T, Hq, D, device=qc.device, dtype=torch.float32)
        dk = torch.zeros(kc.shape, device=kc.device, dtype=torch.float32)
        dv = torch.zeros(vc.shape, device=vc.device, dtype=torch.float32)

        BQ, BK, stages = ctx.bq, ctx.bk, ctx.stages
        qlist, qcnt = _compact_tile_mask(tile.t().contiguous())
        common = (
            qc.stride(0),
            qc.stride(1),
            kc.stride(0),
            kc.stride(1),
            vc.stride(0),
            vc.stride(1),
            sel_bits_c.stride(0),
        )
        _qsa_bs_dq_kernel[(triton.cdiv(T, BQ), Hq)](
            qc,
            kc,
            vc,
            sel_bits_c,
            lo,
            hi,
            blk_base,
            tok_base,
            klist,
            kcnt,
            lse,
            do,
            dq,
            delta,
            *common,
            klist.stride(0),
            do.stride(0),
            do.stride(1),
            T,
            ctx.num_blocks,
            ctx.scale,
            ctx.qk_scale,
            GROUP=ctx.group,
            D=D,
            BQ=BQ,
            BK=BK,
            BLK=ctx.block_size,
            num_warps=4,
            num_stages=stages,
        )
        _qsa_bs_dkdv_kernel[(triton.cdiv(T, BK), kc.shape[1])](
            qc,
            kc,
            vc,
            sel_bits_c,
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
            ctx.num_blocks,
            ctx.scale,
            ctx.qk_scale,
            GROUP=ctx.group,
            D=D,
            BQ=BQ,
            BK=BK,
            BLK=ctx.block_size,
            num_warps=4,
            num_stages=stages,
        )
        return (dq.to(qc.dtype), dk.to(kc.dtype), dv.to(vc.dtype), None, None, None, None, None, None, None, None, None,
                None)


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
    *,
    num_blocks: int | None = None,
) -> Tensor:
    """``q`` [T, Hq, D], ``k``/``v`` [S, Hkv, D], ``sel_blocks`` [T, NB] uint8 or bit-packed [T, ceil(NB/32)] int32."""
    if sel_blocks.dtype == torch.int32:
        if num_blocks is None:
            raise ValueError('num_blocks is required when passing bit-packed int32 sel_blocks.')
        sel_bits = sel_blocks
        nb = num_blocks
    else:
        nb = sel_blocks.shape[1]
        sel_bits = pack_uint8_to_bits(sel_blocks)
    return _QSABlockSparseAttn.apply(q, k, v, sel_bits, nb, lo, hi, blk_base, tok_base, block_first, block_last, scale,
                                     block_size)


def qsa_sparse_attention_from_indices(q: Tensor,
                                      k: Tensor,
                                      v: Tensor,
                                      indices: Tensor,
                                      scale: float,
                                      block_size: int = 4) -> Tensor:
    """Drop-in for the gather kernel: derives the bit-packed bitmap and range from ``indices``."""
    T = q.shape[0]
    num_blocks = -(-T // block_size)
    zeros = torch.zeros(T, dtype=torch.int32, device=q.device)
    sel_bits = pack_indices_to_bits(indices, zeros, zeros, num_blocks, block_size)
    valid = indices >= 0
    big = torch.iinfo(torch.int32).max
    lo = torch.where(valid, indices, torch.full_like(indices, big)).min(dim=1).values.to(torch.int32)
    hi = torch.where(valid, indices, torch.full_like(indices, -1)).max(dim=1).values.to(torch.int32)
    block_first = torch.arange(num_blocks, dtype=torch.int32, device=q.device) * block_size
    block_last = (block_first + block_size).clamp_max(T) - 1
    return qsa_block_sparse_attention(
        q, k, v, sel_bits, lo, hi, zeros, zeros, block_first, block_last, scale, block_size, num_blocks=num_blocks)
