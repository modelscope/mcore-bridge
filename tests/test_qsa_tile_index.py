# Copyright (c) ModelScope Contributors. All rights reserved.
"""CPU + CUDA tests: a packed selection must attend exactly its keys, and the tile map must
list every attended key's tile (including the bit-packed Triton kernels on CUDA)."""
import pytest
import random

torch = pytest.importorskip('torch')
pytest.importorskip('triton')

from mcore_bridge.model.modules.kernels import qsa_block_sparse_attn as qbs  # noqa: E402
from mcore_bridge.model.modules.kernels import qsa_kernels as qk  # noqa: E402

_tile_mask = qbs._tile_mask
build_bitpacked_sel = qbs.build_bitpacked_sel
build_tile_index = qbs.build_tile_index
build_tile_index_pair = qbs.build_tile_index_pair
qsa_block_sparse_attention = qbs.qsa_block_sparse_attention

BQ = 64
_rng = random.Random(0)
PACKS = [
    ([61, 128], 4),
    ([61, 61, 61, 200], 4),
    ([64, 128], 4),
    ([1, 1, 1, 1, 1, 200], 4),
    ([3, 20], 4),
    ([1, 3, 20, 37, 9], 4),
    *[([_rng.randint(1, 300) for _ in range(_rng.randint(2, 6))], _rng.choice([3, 4, 5, 8])) for _ in range(6)],
]


def _selection_rows(lens, ratio, seed=0):
    """Indexer-shaped rows: whole document-relative blocks (with holes) + causal tail."""
    cu = torch.tensor([0, *lens]).cumsum(0)
    total = int(cu[-1])
    starts = cu[:-1]
    seg = torch.zeros(total, dtype=torch.long)
    seg[starts[1:]] = 1
    seg = seg.cumsum(0)
    positions = torch.arange(total) - starts[seg]
    layout = qk._PackedBlockLayout(cu, ratio, 'cpu')
    g = torch.Generator().manual_seed(seed)

    rows = []
    for t in range(total):
        seq = int(seg[t])
        p = int(positions[t])
        visible = (p + 1) // ratio
        blocks = torch.randperm(visible, generator=g)[:min(2, visible)].sort().values if visible else \
            torch.zeros(0, dtype=torch.long)
        full = (blocks[:, None] * ratio + torch.arange(ratio)[None, :]).reshape(-1) + int(starts[seq])
        qn = (p + 1) // ratio
        tail = torch.arange(int(starts[seq]) + qn * ratio, min(int(starts[seq]) + qn * ratio + ratio, t + 1))
        row = torch.cat([full, tail]).unique()
        rows.append(row)
    idx = torch.full((total, max(r.numel() for r in rows)), -1, dtype=torch.int64)
    for t, row in enumerate(rows):
        idx[t, :row.numel()] = row
    return layout, idx


def _admitted(layout, idx, block_size, sel, lo, hi):
    """Kernel membership rule: selected block column and inside [lo, hi]."""
    total = idx.shape[0]
    keys = torch.arange(total)
    tok_base = layout.token_start
    blk_base = layout.token_block_start
    blk = blk_base.unsqueeze(1) + (keys[None, :] - tok_base.unsqueeze(1)) // block_size
    if sel.dtype == torch.int32:
        inside = (blk >= 0) & (blk < layout.num_blocks)
        clamped = blk.clamp(0, max(layout.num_blocks - 1, 0))
        words = torch.gather(sel.to(torch.int64), 1, clamped >> 5)
        gathered = (words >> (clamped & 31)) & 1
    else:
        inside = (blk >= 0) & (blk < sel.shape[1])
        gathered = torch.gather(sel.long(), 1, blk.clamp(0, sel.shape[1] - 1))
    return (gathered != 0) & inside & (keys[None, :] >= lo[:, None]) & (keys[None, :] <= hi[:, None])


def _tile_sets(lst, cnt):
    return [set(lst[i, :int(cnt[i])].tolist()) for i in range(cnt.numel())]


@pytest.mark.parametrize('lens,ratio', PACKS, ids=lambda x: str(x))
def test_packed_off_grid_attends_exactly_the_selection(lens, ratio):
    layout, idx = _selection_rows(lens, ratio)
    sel, lo, hi, blk_base, tok_base, block_first, block_last = qk._block_form(idx, layout, ratio)

    exact = torch.zeros(idx.shape[0], idx.shape[0], dtype=torch.bool)
    rows = torch.arange(idx.shape[0]).unsqueeze(1).expand_as(idx)
    valid = idx >= 0
    exact[rows[valid], idx[valid]] = True
    # rows may list the current block whole; the kernel clips at [lo, hi]
    keys = torch.arange(idx.shape[0])
    exact &= (keys[None, :] >= lo[:, None]) & (keys[None, :] <= hi[:, None])

    admitted = _admitted(layout, idx, ratio, sel, lo, hi)
    extra = int((admitted & ~exact).sum())
    missed = int((exact & ~admitted).sum())
    assert extra == 0, f'{lens} R={ratio}: {extra} keys attended outside the selection'
    assert missed == 0, f'{lens} R={ratio}: {missed} selected keys dropped'


@pytest.mark.parametrize('lens,ratio', PACKS, ids=lambda x: str(x))
def test_packed_off_grid_tile_lists_cover_every_attended_key(lens, ratio):
    layout, idx = _selection_rows(lens, ratio)
    sel, lo, hi, blk_base, tok_base, block_first, block_last = qk._block_form(idx, layout, ratio)
    admitted = _admitted(layout, idx, ratio, sel, lo, hi)
    total = idx.shape[0]

    for bk, pair in ((64, False), (32, True)):
        if pair:
            klist, kcnt, qlist, qcnt = build_tile_index_pair(sel, block_first, block_last, BQ, bk)
        else:
            klist, kcnt = build_tile_index(sel, block_first, block_last, BQ, bk)
            qlist, qcnt = build_tile_index_pair(sel, block_first, block_last, BQ, bk)[2:]
        k_tiles = _tile_sets(klist, kcnt)
        q_tiles = _tile_sets(qlist, qcnt)
        missing = 0
        for t in range(total):
            for key in admitted[t].nonzero().flatten().tolist():
                if key // bk not in k_tiles[t // BQ]:
                    missing += 1
                if t // BQ not in q_tiles[key // bk]:
                    missing += 1
        assert missing == 0, f'{lens} R={ratio} BK={bk}: tile lists miss {missing} (query, key) pairs'


class _PackedSeqParams:

    def __init__(self, cu, padded=None):
        self.cu_seqlens_q = cu
        self.cu_seqlens_q_padded = padded


@pytest.mark.parametrize(
    'cu,padded,total,expected',
    [
        ([0, 3, 23], None, 23, [0, 3, 23]),  # plain padding_free packing
        ([3, 23], None, 23, [0, 3, 23]),  # missing leading 0
        ([5, 8, 28], None, 23, [0, 3, 23]),  # per-batch offset
        ([0, 3, 23], [0, 4, 28], 28, [0, 4, 28]),  # CP: padded space wins
        ([0, 3, 23], None, 28, None),  # nothing describes 28 tokens -> loud
    ])
def test_packed_cu_seqlens_alignment(cu, padded, total, expected):
    psp = _PackedSeqParams(None if cu is None else torch.tensor(cu, dtype=torch.int32),
                           None if padded is None else torch.tensor(padded, dtype=torch.int32))
    if expected is None:
        with pytest.raises(ValueError):
            qk._packed_cu_seqlens(psp, total)
        return
    aligned = qk._packed_cu_seqlens(psp, total)
    assert aligned.tolist() == expected
    assert aligned.dtype == torch.long


def _dense_uint8_sel(idx, blk_base, tok_base, num_blocks, ratio):
    sel_u8 = torch.zeros(idx.shape[0], num_blocks, dtype=torch.uint8, device=idx.device)
    valid = idx >= 0
    if bool(valid.any()):
        rows = torch.arange(idx.shape[0], device=idx.device).unsqueeze(1).expand_as(idx)
        blk = (blk_base.unsqueeze(1).long() +
               (idx - tok_base.unsqueeze(1)).div(ratio, rounding_mode='floor')).clamp_(0, num_blocks - 1)
        sel_u8[rows[valid], blk[valid]] = 1
    return sel_u8


@pytest.mark.parametrize('lens,ratio', PACKS[:6], ids=lambda x: str(x))
def test_bitpacked_sel_matches_uint8_tile_lists(lens, ratio):
    layout, idx = _selection_rows(lens, ratio)
    sel_packed, _lo, _hi, blk_base, tok_base, block_first, block_last = qk._block_form(idx, layout, ratio)
    assert sel_packed.dtype == torch.int32
    assert sel_packed.shape == (idx.shape[0], (layout.num_blocks + 31) // 32)

    sel_u8 = _dense_uint8_sel(idx, blk_base, tok_base, layout.num_blocks, ratio)

    for bk in (64, 32):
        p_kl, p_kc, p_ql, p_qc = build_tile_index_pair(sel_packed, block_first, block_last, BQ, bk)
        u_kl, u_kc, u_ql, u_qc = build_tile_index_pair(sel_u8, block_first, block_last, BQ, bk)
        assert torch.equal(p_kl, u_kl) and torch.equal(p_kc, u_kc)
        assert torch.equal(p_ql, u_ql) and torch.equal(p_qc, u_qc)


CUDA_PACKS = [
    *PACKS,
    ([260, 131], 4),  # nb > 64: exercises word boundaries and bit 31 (int32 sign bit)
    ([65, 33, 129, 7], 3),  # non-power-of-two ratio across multiple words
]
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@requires_cuda
@pytest.mark.parametrize('lens,ratio', CUDA_PACKS, ids=lambda x: str(x))
@pytest.mark.parametrize('idx_dtype', [torch.int64, torch.int32])
def test_cuda_bitpacked_sel_matches_cpu_and_uint8(lens, ratio, idx_dtype):
    layout_cpu, idx_cpu = _selection_rows(lens, ratio)
    # Explicitly force bit 31 (and bit 63 when present) to be set in at least one row
    # so signed int32 bit-shift behavior is verified on GPU.
    if layout_cpu.num_blocks > 31:
        extra_cols = [int(layout_cpu.block_first_token[31])]
        if layout_cpu.num_blocks > 63:
            extra_cols.append(int(layout_cpu.block_first_token[63]))
        pad = torch.full((idx_cpu.shape[0], len(extra_cols)), -1, dtype=idx_cpu.dtype)
        for col, tok in enumerate(extra_cols):
            # pick a query belonging to the same sequence as tok
            seq_start = int(layout_cpu.token_start[tok])
            q_row = int((layout_cpu.token_start == seq_start).nonzero()[-1])
            pad[q_row, col] = tok
        idx_cpu = torch.cat([idx_cpu, pad], dim=1)

    sel_cpu, _, _, blk_base_cpu, tok_base_cpu, _, _ = qk._block_form(idx_cpu, layout_cpu, ratio)
    sel_u8_cpu = _dense_uint8_sel(idx_cpu, blk_base_cpu, tok_base_cpu, layout_cpu.num_blocks, ratio)

    cu = torch.tensor([0, *lens], dtype=torch.long, device='cuda').cumsum(0)
    layout_gpu = qk._PackedBlockLayout(cu, ratio, 'cuda')
    idx_gpu = idx_cpu.to(device='cuda', dtype=idx_dtype)
    sel_gpu, _, _, _, _, _, _ = qk._block_form(idx_gpu, layout_gpu, ratio)

    assert sel_gpu.device.type == 'cuda'
    assert sel_gpu.dtype == torch.int32
    assert sel_gpu.shape == sel_cpu.shape
    assert torch.equal(sel_gpu.cpu(), sel_cpu)

    shifts = torch.arange(32, dtype=torch.int64)
    unpacked = ((sel_gpu.cpu().to(torch.int64).unsqueeze(-1) >> shifts) & 1).view(idx_cpu.shape[0],
                                                                                  -1)[:, :layout_cpu.num_blocks]
    assert torch.equal(unpacked.to(torch.uint8), sel_u8_cpu)


@requires_cuda
@pytest.mark.parametrize('lens,ratio', CUDA_PACKS, ids=lambda x: str(x))
def test_cuda_bitpacked_tile_mask_matches_uint8_and_cpu(lens, ratio):
    layout_cpu, idx_cpu = _selection_rows(lens, ratio)
    # Zero out an entire query tile when T > BQ to cover all-empty (-1) CP padding tiles.
    if idx_cpu.shape[0] > BQ:
        idx_cpu = idx_cpu.clone()
        idx_cpu[:BQ] = -1

    sel_cpu, _, _, _, _, bf_cpu, bl_cpu = qk._block_form(idx_cpu, layout_cpu, ratio)
    cu = torch.tensor([0, *lens], dtype=torch.long, device='cuda').cumsum(0)
    layout_gpu = qk._PackedBlockLayout(cu, ratio, 'cuda')
    idx_gpu = idx_cpu.cuda()
    sel_gpu, _, _, blk_base_gpu, tok_base_gpu, bf_gpu, bl_gpu = qk._block_form(idx_gpu, layout_gpu, ratio)
    sel_u8_gpu = _dense_uint8_sel(idx_gpu, blk_base_gpu, tok_base_gpu, layout_gpu.num_blocks, ratio)

    for bk in (64, 32):
        mask_packed_gpu = _tile_mask(sel_gpu, bf_gpu, bl_gpu, BQ, bk)
        mask_u8_gpu = _tile_mask(sel_u8_gpu, bf_gpu, bl_gpu, BQ, bk)
        mask_cpu = _tile_mask(sel_cpu, bf_cpu, bl_cpu, BQ, bk)
        assert mask_packed_gpu.device.type == 'cuda'
        assert mask_packed_gpu.dtype == torch.bool
        assert torch.equal(mask_packed_gpu, mask_u8_gpu)
        assert torch.equal(mask_packed_gpu.cpu(), mask_cpu)

        p_kl, p_kc = build_tile_index(sel_gpu, bf_gpu, bl_gpu, BQ, bk)
        u_kl, u_kc = build_tile_index(sel_u8_gpu, bf_gpu, bl_gpu, BQ, bk)
        assert torch.equal(p_kl, u_kl) and torch.equal(p_kc, u_kc)

        p_kl, p_kc, p_ql, p_qc = build_tile_index_pair(sel_gpu, bf_gpu, bl_gpu, BQ, bk)
        u_kl, u_kc, u_ql, u_qc = build_tile_index_pair(sel_u8_gpu, bf_gpu, bl_gpu, BQ, bk)
        assert torch.equal(p_kl, u_kl) and torch.equal(p_kc, u_kc)
        assert torch.equal(p_ql, u_ql) and torch.equal(p_qc, u_qc)


@requires_cuda
def test_cuda_bitpacked_sel_empty_and_all_pad():
    T, nb = 280, 70
    blk_base = torch.zeros(T, dtype=torch.int32, device='cuda')
    tok_base = torch.zeros(T, dtype=torch.int32, device='cuda')
    idx_pad = torch.full((T, 16), -1, dtype=torch.int64, device='cuda')
    sel_pad = build_bitpacked_sel(idx_pad, blk_base, tok_base, nb, 4)
    assert sel_pad.shape == (T, (nb + 31) // 32)
    assert int(sel_pad.abs().sum().item()) == 0

    bf = torch.arange(nb, dtype=torch.int32, device='cuda') * 4
    bl = (bf + 3).clamp_max(T - 1)
    mask = _tile_mask(sel_pad, bf, bl, BQ, 64)
    assert not bool(mask.any().item())


@requires_cuda
@pytest.mark.parametrize('lens,ratio', [([61, 128], 4), ([260, 131], 4), ([65, 33, 129, 7], 3)], ids=lambda x: str(x))
def test_cuda_qsa_block_sparse_attention_bitpacked_matches_uint8(lens, ratio):
    _, idx_cpu = _selection_rows(lens, ratio)
    cu = torch.tensor([0, *lens], dtype=torch.long, device='cuda').cumsum(0)
    layout_gpu = qk._PackedBlockLayout(cu, ratio, 'cuda')
    idx_gpu = idx_cpu.cuda()
    sel_packed, lo, hi, blk_base, tok_base, bf, bl = qk._block_form(idx_gpu, layout_gpu, ratio)
    sel_u8 = _dense_uint8_sel(idx_gpu, blk_base, tok_base, layout_gpu.num_blocks, ratio)

    T, hq, hkv, d = idx_gpu.shape[0], 4, 2, 64
    scale = d**-0.5
    g = torch.Generator(device='cuda').manual_seed(42)
    q0 = torch.randn(T, hq, d, device='cuda', dtype=torch.bfloat16, generator=g)
    k0 = torch.randn(T, hkv, d, device='cuda', dtype=torch.bfloat16, generator=g)
    v0 = torch.randn(T, hkv, d, device='cuda', dtype=torch.bfloat16, generator=g)
    dout = torch.randn(T, hq, d, device='cuda', dtype=torch.bfloat16, generator=g)

    q_p, k_p, v_p = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
    q_u, k_u, v_u = (t.clone().requires_grad_(True) for t in (q0, k0, v0))

    o_p = qsa_block_sparse_attention(q_p, k_p, v_p, sel_packed, lo, hi, blk_base, tok_base, bf, bl, scale, ratio)
    o_u = qsa_block_sparse_attention(q_u, k_u, v_u, sel_u8, lo, hi, blk_base, tok_base, bf, bl, scale, ratio)
    o_p.backward(dout)
    o_u.backward(dout)

    assert torch.allclose(o_p, o_u, atol=1e-4, rtol=1e-4)
    assert torch.allclose(q_p.grad, q_u.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(k_p.grad, k_u.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(v_p.grad, v_u.grad, atol=1e-4, rtol=1e-4)
