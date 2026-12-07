# Copyright (c) ModelScope Contributors. All rights reserved.
"""CPU-only forward + backward exactness tests for multi-rank PLE halo assembly."""
import pytest
import torch

from mcore_bridge.model.modules.ple import Qwen4ExpTextPLELayer


class _StubPLELayer(Qwen4ExpTextPLELayer):

    def __init__(self, sp_size: int, cp_size: int, context_rows: int = 11):
        self._sp = sp_size
        self._cp = cp_size
        self._ctx = context_rows

    @property
    def sp_size(self) -> int:
        return self._sp

    @property
    def cp_size(self) -> int:
        return self._cp

    @property
    def cp_rank(self) -> int:
        return 0

    @property
    def tp_cp_stride(self) -> int:
        return self._sp

    @property
    def context_rows(self) -> int:
        return self._ctx


def _make_stub_layer(sp_size: int, cp_size: int, context_rows: int = 11):
    return _StubPLELayer(sp_size, cp_size, context_rows=context_rows)


def _local_runs_for_rank(layer, total, documents, tp_rank, cp_rank):
    local_len = total // (layer.sp_size * layer.cp_size)
    k0 = tp_rank * local_len
    offsets = layer._cp_local_offsets(documents)
    runs = []
    for doc_index, (doc_start, doc_end) in enumerate(documents):
        doc_len = doc_end - doc_start
        if layer.cp_size == 1:
            chunks = [(0, 0, 0, doc_len)]
        else:
            piece = doc_len // (2 * layer.cp_size)
            chunks = [
                (0, 0, cp_rank * piece, piece),
                (1, piece, (2 * layer.cp_size - 1 - cp_rank) * piece, piece),
            ]
        for slot, local_offset, global_offset, piece in chunks:
            cp_start = offsets[doc_index] + local_offset
            lo, hi = max(k0, cp_start), min(k0 + local_len, cp_start + piece)
            if hi > lo:
                runs.append((lo - k0, hi - lo, doc_start + global_offset + (lo - cp_start), 2 * doc_index + slot))
    runs.sort(key=lambda r: r[0])
    return runs


@pytest.mark.parametrize(
    'name,sp_size,cp_size,doc_lens',
    [
        ('sp8_cp2_tail_pad_4tok', 8, 2, [124, 128, 4]),
        ('sp8_cp2_misaligned_runs', 8, 2, [68, 4, 12, 8, 164]),
        ('sp8_cp1_tiny_docs', 8, 1, [34, 2, 6, 86]),
        ('sp8_cp2_multi_rank_chain', 8, 2, [4, 4, 4, 4, 240]),
    ],
)
def test_ple_multi_rank_halo_matches_full_sequence_fwd_and_bwd(name, sp_size, cp_size, doc_lens):
    context_rows = 11
    total = sum(doc_lens)
    docs = []
    cur = 0
    for dl in doc_lens:
        docs.append((cur, cur + dl))
        cur += dl

    layer = _make_stub_layer(sp_size, cp_size, context_rows=context_rows)
    # Confirm _halo_shortfall accepts shortest_run=1 once local_len >= halo slots
    if sp_size == 8 and cp_size == 2 and name == 'sp8_cp2_tail_pad_4tok':
        assert layer._halo_shortfall(2048, [(0, 1020), (1020, 2044), (2044, 2048)]) is None

    dim = 8
    torch.manual_seed(42)
    x_ref = torch.randn(total, dim, dtype=torch.float64, requires_grad=True)
    w_conv = torch.randn(context_rows + 1, dim, dtype=torch.float64)

    ref_out = torch.zeros_like(x_ref)
    for s, e in docs:
        seg = x_ref[s:e]
        rows = []
        for i in range(e - s):
            c = min(context_rows, i)
            win = seg[i - c:i + 1]
            if c < context_rows:
                win = torch.cat([torch.zeros(context_rows - c, dim, dtype=torch.float64), win], dim=0)
            rows.append((win * w_conv).sum(dim=0))
        ref_out[s:e] = torch.stack(rows, dim=0)

    grad_out = torch.randn_like(ref_out)
    (ref_out * grad_out).sum().backward()
    ref_grad = x_ref.grad.clone()

    x_test = x_ref.detach().clone().requires_grad_(True)
    shards = {}
    tails = []
    for cp_rank in range(cp_size):
        for tp_rank in range(sp_size):
            runs = _local_runs_for_rank(layer, total, docs, tp_rank, cp_rank)
            sh = torch.cat([x_test[gstart:gstart + rlen] for _, rlen, gstart, _ in runs], dim=0)
            shards[(tp_rank, cp_rank)] = sh
            t = torch.zeros(2 * len(docs), context_rows, dim, dtype=torch.float64)
            for lstart, rlen, _gstart, slot in runs:
                take = min(context_rows, rlen)
                t[slot, context_rows - take:] = sh[lstart + rlen - take:lstart + rlen]
            tails.append(t)
    halo = torch.stack(tails, dim=0)

    test_out = torch.zeros(total, dim, dtype=torch.float64)
    for cp_rank in range(cp_size):
        for tp_rank in range(sp_size):
            runs = _local_runs_for_rank(layer, total, docs, tp_rank, cp_rank)
            sh = shards[(tp_rank, cp_rank)]
            for lstart, rlen, gstart, _slot in runs:
                doc_start = next(s for s, e in docs if s <= gstart < e)
                for pos in range(lstart, lstart + rlen):
                    gpos = gstart + (pos - lstart)
                    context = min(context_rows, gpos - doc_start)
                    owned = min(context, pos - lstart)
                    need = context - owned
                    own_slice = sh[pos - owned:pos + 1]
                    if need > 0:
                        segs = layer._halo_slices(total, docs, gpos - owned, need)
                        tail = torch.cat([halo[o, sl, a:b] for o, sl, a, b in segs], dim=0)
                        win = torch.cat([tail, own_slice], dim=0)
                    else:
                        win = own_slice
                    if win.shape[0] < context_rows + 1:
                        win = torch.cat([torch.zeros(context_rows + 1 - win.shape[0], dim, dtype=torch.float64), win],
                                        dim=0)
                    test_out[gpos] = (win * w_conv).sum(dim=0)

    assert (test_out - ref_out.detach()).abs().max().item() < 1e-12
    (test_out * grad_out).sum().backward()
    assert (x_test.grad - ref_grad).abs().max().item() < 1e-12
