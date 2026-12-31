# Copyright (c) ModelScope Contributors. All rights reserved.
import math
import pytest
import torch

from mcore_bridge.model.modules import qsa_indexer as qi
from mcore_bridge.model.modules.kernels.qsa_kernels import _cp_query_global_positions_thd


def _global_reference(q, keys, boundaries, ratio, topk):
    lengths = boundaries[1:] - boundaries[:-1]
    blocks = lengths // ratio
    token_doc = torch.repeat_interleave(torch.arange(len(lengths), device=q.device), lengths)
    block_doc = torch.repeat_interleave(torch.arange(len(lengths), device=q.device), blocks)
    block_offsets = torch.cumsum(blocks, 0) - blocks
    block_pos = torch.arange(len(keys), device=q.device) - block_offsets[block_doc]
    visible = (torch.arange(len(q), device=q.device) - boundaries[token_doc] + 1) // ratio
    scores = torch.einsum('thd,kd->thk', q.float(), keys.float()).relu().sum(1) / math.sqrt(q.shape[-1])
    valid = (token_doc[:, None] == block_doc[None, :]) & (block_pos[None, :] < visible[:, None])
    selected = scores.masked_fill(~valid, float('-inf')).sort(dim=-1, descending=True, stable=True).indices
    selected = selected[:, :min(topk, len(keys))]
    return selected.masked_fill(~valid.gather(1, selected), -1)


@pytest.mark.parametrize('lengths', [[33, 18, 49], [0, 3, 0, 13, 2], [3, 1], [65]])
@pytest.mark.parametrize('ties', [False, True])
@pytest.mark.parametrize('chunk_bytes', [256, 1 << 30])
def test_document_scores_match_global_masked_selection(monkeypatch, lengths, ties, chunk_bytes):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(17)
    ratio, topk, heads, dim = 4, 5, 3, 16
    boundaries = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device=device)
    q = torch.randn(sum(lengths), heads, dim, device=device)
    keys = torch.randn(sum(length // ratio for length in lengths), dim, device=device)
    if ties:
        q.zero_()
    expected = _global_reference(q, keys, boundaries, ratio, topk)
    monkeypatch.setattr(qi, '_QSA_INDEX_SCORE_CHUNK_BYTES', chunk_bytes)
    selected, keep = qi._score_packed_blocks(q, keys, boundaries, ratio, topk)
    torch.testing.assert_close(selected.masked_fill(~keep, -1), expected, rtol=0, atol=0)


def test_packed_scoring_skips_cross_document_pairs(monkeypatch):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    lengths = [32, 32, 32, 32]
    boundaries = torch.tensor([0, 32, 64, 96, 128], device=device)
    q = torch.randn(sum(lengths), 3, 16, device=device)
    keys = torch.randn(32, 16, device=device)
    original = torch.einsum
    pairs = []

    def record(equation, queries, blocks):
        pairs.append(queries.shape[0] * blocks.shape[0])
        return original(equation, queries, blocks)

    monkeypatch.setattr(torch, 'einsum', record)
    qi._score_packed_blocks(q, keys, boundaries, 4, 5)
    assert sum(pairs) == 4 * 32 * 8
    assert sum(pairs) < q.shape[0] * keys.shape[0]


@pytest.mark.parametrize('cp_size', [2, 8])
@pytest.mark.parametrize('ties', [True, False])
@pytest.mark.parametrize('chunk_bytes', [4096, 1 << 30])
def test_cp_scoring_matches_attention_rows(monkeypatch, cp_size, ties, chunk_bytes):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(42)
    boundaries = torch.tensor([0, 16, 16, 176, 224], device=device)
    queries = torch.randn(224, 3, 16, device=device)
    keys = torch.randn(56, 16, device=device)
    if ties:
        keys.zero_()
    monkeypatch.setattr(qi, '_QSA_INDEX_SCORE_CHUNK_BYTES', chunk_bytes)
    expected, valid = qi._score_packed_blocks(queries, keys, boundaries, 4, 5)
    original_sort = qi._stable_topk_indices
    original_einsum = torch.einsum
    sorted_rows, scored_rows = [], []

    def record_sort(scores, count):
        sorted_rows.append(len(scores))
        return original_sort(scores, count)

    def record_score(equation, tile, blocks):
        scored_rows.append(len(tile))
        return original_einsum(equation, tile, blocks)

    monkeypatch.setattr(qi, '_stable_topk_indices', record_sort)
    monkeypatch.setattr(torch, 'einsum', record_score)
    for rank in range(cp_size):
        rows = _cp_query_global_positions_thd(boundaries, cp_size, rank, device)
        selected, keep = qi._score_packed_blocks(queries, keys, boundaries, 4, 5, cp_size=cp_size, cp_rank=rank)
        assert torch.equal(selected[rows], expected[rows])
        assert torch.equal(keep[rows], valid[rows])
        assert sum(sorted_rows) == len(rows)
        if chunk_bytes == 4096:
            assert sum(scored_rows) < len(queries)
        sorted_rows.clear()
        scored_rows.clear()
