# Copyright (c) ModelScope Contributors. All rights reserved.
"""CPU tests for GLM-5.4 sparse attention helpers and DSA hook scoping."""
import pytest
import torch
from megatron.core.transformer.experimental_attention_variant import dsa
from types import SimpleNamespace

from mcore_bridge.model.modules.dsa_indexer import DSAIndexer
from mcore_bridge.model.modules.glm_loop_attention import (_sparse_bank_attention, glm_loop_dsa_hooks, own_bank_rows,
                                                           two_bank_attention, window_positions)

pytestmark = pytest.mark.skipif(
    not hasattr(dsa, '_run_sparse_attention'), reason='GLM-5.4 requires megatron-core >= 0.21')


def _dense_sparse_reference(query, key, indices, scale, v_channels):
    sq, b, heads, _ = query.shape
    skv = key.size(0)
    q = query.permute(1, 2, 0, 3).float()
    k = key[:, :, 0].permute(1, 0, 2).float()
    scores = torch.einsum('bhqd,bkd->bhqk', q, k) * scale
    idx = indices.to(torch.int64)
    keep = torch.zeros(b, sq, skv + 1, dtype=torch.bool, device=query.device)
    keep.scatter_(-1, torch.where(idx < 0, skv, idx), True)
    keep = keep[..., :-1].unsqueeze(1).expand(b, heads, sq, skv)
    probs = torch.softmax(scores.masked_fill(~keep, float('-inf')), dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0)
    value = key[:, :, 0, :v_channels].permute(1, 0, 2)
    out = torch.einsum('bhqk,bkd->bhqd', probs.to(value.dtype), value)
    return out.permute(2, 0, 1, 3).contiguous()


def test_bank_window_and_row_helpers():
    starts = torch.tensor([[0, 0], [2, 2]])
    ends = torch.tensor([[3, 1], [5, 4]])
    positions = window_positions(starts, ends, 2)
    assert positions.tolist() == [[[2, 1], [0, -1]], [[4, 3], [3, 2]]]
    rows = own_bank_rows(positions, 10)
    assert rows[0, 0].tolist() == [12, 11]
    assert rows[0, 1].tolist() == [10, -1]


def test_sparse_bank_attention_matches_dense_reference():
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        sq, b, heads, d, v_channels, skv, width = 13, 2, 3, 8, 4, 11, 64
        query = torch.randn(sq, b, heads, d, dtype=dtype)
        key = torch.randn(2 * skv, b, 1, d, dtype=dtype)
        indices = torch.full((b, sq, width), -1, dtype=torch.int32)
        # Two banks, unique rows per query plus padding (-1); row 0 has no selected keys.
        for bi in range(b):
            for qi in range(sq):
                count = 0 if (bi == 0 and qi == 0) else 9
                if count:
                    indices[bi, qi, :count] = torch.randperm(2 * skv)[:count].to(torch.int32)
        scale = d**-0.5
        actual = _sparse_bank_attention(query, key, indices, scale, v_channels)
        expected = _dense_sparse_reference(query, key, indices, scale, v_channels)
        tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
        torch.testing.assert_close(actual.float(), expected.float(), atol=tol, rtol=tol)
        assert torch.equal(actual[0, 0], torch.zeros_like(actual[0, 0]))


def test_sparse_bank_attention_empty_query_shape():
    query = torch.empty(0, 2, 3, 8)
    key = torch.randn(14, 2, 1, 8)
    indices = torch.full((2, 0, 64), -1, dtype=torch.int32)
    out = _sparse_bank_attention(query, key, indices, 0.25, 4)
    assert out.shape == (0, 2, 3, 4)


def _dense_two_bank_reference(query, key0, key1, topk0, window, scale, v_channels):
    sq, b, heads, d = query.shape
    skv = key0.size(0)
    key_all = torch.cat([key0, key1], dim=0)[:, :, 0]  # [2*skv, b, d]
    value_all = key_all[:, :, :v_channels]
    # mask=None => causal bounds [0, s+1) clamped to skv for each query row.
    ends = torch.arange(1, sq + 1).clamp_max(skv)
    allowed = torch.zeros(b, sq, 2 * skv, dtype=torch.bool)
    for qi in range(sq):
        end = int(ends[qi])
        own = window_positions(torch.zeros(1, 1, dtype=torch.int64), ends[qi].view(1, 1), window)
        own = own[own >= 0] + skv
        for bi in range(b):
            row_topk = topk0[bi, qi]
            valid_topk = row_topk[(row_topk >= 0) & (row_topk < end)]
            allowed[bi, qi, valid_topk] = True
            allowed[bi, qi, own] = True
    q = query.permute(1, 2, 0, 3).float()  # [b, heads, sq, d]
    k = key_all.permute(1, 0, 2).float()
    v = value_all.permute(1, 0, 2)
    scores = torch.einsum('bhqd,bkd->bhqk', q, k) * scale
    probs = torch.softmax(scores.masked_fill(~allowed.unsqueeze(1), float('-inf')), dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0)
    out = torch.einsum('bhqk,bkd->bhqd', probs.to(v.dtype), v)
    return out.permute(2, 0, 1, 3).reshape(sq, b, heads * v_channels).contiguous()


def test_two_bank_attention_matches_dense_reference():
    torch.manual_seed(1)
    sq = skv = 5
    b, heads, d, v_channels, window, topk = 2, 2, 8, 4, 2, 3
    query = torch.randn(sq, b, heads, d)
    key0 = torch.randn(skv, b, 1, d)
    key1 = torch.randn(skv, b, 1, d)
    topk0 = torch.stack([torch.randperm(skv)[:topk] for _ in range(b * sq)]).reshape(b, sq, topk)
    scale = d**-0.5
    kw = dict(
        config=SimpleNamespace(kv_lora_rank=v_channels),
        query=query,
        key=key1,
        absorbed_mla=True,
        return_latent=True,
        softmax_scale=scale)
    actual = two_bank_attention(kw, key0, topk0, window)
    expected = _dense_two_bank_reference(query, key0, key1, topk0, window, scale, v_channels)
    assert actual.shape == expected.shape == (sq, b, heads * v_channels)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_missing_dsa_masking_and_sparse_hook_raise_clear_errors(monkeypatch):
    from mcore_bridge.model.modules import glm_loop_attention as attn

    monkeypatch.setattr(attn, 'dsa_masking', None)
    with pytest.raises(RuntimeError, match='megatron-core >= 0.21'):
        attn._require_dsa_masking()
    with pytest.raises(RuntimeError, match='megatron-core >= 0.21'):
        attn._row_bounds({'mask': None}, 2, 2, 1, 'cpu')
    monkeypatch.delattr(attn.dsa, '_run_sparse_attention')
    with pytest.raises(RuntimeError, match='megatron-core >= 0.21'):
        with attn.glm_loop_dsa_hooks():
            pass


def test_dsa_hooks_are_scoped_and_restored():
    original_rotate = dsa.rotate_activation
    original_sparse = dsa._run_sparse_attention
    with glm_loop_dsa_hooks():
        assert dsa.rotate_activation is not original_rotate
        assert dsa._run_sparse_attention is not original_sparse
    assert dsa.rotate_activation is original_rotate
    assert dsa._run_sparse_attention is original_sparse


def test_dsa_indexer_k_norm_fp32_uses_float32_layer_norm(monkeypatch):
    """The fp32 k_norm branch must not rely on TE LayerNorm's input cast."""
    torch.manual_seed(2)
    indexer = SimpleNamespace()
    indexer.config = SimpleNamespace(
        sequence_parallel=False,
        dsa_indexer_k_norm_fp32=True,
        layernorm_zero_centered_gamma=False,
        dsa_indexer_k_norm_epsilon=1e-6)
    indexer.pg_collection = SimpleNamespace(tp=SimpleNamespace(size=lambda: 1))
    indexer.index_n_heads, indexer.index_head_dim, indexer.qk_pos_emb_head_dim = 2, 8, 4
    indexer.softmax_scale = 0.5
    indexer.linear_wq_b = lambda t: (t.repeat(1, 1, 2), None)
    indexer.linear_wk = lambda t: (t, None)
    indexer.linear_weights_proj = lambda t: (t[..., :2], None)
    called = []

    class KNorm(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
            self.bias = torch.nn.Parameter(torch.zeros(8, dtype=torch.bfloat16))
            self.eps = 1e-6

        def forward(self, x):
            called.append(x.dtype)
            return x

    indexer.k_norm = KNorm()
    indexer._apply_rope = lambda x, rope, cu: x
    monkeypatch.setattr(dsa, 'rotate_activation', lambda x: x)
    x = torch.randn(4, 1, 8, dtype=torch.bfloat16)
    packed = SimpleNamespace(rotary_pos_emb=None, cu_seqlens_q=None)
    _, k, _ = DSAIndexer.forward_before_topk(indexer, x, x, packed)
    assert called == []
    expected = torch.nn.functional.layer_norm(x.float(), (8, ), indexer.k_norm.weight.float(),
                                              indexer.k_norm.bias.float(), 1e-6).to(torch.bfloat16)
    torch.testing.assert_close(k.reshape_as(expected), expected, atol=0, rtol=0)
