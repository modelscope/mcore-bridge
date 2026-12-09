# Copyright (c) ModelScope Contributors. All rights reserved.
import math
import pytest
import torch

from mcore_bridge.model.modules import qsa_indexer as qi
from mcore_bridge.model.modules.kernels.qsa_indexer_kernels import (QSA_TRITON_SCORER_ENV, can_use_triton_scorer,
                                                                    qsa_score_blocks_triton)


@pytest.mark.parametrize('n,k', [(10, 10), (10, 15), (32, 8), (64, 1), (128, 16)])
@pytest.mark.parametrize('tie_mode', ['none', 'all_equal', 'boundary_tie', 'interior_tie', 'neg_inf_tail'])
def test_stable_topk_indices_bitwise_matches_stable_sort(n, k, tie_mode):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(123)
    scores = torch.randn(17, n, device=device)
    if tie_mode == 'all_equal':
        scores.fill_(1.5)
    elif tie_mode == 'boundary_tie' and n > k:
        scores = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(0).repeat(17, 1)
        scores[:, :min(n, k + 3)] = 100.0
    elif tie_mode == 'interior_tie' and k >= 3:
        scores[:, 0] = 999.0
        scores[:, n - 1] = 999.0
        scores[:, n // 2] = 999.0
    elif tie_mode == 'neg_inf_tail':
        scores[:, max(1, k // 2):] = float('-inf')

    expected = torch.sort(scores, dim=-1, descending=True, stable=True).indices[..., :min(k, n)]
    actual = qi._stable_topk_indices(scores, min(k, n))
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Triton scorer requires CUDA')
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
@pytest.mark.parametrize('M,N,H,D', [(17, 13, 4, 64), (129, 70, 4, 128), (256, 200, 2, 128)])
def test_qsa_score_blocks_triton_matches_fp32_reference(dtype, M, N, H, D):
    torch.manual_seed(7)
    q = torch.randn(M, H, D, dtype=dtype, device='cuda')
    keys = torch.randn(N, D, dtype=dtype, device='cuda')
    visible = torch.randint(0, N + 1, (M, ), dtype=torch.int32, device='cuda')
    assert can_use_triton_scorer(q, keys)

    actual = qsa_score_blocks_triton(q, keys, visible)
    ref = torch.einsum('mhd,nd->mhn', q.float(), keys.float()).relu().sum(dim=1) / math.sqrt(D)
    valid = torch.arange(N, device='cuda')[None, :] < visible[:, None]
    ref = ref.masked_fill(~valid, float('-inf'))

    assert torch.equal(torch.isneginf(actual), torch.isneginf(ref))
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(actual[valid], ref[valid], rtol=tol, atol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Triton scorer requires CUDA')
def test_qsa_triton_scorer_env_disable_falls_back(monkeypatch):
    q = torch.randn(16, 4, 64, dtype=torch.bfloat16, device='cuda')
    keys = torch.randn(16, 64, dtype=torch.bfloat16, device='cuda')
    assert can_use_triton_scorer(q, keys)
    monkeypatch.setenv(QSA_TRITON_SCORER_ENV, '0')
    assert not can_use_triton_scorer(q, keys)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Triton scorer requires CUDA')
def test_qsa_packed_and_unpacked_triton_bf16_match_fp32_selection():
    from test_qwen4_exp_units import _make_config
    torch.manual_seed(11)
    cfg = _make_config(compress_ratio=4, budget=32)
    idx = qi.QSAIndexer(cfg).to(device='cuda', dtype=torch.bfloat16)
    with torch.no_grad():
        idx.index_qk_proj.weight.normal_(0, 0.02)
        idx.q_layernorm.weight.normal_(0, 0.02)
        idx.k_layernorm.weight.normal_(0, 0.02)

    # Unpacked path
    s, b = 128, 2
    hidden = torch.randn(s, b, cfg.hidden_size, device='cuda', dtype=torch.bfloat16)
    freqs = torch.randn(s, 1, 1, cfg.indexer_head_dim, device='cuda', dtype=torch.bfloat16)
    tb_opt, kp_opt, nb_opt = idx._score_and_topk_blocks(hidden, freqs)
    idx_fp32 = idx.float()
    tb_ref, kp_ref, nb_ref = idx_fp32._score_and_topk_blocks(hidden.float(), freqs.float())
    assert torch.equal(nb_opt, nb_ref)
    matches = total = 0
    for bi in range(b):
        for t in range(s):
            s1 = set(tb_ref[bi, t][kp_ref[bi, t]].tolist())
            s2 = set(tb_opt[bi, t][kp_opt[bi, t]].tolist())
            if s1:
                matches += len(s1 & s2)
                total += len(s1)
    assert matches / total > 0.98

    # Packed (thd) path
    doc_lens = [60, 68]
    T = sum(doc_lens)
    cu = torch.tensor([0, 60, 128], dtype=torch.long, device='cuda')
    h_tok = torch.randn(T, cfg.hidden_size, device='cuda', dtype=torch.bfloat16)
    f_tok = torch.randn(T, 1, 1, cfg.indexer_head_dim, device='cuda', dtype=torch.bfloat16)
    idx_bf16 = qi.QSAIndexer(cfg).to(device='cuda', dtype=torch.bfloat16)
    idx_bf16.load_state_dict(idx_fp32.state_dict())
    out_opt = idx_bf16.select_token_indices_thd(h_tok, f_tok, cu, force_materialize=True)
    out_ref = idx_fp32.select_token_indices_thd(h_tok.float(), f_tok.float(), cu, force_materialize=True)
    matches = total = 0
    for t in range(T):
        s1 = set(x for x in out_ref[t].tolist() if x >= 0)
        s2 = set(x for x in out_opt[t].tolist() if x >= 0)
        if s1:
            matches += len(s1 & s2)
            total += len(s1)
    assert matches / total > 0.98


def test_stable_topk_boundary_tie_chunked_fallback(monkeypatch):
    # Force multi-chunk fallback sorting on heavy -inf causal boundary ties.
    monkeypatch.setattr(qi, '_QSA_INDEX_TIE_SORT_CHUNK_BYTES', 256)
    torch.manual_seed(17)
    n, k = 64, 16
    scores = torch.randn(23, n, dtype=torch.float32)
    # Early causal rows with fewer than k valid entries all tie on -inf at the boundary.
    for row in range(15):
        scores[row, row + 1:] = float('-inf')
    # Finite ties at the boundary as well.
    scores[15:20, :30] = 0.5
    got = qi._stable_topk_indices(scores, k)
    ref = torch.sort(scores, dim=-1, descending=True, stable=True).indices[:, :k]
    assert torch.equal(got, ref)
