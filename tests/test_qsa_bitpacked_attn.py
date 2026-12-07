# Copyright (c) ModelScope Contributors. All rights reserved.
import math
import pytest
import torch

from mcore_bridge.model.modules.kernels import qsa_block_sparse_attn as bs
from mcore_bridge.model.modules.kernels.qsa_kernels import _block_form, _PackedBlockLayout, qsa_sparse_attention_thd


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Triton bit-packing requires CUDA')
@pytest.mark.parametrize('doc_lens,ratio', [([61, 128], 4), ([33, 18, 49, 77], 4), ([1, 3, 20, 37], 3)])
def test_bitpacked_bitmap_and_tile_mask_match_uint8_reference(doc_lens, ratio):
    torch.manual_seed(99)
    T = sum(doc_lens)
    cu = torch.tensor([0, *torch.tensor(doc_lens).cumsum(0).tolist()], dtype=torch.int32, device='cuda')
    layout = _PackedBlockLayout(cu, ratio, torch.device('cuda'))
    tok_base = layout.token_start.to(torch.int32)
    blk_base = layout.token_block_start.to(torch.int32)
    block_first = layout.block_first_token.to(torch.int32)
    block_last = layout.block_last_token.to(torch.int32)

    K = 24
    pos = torch.arange(T, device='cuda')
    spans = (pos - tok_base.long() + 1).clamp_min(1)
    offs = (torch.rand(T, K, device='cuda') * spans[:, None]).long()
    indices = tok_base.long()[:, None] + offs
    indices[torch.rand(T, K, device='cuda') < 0.25] = -1

    sel_u8, *_ = _block_form(indices, layout, ratio)
    bits_from_u8 = bs.pack_uint8_to_bits(sel_u8)
    bits_from_idx = bs.pack_indices_to_bits(indices, blk_base, tok_base, layout.num_blocks, ratio)
    assert torch.equal(bits_from_u8, bits_from_idx)

    for bq, bk in [(64, 32), (64, 64)]:
        tm_ref = bs._tile_mask(sel_u8, block_first, block_last, bq, bk)
        tm_opt = bs._tile_mask_from_bits(bits_from_idx, layout.num_blocks, block_first, block_last, bq, bk)
        assert torch.equal(tm_ref, tm_opt)

        kl_ref, kc_ref = bs.build_tile_index(sel_u8, block_first, block_last, bq, bk)
        kl_opt, kc_opt = bs._compact_tile_mask(tm_opt)
        assert torch.equal(kc_ref, kc_opt)
        for r in range(tm_opt.shape[0]):
            c = int(kc_opt[r].item())
            assert torch.equal(kl_ref[r, :c], kl_opt[r, :c])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='QSA Triton kernels require CUDA')
@pytest.mark.parametrize('D', [64, 128, 256])
def test_bitpacked_qsa_forward_backward_matches_dense_reference(D):
    torch.manual_seed(42)
    doc_lens = [73, 119]
    T = sum(doc_lens)
    Hq, Hkv, R = 4, 2, 4
    cu = torch.tensor([0, 73, T], dtype=torch.int32, device='cuda')
    layout = _PackedBlockLayout(cu, R, torch.device('cuda'))
    tok_base = layout.token_start.to(torch.int32)
    # Build per-query block-aligned causal indices
    indices_rows = []
    for t in range(T):
        s0 = int(tok_base[t].item())
        nb = (t - s0) // R + 1
        chosen_blks = torch.randperm(nb, device='cuda')[:min(6, nb)]
        toks = []
        for b in chosen_blks.tolist():
            for off in range(R):
                idx = s0 + b * R + off
                if idx <= t:
                    toks.append(idx)
        toks = toks + [-1] * (24 - len(toks))
        indices_rows.append(toks[:24])
    indices = torch.tensor(indices_rows, dtype=torch.int64, device='cuda')

    q = torch.randn(T, Hq, D, dtype=torch.bfloat16, device='cuda', requires_grad=True)
    k = torch.randn(T, Hkv, D, dtype=torch.bfloat16, device='cuda', requires_grad=True)
    v = torch.randn(T, Hkv, D, dtype=torch.bfloat16, device='cuda', requires_grad=True)
    do = torch.randn(T, Hq, D, dtype=torch.bfloat16, device='cuda')
    scale = 1.0 / math.sqrt(D)

    out = qsa_sparse_attention_thd(q, k, v, indices, cu, scale, R)
    out.backward(do)
    dq, dk, dv = q.grad.clone(), k.grad.clone(), v.grad.clone()

    # Exact FP32 dense reference
    q_ref = q.detach().float().requires_grad_(True)
    k_ref = k.detach().float().requires_grad_(True)
    v_ref = v.detach().float().requires_grad_(True)
    mask = torch.zeros(T, T, dtype=torch.bool, device='cuda')
    valid = indices >= 0
    rows = torch.arange(T, device='cuda').unsqueeze(1).expand_as(indices)
    mask[rows[valid], indices[valid]] = True
    k_exp = k_ref.repeat_interleave(Hq // Hkv, dim=1)
    v_exp = v_ref.repeat_interleave(Hq // Hkv, dim=1)
    scores = torch.einsum('thd,shd->hts', q_ref, k_exp) * scale
    scores = scores.masked_fill(~mask.unsqueeze(0), float('-inf'))
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(mask.any(dim=-1)[None, :, None], probs, torch.zeros_like(probs))
    out_ref = torch.einsum('hts,shd->thd', probs, v_exp)
    out_ref.backward(do.float())

    torch.testing.assert_close(out.float(), out_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dq.float(), q_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(dk.float(), k_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(dv.float(), v_ref.grad, rtol=3e-2, atol=3e-2)
