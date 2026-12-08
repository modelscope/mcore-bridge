# Copyright (c) ModelScope Contributors. All rights reserved.
"""Tests for Chunked Vocab-Parallel LM-Head + Cross-Entropy (main + MTP).

Covers:
1. CPU gating & single-rank forward/backward numerical parity (runs in CPU CI).
2. Multi-GPU TP=2 parity under SP=False/True and native/TE fused CE (CUDA).
3. 512K TP=2, CP=4 LM-Head + MTP peak VRAM check (CUDA).
"""

import os
import pytest
import time
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from mcore_bridge.model.modules.chunked_lm_head_ce import (can_use_chunked_lm_head_ce, chunked_lm_head_cross_entropy,
                                                           get_chunked_ce_size)


def test_chunked_ce_gating_and_env(monkeypatch):
    linear = nn.Linear(16, 32, bias=False)
    labels = torch.zeros(1, 64, dtype=torch.long)

    monkeypatch.setenv('MCORE_CHUNKED_CE_SIZE', '0')
    assert get_chunked_ce_size() == 0
    assert not can_use_chunked_lm_head_ce(linear, labels)

    monkeypatch.setenv('MCORE_CHUNKED_CE_SIZE', '32')
    assert get_chunked_ce_size() == 32
    assert can_use_chunked_lm_head_ce(linear, labels)
    assert not can_use_chunked_lm_head_ce(linear, torch.zeros(1, 32, dtype=torch.long))
    assert not can_use_chunked_lm_head_ce(linear, None)
    assert not can_use_chunked_lm_head_ce(linear, labels, has_custom_output_transform=True)
    assert not can_use_chunked_lm_head_ce(linear, labels, runtime_gather_output=True)


def test_chunked_ce_cpu_parity_with_and_without_bias():
    torch.manual_seed(42)
    S, B, H, V = 70, 2, 32, 64  # S=70 non-divisible by chunk_size=16 -> 5 chunks
    for use_bias in (False, True):
        layer = nn.Linear(H, V, bias=use_bias)
        h_init = torch.randn(S, B, H) * 0.2
        labels = torch.randint(0, V, (B, S), dtype=torch.long)
        labels[:, :7] = -100
        loss_mask = (labels != -100).to(torch.float32)
        grad_loss = torch.randn(B, S) * loss_mask

        def compute_lm_loss(lbl, lgt):
            # lgt: [S_c, B, V], lbl: [B, S_c] -> [B, S_c]
            lgt_bsv = lgt.transpose(0, 1).contiguous()
            return F.cross_entropy(
                lgt_bsv.reshape(-1, V), lbl.reshape(-1), reduction='none', ignore_index=-100).view(B, -1)

        w0 = layer.weight.detach().clone()
        b0 = layer.bias.detach().clone() if use_bias else None

        # Reference full projection
        h_ref = h_init.clone().requires_grad_(True)
        layer.weight.data.copy_(w0)
        if use_bias:
            layer.bias.data.copy_(b0)
        layer.zero_grad()
        logits_ref = layer(h_ref)
        loss_ref = compute_lm_loss(labels, logits_ref)
        loss_ref.backward(grad_loss)
        dh_ref = h_ref.grad.detach().clone()
        dw_ref = layer.weight.grad.detach().clone()
        db_ref = layer.bias.grad.detach().clone() if use_bias else None

        # Chunked projection
        h_chk = h_init.clone().requires_grad_(True)
        layer.weight.data.copy_(w0)
        if use_bias:
            layer.bias.data.copy_(b0)
        layer.zero_grad()
        loss_chk, c_chk, t_chk = chunked_lm_head_cross_entropy(
            h_chk,
            labels,
            layer,
            compute_lm_loss,
            tp_group=None,
            chunk_size=16,
            acc_mask=loss_mask,
        )
        loss_chk.backward(grad_loss)

        assert torch.allclose(loss_chk, loss_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(h_chk.grad, dh_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(layer.weight.grad, dw_ref, atol=1e-5, rtol=1e-5)
        if use_bias:
            assert torch.allclose(layer.bias.grad, db_ref, atol=1e-5, rtol=1e-5)
        preds = logits_ref.transpose(0, 1).argmax(dim=-1)
        expected_c = ((preds == labels) & (loss_mask > 0)).sum()
        expected_t = (loss_mask > 0).sum()
        assert int(c_chk.item()) == int(expected_c.item())
        assert int(t_chk.item()) == int(expected_t.item())


def _run_tp_chunked_ce_test(tp_size: int, tp_group, sp: bool, ce_impl: str):
    from megatron.core.tensor_parallel.cross_entropy import vocab_parallel_cross_entropy
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear
    from megatron.core.transformer.multi_token_prediction import _compute_mtp_acceptance_counts
    from megatron.core.transformer.transformer_config import TransformerConfig

    rank = dist.get_rank() if dist.is_initialized() else 0
    torch.manual_seed(100)
    S, B, H, V = 132, 2, 128, 256
    assert S % tp_size == 0

    cfg = TransformerConfig(
        num_layers=1,
        hidden_size=H,
        num_attention_heads=4,
        tensor_model_parallel_size=tp_size,
        sequence_parallel=sp,
        params_dtype=torch.bfloat16,
    )
    cfg.bf16 = True
    cfg.cross_entropy_loss_fusion = (ce_impl == 'te')
    cfg.cross_entropy_fusion_impl = ce_impl

    out_layer = ColumnParallelLinear(
        H,
        V,
        config=cfg,
        init_method=lambda w: torch.nn.init.normal_(w, 0.0, 0.05),
        bias=False,
        gather_output=False,
        skip_bias_add=True,
    ).cuda().to(torch.bfloat16)

    torch.manual_seed(200)
    h_global = torch.randn(S, B, H, device='cuda', dtype=torch.bfloat16) * 0.3
    labels = torch.randint(0, V, (B, S), device='cuda', dtype=torch.long)
    labels[:, :11] = -100
    loss_mask = (labels != -100).to(torch.bfloat16)
    grad_loss = torch.randn(B, S, device='cuda', dtype=torch.float32) * loss_mask.float()

    if sp and tp_size > 1:
        s_loc = S // tp_size
        h_in0 = h_global[rank * s_loc:(rank + 1) * s_loc].contiguous()
    else:
        h_in0 = h_global.contiguous()

    if ce_impl == 'te':
        from megatron.core.models.common.language_module.language_module import select_cross_entropy
        ce_fn = select_cross_entropy(cross_entropy_loss_fusion=True, cross_entropy_fusion_impl='te')
    else:

        def ce_fn(logits, tgt, grp):
            return vocab_parallel_cross_entropy(logits, tgt)

    def compute_lm_loss(lbl, lgt):
        return ce_fn(lgt, lbl.transpose(0, 1).contiguous(), tp_group).transpose(0, 1).contiguous()

    w_init = out_layer.weight.detach().clone()
    h_ref = h_in0.clone().detach().requires_grad_(True)
    out_layer.weight.data.copy_(w_init)
    out_layer.weight.grad = None
    logits_ref, _ = out_layer(h_ref)
    c_ref, t_ref = _compute_mtp_acceptance_counts(logits_ref, labels, loss_mask, tp_group=tp_group)
    loss_ref = compute_lm_loss(labels, logits_ref)
    loss_ref.backward(grad_loss.to(loss_ref.dtype))
    dh_ref = h_ref.grad.detach().clone()
    dw_ref = out_layer.weight.grad.detach().clone()

    h_chk = h_in0.clone().detach().requires_grad_(True)
    out_layer.weight.data.copy_(w_init)
    out_layer.weight.grad = None
    loss_chk, c_chk, t_chk = chunked_lm_head_cross_entropy(
        h_chk,
        labels,
        out_layer,
        compute_lm_loss,
        tp_group=tp_group,
        chunk_size=32,
        acc_mask=loss_mask,
    )
    loss_chk.backward(grad_loss.to(loss_chk.dtype))
    dh_chk = h_chk.grad.detach().clone()
    dw_chk = out_layer.weight.grad.detach().clone()

    loss_diff = (loss_chk - loss_ref).abs().max().item()
    dh_diff = (dh_chk - dh_ref).abs().max().item()
    dw_diff = (dw_chk - dw_ref).abs().max().item()
    dw_rel = (dw_chk.float() - dw_ref.float()).norm().item() / max(dw_ref.float().norm().item(), 1e-12)
    assert torch.equal(c_chk, c_ref) and torch.equal(t_chk, t_ref)
    assert loss_diff <= 1e-4, f'loss mismatch {loss_diff}'
    assert dh_diff <= 1e-3, f'dh mismatch {dh_diff}'
    assert dw_diff <= 2e-2 and dw_rel <= 1e-2, f'dw mismatch abs={dw_diff} rel={dw_rel}'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_512k_tp2_cp4_lm_head_vram():
    """Verify chunked Main+MTP CE stays < 8 GiB at 512K TP=2, CP=4 geometry."""
    if not dist.is_initialized():
        pytest.skip('Run under torchrun --nproc_per_node=2 for TP=2 VRAM check')
    from megatron.core import parallel_state
    from megatron.core.models.common.language_module.language_module import select_cross_entropy
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear
    from megatron.core.transformer.transformer_config import TransformerConfig

    tp_group = parallel_state.get_tensor_model_parallel_group()
    tp_size = parallel_state.get_tensor_model_parallel_world_size()
    S_local, B, H, V = 131072, 1, 2048, 248320
    cfg = TransformerConfig(
        num_layers=1,
        hidden_size=H,
        num_attention_heads=16,
        tensor_model_parallel_size=tp_size,
        sequence_parallel=(tp_size > 1),
        params_dtype=torch.bfloat16,
    )
    cfg.bf16 = True
    cfg.cross_entropy_loss_fusion = True
    cfg.cross_entropy_fusion_impl = 'te'

    out_layer = ColumnParallelLinear(
        H,
        V,
        config=cfg,
        init_method=lambda w: torch.nn.init.normal_(w, 0.0, 0.02),
        bias=False,
        gather_output=False,
        skip_bias_add=True,
    ).cuda().to(torch.bfloat16)

    ce_fn = select_cross_entropy(cross_entropy_loss_fusion=True, cross_entropy_fusion_impl='te')

    def compute_lm_loss(lbl, lgt):
        return ce_fn(lgt, lbl.transpose(0, 1).contiguous(), tp_group).transpose(0, 1).contiguous()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    h = (torch.randn(S_local // tp_size, B, H, device='cuda', dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    labels = torch.randint(0, V, (B, S_local), device='cuda', dtype=torch.long)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    loss_main = chunked_lm_head_cross_entropy(h, labels, out_layer, compute_lm_loss, tp_group=tp_group, chunk_size=8192)
    loss_mtp, _, _ = chunked_lm_head_cross_entropy(
        h,
        labels,
        out_layer,
        compute_lm_loss,
        tp_group=tp_group,
        chunk_size=8192,
        acc_mask=torch.ones_like(labels, dtype=torch.bfloat16),
    )
    (loss_main.mean() + 0.1 * loss_mtp.mean()).backward()
    torch.cuda.synchronize()
    peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
    if dist.get_rank() == 0:
        print(f'[512K Main+MTP chunk=8192] peak={peak_gib:.2f} GiB time={(time.perf_counter() - t0) * 1000:.1f} ms')
    assert peak_gib < 8.0


if __name__ == '__main__':
    world = int(os.environ.get('WORLD_SIZE', '1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    torch.cuda.set_device(local_rank)
    if world > 1:
        dist.init_process_group('nccl')
        from megatron.core import parallel_state
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=world)
        model_parallel_cuda_manual_seed(42)
        tp_group = parallel_state.get_tensor_model_parallel_group()
    else:
        tp_group = None

    for sp in ([False, True] if world > 1 else [False]):
        for ce_impl in ('native', 'te'):
            _run_tp_chunked_ce_test(world, tp_group, sp=sp, ce_impl=ce_impl)

    if world > 1:
        test_512k_tp2_cp4_lm_head_vram()
        dist.barrier()
        dist.destroy_process_group()
