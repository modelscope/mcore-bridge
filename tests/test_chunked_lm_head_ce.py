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

from mcore_bridge.model.modules.chunked_lm_head_ce import (_resolve_mtp_acceptance_fn, can_use_chunked_lm_head_ce,
                                                           chunked_lm_head_cross_entropy, get_chunked_ce_size)


def test_chunked_ce_gating_and_env(monkeypatch):
    linear = nn.Linear(16, 32, bias=False)
    labels = torch.zeros(1, 64, dtype=torch.long)

    # Disabled by default (opt-in) so short-context / small-vocab runs stay on native path.
    monkeypatch.delenv('MCORE_CHUNKED_CE_SIZE', raising=False)
    assert get_chunked_ce_size() == 0
    assert not can_use_chunked_lm_head_ce(linear, labels)

    monkeypatch.setenv('MCORE_CHUNKED_CE_SIZE', 'invalid')
    assert get_chunked_ce_size() == 0

    monkeypatch.setenv('MCORE_CHUNKED_CE_SIZE', '0')
    assert get_chunked_ce_size() == 0
    assert not can_use_chunked_lm_head_ce(linear, labels)

    monkeypatch.setenv('MCORE_CHUNKED_CE_SIZE', '32')
    assert get_chunked_ce_size() == 32
    assert can_use_chunked_lm_head_ce(linear, labels)
    assert can_use_chunked_lm_head_ce(linear, labels, hidden_states_shape=(64, 1, 16))
    assert not can_use_chunked_lm_head_ce(linear, labels, hidden_states_shape=(60, 1, 16))
    assert not can_use_chunked_lm_head_ce(linear, labels, hidden_states_shape=(64, 2, 16))
    assert not can_use_chunked_lm_head_ce(linear, torch.zeros(1, 32, dtype=torch.long))
    assert not can_use_chunked_lm_head_ce(linear, None)
    assert not can_use_chunked_lm_head_ce(linear, labels, has_custom_output_transform=True)
    assert not can_use_chunked_lm_head_ce(linear, labels, has_custom_loss=True)
    assert not can_use_chunked_lm_head_ce(linear, labels, runtime_gather_output=True)

    # PEFT / LoRA wrappers (direct or behind _MtpOutputLayerProxy) must fall back safely.
    lora_layer = nn.Linear(16, 32, bias=False)
    lora_layer.lora_A = nn.ModuleDict()
    assert not can_use_chunked_lm_head_ce(lora_layer, labels)

    class _Proxy:

        def __init__(self, layer):
            self._model = type('_M', (), {'output_layer': layer})()
            self.weight = layer.weight

    assert not can_use_chunked_lm_head_ce(_Proxy(lora_layer), labels)
    assert can_use_chunked_lm_head_ce(_Proxy(linear), labels)

    # Tied weight (output_layer.weight is None, weight passed via output_weight)
    tied = nn.Module()
    tied.weight = None
    assert not can_use_chunked_lm_head_ce(tied, labels)
    assert can_use_chunked_lm_head_ce(tied, labels, output_weight=linear.weight)

    # Tensor subclasses (e.g. Float8Tensor / DTensor) must fall back safely.
    class _SubTensor(torch.Tensor):
        pass

    sub_w = torch.Tensor._make_subclass(_SubTensor, torch.zeros(32, 16), require_grad=False)
    assert not can_use_chunked_lm_head_ce(tied, labels, output_weight=sub_w)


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
        if c_chk is not None:
            preds = logits_ref.transpose(0, 1).argmax(dim=-1)
            expected_c = ((preds == labels) & (loss_mask > 0)).sum()
            expected_t = (loss_mask > 0).sum()
            assert int(c_chk.item()) == int(expected_c.item())
            assert int(t_chk.item()) == int(expected_t.item())
        else:
            assert t_chk is None


def test_megatron_018_019_020_mtp_compat(monkeypatch):
    """Verify chunked MTP path adapts cleanly across Megatron 0.18, 0.19, and 0.20+ APIs."""
    from megatron.core import parallel_state
    from megatron.core.transformer import multi_token_prediction as mtp_mod
    from types import SimpleNamespace

    from mcore_bridge.model import mtp as bridge_mtp

    torch.manual_seed(7)
    S, B, H, V = 48, 2, 16, 32
    layer = nn.Linear(H, V, bias=False)
    labels = torch.randint(0, V, (B, S), dtype=torch.long)
    loss_mask = torch.ones((B, S), dtype=torch.float32)

    def compute_lm_loss(lbl, lgt):
        lgt_bsv = lgt.transpose(0, 1).contiguous()
        return F.cross_entropy(lgt_bsv.reshape(-1, V), lbl.reshape(-1), reduction='none').view(B, -1)

    def _roll_5arg(tensor, shifts=-1, dims=-1, cp_group=None, packed_seq_params=None):
        rolled = torch.roll(tensor, shifts=shifts, dims=dims)
        rolled[..., -1] = 0
        return rolled, rolled.sum()

    def _roll_8arg(tensor,
                   shifts=-1,
                   dims=-1,
                   cp_group=None,
                   packed_seq_params=None,
                   return_sum=True,
                   cp_layout='zigzag',
                   fill_value=0):
        rolled = torch.roll(tensor, shifts=shifts, dims=dims)
        rolled[..., -1] = fill_value
        return rolled, (rolled.sum() if return_sum else None)

    class _NoopAutoScaler:

        @staticmethod
        def apply(h, mtp_loss):
            return h + mtp_loss.sum() * 0.0

    cfg = SimpleNamespace(
        mtp_num_layers=1,
        mtp_loss_scaling_factor=0.1,
        calculate_per_token_loss=False,
        mtp_detach_heads=False,
        fp16_lm_cross_entropy=False,
        attention_cp_layout='zigzag',
    )
    monkeypatch.setenv('MCORE_CHUNKED_CE_SIZE', '16')
    monkeypatch.setattr(parallel_state, 'get_data_parallel_group', lambda with_context_parallel=True: None)
    monkeypatch.setattr(mtp_mod, 'MTPLossAutoScaler', _NoopAutoScaler)

    # 1. Megatron 0.18: no _compute_mtp_acceptance_counts, save_loss_to_tracker only, 5-arg roll_tensor
    logged_018 = []

    class _Helper018:

        @staticmethod
        def save_loss_to_tracker(loss, layer_number, num_layers, avg_group=None):
            logged_018.append((float(loss.item()), layer_number, num_layers))

    monkeypatch.delattr(mtp_mod, '_compute_mtp_acceptance_counts', raising=False)
    monkeypatch.setattr(mtp_mod, 'MTPLossLoggingHelper', _Helper018)
    monkeypatch.setattr(mtp_mod, 'roll_tensor', _roll_5arg)
    h_in = torch.randn(2 * S, B, H, requires_grad=True)
    out = bridge_mtp.process_mtp_loss(
        h_in, labels, loss_mask, layer, None, False, True, compute_lm_loss, cfg, cp_group=None)
    assert out.shape == (S, B, H)
    assert len(logged_018) == 1 and logged_018[0][1:] == (0, 1)

    # 2. Megatron 0.19: 6-arg _compute_mtp_acceptance_counts(..., output_layer, runtime_gather_output, tp_group),
    #    save_metrics_to_tracker, 5-arg roll_tensor
    acc_calls_019 = []
    logged_019 = []

    def _acc_019(mtp_logits, mtp_labels, mask, output_layer, runtime_gather_output, tp_group=None):
        acc_calls_019.append((output_layer, runtime_gather_output))
        preds = mtp_logits.transpose(0, 1).argmax(dim=-1)
        return ((preds == mtp_labels) & (mask > 0)).sum().float(), (mask > 0).sum().float()

    class _Helper019:

        @staticmethod
        def save_metrics_to_tracker(loss, correct, total, layer_number, num_layers, avg_group=None):
            logged_019.append((float(correct.item()), float(total.item()), layer_number))

    monkeypatch.setattr(mtp_mod, '_compute_mtp_acceptance_counts', _acc_019, raising=False)
    monkeypatch.setattr(mtp_mod, 'MTPLossLoggingHelper', _Helper019)
    monkeypatch.setattr(mtp_mod, 'roll_tensor', _roll_5arg)
    h_in = torch.randn(2 * S, B, H, requires_grad=True)
    out = bridge_mtp.process_mtp_loss(
        h_in, labels, loss_mask, layer, None, False, True, compute_lm_loss, cfg, cp_group=None)
    assert out.shape == (S, B, H)
    assert len(acc_calls_019) == 3 and all(o is layer and g is False for o, g in acc_calls_019)
    assert len(logged_019) == 1 and int(logged_019[0][1]) == B * (S - 1)

    # 3. Megatron 0.20+: 4-arg _compute_mtp_acceptance_counts(..., tp_group), 8-arg roll_tensor
    acc_calls_020 = []

    def _acc_020(mtp_logits, mtp_labels, mask, tp_group=None):
        acc_calls_020.append(tp_group)
        preds = mtp_logits.transpose(0, 1).argmax(dim=-1)
        return ((preds == mtp_labels) & (mask > 0)).sum().float(), (mask > 0).sum().float()

    monkeypatch.setattr(mtp_mod, '_compute_mtp_acceptance_counts', _acc_020, raising=False)
    monkeypatch.setattr(mtp_mod, 'roll_tensor', _roll_8arg)
    h_in = torch.randn(2 * S, B, H, requires_grad=True)
    out = bridge_mtp.process_mtp_loss(
        h_in, labels, loss_mask, layer, None, False, True, compute_lm_loss, cfg, cp_group=None)
    assert out.shape == (S, B, H)
    assert len(acc_calls_020) == 3


def _resolve_te_cross_entropy():
    """Resolve TE parallel cross-entropy across Megatron 0.18 / 0.19 / 0.20 / dev."""
    for mod_path in (
            'megatron.core.ops.loss.backends',
            'megatron.core.models.common.language_module.language_module',
    ):
        try:
            mod = __import__(mod_path, fromlist=['select_cross_entropy'])
            fn = getattr(mod, 'select_cross_entropy', None)
            if fn is not None:
                return fn(cross_entropy_loss_fusion=True, cross_entropy_fusion_impl='te')
        except ImportError:
            continue
    from megatron.core.extensions.transformer_engine import te_parallel_cross_entropy

    def _te_ce(logits, tgt, grp):
        return te_parallel_cross_entropy(logits, tgt, grp)

    return _te_ce


def _run_tp_chunked_ce_test(tp_size: int, tp_group, sp: bool, ce_impl: str):
    from megatron.core.tensor_parallel.cross_entropy import vocab_parallel_cross_entropy
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear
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
        ce_fn = _resolve_te_cross_entropy()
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
    acc_fn, needs_out = _resolve_mtp_acceptance_fn()
    if acc_fn is None:
        c_ref, t_ref = None, None
    elif needs_out:
        c_ref, t_ref = acc_fn(logits_ref, labels, loss_mask, out_layer, False, tp_group=tp_group)
    else:
        c_ref, t_ref = acc_fn(logits_ref, labels, loss_mask, tp_group=tp_group)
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
    if c_ref is not None:
        assert torch.equal(c_chk, c_ref) and torch.equal(t_chk, t_ref)
    else:
        assert c_chk is None and t_chk is None
    assert loss_diff <= 1e-4, f'loss mismatch {loss_diff}'
    assert dh_diff <= 1e-3, f'dh mismatch {dh_diff}'
    assert dw_diff <= 2e-2 and dw_rel <= 1e-2, f'dw mismatch abs={dw_diff} rel={dw_rel}'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_512k_tp2_cp4_lm_head_vram():
    """Verify chunked Main+MTP CE stays < 8 GiB at 512K TP=2, CP=4 geometry."""
    if not dist.is_initialized():
        pytest.skip('Run under torchrun --nproc_per_node=2 for TP=2 VRAM check')
    from megatron.core import parallel_state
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

    ce_fn = _resolve_te_cross_entropy()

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
