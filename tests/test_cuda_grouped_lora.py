# Copyright (c) ModelScope Contributors. All rights reserved.
"""Numerical parity, DDP FP32 main_grad, zero-copy, and zero-recompilation tests for CUDA MoE Grouped LoRA."""
import pytest
import sys
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from unittest import mock


def _requires_sm90_or_newer_triton_cuda():
    if not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    major, _ = torch.cuda.get_device_capability(0)
    if major < 9:
        pytest.skip('Triton grouped wgrad tests target SM90+ GPUs')


def _requires_native_grouped_mm_cuda():
    if not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    from mcore_bridge.tuners.cuda_grouped_lora import _supports_native_grouped_mm
    if not _supports_native_grouped_mm(0):
        pytest.skip('CUDA grouped_mm fast path requires SM9.x/SM10.x GPU with native CUTLASS grouped_mm')


def _fp64_reference_wgrad(x: torch.Tensor, dy: torch.Tensor, splits):
    out = []
    offset = 0
    for s in splits:
        x_e = x[offset:offset + s].double()
        dy_e = dy[offset:offset + s].double()
        out.append((dy_e.T @ x_e).float())
        offset += s
    return torch.stack(out, dim=0)


def _count_compiled_triton_kernels(jit_fn) -> int:
    cache = getattr(jit_fn, 'cache', None)
    if isinstance(cache, dict):
        total = 0
        for val in cache.values():
            total += len(val) if isinstance(val, dict) else 1
        return total
    device_caches = getattr(jit_fn, 'device_caches', None)
    if isinstance(device_caches, dict):
        return sum(len(v[0]) if isinstance(v, tuple) else len(v) for v in device_caches.values())
    raise AssertionError('Unable to inspect Triton JIT cache on _split_wgrad_kernel')


@pytest.mark.parametrize('rank', [4, 8, 12, 16, 24, 32, 64, 128])
@pytest.mark.parametrize('transposed', [False, True])
def test_triton_grouped_wgrad_arbitrary_ranks_and_empty_experts(rank, transposed):
    _requires_sm90_or_newer_triton_cuda()
    from mcore_bridge.tuners.cuda_grouped_lora import triton_grouped_wgrad

    torch.manual_seed(42 + rank)
    splits = [0, 1, 19, 0, 2053, 127]
    total_tokens = sum(splits)
    hidden = 192
    in_dim, out_dim = (rank, hidden) if transposed else (hidden, rank)
    x = torch.randn(total_tokens, in_dim, device='cuda', dtype=torch.bfloat16)
    dy = torch.randn(total_tokens, out_dim, device='cuda', dtype=torch.bfloat16)

    actual = triton_grouped_wgrad(x, dy, splits)
    ref = _fp64_reference_wgrad(x, dy, splits)
    assert actual.dtype == torch.float32
    assert actual.shape == (len(splits), out_dim, in_dim)
    assert torch.count_nonzero(actual[0]).item() == 0
    assert torch.count_nonzero(actual[3]).item() == 0
    torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-4)


def test_triton_grouped_wgrad_skewed_long_k_precision():
    """Verify FP32 Split-K precision under extreme MoE token skew (K > 80,000)."""
    _requires_sm90_or_newer_triton_cuda()
    from mcore_bridge.tuners.cuda_grouped_lora import triton_grouped_wgrad

    torch.manual_seed(2026)
    splits = [0, 82885, 0, 317, 0, 19, 4096, 0]
    total = sum(splits)
    x = (torch.randn(total, 512, device='cuda', dtype=torch.bfloat16) * 0.1)
    dy = (torch.randn(total, 32, device='cuda', dtype=torch.bfloat16) * 0.1)

    actual = triton_grouped_wgrad(x, dy, splits)
    ref = _fp64_reference_wgrad(x, dy, splits)
    max_err = (actual - ref).abs().max().item()
    assert max_err < 1e-4, f'Unexpected FP32 Split-K max error on skewed K=82885: {max_err}'


def test_triton_grouped_wgrad_no_recompilation_across_dynamic_splits():
    """Verify varying `parts` (1..32) and `chunk` (1024..2688+) triggers zero Triton recompilations."""
    _requires_sm90_or_newer_triton_cuda()
    from mcore_bridge.tuners import cuda_grouped_lora

    torch.manual_seed(7)
    in_dim, out_dim = 256, 32
    # Warm up once for (R=32, D=256)
    x_warm = torch.randn(112, in_dim, device='cuda', dtype=torch.bfloat16)
    dy_warm = torch.randn(112, out_dim, device='cuda', dtype=torch.bfloat16)
    _ = cuda_grouped_lora.triton_grouped_wgrad(x_warm, dy_warm, [16, 32, 0, 64])
    compiled_before = _count_compiled_triton_kernels(cuda_grouped_lora._split_wgrad_kernel)
    assert compiled_before >= 1

    # Sweep across wildly different token counts so both `parts` and `chunk` change dynamically
    for hot_tokens in (128, 2500, 11900, 32768, 50000, 85000):
        splits = [0, hot_tokens, 37, 512]
        total = sum(splits)
        x = (torch.randn(total, in_dim, device='cuda', dtype=torch.bfloat16) * 0.05)
        dy = (torch.randn(total, out_dim, device='cuda', dtype=torch.bfloat16) * 0.05)
        out = cuda_grouped_lora.triton_grouped_wgrad(x, dy, splits)
        ref = _fp64_reference_wgrad(x, dy, splits)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-4)

    compiled_after = _count_compiled_triton_kernels(cuda_grouped_lora._split_wgrad_kernel)
    assert compiled_after == compiled_before, (
        f'Dynamic MoE routing triggered Triton recompilation: {compiled_before} -> {compiled_after}')


def test_zero_copy_single_grouped_weight_and_contiguous_slice_views():
    """Verify frozen `single_grouped_weight=True` and contiguous storage slices run without `torch.stack`."""
    _requires_native_grouped_mm_cuda()
    import transformer_engine.pytorch as te

    from mcore_bridge.tuners import cuda_grouped_lora

    torch.manual_seed(99)
    splits = [8, 0, 16, 24]
    total = sum(splits)

    # 1. `single_grouped_weight=True` frozen TE GroupedLinear -> zero-copy 3D view of `rowwise_data`
    sgw_mod = te.GroupedLinear(
        4, 128, 64, bias=False, params_dtype=torch.bfloat16, single_grouped_weight=True, device='cuda')
    for p in sgw_mod.parameters():
        p.requires_grad_(False)
    w_3d = cuda_grouped_lora._extract_frozen_single_grouped_weight_3d(sgw_mod, 4)
    assert w_3d is not None and w_3d.data_ptr() == sgw_mod.weight.rowwise_data.data_ptr()

    x0 = torch.randn(total, 128, device='cuda', dtype=torch.bfloat16)
    dy0 = torch.randn(total, 64, device='cuda', dtype=torch.bfloat16)

    x_ref = x0.clone().requires_grad_(True)
    y_ref = sgw_mod(x_ref, splits)
    y_ref.backward(dy0)

    x_fast = x0.clone().requires_grad_(True)
    with mock.patch.object(cuda_grouped_lora.torch, 'stack', side_effect=AssertionError('must not torch.stack')):
        y_fast = cuda_grouped_lora.forward_te_grouped_linear(sgw_mod, x_fast, splits)
        y_fast.backward(dy0)
    torch.testing.assert_close(y_fast, y_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x_fast.grad, x_ref.grad, rtol=1e-2, atol=1e-2)

    # 2. `single_grouped_weight=False` where `weight0..weight3` slice one contiguous 3D storage
    sep_mod = te.GroupedLinear(
        4, 128, 64, bias=False, params_dtype=torch.bfloat16, single_grouped_weight=False, device='cuda')
    packed_buf = torch.randn(4, 64, 128, device='cuda', dtype=torch.bfloat16)
    for i in range(4):
        p = getattr(sep_mod, f'weight{i}')
        p.requires_grad_(False)
        p.data = packed_buf[i]
    weights_tuple = tuple(getattr(sep_mod, f'weight{i}') for i in range(4))
    contig_view = cuda_grouped_lora._try_contiguous_3d_view(weights_tuple)
    assert contig_view is not None and contig_view.data_ptr() == packed_buf.data_ptr()

    x_ref2 = x0.clone().requires_grad_(True)
    y_ref2 = sep_mod(x_ref2, splits)
    y_ref2.backward(dy0)

    x_fast2 = x0.clone().requires_grad_(True)
    with mock.patch.object(cuda_grouped_lora.torch, 'stack', side_effect=AssertionError('must not torch.stack')):
        y_fast2 = cuda_grouped_lora.forward_te_grouped_linear(sep_mod, x_fast2, splits)
        y_fast2.backward(dy0)
    torch.testing.assert_close(y_fast2, y_ref2, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x_fast2.grad, x_ref2.grad, rtol=1e-2, atol=1e-2)


def test_trainable_full_rank_falls_back_to_te_and_stream_capture_guard():
    """Verify full-rank trainable experts and CUDA Graph stream capture safely fall back to TE."""
    _requires_native_grouped_mm_cuda()
    import transformer_engine.pytorch as te

    from mcore_bridge.tuners import cuda_grouped_lora

    # 1. Full-rank trainable GroupedLinear must NOT enter Split-K wgrad (even if allow_trainable_wgrad=True)
    full_mod = te.GroupedLinear(4, 512, 512, bias=False, params_dtype=torch.bfloat16, device='cuda')
    splits = [16, 8, 16, 8]
    x = torch.randn(sum(splits), 512, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(sum(splits), 512, device='cuda', dtype=torch.bfloat16)
    with mock.patch.object(
            cuda_grouped_lora, 'triton_grouped_wgrad', side_effect=AssertionError('Split-K called on full-rank')):
        y = cuda_grouped_lora.forward_te_grouped_linear(full_mod, x, splits, allow_trainable_wgrad=True)
        y.backward(dy)
    assert full_mod.weight0.grad is not None

    # 2. Low-rank trainable GroupedLinear with `allow_trainable_wgrad=False` (base_layer contract) also falls back
    low_base = te.GroupedLinear(4, 256, 16, bias=False, params_dtype=torch.bfloat16, device='cuda')
    x_low = torch.randn(sum(splits), 256, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    dy_low = torch.randn(sum(splits), 16, device='cuda', dtype=torch.bfloat16)
    with mock.patch.object(
            cuda_grouped_lora, 'triton_grouped_wgrad', side_effect=AssertionError('Split-K called on base_layer')):
        y_low = cuda_grouped_lora.forward_te_grouped_linear(low_base, x_low, splits, allow_trainable_wgrad=False)
        y_low.backward(dy_low)
    assert low_base.weight0.grad is not None

    # 3. During CUDA Graph capture (`is_current_stream_capturing() == True`), must fall back before `_offsets_for`
    frozen_mod = te.GroupedLinear(4, 128, 64, bias=False, params_dtype=torch.bfloat16, device='cuda')
    for p in frozen_mod.parameters():
        p.requires_grad_(False)
    x_cg = torch.randn(sum(splits), 128, device='cuda', dtype=torch.bfloat16)
    capture_err = AssertionError('_offsets_for during capture')
    with mock.patch.object(torch.cuda, 'is_current_stream_capturing', return_value=True), \
         mock.patch.object(cuda_grouped_lora, '_offsets_for', side_effect=capture_err):
        y_cg = cuda_grouped_lora.forward_te_grouped_linear(frozen_mod, x_cg, splits)
    assert y_cg.shape == (sum(splits), 64)


def test_sm120_and_uncompiled_sm100_fall_back_to_te():
    """Verify SM12.x (e.g. RTX 5090 sm_120 / sm_121), SM11.x, and SM90-only PyTorch builds on SM10.x
    cleanly fall back to TransformerEngine without hitting RuntimeError or `_grouped_mm_fallback`."""
    if not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    import transformer_engine.pytorch as te

    from mcore_bridge.tuners import cuda_grouped_lora

    splits = [16, 8, 16, 8]
    lora_mod = te.GroupedLinear(4, 256, 16, bias=False, params_dtype=torch.bfloat16, device='cuda')
    x = torch.randn(sum(splits), 256, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(sum(splits), 16, device='cuda', dtype=torch.bfloat16)

    for cap in ((12, 0), (12, 1), (11, 0), (8, 9), (8, 0)):
        assert cuda_grouped_lora._supports_native_grouped_mm(0) is not None
        with mock.patch.object(torch.cuda, 'get_device_capability', return_value=cap), \
             mock.patch.object(cuda_grouped_lora, '_call_grouped_mm_2d_3d',
                               side_effect=AssertionError(f'grouped_mm must not run on sm_{cap[0]}{cap[1]}')), \
             mock.patch.object(cuda_grouped_lora, 'triton_grouped_wgrad',
                               side_effect=AssertionError(f'Split-K must not run on sm_{cap[0]}{cap[1]}')):
            assert cuda_grouped_lora._supports_native_grouped_mm(0) is False
            y = cuda_grouped_lora.forward_te_grouped_linear(lora_mod, x, splits, allow_trainable_wgrad=True)
            y.backward(dy)
        lora_mod.zero_grad(set_to_none=True)
        x.grad = None

    # Also verify an older SM90-only PyTorch build running on SM10.x falls back to TE on probe RuntimeError
    cuda_grouped_lora._probe_native_grouped_mm.cache_clear()
    try:
        sm90_only_err = RuntimeError(
            'torch._grouped_mm is only supported on CUDA devices with compute capability = 9.0')
        with mock.patch.object(torch.cuda, 'get_device_capability', return_value=(10, 0)), \
             mock.patch.object(cuda_grouped_lora, '_GROUPED_MM', side_effect=sm90_only_err):
            assert cuda_grouped_lora._supports_native_grouped_mm(0) is False
            y_fb = cuda_grouped_lora.forward_te_grouped_linear(lora_mod, x, splits, allow_trainable_wgrad=True)
            y_fb.backward(dy)
            assert lora_mod.weight0.grad is not None
    finally:
        cuda_grouped_lora._probe_native_grouped_mm.cache_clear()


def _ep_grouped_lora_worker(rank, world_size, init_file):
    sys.argv = [sys.argv[0]]
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', init_method=f'file://{init_file}', rank=rank, world_size=world_size)
    from megatron.core import parallel_state
    from megatron.core.extensions.transformer_engine import TEColumnParallelGroupedLinear, TERowParallelGroupedLinear
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer import TransformerConfig

    from mcore_bridge.tuners import cuda_grouped_lora
    from mcore_bridge.tuners.lora import LoraParallelLinear

    try:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=world_size,
            expert_tensor_parallel_size=1,
        )
        model_parallel_cuda_manual_seed(1234)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=4,
            num_moe_experts=4 * world_size,
            expert_model_parallel_size=world_size,
            params_dtype=torch.bfloat16,
            bf16=True,
            gradient_accumulation_fusion=False,
        )

        cuda_grouped_lora._DISABLE_CUDA_GROUPED_LORA_MM = False
        for lora_rank in (4, 12, 32):
            for splits in ([0, 1, 7, 13], [0, 0, 0, 0], [32, 0, 64, 16]):
                for is_row in (False, True):
                    cls = TERowParallelGroupedLinear if is_row else TEColumnParallelGroupedLinear
                    base = cls(
                        num_gemms=4,
                        input_size=256,
                        output_size=128,
                        config=config,
                        init_method=config.init_method,
                        bias=False,
                        skip_bias_add=False,
                        is_expert=True,
                    ).cuda()
                    base.is_expert = True
                    for p in base.parameters():
                        p.requires_grad_(False)
                    layer = LoraParallelLinear(base, 'default', r=lora_rank, lora_alpha=lora_rank * 2).cuda()
                    with torch.no_grad():
                        for i in range(4):
                            getattr(layer.lora_B['default'], f'weight{i}').normal_(0.0, 0.05)

                    total_m = sum(splits)
                    x0 = torch.randn(total_m, 256, device='cuda', dtype=torch.bfloat16)
                    dy0 = torch.randn(total_m, 128, device='cuda', dtype=torch.bfloat16)

                    x_fast = x0.clone().requires_grad_(True)
                    layer.zero_grad(set_to_none=True)
                    y_fast, _ = layer(x_fast, splits)
                    y_fast.backward(dy0)
                    dx_fast = x_fast.grad.clone()
                    ga_fast = [getattr(layer.lora_A['default'], f'weight{i}').grad.clone() for i in range(4)]
                    gb_fast = [getattr(layer.lora_B['default'], f'weight{i}').grad.clone() for i in range(4)]

                    offset = 0
                    outs = []
                    dxs = []
                    ga_refs = []
                    gb_refs = []
                    scaling = layer.scaling['default']
                    for i, s in enumerate(splits):
                        w_base = getattr(base, f'weight{i}').detach().double()
                        wa = getattr(layer.lora_A['default'], f'weight{i}').detach().double()
                        wb = getattr(layer.lora_B['default'], f'weight{i}').detach().double()
                        if s == 0:
                            ga_refs.append(torch.zeros_like(ga_fast[i]))
                            gb_refs.append(torch.zeros_like(gb_fast[i]))
                            continue
                        xi = x0[offset:offset + s].double()
                        dyi = dy0[offset:offset + s].double()
                        base_out = (xi @ w_base.T).to(torch.bfloat16)
                        h_a = (xi @ wa.T).to(torch.bfloat16)
                        lora_out = (h_a.double() @ wb.T).to(torch.bfloat16)
                        yi = (base_out + lora_out * scaling).to(torch.bfloat16)
                        outs.append(yi)

                        dy_scaled = (dyi * scaling).to(torch.bfloat16).double()
                        gb_refs.append((dy_scaled.T @ h_a.double()).to(torch.bfloat16))
                        dh_a = (dy_scaled @ wb).to(torch.bfloat16).double()
                        ga_refs.append((dh_a.T @ xi).to(torch.bfloat16))
                        dx_base = (dyi @ w_base).to(torch.bfloat16)
                        dx_lora = (dh_a @ wa).to(torch.bfloat16)
                        dxs.append((dx_base + dx_lora).to(torch.bfloat16))
                        offset += s

                    y_ref = torch.cat(outs, dim=0) if total_m > 0 else x_fast.new_empty((0, 128))
                    dx_ref = torch.cat(dxs, dim=0) if total_m > 0 else torch.zeros_like(x_fast)

                    torch.testing.assert_close(y_fast, y_ref, rtol=2e-2, atol=3e-2)
                    torch.testing.assert_close(dx_fast, dx_ref, rtol=2e-2, atol=3e-2)
                    for i in range(4):
                        torch.testing.assert_close(ga_fast[i], ga_refs[i], rtol=2e-2, atol=3e-2)
                        torch.testing.assert_close(gb_fast[i], gb_refs[i], rtol=2e-2, atol=3e-2)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize('ep_size', [1, 2])
def test_grouped_lora_parallel_linear_matches_fp64_reference(tmp_path, ep_size):
    _requires_native_grouped_mm_cuda()
    if torch.cuda.device_count() < ep_size:
        pytest.skip(f'requires {ep_size} CUDA devices')
    init_file = str(tmp_path / f'grouped-lora-ep{ep_size}')
    mp.spawn(_ep_grouped_lora_worker, args=(ep_size, init_file), nprocs=ep_size, join=True)


def _ddp_fp32_main_grad_worker(rank, world_size, init_file):
    """Verify Megatron DDP + `gradient_accumulation_fusion=True` accumulates true FP32 wgrad into `main_grad`."""
    sys.argv = [sys.argv[0]]
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', init_method=f'file://{init_file}', rank=rank, world_size=world_size)
    from megatron.core import parallel_state
    from megatron.core.distributed import DistributedDataParallel as DDP
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.extensions.transformer_engine import TEColumnParallelGroupedLinear
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer import TransformerConfig
    from megatron.core.transformer.module import MegatronModule

    from mcore_bridge.tuners import cuda_grouped_lora
    from mcore_bridge.tuners.lora import LoraParallelLinear

    try:
        # EP=world_size so expert-DP size is 1: `main_grad` after `finish_grad_sync()` equals the
        # exact local FP32 microbatch gradient sum while still exercising full Megatron DDP hooks & buckets.
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=world_size,
            expert_tensor_parallel_size=1,
        )
        model_parallel_cuda_manual_seed(2026)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=4,
            num_moe_experts=4 * world_size,
            expert_model_parallel_size=world_size,
            params_dtype=torch.bfloat16,
            bf16=True,
            gradient_accumulation_fusion=True,
        )

        class TinyWrapper(MegatronModule):

            def __init__(self):
                super().__init__(config=config)
                base = TEColumnParallelGroupedLinear(
                    num_gemms=4,
                    input_size=256,
                    output_size=128,
                    config=config,
                    init_method=config.init_method,
                    bias=False,
                    skip_bias_add=False,
                    is_expert=True,
                ).cuda()
                base.is_expert = True
                for p in base.parameters():
                    p.requires_grad_(False)
                self.proj = LoraParallelLinear(base, 'default', r=16, lora_alpha=32).cuda()
                with torch.no_grad():
                    for i in range(4):
                        getattr(self.proj.lora_B['default'], f'weight{i}').normal_(0.0, 0.25)

            def forward(self, x, splits):
                out, _ = self.proj(x, splits)
                return out

        cuda_grouped_lora._DISABLE_CUDA_GROUPED_LORA_MM = False
        model = TinyWrapper().cuda()
        ddp_cfg = DistributedDataParallelConfig(
            grad_reduce_in_fp32=True,
            overlap_grad_reduce=True,
            use_distributed_optimizer=True,
        )
        ddp_model = DDP(config, ddp_cfg, model)
        ddp_model.zero_grad_buffer()

        splits = [0, 2048, 512, 1024]
        total_m = sum(splits)
        scaling = model.proj.scaling['default']
        gb_fp64_acc = [torch.zeros((128, 16), device='cuda', dtype=torch.float64) for _ in range(4)]
        gb_bf16_trunc_acc = [torch.zeros((128, 16), device='cuda', dtype=torch.float32) for _ in range(4)]

        for mb_idx, scale in enumerate((0.5, 0.015, 0.015)):
            g = torch.Generator(device='cpu').manual_seed(800 + rank * 17 + mb_idx)
            x_mb = (torch.randn(total_m, 256, generator=g, dtype=torch.bfloat16).cuda() * scale).requires_grad_(True)
            dy_mb = (torch.randn(total_m, 128, generator=g, dtype=torch.bfloat16).cuda() * scale)
            y_mb = ddp_model(x_mb, splits)
            y_mb.backward(dy_mb)
            with torch.no_grad():
                h_a_actual, _ = cuda_grouped_lora.forward_te_grouped_linear(model.proj.lora_A['default'], x_mb.detach(),
                                                                            splits)

            off = 0
            for i, s in enumerate(splits):
                if s == 0:
                    continue
                dyi = (dy_mb[off:off + s].float() * scaling).to(torch.bfloat16).double()
                ha_i = h_a_actual[off:off + s].double()
                wg_exact = dyi.T @ ha_i
                gb_fp64_acc[i] += wg_exact
                gb_bf16_trunc_acc[i] += wg_exact.to(torch.bfloat16).float()
                off += s

        ddp_model.finish_grad_sync()

        ddp_scale = 1.0 / parallel_state.get_data_parallel_world_size()
        max_fp32_err = 0.0
        max_bf16_trunc_err = 0.0
        for i in range(4):
            param_a = getattr(model.proj.lora_A['default'], f'weight{i}')
            param_b = getattr(model.proj.lora_B['default'], f'weight{i}')
            assert param_a.grad is None and param_b.grad is None, (
                'Megatron DDP hook must clear dummy param.grad after sync')
            assert param_b.main_grad.dtype == torch.float32
            ref_fp32 = (gb_fp64_acc[i] * ddp_scale).float()
            bf16_trunc_scaled = gb_bf16_trunc_acc[i] * ddp_scale
            max_fp32_err = max(max_fp32_err, (param_b.main_grad - ref_fp32).abs().max().item())
            max_bf16_trunc_err = max(max_bf16_trunc_err, (bf16_trunc_scaled - ref_fp32).abs().max().item())

        # Prove BF16 truncation WOULD have degraded main_grad by > 1e-2, whereas direct FP32 main_grad stays < 1e-4
        assert max_bf16_trunc_err > 1e-2, f'Test setup must expose BF16 truncation (>1e-2), got {max_bf16_trunc_err}'
        assert max_fp32_err < 1e-4, (
            f'main_grad lost FP32 precision (max_fp32_err={max_fp32_err}, bf16_trunc={max_bf16_trunc_err})')

        # Phase 2: Shared/MTP module invoked TWICE within a single microbatch after `set_is_first_microbatch()`.
        # Forward Call 1 sees `is_first_microbatch=True` and flips it to `False`; Forward Call 2 sees `False`.
        # Backward runs in reverse order (Call 2 first, Call 1 second) and MUST accumulate both calls into
        # `main_grad` without Call 1 clobbering Call 2 via `copy_`.
        ddp_model.zero_grad_buffer()
        model.proj.lora_A['default'].is_first_microbatch = True
        model.proj.lora_B['default'].is_first_microbatch = True

        splits1 = [256, 0, 512, 256]
        splits2 = [128, 384, 256, 256]
        g_reuse = torch.Generator(device='cpu').manual_seed(9900 + rank)
        x1 = (torch.randn(sum(splits1), 256, generator=g_reuse, dtype=torch.bfloat16).cuda() * 0.4).requires_grad_(True)
        dy1 = (torch.randn(sum(splits1), 128, generator=g_reuse, dtype=torch.bfloat16).cuda() * 0.4)
        x2 = (torch.randn(sum(splits2), 256, generator=g_reuse, dtype=torch.bfloat16).cuda() * 0.4).requires_grad_(True)
        dy2 = (torch.randn(sum(splits2), 128, generator=g_reuse, dtype=torch.bfloat16).cuda() * 0.4)

        with ddp_model.no_sync():
            y1 = ddp_model(x1, splits1)
            y2 = ddp_model(x2, splits2)
            loss_reuse = (y1.float() * dy1.float()).sum() + (y2.float() * dy2.float()).sum()
            loss_reuse.backward()
        ddp_model.start_grad_sync()
        ddp_model.finish_grad_sync()

        with torch.no_grad():
            ha1, _ = cuda_grouped_lora.forward_te_grouped_linear(model.proj.lora_A['default'], x1.detach(), splits1)
            ha2, _ = cuda_grouped_lora.forward_te_grouped_linear(model.proj.lora_A['default'], x2.detach(), splits2)

        def _per_call_b_wgrad(dy_call, ha_call, sp):
            grads = []
            off = 0
            for s in sp:
                if s == 0:
                    grads.append(torch.zeros((128, 16), device='cuda', dtype=torch.float64))
                else:
                    dyi = (dy_call[off:off + s].float() * scaling).to(torch.bfloat16).double()
                    grads.append(dyi.T @ ha_call[off:off + s].double())
                off += s
            return grads

        wg_call1 = _per_call_b_wgrad(dy1, ha1, splits1)
        wg_call2 = _per_call_b_wgrad(dy2, ha2, splits2)
        for i in range(4):
            param_b = getattr(model.proj.lora_B['default'], f'weight{i}')
            expected_both = ((wg_call1[i] + wg_call2[i]) * ddp_scale).float()
            only_call1 = (wg_call1[i] * ddp_scale).float()
            if splits2[i] > 0:
                assert (expected_both - only_call1).abs().max().item() > 0.1
            assert (param_b.main_grad - expected_both).abs().max().item() < 1e-4, (
                f'Shared module called twice in microbatch 0 lost Call 2 gradient on expert {i}')
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize('ep_size', [1, 2])
def test_grouped_lora_megatron_ddp_fp32_main_grad_accumulation(tmp_path, ep_size):
    _requires_native_grouped_mm_cuda()
    if torch.cuda.device_count() < ep_size:
        pytest.skip(f'requires {ep_size} CUDA devices')
    init_file = str(tmp_path / f'grouped-lora-ddp-ep{ep_size}')
    mp.spawn(_ddp_fp32_main_grad_worker, args=(ep_size, init_file), nprocs=ep_size, join=True)


def test_shared_module_two_calls_in_first_microbatch_and_overwrite_main_grad():
    """Verify 2 calls in one microbatch with `is_first_microbatch=True` accumulate both wgrads, while
    `overwrite_main_grad=True` explicitly overwrites `main_grad`."""
    _requires_native_grouped_mm_cuda()
    import transformer_engine.pytorch as te

    from mcore_bridge.tuners import cuda_grouped_lora

    torch.manual_seed(314)
    mod = te.GroupedLinear(
        4, 256, 16, bias=False, params_dtype=torch.bfloat16, fuse_wgrad_accumulation=True, device='cuda')
    for i in range(4):
        p = getattr(mod, f'weight{i}')
        p.main_grad = torch.zeros_like(p, dtype=torch.float32)
        p.grad_added_to_main_grad = False

    # Call 1 starts with `is_first_microbatch = True`, Call 2 runs in the same microbatch (`False`).
    mod.is_first_microbatch = True
    splits1 = [16, 32, 0, 16]
    splits2 = [16, 16, 24, 8]
    x1 = torch.randn(sum(splits1), 256, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    dy1 = torch.randn(sum(splits1), 16, device='cuda', dtype=torch.bfloat16)
    x2 = torch.randn(sum(splits2), 256, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    dy2 = torch.randn(sum(splits2), 16, device='cuda', dtype=torch.bfloat16)

    y1 = cuda_grouped_lora.forward_te_grouped_linear(mod, x1, splits1, allow_trainable_wgrad=True)
    assert mod.is_first_microbatch is False
    y2 = cuda_grouped_lora.forward_te_grouped_linear(mod, x2, splits2, allow_trainable_wgrad=True)
    ((y1.float() * dy1.float()).sum() + (y2.float() * dy2.float()).sum()).backward()

    ref_both = _fp64_reference_wgrad(x1.detach(), dy1, splits1) + _fp64_reference_wgrad(x2.detach(), dy2, splits2)
    for i in range(4):
        p = getattr(mod, f'weight{i}')
        assert p.grad_added_to_main_grad is True
        torch.testing.assert_close(p.main_grad, ref_both[i], rtol=1e-5, atol=1e-4)

    # Now verify `param.overwrite_main_grad = True` overwrites rather than accumulates
    for i in range(4):
        p = getattr(mod, f'weight{i}')
        p.main_grad.fill_(100.0)
        p.overwrite_main_grad = True
    x3 = torch.randn(sum(splits1), 256, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    y3 = cuda_grouped_lora.forward_te_grouped_linear(mod, x3, splits1, allow_trainable_wgrad=True)
    (y3.float() * dy1.float()).sum().backward()
    ref3 = _fp64_reference_wgrad(x3.detach(), dy1, splits1)
    for i in range(4):
        torch.testing.assert_close(getattr(mod, f'weight{i}').main_grad, ref3[i], rtol=1e-5, atol=1e-4)
