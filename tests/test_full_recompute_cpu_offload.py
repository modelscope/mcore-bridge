# Copyright (c) ModelScope Contributors. All rights reserved.
"""Unit tests for async pinned-memory CPU offload under full activation recomputation."""

try:
    import pytest
except ImportError:
    pytest = None

import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

from mcore_bridge.model.modules.full_recompute_cpu_offload import (FullRecomputeCPUOffloadChain, _DeviceOffloadRuntime,
                                                                   _get_runtime, clear_full_recompute_offload_cache,
                                                                   get_full_recompute_offload_layers)


def _skipif_no_cuda(fn):
    if pytest is not None:
        return pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')(fn)
    return fn


def test_env_parsing(monkeypatch):
    monkeypatch.delenv('MCORE_FULL_RECOMPUTE_OFFLOAD_LAYERS', raising=False)
    assert get_full_recompute_offload_layers() == 0
    monkeypatch.setenv('MCORE_FULL_RECOMPUTE_OFFLOAD_LAYERS', 'all')
    assert get_full_recompute_offload_layers() == -1
    monkeypatch.setenv('MCORE_FULL_RECOMPUTE_OFFLOAD_LAYERS', '-1')
    assert get_full_recompute_offload_layers() == -1
    monkeypatch.setenv('MCORE_FULL_RECOMPUTE_OFFLOAD_LAYERS', '24')
    assert get_full_recompute_offload_layers() == 24
    monkeypatch.setenv('MCORE_FULL_RECOMPUTE_OFFLOAD_LAYERS', 'off')
    assert get_full_recompute_offload_layers() == 0


def test_tensor_subclass_and_cpu_skipped_cleanly():
    """Tensor subclasses (Float8Tensor / DTensor / FakeTensor) and CPU tensors must be skipped."""

    class _SubTensor(torch.Tensor):
        pass

    chain = FullRecomputeCPUOffloadChain(max_offload_layers=-1, min_bytes=1)
    cpu_t = torch.randn(4, 4, requires_grad=True)
    with chain.checkpoint_scope(cpu_t):
        y = (cpu_t * 2).sum()
    y.backward()
    assert chain._offloaded_count == 0

    sub_t = torch.Tensor._make_subclass(_SubTensor, torch.randn(4, 4), require_grad=False)
    with chain.checkpoint_scope(sub_t):
        pass
    assert chain._offloaded_count == 0


def test_quantize_capacity_and_clear_cache():
    """Verify <=12.5% octave-step quantization (no 2x jump past 512 MiB) and explicit cache clear."""
    mib = 1024 * 1024
    q = _DeviceOffloadRuntime._quantize_capacity
    assert q(1) == 4 * mib
    assert q(4 * mib) == 4 * mib
    assert q(512 * mib) == 512 * mib
    # Just past 512 MiB rounds to 576 MiB (+12.5%), NOT 1024 MiB (+100%).
    assert q(512 * mib + 1) == 576 * mib
    assert q(576 * mib) == 576 * mib
    assert q(1024 * mib) == 1024 * mib

    prev = 0
    for mb in range(32, 1025, 7):
        nbytes = mb * mib
        cap = q(nbytes)
        assert cap >= nbytes
        assert cap <= nbytes * 1.125 + 4 * mib
        assert cap >= prev
        prev = cap

    # Explicit cache clear is safe even when no CUDA runtime has been initialized.
    assert clear_full_recompute_offload_cache() >= 0


@_skipif_no_cuda
def test_full_recompute_cpu_offload_bitwise_parity_and_vram():
    """Verify bit-exact parity (loss/dX/dW == 0.000000), multi-microbatch 1F1B safety, and VRAM reduction."""
    torch.manual_seed(1234)
    num_layers = 24
    S, B, H = 8192, 1, 1024  # 16 MiB per layer input -> 384 MiB across 24 layers
    layers = nn.ModuleList(
        [nn.Linear(H, H, bias=False, device='cuda', dtype=torch.bfloat16) for _ in range(num_layers)])
    for layer in layers:
        nn.init.normal_(layer.weight, 0.0, 0.02)

    x0 = (torch.randn(S, B, H, device='cuda', dtype=torch.bfloat16) * 0.2)
    x1 = (torch.randn(S, B, H, device='cuda', dtype=torch.bfloat16) * 0.2)
    dy0 = torch.randn(S, B, H, device='cuda', dtype=torch.bfloat16) * 0.1
    dy1 = torch.randn(S, B, H, device='cuda', dtype=torch.bfloat16) * 0.1

    def run_two_inflight_microbatches(offload_layers: int):
        for layer in layers:
            layer.weight.grad = None
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        xs = [x0.clone().detach().requires_grad_(True), x1.clone().detach().requires_grad_(True)]
        ys = []
        # Interleave 2 forward passes (simulating PP=2 1F1B warmup!) before running backward
        for x in xs:
            h = x
            chain = FullRecomputeCPUOffloadChain(max_offload_layers=offload_layers, min_bytes=1024 * 1024)
            for layer in layers:
                with chain.checkpoint_scope(h):
                    h = ckpt.checkpoint(lambda inp, mod=layer: inp + mod(inp) * 0.05, h, use_reentrant=True)
            ys.append(h)

        torch.cuda.synchronize()
        fwd_alloc_mb = torch.cuda.memory_allocated() / (1024**2)

        ys[0].backward(dy0)
        ys[1].backward(dy1)
        torch.cuda.synchronize()
        peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024**2)
        dxs = [x.grad.detach().cpu().clone() for x in xs]
        dws = [layer.weight.grad.detach().cpu().clone() for layer in layers]
        return [y.detach().cpu().clone() for y in ys], dxs, dws, fwd_alloc_mb, peak_alloc_mb

    y_ref, dx_ref, dw_ref, fwd_ref, peak_ref = run_two_inflight_microbatches(0)
    run_two_inflight_microbatches(-1)
    y_off, dx_off, dw_off, fwd_off, peak_off = run_two_inflight_microbatches(-1)

    for i in range(2):
        assert torch.equal(y_off[i], y_ref[i]), f'y[{i}] mismatch'
        assert torch.equal(dx_off[i], dx_ref[i]), f'dx[{i}] mismatch'
    for i in range(num_layers):
        assert torch.equal(dw_off[i], dw_ref[i]), f'dw[{i}] mismatch'

    saved_mb = fwd_ref - fwd_off
    print(f'[FullRecomputeCPUOffload 2x24L] fwd_alloc: {fwd_ref:.1f} -> {fwd_off:.1f} MiB (saved {saved_mb:.1f} MiB), '
          f'peak: {peak_ref:.1f} -> {peak_off:.1f} MiB, bitwise_exact=True')
    assert saved_mb > 600.0, f'Expected > 600 MiB saved, got {saved_mb:.1f} MiB'

    y_part, dx_part, dw_part, fwd_part, _ = run_two_inflight_microbatches(12)
    for i in range(2):
        assert torch.equal(y_part[i], y_ref[i])
        assert torch.equal(dx_part[i], dx_ref[i])
    for i in range(num_layers):
        assert torch.equal(dw_part[i], dw_ref[i])
    print(f'[Partial offload 12/24L] fwd_alloc: {fwd_part:.1f} MiB '
          f'(saved {fwd_ref - fwd_part:.1f} MiB), bitwise_exact=True')


@_skipif_no_cuda
def test_variable_packed_length_pool_bounded():
    """Verify flat pinned pool stays strictly bounded across varying packed sequence lengths."""
    torch.manual_seed(99)
    num_layers = 8
    H = 1024
    layers = nn.ModuleList(
        [nn.Linear(H, H, bias=False, device='cuda', dtype=torch.bfloat16) for _ in range(num_layers)])
    rt = _get_runtime(torch.device('cuda:0'))
    rt._pool.clear()
    for s in [2048, 3072, 2560, 4096, 3584, 5120, 4608, 2816, 5120, 3328]:
        x = torch.randn(s, 1, H, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        h = x
        chain = FullRecomputeCPUOffloadChain(max_offload_layers=-1, min_bytes=1024 * 1024)
        for layer in layers:
            with chain.checkpoint_scope(h):
                h = ckpt.checkpoint(lambda inp, mod=layer: inp + mod(inp) * 0.05, h, use_reentrant=True)
        h.sum().backward()
        torch.cuda.synchronize()
    assert len(rt._pool) == num_layers, f'Expected pool size {num_layers}, got {len(rt._pool)}'
    max_buf_bytes = max(b.numel() for _, b in rt._pool)
    assert max_buf_bytes == rt._quantize_capacity(5120 * 1 * H * 2)
    print(f'[Variable packed length pool] 10 distinct lengths -> pool_count={len(rt._pool)} '
          f'(exact), max_buf={max_buf_bytes / 1e6:.2f}MB')


if __name__ == '__main__':
    test_full_recompute_cpu_offload_bitwise_parity_and_vram()
    test_variable_packed_length_pool_bounded()
    print('ALL_FULL_RECOMPUTE_CPU_OFFLOAD_TESTS_PASSED')
