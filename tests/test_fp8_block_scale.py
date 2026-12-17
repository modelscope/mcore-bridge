# Copyright (c) ModelScope Contributors. All rights reserved.
"""Check HF block scales through TE forward and input-gradient GEMMs."""
import pytest
import torch
from types import SimpleNamespace

from mcore_bridge import GPTBridge


@pytest.mark.parametrize('major', [9, 10, 12])
def test_fp8_block_scale_compatibility(monkeypatch, major):
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (major, 0))
    device = torch.device('cuda')
    scales = torch.tensor([[1., 0.5], [2., 0.25]])
    assert not GPTBridge._needs_fp8_requantization(device, scales)
    if hasattr(torch, 'float8_e8m0fnu'):
        assert not GPTBridge._needs_fp8_requantization(device, scales.to(torch.float8_e8m0fnu))
    # One ULP above a power of two is already incompatible.
    scales[1, 0] = 1. + torch.finfo(torch.float32).eps
    assert GPTBridge._needs_fp8_requantization(device, scales) == (major >= 10)
    assert not GPTBridge._needs_fp8_requantization(torch.device('cpu'), scales)
    assert GPTBridge._needs_fp8_requantization(device, torch.tensor([2.**-128])) == (major >= 10)


@pytest.mark.accel(1)
def test_fp8_scale_padding():
    if not torch.cuda.is_available() or not hasattr(torch, 'float8_e8m0fnu'):
        pytest.skip('CUDA and E8M0 are required')
    scales = torch.tensor([[1., 2., 4.], [8., 16., 32.]], device='cuda').T.to(torch.float8_e8m0fnu)
    param = SimpleNamespace(_rowwise_scale_inv=torch.empty(3, 4, device='cuda'))
    GPTBridge._copy_scale_inv(param, scales)
    torch.testing.assert_close(param._rowwise_scale_inv[:, :2], scales.float(), rtol=0, atol=0)
    assert not torch.count_nonzero(param._rowwise_scale_inv[:, 2:])


@pytest.mark.accel(1)
@pytest.mark.parametrize('preserve_init', [True, False])
@pytest.mark.parametrize('code, last_block', [(64., 1.), (256., 1.5)])
def test_fp8_block_scale_gemm(code, last_block, preserve_init):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0):
        pytest.skip('Blackwell blockwise FP8 uses exponent-only scales')
    te = pytest.importorskip('transformer_engine.pytorch')
    if not hasattr(te, 'quantized_model_init') or not te.is_fp8_block_scaling_available():
        pytest.skip('TE blockwise FP8 is unavailable')
    from transformer_engine.common.recipe import Float8BlockScaling, Format

    recipe = Float8BlockScaling(fp8_format=Format.E4M3)
    with te.quantized_model_init(recipe=recipe, preserve_high_precision_init_val=preserve_init):
        layer = te.Linear(256, 256, bias=False, params_dtype=torch.bfloat16, device='cuda')
    layer.requires_grad_(False)

    # All four blocks are exactly representable. Only the last scale can have a mantissa.
    blocks = torch.tensor([[1., 0.5], [2., last_block]])
    q = torch.full((256, 256), code).to(torch.float8_e4m3fn)
    bridge = GPTBridge.__new__(GPTBridge)
    with torch.no_grad():
        bridge._set_param(layer.weight, q, blocks / code)

    eye = torch.eye(256, device='cuda', dtype=torch.bfloat16)
    x = eye.clone().requires_grad_()
    with te.autocast(recipe=recipe):
        y = layer(x)
    y.backward(eye)
    expected = blocks.repeat_interleave(128, 0).repeat_interleave(128, 1).to(eye)
    torch.testing.assert_close(y, expected.T, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, expected, rtol=0, atol=0)
    if last_block == 1.:
        # Requantizing even compatible blocks would change their codes from 64 to 256.
        assert torch.equal(layer.weight._rowwise_data.cpu(), q.view(torch.uint8))
    elif preserve_init:
        torch.testing.assert_close(layer.weight.get_high_precision_init_val(), expected.cpu(), rtol=0, atol=0)
