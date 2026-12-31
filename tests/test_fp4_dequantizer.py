# Copyright (c) ModelScope Contributors. All rights reserved.
"""CPU checks for the shared checkpoint conversion path, independent of Megatron."""
import importlib.util
import pytest
import torch
from pathlib import Path

_PATH = Path(__file__).parents[1] / 'src/mcore_bridge/utils/dequantizer.py'
_spec = importlib.util.spec_from_file_location('dequantizer_under_test', _PATH)
dequantizer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dequantizer)


def _reference(packed):
    # Decode the low and high nibbles independently. Preserve the sign of zero.
    magnitudes = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.])
    codes = packed.contiguous().view(torch.uint8)
    nibbles = torch.stack([codes & 15, codes >> 4], dim=-1).flatten(-2)
    values = magnitudes[(nibbles & 7).long()]
    return torch.where(nibbles >= 8, -values, values)


@pytest.mark.parametrize('layout', ['flat', 'transposed', 'batched', 'signed', 'empty'])
def test_unpack_all_byte_values(layout):
    packed = torch.arange(256, dtype=torch.uint8)
    if layout == 'transposed':
        packed = packed.view(16, 16).T
    elif layout == 'batched':
        packed = packed.view(2, 4, 32)
    elif layout == 'signed':
        packed = packed.view(torch.int8)
    elif layout == 'empty':
        packed = packed[:0].view(2, 0)
    original = packed.clone()
    expected = _reference(packed)
    actual = dequantizer.unpack_e2m1(packed)
    fp8 = dequantizer.fp4_to_fp8(packed)
    assert actual.shape == fp8.shape == expected.shape
    assert actual.dtype == torch.float32 and fp8.dtype == torch.float8_e4m3fn
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(fp8.view(torch.uint8), expected.to(torch.float8_e4m3fn).view(torch.uint8))
    assert torch.equal(packed, original)


@pytest.mark.parametrize('rows,groups', [(1, 1), (3, 7), (8, 32)])
def test_mxfp4_group_scaling(rows, groups):
    packed = torch.arange(rows * groups * 16).to(torch.uint8).view(groups * 16, rows).T
    scale = (torch.arange(rows * groups) % 255).to(torch.uint8).view(groups, rows).T
    original = packed.clone(), scale.clone()
    expanded = torch.exp2(scale.float() - 127).repeat_interleave(32, dim=1)
    expected = (_reference(packed) * expanded).bfloat16()
    actual = dequantizer.dequant_mxfp4(packed, scale)
    assert actual.dtype == torch.bfloat16 and actual.is_contiguous()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(packed, original[0]) and torch.equal(scale, original[1])
