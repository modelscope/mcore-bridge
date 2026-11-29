# Copyright (c) ModelScope Contributors. All rights reserved.
"""M01-1: with context parallelism, the padding mask is cut to the CP shard exactly once.

The data pipeline (twinkle ``InputProcessor.split_cp``) already cuts a dense 4-D attention mask on its query
and key axes with the same zigzag as ``input_ids``. ``HybridModel._get_padding_mask`` folded that mask into a
[B, S] padding mask and cut it AGAIN: the result was half the length of the CP-local hidden states (G43: a
crash under cp=2 with padded rows). Only a 2-D [B, S] mask arrives whole and still needs the cut.
"""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip('megatron.core')

import mcore_bridge.model.hybrid_model as hybrid_model  # noqa: E402
from mcore_bridge.model.hybrid_model import HybridModel  # noqa: E402


def _model(cp_size):
    return SimpleNamespace(
        config=SimpleNamespace(context_parallel_size=cp_size, tensor_model_parallel_size=1, sequence_parallel=False))


@pytest.fixture
def cuts(monkeypatch):
    """Record every CP cut and answer with the (zigzag-shaped) local half."""
    calls = []

    def split_cp_inputs(inputs, cu_seqlens, dim, *args, **kwargs):
        calls.append((tuple(inputs.shape), cu_seqlens, dim))
        return inputs[:, :inputs.shape[1] // 2]

    monkeypatch.setattr(hybrid_model, 'split_cp_inputs', split_cp_inputs)
    return calls


def _dense_mask(batch=2, seq=8):
    """A [B, 1, S, S] mask in the dense convention (``True`` = not attendable): the last ``seq // 4`` key
    positions of every row are padding."""
    mask = torch.zeros(batch, 1, seq, seq, dtype=torch.bool)
    mask[:, :, :, seq - seq // 4:] = True
    return mask


@pytest.mark.parametrize('cp_size', [1, 2])
def test_dense_mask_is_not_cut_twice(cuts, cp_size):
    """M01-1: a dense 4-D mask is CP-local already; the padding mask folded from it must line up with the local
    hidden states as is.

    Kills: the second cut (the mask comes back half as long as the hidden states). Reverse: restore the
    unconditional ``split_cp_inputs(padding_mask, None, 1)`` -> ``cuts`` has one entry and the length is 4.
    """
    padding_mask = HybridModel._get_padding_mask(_model(cp_size), _dense_mask())
    assert padding_mask.shape == (2, 8)  # one entry per LOCAL sequence position
    expected = torch.zeros(2, 8, dtype=torch.bool)
    expected[:, 6:] = True  # a key position no row may attend to is padding
    assert torch.equal(padding_mask, expected)
    assert cuts == []


def test_2d_mask_is_cut_to_the_cp_shard(cuts):
    """Only a 2-D [B, S] mask (``True`` = a real token) arrives whole, so it is the one shape that still takes
    the cut."""
    mask = torch.ones(2, 8, dtype=torch.bool)
    mask[:, 2:] = False
    padding_mask = HybridModel._get_padding_mask(_model(2), mask)
    assert cuts == [((2, 8), None, 1)]
    assert padding_mask.shape == (2, 4)
    assert padding_mask.tolist() == [[False, False, True, True]] * 2


def test_mask_forms_without_a_cut(cuts):
    """The unwrapping and the empty cases are unchanged: a dict mask folds to its dense entry, ``None`` stays."""
    assert HybridModel._get_padding_mask(_model(2), None) is None
    assert torch.equal(HybridModel._get_padding_mask(_model(2), {'full_attention': _dense_mask()}),
                       HybridModel._get_padding_mask(_model(2), _dense_mask()))
    assert cuts == []
