# Copyright (c) ModelScope Contributors. All rights reserved.
"""HybridModel output_processor hook requires megatron-core >= 0.21."""
import inspect
import pytest
import torch
import torch.nn as nn
from types import SimpleNamespace

pytest.importorskip('megatron.core')

from megatron.core.models.hybrid.hybrid_model import HybridModel as McoreHybridModel  # noqa: E402

import mcore_bridge.model.hybrid_model as hybrid_model  # noqa: E402
from mcore_bridge.model.hybrid_model import HybridModel  # noqa: E402


class _Decoder(nn.Module):

    def forward(self, hidden_states, **kwargs):
        return hidden_states * 2


class _FailOutputLayer(nn.Module):

    def __init__(self, hidden=4, vocab=5):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(vocab, hidden))

    def forward(self, *args, **kwargs):
        raise AssertionError('output_layer must be skipped when output_processor is set')


def _stub_model():
    model = object.__new__(HybridModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        context_parallel_size=1, tensor_model_parallel_size=1, sequence_parallel=False, mtp_num_layers=0)
    model.post_process = True
    model.share_embeddings_and_output_weights = False
    model.decoder = _Decoder()
    model.output_layer = _FailOutputLayer()
    model.compute_language_model_loss = lambda labels, logits: None
    model._scale_logits = lambda logits: logits
    model.mtp_process = False
    return model


def test_bridge_forward_declares_output_processor_hook():
    params = inspect.signature(HybridModel.forward).parameters
    assert 'output_processor' in params
    assert 'output_processor_context' in params
    assert HybridModel.supports_output_processor is hybrid_model._UPSTREAM_HAS_OUTPUT_PROCESSOR


def test_native_upstream_hook_passthrough(monkeypatch):
    calls = {}

    def fake_forward(self,
                     input_ids,
                     position_ids,
                     attention_mask,
                     *args,
                     packed_seq_params=None,
                     padding_mask=None,
                     **kwargs):
        calls.update(kwargs)
        return 'sentinel'

    monkeypatch.setattr(hybrid_model, '_UPSTREAM_HAS_OUTPUT_PROCESSOR', True)
    monkeypatch.setattr(McoreHybridModel, 'forward', fake_forward)
    model = _stub_model()
    callback = object()
    context = object()
    result = HybridModel.forward(
        model,
        torch.zeros(2, 3, dtype=torch.long),
        torch.zeros(2, 3, dtype=torch.long),
        None,
        packed_seq_params=object(),
        compute_mtp_loss=False,
        output_processor=callback,
        output_processor_context=context)
    assert result == 'sentinel'
    assert calls['compute_mtp_loss'] is False
    assert calls['output_processor'] is callback
    assert calls['output_processor_context'] is context


def test_old_upstream_without_hook_fails_loudly(monkeypatch):
    monkeypatch.setattr(hybrid_model, '_UPSTREAM_HAS_OUTPUT_PROCESSOR', False)
    model = _stub_model()
    with pytest.raises(NotImplementedError, match='megatron-core >= 0.21'):
        HybridModel.forward(
            model,
            torch.zeros(2, 3, dtype=torch.long),
            torch.zeros(2, 3, dtype=torch.long),
            None,
            packed_seq_params=object(),
            output_processor=lambda **kwargs: None)
