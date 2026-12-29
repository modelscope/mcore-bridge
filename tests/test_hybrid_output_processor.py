# Copyright (c) ModelScope Contributors. All rights reserved.
"""HybridModel output_processor hook survives both megatron-core 0.21 and older releases."""
import inspect
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

pytest.importorskip('megatron.core')

import mcore_bridge.model.hybrid_model as hybrid_model  # noqa: E402
from megatron.core.models.hybrid.hybrid_model import HybridModel as McoreHybridModel  # noqa: E402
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


def _stub_model(post_process=True):
    model = object.__new__(HybridModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        context_parallel_size=1,
        tensor_model_parallel_size=1,
        sequence_parallel=False,
        mtp_num_layers=0)
    model.post_process = post_process
    model.share_embeddings_and_output_weights = False
    model.decoder = _Decoder()
    model.output_layer = _FailOutputLayer()
    model.compute_language_model_loss = lambda labels, logits: None
    model._scale_logits = lambda logits: logits
    model.mtp_process = False
    return model


def test_bridge_forward_declares_output_processor_hook():
    assert 'output_processor' in inspect.signature(HybridModel.forward).parameters
    assert 'output_processor_context' in inspect.signature(HybridModel.forward).parameters


def test_native_upstream_hook_passthrough(monkeypatch):
    calls = {}

    def fake_forward(self, input_ids, position_ids, attention_mask, *args, packed_seq_params=None, padding_mask=None,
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
        output_processor=callback,
        output_processor_context=context)
    assert result == 'sentinel'
    assert calls['output_processor'] is callback
    assert calls['output_processor_context'] is context


def _fake_legacy_forward(self,
                         input_ids,
                         position_ids,
                         attention_mask,
                         decoder_input=None,
                         labels=None,
                         inference_context=None,
                         runtime_gather_output=None,
                         *,
                         inference_params=None,
                         loss_mask=None,
                         packed_seq_params=None,
                         padding_mask=None):
    hidden = self.decoder(
        hidden_states=decoder_input,
        attention_mask=attention_mask,
        packed_seq_params=packed_seq_params,
        padding_mask=padding_mask)
    logits, _ = self.output_layer(hidden, weight=None, runtime_gather_output=runtime_gather_output)
    return logits


def test_legacy_upstream_hook_intercepts_decoder(monkeypatch):
    monkeypatch.setattr(hybrid_model, '_UPSTREAM_HAS_OUTPUT_PROCESSOR', False)
    monkeypatch.setattr(McoreHybridModel, 'forward', _fake_legacy_forward)
    model = _stub_model()
    decoder_input = torch.randn(3, 2, 4, requires_grad=True)
    seen = {}

    def callback(*, hidden_states, output_layer, output_weight, labels, loss_mask, input_ids, position_ids,
                 attention_mask, decoder_input, inference_context, packed_seq_params, runtime_gather_output, context,
                 compute_language_model_loss, scale_logits, config, **kwargs):
        seen.update(
            hidden_states=hidden_states,
            output_layer=output_layer,
            output_weight=output_weight,
            labels=labels,
            loss_mask=loss_mask,
            context=context,
            config=config)
        return hidden_states.transpose(0, 1).contiguous()

    context = object()
    output = HybridModel.forward(
        model,
        torch.zeros(2, 3, dtype=torch.long),
        torch.zeros(2, 3, dtype=torch.long),
        None,
        decoder_input,
        packed_seq_params=object(),
        output_processor=callback,
        output_processor_context=context)
    assert seen['labels'] is None
    assert seen['output_weight'] is None
    assert seen['output_layer'] is model.output_layer
    assert seen['context'] is context
    assert seen['config'] is model.config
    torch.testing.assert_close(output, (decoder_input * 2).transpose(0, 1).contiguous())
    output.sum().backward()
    torch.testing.assert_close(decoder_input.grad, torch.full_like(decoder_input, 2.0))


def test_legacy_upstream_hook_rejects_mtp(monkeypatch):
    monkeypatch.setattr(hybrid_model, '_UPSTREAM_HAS_OUTPUT_PROCESSOR', False)
    monkeypatch.setattr(McoreHybridModel, 'forward', _fake_legacy_forward)
    model = _stub_model()
    model.config.mtp_num_layers = 1
    with pytest.raises(NotImplementedError, match='MTP'):
        HybridModel.forward(
            model,
            torch.zeros(2, 3, dtype=torch.long),
            torch.zeros(2, 3, dtype=torch.long),
            None,
            torch.randn(3, 2, 4),
            packed_seq_params=object(),
            output_processor=lambda **kwargs: None)
