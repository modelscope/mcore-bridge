# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
from types import SimpleNamespace

from mcore_bridge.tuners import patcher
from mcore_bridge.tuners.patcher import dispatch_megatron


class _FakeBaseLayer:
    pass


class _CapturingLora:

    def __init__(self, base_layer, adapter_name, **kwargs):
        self.base_layer = base_layer
        self.adapter_name = adapter_name
        self.kwargs = kwargs


@pytest.fixture
def fake_target(monkeypatch):
    # Avoid constructing a real TransformerEngine layer: dispatch only needs
    # isinstance() to match and a lora_cls to instantiate.
    monkeypatch.setattr(patcher, 'TELinear', _FakeBaseLayer)
    target = _FakeBaseLayer()
    target.lora_cls = _CapturingLora
    return target


def _lora_config():
    return SimpleNamespace(
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        fan_in_fan_out=True,
        init_lora_weights=False,
        use_rslora=True,
        use_dora=True,
        lora_bias=True,
    )


def test_dispatch_megatron_forwards_config_fields(fake_target):
    # peft >= 0.19 call shape: the LoraConfig arrives as config=, alongside the
    # per-target r/lora_alpha resolved from rank_pattern/alpha_pattern.
    module = dispatch_megatron(
        fake_target,
        'default',
        config=_lora_config(),
        r=4,
        lora_alpha=8,
        lora_dropout=0.25,
        target_name='q_proj',
    )
    assert module.base_layer is fake_target
    assert module.adapter_name == 'default'
    assert module.kwargs == {
        'r': 4,
        'lora_alpha': 8,
        'lora_dropout': 0.25,
        'target_name': 'q_proj',
        'fan_in_fan_out': True,
        'init_lora_weights': False,
        'use_rslora': True,
        'use_dora': True,
        'lora_bias': True,
    }


def test_dispatch_megatron_forwards_legacy_lora_config(fake_target):
    # peft < 0.19 passes the same config as lora_config= instead.
    module = dispatch_megatron(fake_target, 'default', lora_config=_lora_config())
    assert module.kwargs == {
        'r': 8,
        'lora_alpha': 16,
        'lora_dropout': 0.1,
        'fan_in_fan_out': True,
        'init_lora_weights': False,
        'use_rslora': True,
        'use_dora': True,
        'lora_bias': True,
    }


def test_dispatch_megatron_without_config_is_unchanged(fake_target):
    module = dispatch_megatron(fake_target, 'default', r=4, lora_alpha=8)
    assert module.kwargs == {'r': 4, 'lora_alpha': 8}
