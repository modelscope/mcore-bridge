# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

from mcore_bridge.bridge.gpt_bridge import GPTBridge


class _FakeBridge(GPTBridge):

    def __init__(self, *, task_type='causal_lm', untie_embeddings_and_output_weights=True, is_multimodal=False):
        self.config = SimpleNamespace(
            task_type=task_type,
            untie_embeddings_and_output_weights=untie_embeddings_and_output_weights,
            init_method=lambda tensor: tensor,
        )
        self.is_multimodal = is_multimodal
        self.calls = []

    def _set_state_dict(self, mg_module, mg_key, hf_state_dict, hf_key, to_mcore):
        self.calls.append((mg_key, hf_key, to_mcore))
        if not to_mcore:
            hf_state_dict[hf_key] = f'exported:{mg_key}'

    def _set_final_layernorm(self, lm_model, hf_state_dict, to_mcore):
        pass


def _fake_model(weight='w'):
    return SimpleNamespace(output_layer=SimpleNamespace(weight=weight))


def test_untied_causal_lm_loads_and_exports_lm_head():
    bridge = _FakeBridge(task_type='causal_lm', untie_embeddings_and_output_weights=True)
    model = _fake_model()

    hf_state = {'model.embed_tokens.weight': 'embed', 'lm_head.weight': 'lm_head'}
    bridge._convert_post_process(model, hf_state, '', to_mcore=True)
    assert bridge.calls == [('output_layer.weight', 'lm_head.weight', True)]

    bridge.calls.clear()
    exported = bridge._convert_post_process(model, {}, '', to_mcore=False)
    assert bridge.calls == [('output_layer.weight', 'lm_head.weight', False)]
    assert exported == {'lm_head.weight': 'exported:output_layer.weight'}


def test_untied_causal_lm_skips_missing_lm_head_on_load():
    """PEFT/adapter checkpoints without lm_head.weight must not fail during to_mcore load."""
    bridge = _FakeBridge(task_type='causal_lm', untie_embeddings_and_output_weights=True)
    model = _fake_model()

    bridge._convert_post_process(model, {'model.embed_tokens.weight': 'embed'}, '', to_mcore=True)
    assert bridge.calls == []


def test_tied_causal_lm_loads_embed_and_omits_lm_head_on_export():
    bridge = _FakeBridge(task_type='causal_lm', untie_embeddings_and_output_weights=False)
    model = _fake_model()

    hf_state = {'model.embed_tokens.weight': 'embed'}
    bridge._convert_post_process(model, hf_state, '', to_mcore=True)
    assert bridge.calls == [('output_layer.weight', 'model.embed_tokens.weight', True)]

    bridge.calls.clear()
    exported = bridge._convert_post_process(model, {}, '', to_mcore=False)
    assert bridge.calls == []
    assert exported == {}


def test_seq_cls_preserves_score_head_behavior():
    bridge = _FakeBridge(task_type='seq_cls', untie_embeddings_and_output_weights=True)
    model = _fake_model()

    bridge._convert_post_process(model, {'score.weight': 'score'}, '', to_mcore=True)
    assert bridge.calls == [('output_layer.weight', 'score.weight', True)]

    bridge.calls.clear()
    exported = bridge._convert_post_process(model, {}, '', to_mcore=False)
    assert bridge.calls == [('output_layer.weight', 'score.weight', False)]
    assert exported == {'score.weight': 'exported:output_layer.weight'}
