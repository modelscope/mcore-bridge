# Copyright (c) ModelScope Contributors. All rights reserved.
"""An expert carrying lora_A but no lora_B must raise ValueError naming lora_B, not StopIteration."""
import ast
import pytest
import re
import textwrap
import torch
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

SRC = Path(__file__).resolve().parents[1] / 'src' / 'mcore_bridge' / 'bridge' / 'gpt_bridge.py'


class _LoraParallelLinearStub:
    """The isinstance sentinel the extracted body checks against."""


def _extract_set_mlp_state():
    tree = ast.parse(SRC.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'GPTBridge')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_set_mlp_state')
    source = textwrap.dedent(ast.get_source_segment(SRC.read_text(), fn))
    namespace = {
        're': re,
        'torch': torch,
        'Optional': Optional,
        'LoraParallelLinear': _LoraParallelLinearStub,
        'logger': SimpleNamespace(warning_once=lambda *a, **k: None)
    }
    exec(compile(source, str(SRC), 'exec'), namespace)
    return namespace['_set_mlp_state']


def _lazy(tensor):
    return SimpleNamespace(load=lambda t=tensor: t)


def _bridge(set_weight_calls):

    def _set_weight(mg, hf, key, is_expert=False, hf_scale_inv=None):
        set_weight_calls.append(key)

    return SimpleNamespace(
        config=SimpleNamespace(num_moe_experts=2, add_bias_linear=False),
        ep_size=1,
        _adapter_name='default',
        _peft_format=True,
        _remove_prefix=lambda d, prefix: {
            k[len(prefix):] if k.startswith(prefix) else k: v
            for k, v in d.items()
        },
        _get_need_transpose=lambda: False,
        _set_weight=_set_weight,
    )


def _mg_mlp():
    weights = {
        part: SimpleNamespace(weight0=torch.zeros(4, 2), weight1=torch.zeros(4, 2))
        for part in ('lora_A', 'lora_B')
    }
    fc1 = _LoraParallelLinearStub()
    fc1.lora_A = {'default': SimpleNamespace(weight0=torch.zeros(2, 4), weight1=torch.zeros(2, 4))}
    fc1.lora_B = {'default': weights['lora_B']}
    return SimpleNamespace(linear_fc1=fc1, linear_fc2=object())


def _paired_state():
    """Both experts, both members, consistent A within each expert -- the legal adapter."""
    state = {}
    for expert in (0, 1):
        a = torch.ones(2, 4) * (expert + 1)
        for member in ('gate_proj', 'up_proj'):
            state[f'{expert}.{member}.lora_A.weight'] = _lazy(a.clone())
            state[f'{expert}.{member}.lora_B.weight'] = _lazy(torch.ones(4, 2))
    return state


def test_expert_lora_a_without_lora_b_raises_valueerror_naming_lora_b():
    fn = _extract_set_mlp_state()
    calls = []
    state = {'1.gate_proj.lora_A.weight': _lazy(torch.ones(2, 4))}
    with pytest.raises(ValueError, match='lora_B'):
        fn(_bridge(calls), _mg_mlp(), state, '', 0, True, ep_rank=0)
    assert calls == []  # nothing was written before the refusal


def test_paired_expert_lora_loads_without_raise():
    fn = _extract_set_mlp_state()
    calls = []
    fn(_bridge(calls), _mg_mlp(), _paired_state(), '', 0, True, ep_rank=0)
    assert 'linear_fc1.lora_A.default.weight' in calls
    assert 'linear_fc1.lora_B.default.weight' in calls


def test_adding_the_missing_lora_b_clears_the_refusal():
    """Supply expert 1's lora_B (up_proj zero-filled) -> no raise."""
    fn = _extract_set_mlp_state()
    calls = []
    state = _paired_state()
    # expert 1 keeps only gate_proj; up_proj's B is absent and must zero-fill, not crash.
    del state['1.up_proj.lora_A.weight']
    del state['1.up_proj.lora_B.weight']
    fn(_bridge(calls), _mg_mlp(), state, '', 0, True, ep_rank=0)
    assert 'linear_fc1.lora_B.default.weight' in calls


def test_unpaired_guard_precedes_the_expert_guard():
    """The unpaired-member guard fires before the per-expert raise; the refusal names the
    MEMBER, not the expert index."""
    fn = _extract_set_mlp_state()
    state = {'1.gate_proj.lora_A.weight': _lazy(torch.ones(2, 4))}
    with pytest.raises(ValueError) as excinfo:
        fn(_bridge([]), _mg_mlp(), state, '', 0, True, ep_rank=0)
    assert 'only one of lora_A/lora_B' in str(excinfo.value)


def test_every_expert_has_a_but_one_lacks_b_is_refused():
    """All experts carry lora_A but expert 1 has no lora_B: must raise ValueError naming
    lora_B, not a bare StopIteration."""
    fn = _extract_set_mlp_state()
    state = {
        '0.gate_proj.lora_A.weight': _lazy(torch.ones(2, 4)),
        '0.gate_proj.lora_B.weight': _lazy(torch.ones(4, 2)),
        '1.gate_proj.lora_A.weight': _lazy(torch.ones(2, 4)),
    }
    with pytest.raises(ValueError, match='lora_B'):
        fn(_bridge([]), _mg_mlp(), state, '', 0, True, ep_rank=0)


@pytest.mark.parametrize('declared, expected', [
    ({'gate_proj', 'linear_fc1', 'up_proj'}, 'gate_up_proj'),
    ({'model.layers.25.mlp.experts.gate_proj'}, 'gate_up_proj'),
    ({'gate_up_proj'}, 'gate_up_proj'),
    ({'down_proj'}, 'down_proj'),
])
def test_lone_fused_pair_resolves_from_the_declaration(declared, expected):
    """The exporter declares the fc1 HALF while _fold_split_gate_up writes the folded gate_up_proj
    key, so a gate_proj declaration must resolve the lone fused pair instead of refusing the save."""
    from mcore_bridge.utils.moe_lora_layout import _resolve_projection
    prefix = 'base_model.model.model.layers.25.mlp.experts'
    assert _resolve_projection(prefix, '', {''}, declared) == expected


def test_lone_fused_pair_without_any_projection_declaration_is_refused():
    from mcore_bridge.utils.moe_lora_layout import _resolve_projection
    with pytest.raises(ValueError, match='declare target_parameters'):
        _resolve_projection('base_model.model.model.layers.25.mlp.experts', '', {''}, {'linear_fc1'})
