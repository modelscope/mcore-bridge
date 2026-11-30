# Copyright (c) ModelScope Contributors. All rights reserved.
"""F18 / R-14: an expert carrying lora_A but no lora_B must fail loudly, not StopIteration.

review2_20261128/report.md R-14 (confirmed review2 confirm/CONFIRM_REPORT.md:93): the expert
branch of ``GPTBridge._set_mlp_state`` did ``reference = next(iter(member_b.values()))`` with no
empty-set guard -- an expert with only lora_A crashed with a bare StopIteration.

U5c_report.md R-14 (ut_gap_20261129): the fix at gpt_bridge.py:1072-1076 raises ValueError, but
that raise is UNREACHABLE -- the unpaired-member guard at :1030-1034 fires first. The oracle is
Python semantics of the extracted function, not the guard's location:

  AST-extract ``_set_mlp_state``; hf_state_dict carries expert 1's ``lora_A`` without ``lora_B``
  -> ValueError whose message contains 'lora_B'; add the missing ``lora_B`` -> no raise.

Reverse control: restore the pre-fix state (BOTH guards removed -- they are redundant, either one
alone still satisfies the oracle) -> bare StopIteration from ``next(iter(...))`` -> RED.
"""
import ast
import re
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest
import torch

SRC = Path(__file__).resolve().parents[1] / 'src' / 'mcore_bridge' / 'bridge' / 'gpt_bridge.py'


class _LoraParallelLinearStub:
    """The isinstance sentinel the extracted body checks against (AST extraction, per the row)."""


def _extract_set_mlp_state():
    tree = ast.parse(SRC.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'GPTBridge')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_set_mlp_state')
    source = textwrap.dedent(ast.get_source_segment(SRC.read_text(), fn))
    namespace = {'re': re, 'torch': torch, 'Optional': Optional,
                 'LoraParallelLinear': _LoraParallelLinearStub,
                 'logger': SimpleNamespace(warning_once=lambda *a, **k: None)}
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
        _remove_prefix=lambda d, prefix: {k[len(prefix):] if k.startswith(prefix) else k: v
                                          for k, v in d.items()},
        _get_need_transpose=lambda: False,
        _set_weight=_set_weight,
    )


def _mg_mlp():
    weights = {part: SimpleNamespace(weight0=torch.zeros(4, 2), weight1=torch.zeros(4, 2))
               for part in ('lora_A', 'lora_B')}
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
    """The row's second half: supply expert 1's lora_B (up_proj zero-filled) -> no raise."""
    fn = _extract_set_mlp_state()
    calls = []
    state = _paired_state()
    # expert 1 keeps only gate_proj; up_proj's B is absent and must zero-fill, not crash.
    del state['1.up_proj.lora_A.weight']
    del state['1.up_proj.lora_B.weight']
    fn(_bridge(calls), _mg_mlp(), state, '', 0, True, ep_rank=0)
    assert 'linear_fc1.lora_B.default.weight' in calls


def test_unpaired_guard_precedes_the_expert_guard():
    """U5c's finding, measured: the :1030-1034 unpaired guard fires before the per-expert
    :1072-1076 raise can be reached -- the refusal names the MEMBER, not the expert index."""
    fn = _extract_set_mlp_state()
    state = {'1.gate_proj.lora_A.weight': _lazy(torch.ones(2, 4))}
    with pytest.raises(ValueError) as excinfo:
        fn(_bridge([]), _mg_mlp(), state, '', 0, True, ep_rank=0)
    assert 'only one of lora_A/lora_B' in str(excinfo.value)


def test_every_expert_has_a_but_one_lacks_b_is_refused():
    """The original R-14 shape: all experts carry lora_A (so the per-expert loop reaches the
    empty member_b), expert 1 has no lora_B. Pre-fix this was a bare StopIteration from
    ``next(iter(member_b.values()))``; now it must be a ValueError naming lora_B."""
    fn = _extract_set_mlp_state()
    state = {
        '0.gate_proj.lora_A.weight': _lazy(torch.ones(2, 4)),
        '0.gate_proj.lora_B.weight': _lazy(torch.ones(4, 2)),
        '1.gate_proj.lora_A.weight': _lazy(torch.ones(2, 4)),
    }
    with pytest.raises(ValueError, match='lora_B'):
        fn(_bridge([]), _mg_mlp(), state, '', 0, True, ep_rank=0)