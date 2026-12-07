"""Per-expert LoRA factors: collection, export, and the stacked `w13`/`w2` adapter layout.

peft wraps `linear_fc1`/`linear_fc2` per expert; export stacks the local factors into
`[E, r, H]` / `[E, 2I, r]` / `[E, r, I]` / `[E, H, r]` per layer (96 keys for 24 layers).
"""
import re
from dataclasses import dataclass

import torch

# --- stacked export / import of expert adapters (fused w13/w2 families) ---

LAYER_MARKER = '.layers.'
# Expert keys must live in the same namespace as the attention adapters written by the base
# bridge (`base_model.model.model.language_model.layers.{i}...`). Reads accept any prefix
# (they parse by `LAYER_MARKER`) so adapters written by older builds still load.
DEFAULT_KEY_PREFIX = 'base_model.model.model.language_model'
EXPERT_KEY_RE = re.compile(r'\.layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight\.lora_([AB])\.weight$')

PER_EXPERT_PATTERN = re.compile(r'\.mlp\.native\.experts\.linear_fc([12])\.lora_([AB])\.default\.weight(\d+)$')


@dataclass(frozen=True)
class ExpertAdapter:
    """One layer's expert factors, already collected into global order.

    Every factor carries the expert dimension: `w13_a [E, r, H]`, `w13_b [E, 2I, r]`,
    `w2_a [E, r, I]`, `w2_b [E, H, r]`.
    """

    layer: int
    w13_a: torch.Tensor
    w13_b: torch.Tensor
    w2_a: torch.Tensor
    w2_b: torch.Tensor

    def check(self, num_experts):
        for name in ('w13_a', 'w13_b', 'w2_a', 'w2_b'):
            tensor = getattr(self, name)
            if tensor.dim() != 3 or tensor.shape[0] != num_experts:
                raise ValueError(f'layer {self.layer} {name}: expected [E={num_experts}, ...], got '
                                 f'{tuple(tensor.shape)}. Adapters written before the per-expert layout '
                                 '(2-D shared factors) are not supported; re-export the adapter.')
        if self.w13_a.shape[1] != self.w13_b.shape[-1] or self.w2_b.shape[-1] != self.w2_a.shape[1]:
            raise ValueError(f'layer {self.layer}: rank mismatch between outer and inner factors')
        return self


def scatter_by_global_id(stacked, local_ids, num_experts):
    """Inverse of `gather_by_global_id`: keep only this rank's expert rows.

    `stacked` is the `[E, ...]` tensor read from the adapter file; the returned dict is keyed by
    **global** expert id, ready to be copied into the local `lora_B.{i}` / `lora_A.{i}` parameters.
    """
    if stacked.shape[0] != num_experts:
        raise ValueError(f'stacked adapter holds {stacked.shape[0]} experts, expected {num_experts}')
    ids = sorted(int(expert_id) for expert_id in local_ids)
    if len(set(ids)) != len(ids):
        raise ValueError(f'duplicate local expert ids: {ids}')
    if ids and (ids[0] < 0 or ids[-1] >= num_experts):
        raise ValueError(f'local expert ids out of range [0, {num_experts}): {ids[:4]}...{ids[-1]}')
    return {expert_id: stacked[expert_id].clone() for expert_id in ids}


ATTENTION_TARGETS = ('self_attn.q_proj.linear', 'self_attn.k_proj.linear', 'self_attn.v_proj.linear',
                     'self_attn.relative_position_bias.linear', 'self_attn.o_proj.gate_proj', 'self_attn.o_proj.linear')
EXPERT_TARGETS = ('mlp.experts.w13', 'mlp.experts.w2')


def check_replicated(tensors, name):
    """Assert a factor that every rank holds a copy of is bitwise identical across ranks."""
    if not tensors:
        raise ValueError(f'{name}: no tensors to compare')
    reference = tensors[0]
    for rank, tensor in enumerate(tensors[1:], start=1):
        if tensor.shape != reference.shape or not torch.equal(tensor, reference):
            raise ValueError(f'{name}: rank {rank} copy differs from rank 0; replicas must be bitwise '
                             'identical (an optimizer that updates only some ranks would be masked here)')
    return reference


def check_export_dtype(state, dtype):
    """The adapter file must use the same dtype as the attention adapter (fp32 today)."""
    wrong = {key: tensor.dtype for key, tensor in state.items() if tensor.dtype != dtype}
    if wrong:
        sample = dict(list(wrong.items())[:3])
        raise ValueError(f'expert adapter tensors must be {dtype}, got {sample}')
    return state


def export_keys(layer: int, prefix=DEFAULT_KEY_PREFIX):
    return {
        'w13_a': f'{prefix}.layers.{layer}.mlp.experts.w13_weight.lora_A.weight',
        'w13_b': f'{prefix}.layers.{layer}.mlp.experts.w13_weight.lora_B.weight',
        'w2_a': f'{prefix}.layers.{layer}.mlp.experts.w2_weight.lora_A.weight',
        'w2_b': f'{prefix}.layers.{layer}.mlp.experts.w2_weight.lora_B.weight',
    }


def _interleave_w13(tensor, to_ckpt: bool):
    """mcore `[gate; up]` blocks <-> checkpoint's interleaved `[g0, u0, g1, u1, ...]` rows."""
    experts, rows, rank = tensor.shape
    if to_ckpt:
        return tensor.reshape(experts, 2, rows // 2, rank).transpose(1, 2).reshape(experts, rows, rank)
    return tensor.reshape(experts, rows // 2, 2, rank).transpose(1, 2).reshape(experts, rows, rank)


def to_hf_state(layers, num_experts, prefix=DEFAULT_KEY_PREFIX, permute_w13=True):
    """`{layer: ExpertAdapter}` -> `{hf_key: tensor}` (96 keys for 24 layers)."""
    state = {}
    for layer, adapter in sorted(layers.items()):
        adapter.check(num_experts)
        keys = export_keys(layer, prefix)
        state[keys['w13_a']] = adapter.w13_a.clone()
        w13_b = adapter.w13_b.clone()
        state[keys['w13_b']] = _interleave_w13(w13_b, True) if permute_w13 else w13_b
        state[keys['w2_a']] = adapter.w2_a.clone()
        state[keys['w2_b']] = adapter.w2_b.clone()
    return state


def from_hf_state(state, num_experts, prefix=DEFAULT_KEY_PREFIX, permute_w13=True):
    """Inverse of `to_hf_state`; returns `{layer: ExpertAdapter}` and rejects stray keys."""
    layers = {}
    for key, tensor in state.items():
        if '.mlp.experts.' not in key:
            continue
        match = EXPERT_KEY_RE.search(key)
        if match is None:
            raise ValueError(f'unexpected expert adapter key {key}')
        layer, family, which = int(match.group(1)), match.group(2), match.group(3).lower()
        slots = layers.setdefault(layer, {})
        slots[f'{family}_{which}'] = tensor
    result = {}
    for layer, slots in layers.items():
        missing = {'w13_a', 'w13_b', 'w2_a', 'w2_b'} - set(slots)
        if missing:
            raise ValueError(f'layer {layer} is missing expert adapter tensors: {sorted(missing)}')
        w13_b = slots['w13_b']
        result[layer] = ExpertAdapter(
            layer=layer,
            w13_a=slots['w13_a'],
            w13_b=_interleave_w13(w13_b, False) if permute_w13 else w13_b,
            w2_a=slots['w2_a'],
            w2_b=slots['w2_b']).check(num_experts)
    return result
