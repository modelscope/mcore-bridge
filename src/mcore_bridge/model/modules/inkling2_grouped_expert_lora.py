"""Per-expert LoRA factors: collection, export, and the stacked `w13`/`w2` adapter layout.

peft wraps `linear_fc1`/`linear_fc2` per expert; export stacks the local factors into
`[E, r, H]` / `[E, 2I, r]` / `[E, r, I]` / `[E, H, r]` per layer (96 keys for 24 layers).
"""
import math
import re
import torch
import torch.nn as nn
from dataclasses import dataclass


def per_layer_tensor_count(num_experts: int) -> int:
    """fc1 + fc2 = `2 * E + 2`; 24 layers x 128 experts = 6192 tensors."""
    return 2 * (num_experts + 1)


# --- stacked export / import of expert adapters (fused w13/w2 families) ---

LAYER_MARKER = '.decoder.layers.'
FAMILIES = ('w13', 'w2')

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


def collect_per_expert_adapters(named_parameters, local_expert_ids_by_layer, num_experts, prefix='language_model'):
    """Gather peft's per-expert factors into `{layer: ExpertAdapter}`.

    `local_expert_ids_by_layer[layer]` lists the global ids in local order (slot i is `weight{i}`).
    """
    buckets = {}
    for name, tensor in named_parameters:
        match = PER_EXPERT_PATTERN.search(name)
        if match is None:
            continue
        layer = int(name.split('.decoder.layers.')[1].split('.')[0])
        family = 'w13' if match.group(1) == '1' else 'w2'
        which = match.group(2).lower()
        slot = f'{family}_{which}'
        local_index = int(match.group(3))
        buckets.setdefault(layer, {}).setdefault(slot, {})[local_index] = tensor.detach().float()
    result = {}
    for layer, slots in buckets.items():
        local_ids = list(local_expert_ids_by_layer[layer])
        if set(slots) != {'w13_a', 'w13_b', 'w2_a', 'w2_b'}:
            raise ValueError(f'layer {layer}: incomplete per-expert adapter, found {sorted(slots)}')
        merged = {}
        for slot, by_index in slots.items():
            if sorted(by_index) != list(range(len(local_ids))):
                raise ValueError(f'layer {layer} {slot}: expected local experts 0..{len(local_ids) - 1}, '
                                 f'got {sorted(by_index)[:4]}')
            merged[slot] = gather_by_global_id([{
                expert_id: by_index[index]
                for index, expert_id in enumerate(local_ids)
            }])
        result[layer] = ExpertAdapter(layer=layer, **merged).check(num_experts)
    return result


def gather_by_global_id(chunks):
    """Scatter per-rank `{global_id: tensor}` maps into one `[E, ...]` tensor in id order.

    Every id in `range(E)` must appear exactly once across the ranks; a gap or a duplicate is a
    sharding bug that would silently misalign the adapter, so it fails here.
    """
    merged = {}
    for chunk in chunks:
        for expert_id, tensor in chunk.items():
            if expert_id in merged:
                raise ValueError(f'global expert id {expert_id} appears on more than one rank')
            merged[expert_id] = tensor
    ids = sorted(merged)
    if ids != list(range(len(ids))):
        missing = sorted(set(range(max(ids) + 1)) - set(ids))
        raise ValueError(f'global expert ids are not contiguous: missing {missing[:8]}')
    return torch.stack([merged[expert_id] for expert_id in ids], dim=0)


def check_shard_partition(local_ids_per_rank, num_experts):
    """Assert that the per-rank expert id sets partition `range(num_experts)`.

    Under EP>1 the adapter file holds `[E, ...]`, so every rank must take a **disjoint** slice and
    the union must cover every expert. A duplicated id means two ranks silently load the same
    experts (the same failure shape as the `position_ids` incident), a gap means some expert never
    receives its adapter.
    """
    seen = {}
    for rank, ids in enumerate(local_ids_per_rank):
        for expert_id in ids:
            if expert_id in seen:
                raise ValueError(f'global expert id {expert_id} assigned to ranks {seen[expert_id]} and {rank}')
            seen[expert_id] = rank
    expected = set(range(num_experts))
    missing = sorted(expected - set(seen))
    extra = sorted(set(seen) - expected)
    if missing or extra:
        raise ValueError(f'expert shard partition is incomplete: missing {missing[:8]}, out of range {extra[:8]}')
    return {rank: sorted(ids) for rank, ids in enumerate(local_ids_per_rank)}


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
ATTENTION_KEY_COUNT = 288  # 24 layers x 6 projections x (A, B)
EXPERTS_PER_LAYER = 4  # w13.A, w13.B, w2.A, w2.B


def expected_key_count(num_layers, expert_lora):
    """384 with expert LoRA (288 attention + 96 expert), 288 without."""
    return ATTENTION_KEY_COUNT + (num_layers * EXPERTS_PER_LAYER if expert_lora else 0)


def expected_targets(expert_lora):
    """Eight targets with expert LoRA, six without; the expert entries are the fused families."""
    return list(ATTENTION_TARGETS) + (list(EXPERT_TARGETS) if expert_lora else [])


def canonical_target(target):
    """Map a module path or CLI name to the canonical adapter target name."""
    target = target.rstrip('.')
    for marker in ('.self_attn.', '.mlp.'):
        if marker in target:
            target = marker[1:] + target.split(marker, 1)[1]
            break
    if target.startswith(('mlp.native.experts.linear_fc1', 'mlp.experts.w13')):
        return 'mlp.experts.w13'
    if target.startswith(('mlp.native.experts.linear_fc2', 'mlp.experts.w2')):
        return 'mlp.experts.w2'
    if target.startswith('self_attn.'):
        for known in ('q_proj', 'k_proj', 'v_proj', 'relative_position_bias'):
            if target.startswith(f'self_attn.{known}'):
                return f'self_attn.{known}.linear'
        if target.startswith('self_attn.o_proj.gate_proj'):
            return 'self_attn.o_proj.gate_proj'
        if target.startswith('self_attn.o_proj'):
            return 'self_attn.o_proj.linear'
    return target


def inkling_peft_module_paths(model, targets, expert_lora=True):
    """Translate requested targets (canonical or CLI spelling) into real module paths."""
    enumerated = inkling_peft_target_list(model, expert_lora=expert_lora)
    resolved = []
    for target in targets:
        canonical = canonical_target(target)
        if canonical in ('mlp.experts.w13', 'mlp.experts.w2'):
            suffix = '.experts.linear_fc1' if canonical.endswith('w13') else '.experts.linear_fc2'
            matches = [path for path in enumerated if any(v.endswith(suffix) for v in _variants(path))]
        else:
            matches = [path for path in enumerated if any(v.endswith(canonical) for v in _variants(path))]
        if not matches:
            raise ValueError(f'target {target!r} matches no module in this model; '
                             f'supported targets: {INKLING_PEFT_TARGETS}')
        resolved.extend(matches)
    return resolved


def check_target_config(target_modules):
    """Reject the pre-stacked contract (`w1`/`w3`) instead of half-loading an old adapter."""
    target_modules = [canonical_target(target) for target in target_modules]
    stale = [target for target in target_modules if target.endswith(('w1', 'w3'))]
    if stale:
        raise ValueError(f'adapter_config.json lists {stale}, which belongs to the per-expert contract; this build '
                         'exports/loads expert adapters as fused `mlp.experts.w13` / `mlp.experts.w2` (stacked). '
                         'Re-export the adapter with this version, or use a build that matches the file.')
    unknown = [target for target in target_modules if target not in ATTENTION_TARGETS + EXPERT_TARGETS]
    if unknown:
        raise ValueError(f'unknown adapter target modules {unknown}; supported: '
                         f'{list(ATTENTION_TARGETS + EXPERT_TARGETS)}')
    return list(target_modules)


GROUPED_EXPERT_NAMES = ('mlp.experts.linear_fc1', 'mlp.experts.linear_fc2', 'mlp.experts.w1', 'mlp.experts.w3',
                        'mlp.experts.experts', 'mlp.experts.linear_fc1.linear', 'mlp.experts.linear_fc2.linear')


def resolve_target_modules(target_modules, expert_lora):
    """Expand `all-linear` ourselves and reject grouped/per-expert expert targets.

    peft's own `all-linear` would inject a factor per expert weight (6192 tensors, a different
    adapter contract). Inkling experts are fused (`w13`/`w2`), so `all-linear` means exactly
    `expected_targets(expert_lora)`.
    """
    targets = list(target_modules)
    if any(target == 'all-linear' for target in targets):
        if len(targets) > 1:
            raise ValueError('`all-linear` cannot be combined with explicit targets for Inkling; '
                             f'remove {[t for t in targets if t != "all-linear"]}.')
        return expected_targets(expert_lora)
    # Exact match or a dotted child: `mlp.experts.w13` must NOT match the grouped `w1` prefix.
    grouped = [
        target for target in targets
        if any(target == name or target.startswith(name + '.') for name in GROUPED_EXPERT_NAMES)
    ]
    if grouped:
        raise ValueError(f'{grouped} targets grouped/per-expert expert weights; Inkling adapters use the fused '
                         '`mlp.experts.w13` / `mlp.experts.w2` contract (one tensor with an expert dimension).')
    if expert_lora and not any(target in EXPERT_TARGETS for target in targets):
        raise ValueError('expert LoRA is enabled but the targets omit `mlp.experts.w13` / '
                         '`mlp.experts.w2`; use `all-linear` or list them explicitly.')
    if not expert_lora and any(target in EXPERT_TARGETS for target in targets):
        raise ValueError('`mlp.experts.w13` / `mlp.experts.w2` require expert LoRA; use '
                         '`all-linear` or drop those targets.')
    # Attention names pass through untouched: the CLI spells them with a `.linear` suffix that is
    # peft's module path, not the canonical name used in `adapter_config.json`.
    return targets


# LoRA is the wrong tool for these: at typical ranks the factor already spans a large share of the
# output dimension, and they are numerically sensitive gates / conv-kernel generators / per-head
# sink logits rather than feature projections. They stay frozen under LoRA; training them needs
# `modules_to_save` (not supported in this change set).
EXCLUDED_LORA_SUFFIXES = ('.self_attn.sink_proj', '.self_attn.k_proj.sconv', '.self_attn.v_proj.sconv',
                          '_message_gate.')
ATTENTION_LORA_SUFFIXES = ('.self_attn.q_proj.linear', '.self_attn.k_proj.linear', '.self_attn.v_proj.linear',
                           '.self_attn.o_proj.linear', '.self_attn.o_proj.gate_proj',
                           '.self_attn.relative_position_bias')
EXPERT_LORA_SUFFIXES = ('.experts.linear_fc1', '.experts.linear_fc2')


def _variants(name):
    """The path with 0..2 trailing `.linear` segments removed (wrapper + inner linear)."""
    variants = {name}
    trimmed = name
    for _ in range(2):
        if not trimmed.endswith('.linear'):
            break
        trimmed = trimmed[:-len('.linear')]
        variants.add(trimmed)
    return variants


def _matches(name, suffixes):
    """Match a module path, tolerating the `.linear` wrapper(s) around the real linear."""
    return any(variant.endswith(suffix) for variant in _variants(name) for suffix in suffixes)


def classify_inkling_module(name):
    """`attention` | `expert` | `excluded` | `other`, from the module path alone."""
    if _matches(name, EXCLUDED_LORA_SUFFIXES):
        return 'excluded'
    if _matches(name, EXPERT_LORA_SUFFIXES):
        return 'expert'
    if _matches(name, ATTENTION_LORA_SUFFIXES):
        return 'attention'
    return 'other'


def check_lora_targets_supported(targets):
    """Reject explicit requests for the excluded families instead of freezing them silently."""
    bad = [target for target in targets if any(suffix.strip('.') in target for suffix in EXCLUDED_LORA_SUFFIXES)]
    if bad:
        raise ValueError(f'{bad} is not supported as a LoRA target on Inkling: at typical ranks the factor already '
                         'spans a large part of the output dimension, and these are numerically sensitive gate / '
                         'conv-kernel / per-head sink parameters. They stay frozen under LoRA; training them needs '
                         '`modules_to_save` (planned, not in this change set).')
    return list(targets)


def inkling_peft_target_list(model, expert_lora):
    """Enumerate the module names peft may wrap: six attention projections per layer, plus the two
    grouped expert linears when expert LoRA is on. `all-linear` must never reach peft directly -
    it would also wrap sinks, conv-kernel generators and loop gates.
    """
    wanted = ('attention', 'expert') if expert_lora else ('attention', )
    targets = []
    for name, module in model.named_modules():
        # Grouped expert linears expose `weight0..N`, not `weight`.
        if not (hasattr(module, 'weight') or hasattr(module, 'weight0')):
            continue
        # `*TensorLinear` is the parallel wrapper around the real linear; peft wraps the inner one
        # (that is why the CLI spells these targets with a doubled `.linear`).
        if 'TensorLinear' in type(module).__name__:
            continue
        if classify_inkling_module(name) in wanted:
            targets.append(name)
    return targets


INKLING_PEFT_TARGETS = ('self_attn.q_proj.linear.linear', 'self_attn.k_proj.linear.linear',
                        'self_attn.v_proj.linear.linear', 'self_attn.relative_position_bias.linear.linear',
                        'self_attn.o_proj.gate_proj.linear', 'self_attn.o_proj.linear.linear')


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


def all_linear_targets():
    """Export-side target families: six attention projections plus the two expert ones."""
    return expected_targets(True)


def export_keys(layer: int, prefix='language_model'):
    return {
        'w13_a': f'{prefix}.decoder.layers.{layer}.mlp.experts.w13.lora_A.weight',
        'w13_b': f'{prefix}.decoder.layers.{layer}.mlp.experts.w13.lora_B.weight',
        'w2_a': f'{prefix}.decoder.layers.{layer}.mlp.experts.w2.lora_A.weight',
        'w2_b': f'{prefix}.decoder.layers.{layer}.mlp.experts.w2.lora_B.weight',
    }


def to_hf_state(layers, num_experts, prefix='language_model'):
    """`{layer: ExpertAdapter}` -> `{hf_key: tensor}` (96 keys for 24 layers)."""
    state = {}
    for layer, adapter in sorted(layers.items()):
        adapter.check(num_experts)
        keys = export_keys(layer, prefix)
        state[keys['w13_a']] = adapter.w13_a.clone()
        state[keys['w13_b']] = adapter.w13_b.clone()
        state[keys['w2_a']] = adapter.w2_a.clone()
        state[keys['w2_b']] = adapter.w2_b.clone()
    return state


def from_hf_state(state, num_experts, prefix='language_model'):
    """Inverse of `to_hf_state`; returns `{layer: ExpertAdapter}` and rejects stray keys."""
    layers = {}
    for key, tensor in state.items():
        if '.mlp.experts.' not in key:
            continue
        if key.split('.')[-1] != 'weight' or 'lora_' not in key:
            raise ValueError(f'unexpected expert adapter key {key}')
        layer = int(key.split(LAYER_MARKER)[1].split('.')[0])
        family = key.split('.mlp.experts.')[1].split('.')[0]
        which = 'a' if '.lora_A.' in key else 'b'
        if family not in FAMILIES:
            raise ValueError(f'unknown expert family {family!r} in {key}')
        slots = layers.setdefault(layer, {})
        slots[f'{family}_{which}'] = tensor
    result = {}
    for layer, slots in layers.items():
        missing = {'w13_a', 'w13_b', 'w2_a', 'w2_b'} - set(slots)
        if missing:
            raise ValueError(f'layer {layer} is missing expert adapter tensors: {sorted(missing)}')
        result[layer] = ExpertAdapter(
            layer=layer, w13_a=slots['w13_a'], w13_b=slots['w13_b'], w2_a=slots['w2_a'],
            w2_b=slots['w2_b']).check(num_experts)
    return result
