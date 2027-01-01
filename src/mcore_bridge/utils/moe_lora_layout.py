import re
import torch
from typing import Dict, List, Tuple

# Per-expert packed MoE LoRA keys, e.g.
# ``base_model.model.model.layers.0.mlp.experts.7.gate_up_proj.lora_A.weight``.
_PACKED_EXPERT_LORA_RE = re.compile(r'^(?P<prefix>.+\.experts)\.(?P<index>\d+)\.'
                                    r'(?P<projection>gate_up_proj|gate_proj|up_proj|down_proj)\.'
                                    r'(?P<factor>lora_A|lora_B)\.weight$')
_PER_EXPERT_KEY_RE = re.compile(r'^(?P<prefix>.+\.experts)\.\d+\.')
_FUSED_EXPERT_LORA_RE = re.compile(r'^(?P<prefix>.+\.experts)(?:\.base_layer)?\.lora_(?P<factor>A|B)\.weight$')
_PROJECTIONS = ('gate_up_proj', 'down_proj')
_FACTORS = ('lora_A', 'lora_B')


def _wrapper_infix(projections) -> Dict[str, str]:
    """PEFT nests the down_proj wrapper around the gate_up_proj one, so only the INNER wrapper's keys
    carry ``.base_layer``. A lone adapted projection is outermost and carries none."""
    if len(projections) == 2:
        return {'gate_up_proj': '.base_layer', 'down_proj': ''}
    return {projection: '' for projection in projections}


def _resolve_projection(prefix: str, wrapper: str, wrappers, declared) -> str:
    """Which parameter a fused pair adapts. With both wrappers present the nesting rules it; with one,
    only a declaration can tell gate_up from down. ``declared`` accepts the adapter's fully qualified
    ``target_parameters`` entries or bare projection names."""
    if len(wrappers) == 2:
        return 'gate_up_proj' if wrapper == '.base_layer' else 'down_proj'
    relative = prefix[len('base_model.model.'):] if prefix.startswith('base_model.model.') else prefix
    declared = set(declared or ())

    def declares(projection):
        if projection in declared or f'{relative}.{projection}' in declared:
            return True
        # _fold_split_gate_up rewrites a declared gate_proj into the gate_up_proj spelling, so the
        # exporter's declaration can name the half while the key names the folded parameter.
        return projection == 'gate_up_proj' and ('gate_proj' in declared or f'{relative}.gate_proj' in declared)

    candidates = [p for p in _PROJECTIONS if declares(p)]
    if len(candidates) != 1:
        raise ValueError(f'fused MoE LoRA for {prefix} adapts a single projection, so its key does not say '
                         f'which one; declare target_parameters for it (got {sorted(declared)})')
    return candidates[0]


def has_packed_expert_lora(tensors: Dict[str, torch.Tensor]) -> bool:
    """Whether the adapter carries per-expert packed MoE LoRA tensors."""
    return any(_PACKED_EXPERT_LORA_RE.match(name) for name in tensors)


def has_fused_expert_lora(tensors: Dict[str, torch.Tensor]) -> bool:
    """Whether the adapter already carries the fused (3D) MoE LoRA layout."""
    return any(_FUSED_EXPERT_LORA_RE.match(name) for name in tensors)


def _fold_split_gate_up(tensors: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Rewrite per-expert ``gate_proj``/``up_proj`` LoRA into the ``gate_up_proj`` spelling.

    Some families name the two row halves of the packed fc1 separately while the HF base stores one
    ``gate_up_proj`` parameter. Megatron's fc1 has ONE lora_A shared by both halves, so the folded
    pair keeps that A and concatenates the B rows. Halves with different A cannot be expressed by
    one fused pair, so they are refused instead of silently dropping one half's delta.
    """
    groups: Dict[Tuple[str, str, str], Dict[int, str]] = {}
    for name in tensors:
        match = _PACKED_EXPERT_LORA_RE.match(name)
        if match is None or match['projection'] not in ('gate_proj', 'up_proj'):
            continue
        groups.setdefault((match['prefix'], match['projection'], match['factor']), {})[int(match['index'])] = name
    # No gate_proj anywhere means these experts are not the gated pair (nemotron_h keeps up/down).
    if not any(projection == 'gate_proj' for _, projection, _ in groups):
        return tensors

    folded = dict(tensors)
    for prefix in sorted({key[0] for key in groups}):
        members = {
            (projection, factor): found
            for (owner, projection, factor), found in groups.items() if owner == prefix
        }
        if not any(projection == 'gate_proj' for projection, _ in members):
            continue
        experts = sorted({index for found in members.values() for index in found})
        if experts != list(range(len(experts))):
            raise ValueError(f'MoE LoRA for {prefix} must cover experts 0..{len(experts) - 1}, got {experts[:8]}')
        for index in experts:
            a_names = [
                members[(projection, 'lora_A')][index] for projection in ('gate_proj', 'up_proj')
                if (projection, 'lora_A') in members and index in members[(projection, 'lora_A')]
            ]
            if not a_names:
                raise ValueError(f'MoE LoRA for {prefix} expert {index} carries lora_B but no lora_A')
            factor_a = tensors[a_names[0]]
            for other in a_names[1:]:
                if not torch.equal(factor_a, tensors[other]):
                    raise ValueError(f'MoE LoRA for {prefix} expert {index}: gate_proj and up_proj must share one '
                                     'lora_A inside the packed fc1; differing A cannot be folded into one pair')
            b_names = {
                projection: members[(projection, 'lora_B')][index]
                for projection in ('gate_proj', 'up_proj')
                if (projection, 'lora_B') in members and index in members[(projection, 'lora_B')]
            }
            if not b_names:
                raise ValueError(f'MoE LoRA for {prefix} expert {index} carries lora_A but no lora_B member')
            reference = tensors[next(iter(b_names.values()))]
            # A half that was not adapted contributes no delta, the same semantics the load side uses.
            b_gate = tensors[b_names['gate_proj']] if 'gate_proj' in b_names else torch.zeros_like(reference)
            b_up = tensors[b_names['up_proj']] if 'up_proj' in b_names else torch.zeros_like(reference)
            for name in a_names + list(b_names.values()):
                folded.pop(name, None)
            folded[f'{prefix}.{index}.gate_up_proj.lora_A.weight'] = factor_a
            folded[f'{prefix}.{index}.gate_up_proj.lora_B.weight'] = torch.concat([b_gate, b_up], dim=0)
    return folded


def fuse_packed_expert_lora(tensors: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], bool]:
    """Rewrite per-expert packed MoE LoRA tensors into the fused (3D) layout.

    Transformers 5 stores the experts of one layer as stacked parameters, and PEFT adapts such a
    parameter with LoRA factors that stack the experts the same way: one pair per layer, spelled
    ``{module}.base_layer.lora_{A,B}`` for gate_up_proj and ``{module}.lora_{A,B}`` for down_proj when
    both are adapted (see :func:`_wrapper_infix` for the lone-projection spelling). vLLM reads the same
    pair and splits it back into per-expert ``[w1, w2, w3]``
    itself, so gate/up ordering and EP slicing stay the engine's decision. The reshapes fix the
    layout this function must produce: ``lora_A`` rows are expert-major (``expert * rank + r``)
    and ``lora_B`` columns are rank-major (``r * num_experts + expert``).
    """
    tensors = _fold_split_gate_up(tensors)
    groups: Dict[Tuple[str, str, str], Dict[int, str]] = {}
    for name in tensors:
        match = _PACKED_EXPERT_LORA_RE.match(name)
        if match is None:
            continue
        key = (match['prefix'], match['projection'], match['factor'])
        groups.setdefault(key, {})[int(match['index'])] = name
    if not groups:
        return tensors, False

    fused = dict(tensors)
    did_fuse = False
    for prefix in sorted({key[0] for key in groups}):
        # No gate_up_proj at all means this model's experts are not the fused gate_up/down pair (e.g.
        # nemotron_h keeps per-expert up_proj/down_proj). Its per-expert keys are already the layout
        # PEFT loads, so leave them; only an incomplete gate_up set below is a real corruption.
        if (prefix, 'gate_up_proj', 'lora_A') not in groups:
            continue
        names: Dict[Tuple[str, str], Dict[int, str]] = {}
        # Adapting only one of the two projections is a legal LoRA target choice: each projection
        # present must carry both factors, but the absent one is simply not adapted.
        projections = [p for p in _PROJECTIONS if any((prefix, p, f) in groups for f in _FACTORS)]
        for projection in projections:
            for factor in _FACTORS:
                found = groups.get((prefix, projection, factor))
                if found is None:
                    raise ValueError(f'MoE LoRA for {prefix} is missing {projection}.{factor}')
                if set(found) != set(range(len(found))):
                    raise ValueError(f'MoE LoRA for {prefix}.{projection}.{factor} must cover experts '
                                     f'0..{len(found) - 1}, got {sorted(found)[:8]}')
                names[(projection, factor)] = found

        num_experts = len(names[('gate_up_proj', 'lora_A')])
        rank = tensors[names[('gate_up_proj', 'lora_A')][0]].shape[0]
        for (projection, factor), found in names.items():
            if len(found) != num_experts:
                raise ValueError(f'MoE LoRA for {prefix} adapts {projection} on {len(found)} experts '
                                 f'but gate_up_proj on {num_experts}')
            shape = tensors[found[0]].shape
            inner = shape[0] if factor == 'lora_A' else shape[1]
            if inner != rank:
                raise ValueError(f'MoE LoRA for {prefix} mixes ranks: {projection}.{factor} {tuple(shape)} '
                                 f'has inner dim {inner}, expected {rank}')

        stacked: Dict[Tuple[str, str], torch.Tensor] = {}
        for projection in projections:
            a = tensors[names[(projection, 'lora_A')][0]]
            b = tensors[names[(projection, 'lora_B')][0]]
            stacked[(projection, 'lora_A')] = torch.empty((num_experts, rank, a.shape[1]),
                                                          dtype=a.dtype,
                                                          device=a.device)
            stacked[(projection, 'lora_B')] = torch.empty((b.shape[0], rank, num_experts),
                                                          dtype=b.dtype,
                                                          device=b.device)
            for index in range(num_experts):
                stacked[(projection, 'lora_A')][index] = fused.pop(names[(projection, 'lora_A')][index])
                stacked[(projection, 'lora_B')][:, :, index] = fused.pop(names[(projection, 'lora_B')][index])

        leftover = [name for name in fused if _PER_EXPERT_KEY_RE.match(name) and name.startswith(prefix + '.')]
        if leftover:
            raise ValueError(f'{prefix} mixes packed and split per-expert MoE LoRA layouts, e.g. {leftover[:2]}')

        # Only the inner wrapper carries .base_layer, and there is an inner one only when both
        # projections are adapted.
        infix = _wrapper_infix(projections)
        for projection in projections:
            a_stacked = stacked[(projection, 'lora_A')]
            b_stacked = stacked[(projection, 'lora_B')]
            fused[f'{prefix}{infix[projection]}.lora_A.weight'] = a_stacked.reshape(rank * num_experts, -1)
            fused[f'{prefix}{infix[projection]}.lora_B.weight'] = b_stacked.reshape(b_stacked.shape[0],
                                                                                    rank * num_experts)
        did_fuse = True

    return fused, did_fuse


def split_fused_expert_lora(tensors: Dict[str, torch.Tensor],
                            num_experts: int,
                            *,
                            target_parameters=None) -> Dict[str, torch.Tensor]:
    """Undo :func:`fuse_packed_expert_lora`: the fused pairs go back to one tensor per expert.

    ``num_experts`` is the model's expert count; each projection's ``lora_A`` stacks
    ``rank * num_experts`` rows, so its rank is read off that projection alone. Values may still be
    lazy loads. ``target_parameters`` is the adapter's declaration, needed only when a single
    projection is adapted and the key therefore does not identify it.
    """
    fused = dict(tensors)
    prefixes = sorted({match['prefix'] for name in tensors if (match := _FUSED_EXPERT_LORA_RE.match(name))})
    for prefix in prefixes:
        # Mirror fuse: only the adapted projections are present, each still carrying both factors.
        wrappers = [w for w in ('.base_layer', '') if any(f'{prefix}{w}.lora_{f}.weight' in fused for f in ('A', 'B'))]
        pair = {}
        for wrapper in wrappers:
            projection = _resolve_projection(prefix, wrapper, wrappers, target_parameters)
            for factor in ('A', 'B'):
                name = f'{prefix}{wrapper}.lora_{factor}.weight'
                if name not in fused:
                    raise ValueError(f'fused MoE LoRA for {prefix} is missing {name}')
                tensor = fused.pop(name)
                pair[(projection, f'lora_{factor}')] = (tensor.load() if hasattr(tensor, 'load') else tensor)
        if num_experts is None or num_experts <= 0:
            raise ValueError(f'fused MoE LoRA for {prefix} needs the model\'s expert count to be split, '
                             f'got {num_experts}')
        for projection in [p for p in _PROJECTIONS if (p, 'lora_A') in pair]:
            factor_a = pair[(projection, 'lora_A')]
            factor_b = pair[(projection, 'lora_B')]
            rank, remainder = divmod(factor_a.shape[0], num_experts)
            if remainder or rank == 0:
                raise ValueError(f'fused MoE LoRA for {prefix}.{projection}: lora_A has {factor_a.shape[0]} rows, '
                                 f'which is not a multiple of the {num_experts} experts')
            # rows of lora_A: expert * rank + r; columns of lora_B [rows, rank, experts]: r * num_experts + expert
            expert_a = factor_a.reshape(num_experts, rank, factor_a.shape[1])
            expert_b = factor_b.reshape(factor_b.shape[0], rank, num_experts).permute(0, 2, 1)
            for index in range(num_experts):
                fused[f'{prefix}.{index}.{projection}.lora_A.weight'] = expert_a[index].contiguous()
                fused[f'{prefix}.{index}.{projection}.lora_B.weight'] = expert_b[:, index].contiguous()
    return fused


def fused_expert_lora_parameters(tensors: Dict[str, torch.Tensor], *, target_parameters=None) -> Dict[str, str]:
    """``fused LoRA key -> the experts parameter it adapts`` for every fused pair in ``tensors``."""
    parameters = {}
    prefixes = {}
    for name in tensors:
        match = _FUSED_EXPERT_LORA_RE.match(name)
        if match is not None:
            wrapper = '.base_layer' if '.base_layer.' in name else ''
            prefixes.setdefault(match['prefix'], set()).add(wrapper)
    for name in tensors:
        match = _FUSED_EXPERT_LORA_RE.match(name)
        if match is not None:
            wrapper = '.base_layer' if '.base_layer.' in name else ''
            projection = _resolve_projection(match['prefix'], wrapper, prefixes[match['prefix']], target_parameters)
            parameters[name] = f'{match["prefix"]}.{projection}'
    return parameters


def peft_mount_scope(saved_keys, *, target_parameters=None) -> Dict[str, List[str]]:
    """The PEFT mount scope an adapter file declares, so reloading injects nothing it does not carry.

    A fused expert pair is declared through ``target_parameters``; naming its owner module in
    ``target_modules`` too makes peft refuse the mount (target_parameter/target_module collision).
    """
    fused = fused_expert_lora_parameters(saved_keys, target_parameters=target_parameters)
    modules, parameters = set(), set()
    for parameter in fused.values():
        parameters.add(parameter.replace('base_model.model.', '', 1))
    for key in saved_keys:
        if key in fused:
            continue
        match = re.match(r'^(?P<module>.+)\.lora(?:_embedding)?_A\.weight$', key)
        if match:
            modules.add(match['module'].replace('base_model.model.', '', 1))
    return {'target_modules': sorted(modules), 'target_parameters': sorted(parameters)}
