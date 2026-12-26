import re
import torch
from typing import Dict, Tuple

# Per-expert packed MoE LoRA keys, e.g.
# ``base_model.model.model.layers.0.mlp.experts.7.gate_up_proj.lora_A.weight``.
_PACKED_EXPERT_LORA_RE = re.compile(
    r'^(?P<prefix>.+\.experts)\.(?P<index>\d+)\.(?P<projection>gate_up_proj|down_proj)\.'
    r'(?P<factor>lora_A|lora_B)\.weight$')
_PER_EXPERT_KEY_RE = re.compile(r'^(?P<prefix>.+\.experts)\.\d+\.')
_FUSED_EXPERT_LORA_RE = re.compile(r'^(?P<prefix>.+\.experts)(?:\.base_layer)?\.lora_(?P<factor>A|B)\.weight$')
_PROJECTIONS = ('gate_up_proj', 'down_proj')
_FACTORS = ('lora_A', 'lora_B')
# The parameter each fused pair adapts. A wrapper PEFT puts around the experts module for
# ``gate_up_proj`` becomes the ``base_layer`` of the one it puts around it for ``down_proj``.
_FUSED_PARAMETER = {
    ('.base_layer', 'A'): 'gate_up_proj',
    ('.base_layer', 'B'): 'gate_up_proj',
    ('', 'A'): 'down_proj',
    ('', 'B'): 'down_proj'
}


def has_packed_expert_lora(tensors: Dict[str, torch.Tensor]) -> bool:
    """Whether the adapter carries per-expert packed MoE LoRA tensors."""
    return any(_PACKED_EXPERT_LORA_RE.match(name) for name in tensors)


def has_fused_expert_lora(tensors: Dict[str, torch.Tensor]) -> bool:
    """Whether the adapter already carries the fused (3D) MoE LoRA layout."""
    return any(_FUSED_EXPERT_LORA_RE.match(name) for name in tensors)


def fuse_packed_expert_lora(tensors: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], bool]:
    """Rewrite per-expert packed MoE LoRA tensors into the fused (3D) layout.

    Transformers 5 stores the experts of one layer as stacked parameters, and PEFT adapts such a
    parameter with LoRA factors that stack the experts the same way: one pair per layer,
    ``{module}.base_layer.lora_{A,B}`` for gate_up_proj and ``{module}.lora_{A,B}`` for
    down_proj. vLLM reads the same pair and splits it back into per-expert ``[w1, w2, w3]``
    itself, so gate/up ordering and EP slicing stay the engine's decision. The reshapes fix the
    layout this function must produce: ``lora_A`` rows are expert-major (``expert * rank + r``)
    and ``lora_B`` columns are rank-major (``r * num_experts + expert``).
    """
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
        for projection in _PROJECTIONS:
            for factor in _FACTORS:
                found = groups.get((prefix, projection, factor))
                if found is None:
                    raise ValueError(f'MoE LoRA for {prefix} is missing {projection}.{factor}')
                if set(found) != set(range(len(found))):
                    raise ValueError(f'MoE LoRA for {prefix}.{projection}.{factor} must cover experts '
                                     f'0..{len(found) - 1}, got {sorted(found)[:8]}')
                names[(projection, factor)] = found

        num_experts = len(names[('gate_up_proj', 'lora_A')])
        gate_up_a = tensors[names[('gate_up_proj', 'lora_A')][0]]
        gate_up_b = tensors[names[('gate_up_proj', 'lora_B')][0]]
        down_a = tensors[names[('down_proj', 'lora_A')][0]]
        down_b = tensors[names[('down_proj', 'lora_B')][0]]
        rank = gate_up_a.shape[0]
        if not (gate_up_b.shape[1] == rank and down_a.shape[0] == rank and down_b.shape[1] == rank):
            raise ValueError(f'MoE LoRA for {prefix} mixes ranks: gate_up A {tuple(gate_up_a.shape)}, '
                             f'gate_up B {tuple(gate_up_b.shape)}, down A {tuple(down_a.shape)}, '
                             f'down B {tuple(down_b.shape)}')

        stacked = {
            ('gate_up_proj', 'lora_A'):
            torch.empty((num_experts, rank, gate_up_a.shape[1]), dtype=gate_up_a.dtype, device=gate_up_a.device),
            ('gate_up_proj', 'lora_B'):
            torch.empty((gate_up_b.shape[0], rank, num_experts), dtype=gate_up_b.dtype, device=gate_up_b.device),
            ('down_proj', 'lora_A'):
            torch.empty((num_experts, rank, down_a.shape[1]), dtype=down_a.dtype, device=down_a.device),
            ('down_proj', 'lora_B'):
            torch.empty((down_b.shape[0], rank, num_experts), dtype=down_b.dtype, device=down_b.device),
        }
        for index in range(num_experts):
            stacked[('gate_up_proj', 'lora_A')][index] = fused.pop(names[('gate_up_proj', 'lora_A')][index])
            stacked[('gate_up_proj', 'lora_B')][:, :, index] = fused.pop(names[('gate_up_proj', 'lora_B')][index])
            stacked[('down_proj', 'lora_A')][index] = fused.pop(names[('down_proj', 'lora_A')][index])
            stacked[('down_proj', 'lora_B')][:, :, index] = fused.pop(names[('down_proj', 'lora_B')][index])

        leftover = [name for name in fused if _PER_EXPERT_KEY_RE.match(name) and name.startswith(prefix + '.')]
        if leftover:
            raise ValueError(f'{prefix} mixes packed and split per-expert MoE LoRA layouts, e.g. {leftover[:2]}')

        fused[f'{prefix}.base_layer.lora_A.weight'] = stacked[('gate_up_proj',
                                                               'lora_A')].reshape(rank * num_experts, -1)
        fused[f'{prefix}.base_layer.lora_B.weight'] = stacked[('gate_up_proj',
                                                               'lora_B')].reshape(gate_up_b.shape[0],
                                                                                  rank * num_experts)
        fused[f'{prefix}.lora_A.weight'] = stacked[('down_proj', 'lora_A')].reshape(rank * num_experts, -1)
        down_b_stacked = stacked[('down_proj', 'lora_B')]
        fused[f'{prefix}.lora_B.weight'] = down_b_stacked.reshape(down_b.shape[0], rank * num_experts)
        did_fuse = True

    return fused, did_fuse


def split_fused_expert_lora(tensors: Dict[str, torch.Tensor], num_experts: int) -> Dict[str, torch.Tensor]:
    """Undo :func:`fuse_packed_expert_lora`: the fused pairs go back to one tensor per expert.

    ``num_experts`` is the model's expert count; a fused ``lora_A`` stacks ``rank * num_experts``
    rows, so the rank is read off it. Values may still be lazy loads.
    """
    fused = dict(tensors)
    prefixes = sorted({match['prefix'] for name in tensors if (match := _FUSED_EXPERT_LORA_RE.match(name))})
    for prefix in prefixes:
        pair = {}
        for wrapper, factor in _FUSED_PARAMETER:
            name = f'{prefix}{wrapper}.lora_{factor}.weight'
            if name not in fused:
                raise ValueError(f'fused MoE LoRA for {prefix} is missing {name}')
            tensor = fused.pop(name)
            pair[(_FUSED_PARAMETER[(wrapper, factor)], f'lora_{factor}')] = (
                tensor.load() if hasattr(tensor, 'load') else tensor)
        if num_experts is None or num_experts <= 0:
            raise ValueError(f'fused MoE LoRA for {prefix} needs the model\'s expert count to be split, '
                             f'got {num_experts}')
        gate_up_a = pair[('gate_up_proj', 'lora_A')]
        rank, remainder = divmod(gate_up_a.shape[0], num_experts)
        if remainder or rank == 0:
            raise ValueError(f'fused MoE LoRA for {prefix}: lora_A has {gate_up_a.shape[0]} rows, which is not a '
                             f'multiple of the {num_experts} experts')
        for projection in _PROJECTIONS:
            factor_a = pair[(projection, 'lora_A')]
            factor_b = pair[(projection, 'lora_B')]
            # rows of lora_A: expert * rank + r; columns of lora_B [rows, rank, experts]: r * num_experts + expert
            expert_a = factor_a.reshape(num_experts, rank, factor_a.shape[1])
            expert_b = factor_b.reshape(factor_b.shape[0], rank, num_experts).permute(0, 2, 1)
            for index in range(num_experts):
                fused[f'{prefix}.{index}.{projection}.lora_A.weight'] = expert_a[index].contiguous()
                fused[f'{prefix}.{index}.{projection}.lora_B.weight'] = expert_b[:, index].contiguous()
    return fused


def fused_expert_lora_parameters(tensors: Dict[str, torch.Tensor]) -> Dict[str, str]:
    """``fused LoRA key -> the experts parameter it adapts`` for every fused pair in ``tensors``."""
    parameters = {}
    for name in tensors:
        match = _FUSED_EXPERT_LORA_RE.match(name)
        if match is not None:
            wrapper = '.base_layer' if '.base_layer.' in name else ''
            parameters[name] = f'{match["prefix"]}.{_FUSED_PARAMETER[(wrapper, match["factor"])]}'
    return parameters
