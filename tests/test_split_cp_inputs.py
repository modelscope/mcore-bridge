# Copyright (c) ModelScope Contributors. All rights reserved.
"""CP slicing: the zigzag chunk index stays on the activation device, and each layout splits and
restores a packed batch."""
import functools
import importlib.util
import pytest
import sys
import torch
import types
from pathlib import Path


@functools.lru_cache(maxsize=None)
def _load_megatron_utils():
    # Loaded once per process: re-executing torch's import graph after a sys.modules wipe breaks it.
    root = Path(__file__).resolve().parents[1] / 'src' / 'mcore_bridge'
    pkg = types.ModuleType('mcore_bridge')
    pkg.__path__ = [str(root)]
    pkg.__package__ = 'mcore_bridge'
    utils = types.ModuleType('mcore_bridge.utils')
    utils.__path__ = [str(root / 'utils')]
    utils.__package__ = 'mcore_bridge.utils'
    sys.modules['mcore_bridge'] = pkg
    sys.modules['mcore_bridge.utils'] = utils

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    load('mcore_bridge.utils.logger', root / 'utils' / 'logger.py')

    megatron = types.ModuleType('megatron')
    core = types.ModuleType('megatron.core')
    megatron.core = core
    mpu = types.SimpleNamespace(get_context_parallel_world_size=lambda: 2, get_context_parallel_rank=lambda: 0)
    core.mpu = mpu
    core.tensor_parallel = types.SimpleNamespace()
    core_utils = types.ModuleType('megatron.core.utils')
    core_utils.unwrap_model = lambda models, module_instances=None: models
    ssm = types.ModuleType('megatron.core.ssm.mamba_context_parallel')
    ssm._undo_attention_load_balancing = lambda tensor, *args, **kwargs: tensor
    mtp = types.ModuleType('megatron.core.transformer.multi_token_prediction')

    def roll_tensor(tensor, shifts, dims):
        return tensor, tensor.sum()

    mtp.roll_tensor = roll_tensor
    block = types.ModuleType('megatron.core.transformer.transformer_block')
    block.get_num_layers_to_build = lambda *args, **kwargs: 0
    layer = types.ModuleType('megatron.core.transformer.transformer_layer')
    layer.get_transformer_layer_offset = lambda *args, **kwargs: 0
    for name, module in {
            'megatron': megatron,
            'megatron.core': core,
            'megatron.core.utils': core_utils,
            'megatron.core.ssm': types.ModuleType('megatron.core.ssm'),
            'megatron.core.ssm.mamba_context_parallel': ssm,
            'megatron.core.transformer': types.ModuleType('megatron.core.transformer'),
            'megatron.core.transformer.multi_token_prediction': mtp,
            'megatron.core.transformer.transformer_block': block,
            'megatron.core.transformer.transformer_layer': layer,
    }.items():
        sys.modules[name] = module

    loaded = load('mcore_bridge.utils.megatron_utils', root / 'utils' / 'megatron_utils.py')
    loaded.mpu = mpu
    return loaded


def test_zigzag_split_keeps_index_on_cpu():
    saved = sys.modules.copy()
    try:
        utils = _load_megatron_utils()
        # 8 tokens, cp=2, rank 0 owns chunks 0 and 3 (zigzag).
        values = torch.arange(8, dtype=torch.float32)
        local = utils.split_cp_inputs(values, None, 0, 'zigzag')
    finally:
        sys.modules.clear()
        sys.modules.update(saved)
    assert local.device.type == 'cpu'
    assert local.tolist() == [0, 1, 6, 7]


def test_layouts_split_and_restore_packed_segments():
    """For each layout the ranks tile the packed batch (40 + 24 tokens) exactly once, and what
    ``split`` took is what ``assemble`` puts back, on the sequence dim and on another one.

    zigzag: rank r holds chunks [r, 2*cp-1-r] of each segment; contiguous: rank r holds block r.
    """
    saved = sys.modules.copy()
    try:
        utils = _load_megatron_utils()
        full = torch.arange(64, dtype=torch.float32).view(1, 64, 1)
        segments = utils.cp_segments(torch.tensor([0, 40, 64]), 64)
        # zigzag, cp=2: chunk 10 of the 40-token segment and chunk 6 of the 24-token one; rank 0
        # keeps chunks 0 and 3, rank 1 chunks 1 and 2, each in segment order (front, back).
        expected = {
            'zigzag': [
                list(range(0, 10)) + list(range(30, 40)) + list(range(40, 46)) + list(range(58, 64)),
                list(range(10, 30)) + list(range(46, 58))
            ],
            'contiguous': [list(range(0, 32)), list(range(32, 64))],
        }
        for mode, rows in expected.items():
            partition = utils.ContextParallelPartition.of(mode)
            for dim, tensor in ((1, full), (0, full[0])):
                shards = [partition.split(tensor, dim, segments, 64, 2, rank) for rank in range(2)]
                assert [row for shard in shards
                        for row in shard.reshape(-1).tolist()] == [row for rank_rows in rows for row in rank_rows]
                assert torch.equal(partition.assemble(torch.cat(shards, dim=dim), dim, segments, 64, 2), tensor)
    finally:
        sys.modules.clear()
        sys.modules.update(saved)


def test_layouts_reject_what_they_cannot_split():
    """An unknown name and a length the layout cannot cut evenly fail loudly, never a silent reorder."""
    saved = sys.modules.copy()
    try:
        utils = _load_megatron_utils()
        with pytest.raises(ValueError, match='expected one of'):
            utils.ContextParallelPartition.of('balanced')
        # zigzag cuts every sequence into 2*cp chunks: 6 tokens cannot be split over cp=4.
        with pytest.raises(ValueError, match=r'divisible by 2\*cp_size=8'):
            utils.ContextParallelPartition.of('zigzag').split(torch.arange(6), 0, [(0, 6)], 6, 4, 0)
        # contiguous cuts the whole batch: cp=4 needs a multiple of 4 tokens.
        with pytest.raises(ValueError, match='divisible by cp_size=4'):
            utils.ContextParallelPartition.of('contiguous').split(torch.arange(6), 0, [(0, 6)], 6, 4, 0)
    finally:
        sys.modules.clear()
        sys.modules.update(saved)
