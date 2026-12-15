# Copyright (c) ModelScope Contributors. All rights reserved.
"""The QSA block bitmap is sized from the key length, not the query count."""
import ast
import torch
from pathlib import Path


def _bitmap():
    path = Path(__file__).resolve().parents[1] / 'src/mcore_bridge/model/modules/kernels/qsa_block_sparse_attn.py'
    tree = ast.parse(path.read_text())
    fn = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'selection_to_block_bitmap')
    module = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {'Tensor': torch.Tensor, 'torch': torch}
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace['selection_to_block_bitmap']


def test_short_query_can_flag_a_later_key_block():
    bitmap = _bitmap()
    # 2 queries, keys of length 8, block 4. Index 6 is in block 1, past the query count.
    indices = torch.tensor([[6, -1], [-1, -1]])
    flags = bitmap(indices, 8, 4)
    assert flags.shape == (2, 2)
    assert int(flags[0, 1]) == 1
    assert int(flags[0, 0]) == 0


def _index_path(captured):
    path = Path(__file__).resolve().parents[1] / 'src/mcore_bridge/model/modules/kernels/qsa_block_sparse_attn.py'
    tree = ast.parse(path.read_text())
    names = {'selection_to_block_bitmap', 'qsa_sparse_attention_from_indices'}
    fns = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]

    def fake_triton(q, k, v, sel, lo, hi, blk_base, tok_base, block_first, block_last, scale, block_size):
        captured['blk_base'] = blk_base
        captured['tok_base'] = tok_base
        return q

    module = ast.Module(body=fns, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        'Tensor': torch.Tensor,
        'torch': torch,
        'qsa_block_sparse_attention': fake_triton,
    }
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace['qsa_sparse_attention_from_indices']


def test_index_path_bases_follow_the_query_count_when_keys_are_longer():
    captured = {}
    fn = _index_path(captured)
    q = torch.zeros(2, 1, 4)
    k = torch.zeros(8, 1, 4)
    indices = torch.tensor([[6, -1], [-1, -1]])
    out = fn(q, k, k, indices, 1.0, 4)
    assert out.shape == q.shape
    assert captured['blk_base'].shape == (2, )
    assert captured['tok_base'].shape == (2, )
    assert int(captured['blk_base'].sum()) == 0
    assert int(captured['tok_base'].sum()) == 0


def test_local_rows_keep_global_causal_bounds_and_late_key_tiles():
    root = Path(__file__).resolve().parents[1] / 'src/mcore_bridge/model/modules/kernels'
    ns = {'Tensor': torch.Tensor, 'torch': torch}
    for filename in ('qsa_kernels.py', 'qsa_block_sparse_attn.py'):
        path = root / filename
        tree = ast.parse(path.read_text())
        names = {'_PackedBlockLayout', '_block_form', '_tile_mask', '_compact_tile_mask', 'build_tile_index_pair'}
        nodes = [node for node in tree.body if getattr(node, 'name', '') in names]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), ns)
    layout = ns['_PackedBlockLayout'](torch.tensor([0, 3, 10]), 4, 'cpu')
    positions = torch.tensor([1, 9])
    indices = torch.full((10, 2), -1)
    indices[1, 0] = 0
    indices[9, 0] = 8
    full = ns['_block_form'](indices, layout, 4)
    local = ns['_block_form'](indices[positions], layout, 4, positions)
    for actual, expected in zip(local[:5], full[:5]):
        assert torch.equal(actual, expected[positions])
    klist, kcnt, qlist, qcnt = ns['build_tile_index_pair'](local[0], *local[-2:], 2, 4, 10)
    assert kcnt.tolist() == [3]
    assert klist.tolist() == [[0, 1, 2]]
    assert qcnt.tolist() == [1, 1, 1]
    assert qlist.tolist() == [[0], [0], [0]]
