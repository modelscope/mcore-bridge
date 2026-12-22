# Copyright (c) ModelScope Contributors. All rights reserved.
"""Unit and multi-GPU parity tests for master-only CPU export in `GPTBridge`.

2-GPU topologies (`tp2`, `pp2`, `ep2`) run automatically in single-process `pytest` via
`test_master_only_cpu_export_2gpu` (`@pytest.mark.accel(2)`). Multi-rank 4/8-GPU topologies
(BF16 and SM90+ blockwise FP8) run under `torchrun`:

MASTER_EXPORT_TOPOLOGY=tp2pp2     torchrun --nproc_per_node=4 -m pytest tests/test_master_only_cpu_export.py -k parallel
MASTER_EXPORT_TOPOLOGY=etp2ep2    torchrun --nproc_per_node=4 -m pytest tests/test_master_only_cpu_export.py -k parallel
MASTER_EXPORT_TOPOLOGY=tp4pp2     torchrun --nproc_per_node=8 -m pytest tests/test_master_only_cpu_export.py -k parallel
MASTER_EXPORT_TOPOLOGY=tp2ep4etp2 torchrun --nproc_per_node=8 -m pytest tests/test_master_only_cpu_export.py -k parallel
"""
import atexit
import os
import pytest
import threading
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from contextlib import contextmanager

import mcore_bridge.bridge.gpt_bridge as gb
from mcore_bridge.bridge.gpt_bridge import GPTBridge

PARALLEL_CASES = {
    'tp2': (2, 1, 1, 1),
    'pp2': (1, 2, 1, 1),
    'ep2': (1, 1, 2, 1),
    'tp2pp2': (2, 2, 1, 1),
    'etp2ep2': (2, 1, 2, 2),
    'tp4pp2': (4, 2, 1, 1),
    'tp2ep4etp2': (2, 1, 4, 2),
}

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
requires_nccl = pytest.mark.skipif(not dist.is_nccl_available(), reason='requires NCCL')


@contextmanager
def _record_d2h():
    stats = {'calls': 0, 'bytes': 0}
    orig_cpu = torch.Tensor.cpu
    orig_to = torch.Tensor.to
    tls = threading.local()

    def wrapped_cpu(self, *args, **kwargs):
        if getattr(tls, 'active', False):
            return orig_cpu(self, *args, **kwargs)
        was_cuda = self.is_cuda
        nbytes = self.numel() * self.element_size() if was_cuda else 0
        tls.active = True
        try:
            out = orig_cpu(self, *args, **kwargs)
        finally:
            tls.active = False
        if was_cuda:
            stats['calls'] += 1
            stats['bytes'] += nbytes
        return out

    def wrapped_to(self, *args, **kwargs):
        if getattr(tls, 'active', False):
            return orig_to(self, *args, **kwargs)
        was_cuda = self.is_cuda
        nbytes = self.numel() * self.element_size() if was_cuda else 0
        tls.active = True
        try:
            out = orig_to(self, *args, **kwargs)
        finally:
            tls.active = False
        if was_cuda and isinstance(out, torch.Tensor) and out.device.type == 'cpu':
            stats['calls'] += 1
            stats['bytes'] += nbytes
        return out

    torch.Tensor.cpu = wrapped_cpu
    torch.Tensor.to = wrapped_to
    try:
        yield stats
    finally:
        torch.Tensor.cpu = orig_cpu
        torch.Tensor.to = orig_to


def test_keep_tp_gather_lane_selection(monkeypatch):
    lane0, lane1 = object(), object()
    group_ranks = {lane0: [0, 2], lane1: [1, 3]}
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(dist, 'get_process_group_ranks', lambda g: group_ranks[g])

    bridge = GPTBridge.__new__(GPTBridge)
    bridge._only_master_rank = True
    bridge.pp_size = 2
    bridge.ep_pp_size = 2
    bridge.pp_group = lane0
    bridge.ep_pp_group = lane0

    monkeypatch.setattr(gb, 'is_master', lambda: True)
    assert bridge._keep_export() is True
    assert bridge._keep_tp_gather(False) is True

    monkeypatch.setattr(gb, 'is_master', lambda: False)
    assert bridge._keep_export() is False
    assert bridge._keep_tp_gather(False) is True

    bridge.pp_group = lane1
    bridge.ep_pp_group = lane1
    assert bridge._keep_tp_gather(False) is False
    assert bridge._keep_tp_gather(True) is False

    # Re-assigning group membership on the same bridge immediately reflects updated ranks.
    group_ranks[lane1] = [0, 1]
    assert bridge._keep_tp_gather(False) is True


def test_chunked_collectives_return_none_when_not_kept(monkeypatch):
    bridge = GPTBridge.__new__(GPTBridge)
    bridge.export_chunk_bytes = 16
    bridge._only_master_rank = True
    monkeypatch.setattr(gb, 'is_master', lambda: False)

    gather_calls = []

    def fake_all_gather(out_list, local, group=None):
        gather_calls.append(tuple(local.shape))
        for idx, buf in enumerate(out_list):
            buf.copy_(local + idx * 100)

    monkeypatch.setattr(dist, 'all_gather', fake_all_gather)
    shard = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    kept = bridge._chunked_all_gather_tp(shard, 0, object(), 2, keep=True)
    skipped = bridge._chunked_all_gather_tp(shard, 0, object(), 2, keep=False)
    assert kept.device.type == 'cpu' and kept.shape == (8, 4)
    assert skipped is None
    assert len(gather_calls) >= 4 and len(gather_calls) % 2 == 0


def test_get_weight_preserves_two_arg_broadcast_contract():
    bridge = GPTBridge.__new__(GPTBridge)
    bridge.config = type('Cfg', (), {'num_moe_experts': None, 'actual_vocab_size': 6, 'task_type': 'causal_lm'})()
    bridge.ep_size = 1
    bridge._target_device = None
    bridge._only_master_rank = False
    bridge._all_gather_tp = lambda tensor, *_: tensor
    bridge._broadcast_ep_pp = lambda tensor, *_: tensor
    source = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4)
    out, scale = bridge._get_weight(source, 'embedding.word_embeddings.weight')
    assert scale is None
    torch.testing.assert_close(out, source[:6], rtol=0, atol=0)


def test_get_weight_non_keeping_lane0_joins_fp8_scale_broadcast(monkeypatch):
    lane0 = object()
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(dist, 'get_process_group_ranks', lambda g: [0, 1])
    monkeypatch.setattr(dist, 'all_reduce', lambda t, group=None: t.fill_(0))
    monkeypatch.setattr(dist, 'get_global_rank', lambda group, r: r)
    monkeypatch.setattr(gb, 'is_master', lambda: False)

    tensor_factory = torch.tensor
    zeros_factory = torch.zeros
    empty_factory = torch.empty
    monkeypatch.setattr(gb.torch, 'tensor', lambda *a, **kw: tensor_factory(*a, **{**kw, 'device': 'cpu'}))
    monkeypatch.setattr(gb.torch, 'zeros', lambda *a, **kw: zeros_factory(*a, **{**kw, 'device': 'cpu'}))
    monkeypatch.setattr(gb.torch, 'empty', lambda *a, **kw: empty_factory(*a, **{**kw, 'device': 'cpu'}))

    broadcast_shapes = []
    meta_dtypes = iter([4, 1])  # 4 -> torch.uint8 (FP8 weight), 1 -> torch.float32 (scale_inv)

    def fake_broadcast(buf, src=0, group=None):
        if buf.ndim == 1 and buf.numel() == 10 and buf.dtype == torch.int64:
            buf.zero_()
            buf[0] = 2
            buf[1] = 4
            buf[2] = 4
            buf[-1] = next(meta_dtypes)
        else:
            broadcast_shapes.append((tuple(buf.shape), buf.dtype))

    monkeypatch.setattr(dist, 'broadcast', fake_broadcast)

    bridge = GPTBridge.__new__(GPTBridge)
    bridge.config = type('Cfg', (), {'num_moe_experts': None, 'actual_vocab_size': 8, 'task_type': 'causal_lm'})()
    bridge.tp_size = bridge.etp_size = bridge.ep_size = 1
    bridge.pp_size = bridge.ep_pp_size = 2
    bridge.pp_rank = bridge.ep_pp_rank = 1
    bridge.pp_group = bridge.ep_pp_group = bridge.tp_group = bridge.etp_group = lane0
    bridge.export_chunk_bytes = 8
    bridge._target_device = 'cpu'
    bridge._only_master_rank = True
    bridge._all_gather_tp = lambda tensor, *_: tensor

    out, scale = bridge._get_weight(None, 'linear_qkv.weight')
    assert out is None and scale is None
    assert broadcast_shapes == [((2, 4), torch.uint8)] * 2 + [((1, 4), torch.float32)] * 4


def _build_tiny_moe_model(tp=1, pp=1, ep=1, etp=1, fp8=False):
    from transformers import Qwen3MoeConfig

    from mcore_bridge.config import ModelConfig, hf_to_mcore_config
    from mcore_bridge.model import get_mcore_model

    dim = 512 if fp8 else 128
    hf_config = Qwen3MoeConfig(
        vocab_size=dim,
        hidden_size=dim,
        intermediate_size=dim,
        moe_intermediate_size=256 if fp8 else 128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128 if fp8 else 32,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        max_position_embeddings=32,
    )
    values = hf_to_mcore_config(hf_config)
    values.update(
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        bf16=True,
        perform_initialization=True,
        use_cpu_initialization=False,
        moe_grouped_gemm=True,
        overlap_p2p_comm=False,
        tensor_model_parallel_size=tp,
        pipeline_model_parallel_size=pp,
        expert_model_parallel_size=ep,
        expert_tensor_parallel_size=etp,
        context_parallel_size=1,
        sequence_parallel=False,
    )
    if fp8:
        values.update(fp8='e4m3', fp8_recipe='blockwise', fp8_param=True)
    config = ModelConfig(**values)
    models = [m.cuda().eval() for m in get_mcore_model(config)]
    return config, models


def _feeder_d2h_upper_bound(models, tp, pp, ep, etp, chunk_bytes):
    from megatron.core import parallel_state

    if dist.get_rank() == 0:
        return 0
    dense_feeder = pp > 1 and tp > 1 and (0 in dist.get_process_group_ranks(
        parallel_state.get_pipeline_model_parallel_group()))
    expert_feeder = (ep * pp > 1) and etp > 1 and (parallel_state.get_expert_tensor_parallel_rank() == 0
                                                   and parallel_state.get_expert_data_parallel_rank() == 0)
    if not dense_feeder and not expert_feeder:
        return 0
    bound = 0
    for model in models:
        for name, param in model.named_parameters():
            is_exp = 'mlp.experts.' in name
            if is_exp and not expert_feeder:
                continue
            if not is_exp and not dense_feeder:
                continue
            scale = etp if is_exp else tp
            nbytes = param.numel() * param.element_size()
            if hasattr(param, '_rowwise_data'):
                nbytes = param._rowwise_data.numel() + param._rowwise_scale_inv.numel() * 4
            bound += nbytes * scale
    return bound


def _check_topology(save_dir, topology, fp8=False):
    from safetensors.torch import safe_open

    tp, pp, ep, etp = PARALLEL_CASES[topology]
    rank = dist.get_rank()
    config, models = _build_tiny_moe_model(tp=tp, pp=pp, ep=ep, etp=etp, fp8=fp8)
    bridge = config.bridge
    bridge.export_chunk_bytes = 4096

    ref_cpu = dict(bridge.export_weights(models, target_device='cpu', only_master_rank=False, disable_tqdm=True))
    with _record_d2h() as d2h_stats:
        master_cpu = dict(bridge.export_weights(models, target_device='cpu', only_master_rank=True, disable_tqdm=True))

    if rank == 0:
        assert set(master_cpu) == set(ref_cpu)
        for key, ref_val in ref_cpu.items():
            assert master_cpu[key].device.type == 'cpu'
            assert torch.equal(master_cpu[key], ref_val), key
        assert d2h_stats['bytes'] > 0
    else:
        assert master_cpu == {}
        upper = _feeder_d2h_upper_bound(models, tp, pp, ep, etp, bridge.export_chunk_bytes)
        assert d2h_stats['bytes'] <= upper, f'rank={rank} topo={topology}: {d2h_stats} > {upper}'
        if upper == 0:
            assert d2h_stats == {'calls': 0, 'bytes': 0}, f'rank={rank} topo={topology}: {d2h_stats}'

    if not fp8:
        master_gpu = dict(bridge.export_weights(models, target_device=None, only_master_rank=True, disable_tqdm=True))
        if rank == 0:
            assert set(master_gpu) == set(ref_cpu)
            for key, ref_val in ref_cpu.items():
                assert master_gpu[key].is_cuda and torch.equal(master_gpu[key].cpu(), ref_val), key
        else:
            assert master_gpu == {}

    dirs = [str(save_dir) if rank == 0 else None]
    dist.broadcast_object_list(dirs, src=0)
    bridge.save_weights(models, dirs[0])
    if rank == 0:
        saved = {}
        for fname in sorted(os.listdir(dirs[0])):
            if fname.endswith('.safetensors'):
                with safe_open(os.path.join(dirs[0], fname), framework='pt', device='cpu') as handle:
                    for key in handle.keys():
                        saved[key] = handle.get_tensor(key)
        assert set(saved) == set(ref_cpu)
        for key, ref_val in ref_cpu.items():
            assert torch.equal(saved[key], ref_val), key
    dist.barrier()


def _spawn_worker(rank, world_size, init_file, base_dir, topologies):
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    os.environ['RANK'] = str(rank)
    os.environ['LOCAL_RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', init_method=f'file://{init_file}', rank=rank, world_size=world_size)
    try:
        for topo in topologies:
            tp, pp, ep, etp = PARALLEL_CASES[topo]
            gb.EP_PP_GROUP = gb.EP_PP_RANK = gb.EP_PP_SIZE = None
            parallel_state.initialize_model_parallel(
                tensor_model_parallel_size=tp,
                pipeline_model_parallel_size=pp,
                expert_model_parallel_size=ep,
                expert_tensor_parallel_size=etp,
                context_parallel_size=1,
            )
            try:
                model_parallel_cuda_manual_seed(1234)
                _check_topology(os.path.join(base_dir, f'ckpt_{topo}'), topo, fp8=False)
            finally:
                parallel_state.destroy_model_parallel()
    finally:
        gb.EP_PP_GROUP = gb.EP_PP_RANK = gb.EP_PP_SIZE = None
        if dist.is_initialized():
            dist.destroy_process_group()


@requires_cuda
@requires_nccl
@pytest.mark.accel(2)
def test_master_only_cpu_export_2gpu(tmp_path):
    pytest.importorskip('megatron.core')
    if int(os.environ.get('WORLD_SIZE', '1')) > 1:
        pytest.skip('single-launcher test; torchrun uses test_parallel_*')
    if torch.cuda.device_count() < 2:
        pytest.skip('requires 2 CUDA devices')
    init_file = str(tmp_path / 'master-export-init')
    mp.spawn(_spawn_worker, args=(2, init_file, str(tmp_path), ('tp2', 'pp2', 'ep2')), nprocs=2, join=True)


@requires_cuda
@requires_nccl
@pytest.mark.parametrize('fp8', [False, True], ids=['bf16', 'fp8'])
def test_parallel_master_only_cpu_export(tmp_path, fp8):
    pytest.importorskip('megatron.core')
    topology = os.environ.get('MASTER_EXPORT_TOPOLOGY')
    if not topology:
        pytest.skip('set MASTER_EXPORT_TOPOLOGY under torchrun')
    if fp8 and torch.cuda.get_device_capability() < (9, 0):
        pytest.skip('FP8 blockwise parameter test requires SM90+')
    tp, pp, ep, etp = PARALLEL_CASES[topology]
    if int(os.environ.get('WORLD_SIZE', '1')) != tp * pp * ep:
        pytest.skip(f'requires world size {tp * pp * ep}')
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')))
    if not dist.is_initialized():
        dist.init_process_group('nccl')
        atexit.register(lambda: dist.destroy_process_group() if dist.is_initialized() else None)
    if parallel_state.model_parallel_is_initialized():
        parallel_state.destroy_model_parallel()
    gb.EP_PP_GROUP = gb.EP_PP_RANK = gb.EP_PP_SIZE = None
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=tp,
        pipeline_model_parallel_size=pp,
        expert_model_parallel_size=ep,
        expert_tensor_parallel_size=etp,
        context_parallel_size=1,
    )
    try:
        model_parallel_cuda_manual_seed(1234)
        _check_topology(str(tmp_path / f'ckpt_{topology}_{int(fp8)}'), topology, fp8=fp8)
        dist.barrier()
    finally:
        parallel_state.destroy_model_parallel()
        gb.EP_PP_GROUP = gb.EP_PP_RANK = gb.EP_PP_SIZE = None
