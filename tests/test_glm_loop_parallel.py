# Copyright (c) ModelScope Contributors. All rights reserved.
"""Two-GPU TP/EP and dist-ckpt metadata checks for GLM-5.4 (tiny fixture).

TP2+sequence_parallel and EP2 are compared against a TP1/EP1 reference exported through
``GlmLoopBridge``; the sharded-state test reassembles TP-sharded weights from per-rank
offsets and checks that the custom loop-block children stay replicated.
"""
import os
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_glm_loop import _glm_loop_mcore_available, _inputs, _TinyGlmConfig

pytestmark = [
    pytest.mark.accel(2),
    pytest.mark.skipif(not _glm_loop_mcore_available(), reason='GLM-5.4 requires megatron-core >= 0.21'),
]

_REF_TENSORS = (
    'language_model.embedding.word_embeddings.weight',
    'language_model.decoder.layers.0.self_attention.linear_proj.weight',
    'language_model.decoder.layers.0.self_attention.linear_kv_up_proj.weight',
    'language_model.decoder.layers.0.input_layernorm.weight',
    'language_model.decoder.loop_gates.0.weight',
    'language_model.decoder.loop_gates.0.bias',
)


def _build_model(tp=1, ep=1, sequence_parallel=False, seed=123):
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    from mcore_bridge.config import MLAModelConfig
    from mcore_bridge.config.parser import hf_to_mcore_config
    from mcore_bridge.model.register import get_mcore_model

    model_parallel_cuda_manual_seed(seed)
    values = hf_to_mcore_config(_TinyGlmConfig(name_or_path=''))
    values.update(
        params_dtype=torch.float32,
        pipeline_dtype=torch.float32,
        bf16=False,
        fp16=False,
        perform_initialization=True,
        use_cpu_initialization=False,
        overlap_p2p_comm=False,
        language_model_only=True,
        tensor_model_parallel_size=tp,
        expert_model_parallel_size=ep,
        sequence_parallel=sequence_parallel,
        moe_grouped_gemm=True,
    )
    cfg = MLAModelConfig(**values)
    (model, ) = get_mcore_model(cfg)
    return cfg, model.cuda()


def _init_weights(model):
    generator = torch.Generator(device='cpu').manual_seed(7)
    with torch.no_grad():
        for name, param in model.named_parameters():
            std = 0.05 if 'expert_bias' in name else 0.02
            param.copy_(torch.randn(param.shape, generator=generator).to(device=param.device, dtype=param.dtype) * std)


def _fixtures():
    from megatron.core.packed_seq_params import PackedSeqParams

    padded = _inputs()
    padded['packed'] = None
    padded['probe'] = torch.randn(1, 24, 256, generator=torch.Generator(device='cpu').manual_seed(1)).cuda()
    torch.manual_seed(0)
    lengths = (8, 16)
    total = sum(lengths)
    ids = torch.randint(0, 256, (1, total), device='cuda')
    pos = torch.cat([torch.arange(n, device='cuda') for n in lengths]).unsqueeze(0)
    probe = torch.randn(1, total, 256, generator=torch.Generator(device='cpu').manual_seed(1)).cuda()
    cu = torch.tensor([0, 8, 24], dtype=torch.int32, device='cuda')
    packed = {
        'ids':
        ids,
        'position_ids':
        pos,
        'probe':
        probe,
        'packed':
        PackedSeqParams(
            qkv_format='thd', cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=max(lengths), max_seqlen_kv=max(lengths))
    }
    return {'padded': padded, 'packed': packed}


def _forward(model, fixture):
    out = model(
        fixture['input_ids'] if 'input_ids' in fixture else fixture['ids'],
        fixture['position_ids'],
        None,
        packed_seq_params=fixture['packed'],
        runtime_gather_output=True)
    return out[0] if isinstance(out, tuple) else out


def _reference_worker(rank, init_file, weights_dir, ref_path):
    try:
        torch.cuda.set_device(0)
        dist.init_process_group('nccl', init_method=f'file://{init_file}', rank=0, world_size=1)
        from megatron.core import parallel_state

        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1)
        cfg, model = _build_model(1, 1, False, seed=123)
        _init_weights(model)
        cfg.bridge.save_weights([model], weights_dir)
        ref = {'logits': {}, 'loss': {}, 'tensors': {}}
        for name, fixture in _fixtures().items():
            model.eval()
            with torch.no_grad():
                logits = _forward(model, fixture)
            model.train()
            for param in model.parameters():
                param.grad = None
            out = _forward(model, fixture)
            loss = (out.float() * fixture['probe']).sum()
            loss.backward()
            ref['logits'][name] = logits.detach().cpu()
            ref['loss'][name] = float(loss.detach())
        state = model.state_dict()
        ref['tensors'] = {key: state[key].detach().cpu() for key in _REF_TENSORS}
        torch.save(ref, ref_path)
    finally:
        from megatron.core import parallel_state as ps

        if ps.model_parallel_is_initialized():
            ps.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


def _parallel_worker(rank, world_size, init_file, weights_dir, ref_path, tp, ep, sequence_parallel, record):
    try:
        torch.cuda.set_device(rank)
        dist.init_process_group('nccl', init_method=f'file://{init_file}', rank=rank, world_size=world_size)
        from megatron.core import parallel_state

        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=tp, pipeline_model_parallel_size=1, expert_model_parallel_size=ep)
        cfg, model = _build_model(tp, ep, sequence_parallel, seed=999)
        assert cfg.tensor_model_parallel_size == tp and cfg.expert_model_parallel_size == ep
        assert cfg.sequence_parallel is sequence_parallel
        experts = model.language_model.decoder.layers[2].mlp.experts
        assert experts.num_local_experts == 8 // ep
        cfg.bridge.load_weights([model], weights_dir)
        ref = torch.load(ref_path, weights_only=False)
        for name, fixture in _fixtures().items():
            model.eval()
            with torch.no_grad():
                logits = _forward(model, fixture)
            torch.testing.assert_close(logits.float().cpu(), ref['logits'][name].float(), atol=1e-3, rtol=1e-3)
            model.train()
            for param in model.parameters():
                param.grad = None
            out = _forward(model, fixture)
            loss = (out.float() * fixture['probe']).sum()
            assert torch.isfinite(loss)
            torch.testing.assert_close(loss.detach().cpu(), torch.tensor(ref['loss'][name]), atol=2e-2, rtol=2e-2)
            loss.backward()
            grads = [(n, p.grad) for n, p in model.named_parameters() if p.requires_grad and p.grad is not None]
            assert grads, f'{name}: no gradients on rank {rank}'
            assert all(torch.isfinite(g).all() for _, g in grads), f'{name}: non-finite gradient'
            assert any(g.abs().sum() > 0 for n, g in grads if any(
                key in n for key in ('loop_gates', 'linear_q_up_proj',
                                     'mlp.experts'))), (f'{name}: all sampled gradients are zero')
        record['error'] = None
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        record['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        from megatron.core import parallel_state as ps

        if ps.model_parallel_is_initialized():
            ps.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


def _metadata_worker(rank, world_size, init_file, weights_dir, out_prefix):
    try:
        torch.cuda.set_device(rank)
        dist.init_process_group('nccl', init_method=f'file://{init_file}', rank=rank, world_size=world_size)
        from megatron.core import parallel_state

        parallel_state.initialize_model_parallel(tensor_model_parallel_size=world_size)
        cfg, model = _build_model(world_size, 1, True, seed=999)
        cfg.bridge.load_weights([model], weights_dir)
        state = model.sharded_state_dict(prefix='')
        record = {}
        for key in _REF_TENSORS:
            tensor = state[key]
            record[key] = {
                'global_shape': tuple(tensor.global_shape),
                'local_shape': tuple(tensor.local_shape),
                'offset': tuple(tensor.global_offset),
                'data': tensor.data.detach().cpu(),
            }
        torch.save(record, f'{out_prefix}{rank}.pt')
    finally:
        from megatron.core import parallel_state as ps

        if ps.model_parallel_is_initialized():
            ps.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.fixture(scope='module')
def glm_loop_reference(tmp_path_factory):
    if torch.cuda.device_count() < 2:
        pytest.skip('requires 2 CUDA devices')
    if int(os.environ.get('WORLD_SIZE', '1')) > 1:
        pytest.skip('single-launcher test; torchrun is not used here')
    root = tmp_path_factory.mktemp('glm_loop_parallel')
    weights_dir = str(root / 'weights')
    ref_path = str(root / 'ref.pt')
    mp.spawn(_reference_worker, args=(str(root / 'ref-init'), weights_dir, ref_path), nprocs=1, join=True)
    return root, weights_dir, ref_path


def _run_parallel(root, weights_dir, ref_path, tp, ep, sequence_parallel):
    manager = mp.Manager()
    record = manager.dict()
    init_file = str(root / f'init-{tp}-{ep}')
    mp.spawn(
        _parallel_worker,
        args=(2, init_file, weights_dir, ref_path, tp, ep, sequence_parallel, record),
        nprocs=2,
        join=True)
    assert record.get('error') is None, f'parallel worker failed: {record.get("error")}'


def test_glm_loop_tp2_sequence_parallel_matches_tp1(glm_loop_reference):
    root, weights_dir, ref_path = glm_loop_reference
    _run_parallel(root, weights_dir, ref_path, tp=2, ep=1, sequence_parallel=True)


def test_glm_loop_ep2_matches_ep1(glm_loop_reference):
    root, weights_dir, ref_path = glm_loop_reference
    _run_parallel(root, weights_dir, ref_path, tp=1, ep=2, sequence_parallel=False)


def test_glm_loop_tp2_sharded_state_dict_layout(glm_loop_reference):
    root, weights_dir, ref_path = glm_loop_reference
    ref = torch.load(ref_path, weights_only=False)['tensors']
    out_prefix = str(root / 'sharded-rank')
    mp.spawn(_metadata_worker, args=(2, str(root / 'sharded-init'), weights_dir, out_prefix), nprocs=2, join=True)
    meta_paths = [f'{out_prefix}{rank}.pt' for rank in range(2)]
    shards = [torch.load(path, weights_only=False) for path in meta_paths]
    for key in _REF_TENSORS:
        assert key in shards[0] and key in shards[1], f'{key} missing from sharded_state_dict'
    embedding = [shards[rank]['language_model.embedding.word_embeddings.weight'] for rank in range(2)]
    assert embedding[0]['global_shape'] == (256, 256)
    assert embedding[0]['local_shape'] == (128, 256)
    for rank in range(2):
        assert embedding[rank]['offset'] == (rank * 128, 0)
    torch.testing.assert_close(
        torch.cat([item['data'] for item in embedding], dim=0),
        ref['language_model.embedding.word_embeddings.weight'],
        atol=1e-5,
        rtol=1e-5)
    proj_key = 'language_model.decoder.layers.0.self_attention.linear_proj.weight'
    proj = [shards[rank][proj_key] for rank in range(2)]
    assert proj[0]['global_shape'] == (256, 512) and proj[0]['local_shape'] == (256, 256)
    for rank in range(2):
        assert proj[rank]['offset'] == (0, rank * 256)
    torch.testing.assert_close(
        torch.cat([item['data'] for item in proj], dim=1),
        ref['language_model.decoder.layers.0.self_attention.linear_proj.weight'],
        atol=1e-5,
        rtol=1e-5)
    kv_up = [
        shards[rank]['language_model.decoder.layers.0.self_attention.linear_kv_up_proj.weight'] for rank in range(2)
    ]
    assert kv_up[0]['global_shape'] == (1024, 128) and kv_up[0]['local_shape'] == (512, 128)
    for rank in range(2):
        assert kv_up[rank]['offset'] == (rank * 512, 0)
    torch.testing.assert_close(
        torch.cat([item['data'] for item in kv_up], dim=0),
        ref['language_model.decoder.layers.0.self_attention.linear_kv_up_proj.weight'],
        atol=1e-5,
        rtol=1e-5)
    for key in ('language_model.decoder.loop_gates.0.weight', 'language_model.decoder.loop_gates.0.bias',
                'language_model.decoder.layers.0.input_layernorm.weight'):
        for rank in range(2):
            item = shards[rank][key]
            assert item['global_shape'] == item['local_shape'], f'{key} must stay replicated'
            assert item['offset'] == (0, ) * len(item['global_shape'])
            torch.testing.assert_close(item['data'], ref[key], atol=1e-5, rtol=1e-5)
