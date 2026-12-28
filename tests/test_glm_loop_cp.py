# Copyright (c) ModelScope Contributors. All rights reserved.
"""Two-GPU context-parallel check for GLM-5.4: CP2 forward/backward must match CP1.

Covers both the padded (bshd) and packed (THD) DSA masks, whose CP ``[start, end)`` bounds come
from different megatron-core paths (position ids vs packed query positions). The loop's cycle-0
key/top-k are banked per CP rank and the two banks are stacked so DSA's all-gather CP moves both.
"""
import os
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_glm_loop import _glm_loop_mcore_available
from transformers import PretrainedConfig

pytestmark = [
    pytest.mark.accel(2),
    pytest.mark.skipif(not _glm_loop_mcore_available(), reason='GLM-5.4 requires megatron-core >= 0.21'),
]

_TINY_TEXT = dict(
    model_type='glm_loop_text',
    vocab_size=256,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    hidden_size=256,
    intermediate_size=512,
    moe_intermediate_size=128,
    num_hidden_layers=6,
    num_attention_heads=8,
    num_key_value_heads=8,
    n_routed_experts=8,
    n_shared_experts=1,
    num_experts_per_tok=2,
    n_group=1,
    topk_group=1,
    routed_scaling_factor=2.5,
    norm_topk_prob=True,
    scoring_func='sigmoid',
    topk_method='noaux_tc',
    q_lora_rank=128,
    kv_lora_rank=128,
    qk_nope_head_dim=64,
    qk_rope_head_dim=64,
    v_head_dim=64,
    index_topk=16,
    index_head_dim=128,
    index_n_heads=8,
    indexer_rope_interleave=True,
    indexer_types=['full', 'full', 'full', 'shared', 'shared', 'full'],
    mlp_layer_types=['dense', 'dense', 'sparse', 'sparse', 'sparse', 'sparse'],
    loop_prelude_layers=2,
    loop_layers=2,
    loop_cycles=2,
    loop_coda_layers=2,
    loop_swa_window=8,
    rms_norm_eps=1e-5,
    max_position_embeddings=1024,
    tie_word_embeddings=False,
    attention_bias=False,
    attention_dropout=0.0,
    hidden_act='silu',
    moe_router_dtype='float32',
    first_k_dense_replace=2,
    layer_types=['indexed_attention'] * 6,
    num_nextn_predict_layers=0,
    index_share_for_mtp_iteration=True,
    rope_parameters={
        'mrope_section': [8, 12, 12],
        'partial_rotary_factor': 1.0,
        'rope_theta': 1000000,
        'rope_type': 'default',
    },
    rope_interleave=True,
    position_embedding_type='mrope-interleave',
)


class _TinyTextConfig(PretrainedConfig):

    model_type = 'glm_loop_text'

    def __init__(self, **kwargs):
        super().__init__(**{**_TINY_TEXT, **kwargs})


class _TinyGlmConfig(PretrainedConfig):

    model_type = 'glm_loop'

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.text_config = _TinyTextConfig()
        self.tie_word_embeddings = False
        self.architectures = ['GlmLoopForConditionalGeneration']


def _build_model(cp_size):
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    from mcore_bridge.config import MLAModelConfig
    from mcore_bridge.config.parser import hf_to_mcore_config
    from mcore_bridge.model.register import get_mcore_model

    model_parallel_cuda_manual_seed(123)
    values = hf_to_mcore_config(_TinyGlmConfig(name_or_path=''))
    values.update(
        params_dtype=torch.float32,
        pipeline_dtype=torch.float32,
        bf16=False,
        fp16=False,
        perform_initialization=True,
        use_cpu_initialization=False,
        overlap_p2p_comm=False,
        context_parallel_size=cp_size,
        cp_comm_type='allgather',
        language_model_only=True,
        recompute_granularity=None)
    cfg = MLAModelConfig(**values)
    (model, ) = get_mcore_model(cfg)
    return model.cuda()


def _padded_fixture():
    torch.manual_seed(0)
    ids = torch.randint(0, 256, (1, 24), device='cuda')
    pos = torch.arange(24, device='cuda').unsqueeze(0)
    probe = torch.randn(1, 24, 256, generator=torch.Generator(device='cpu').manual_seed(1)).cuda()
    return ids, pos, probe, None


def _packed_fixture():
    torch.manual_seed(0)
    lengths = (8, 16)
    total = sum(lengths)
    ids = torch.randint(0, 256, (1, total), device='cuda')
    pos = torch.cat([torch.arange(n, device='cuda') for n in lengths]).unsqueeze(0)
    probe = torch.randn(1, total, 256, generator=torch.Generator(device='cpu').manual_seed(1)).cuda()
    from megatron.core.packed_seq_params import PackedSeqParams

    cu = torch.tensor([0, 8, 24], dtype=torch.int32, device='cuda')
    packed = PackedSeqParams(
        qkv_format='thd', cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=max(lengths), max_seqlen_kv=max(lengths))
    return ids, pos, probe, packed


def _forward(model, ids, pos, packed):
    out = model(ids, pos, None, packed_seq_params=packed)
    return out[0] if isinstance(out, tuple) else out


def _init_weights(model):
    """Deterministic HF-scale weights (avoid mcore's random-init routing ties)."""
    generator = torch.Generator(device='cpu').manual_seed(7)
    with torch.no_grad():
        for name, param in model.named_parameters():
            std = 0.05 if 'expert_bias' in name else 0.02
            param.copy_(torch.randn(param.shape, generator=generator).to(device=param.device, dtype=param.dtype) * std)


def _cp1_worker(rank, init_file, ref_path):
    try:
        torch.cuda.set_device(0)
        dist.init_process_group('nccl', init_method=f'file://{init_file}', rank=rank, world_size=1)
        from megatron.core import parallel_state

        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1)
        model = _build_model(1)
        _init_weights(model)
        state = {}
        for key, value in model.state_dict().items():
            if key.endswith('._extra_state'):
                continue
            assert value is not None, key
            state[key] = value.cpu()
        ref = {'state': state}
        for name, fixture in (('padded', _padded_fixture), ('packed', _packed_fixture)):
            ids, pos, probe, packed = fixture()
            model.eval()
            with torch.no_grad():
                logits = _forward(model, ids, pos, packed)
            model.train()
            for param in model.parameters():
                param.grad = None
            out = _forward(model, ids, pos, packed)
            loss = (out.float() * probe).sum()
            loss.backward()
            grads = {
                key: param.grad.detach().cpu()
                for key, param in model.named_parameters() if param.requires_grad and param.grad is not None
            }
            ref[name] = {'logits': logits.detach().cpu(), 'grads': grads}
        torch.save(ref, ref_path)
    finally:
        from megatron.core import parallel_state as ps

        if ps.model_parallel_is_initialized():
            ps.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


def _cp2_worker(rank, world_size, init_file, ref_path, record):
    try:
        torch.cuda.set_device(rank)
        dist.init_process_group('nccl', init_method=f'file://{init_file}', rank=rank, world_size=world_size)
        from megatron.core import parallel_state
        from megatron.core.transformer.experimental_attention_variant.dsa_layout import build_zigzag_cp_local_positions

        from mcore_bridge.utils import split_cp_inputs

        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=world_size)
        model = _build_model(world_size)
        ref = torch.load(ref_path, weights_only=False)
        missing, unexpected = model.load_state_dict(ref['state'], strict=False)
        missing = [key for key in missing if not key.endswith('._extra_state')]
        assert not missing and not unexpected, (missing, unexpected)
        for name, fixture in (('padded', _padded_fixture), ('packed', _packed_fixture)):
            ids, pos, probe, packed = fixture()
            if packed is None:
                local_idx = build_zigzag_cp_local_positions(ids.shape[1], world_size, rank, ids.device)
                local_ids = ids[:, local_idx]
                local_pos = local_idx.unsqueeze(0)
                local_probe = probe[:, local_idx]
            else:
                cu = packed.cu_seqlens_q
                local_idx = split_cp_inputs(torch.arange(ids.shape[1], device='cuda').unsqueeze(0), cu, -1)[0]
                local_ids = split_cp_inputs(ids, cu, -1)
                local_pos = split_cp_inputs(pos, cu, -1)
                local_probe = split_cp_inputs(probe, cu, 1)

            model.eval()
            with torch.no_grad():
                logits = _forward(model, local_ids, local_pos, packed)
            expected = ref[name]['logits'][:, local_idx.cpu()]
            diff = float((logits.float().cpu() - expected.float()).abs().max())
            print(f'[rank{rank}] {name} logits max diff {diff:.3e}', flush=True)
            torch.testing.assert_close(logits.float().cpu(), expected.float(), atol=1e-5, rtol=1e-5, msg=name)

            model.train()
            for param in model.parameters():
                param.grad = None
            out = _forward(model, local_ids, local_pos, packed)
            loss = (out.float() * local_probe).sum()
            loss.backward()
            # Finish every collective before asserting: an assertion on one rank must never leave
            # the peer blocked in a pending all_reduce.
            cp2_grads = {}
            for key, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                has_grad = param.grad is not None
                grad = param.grad.detach().clone() if has_grad else torch.zeros_like(param)
                dist.all_reduce(grad, op=dist.ReduceOp.SUM)
                flag = torch.tensor([int(has_grad)], dtype=torch.int32, device=grad.device)
                dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                cp2_grads[key] = grad.cpu() if int(flag.item()) else None
            ref_grads = ref[name]['grads']
            assert set(cp2_grads) == set(ref_grads), (name, sorted(set(cp2_grads) ^ set(ref_grads)))
            for key, expected in ref_grads.items():
                grad = cp2_grads[key]
                assert grad is not None, f'{name}:{key} is missing a gradient on a CP rank'
                assert torch.isfinite(grad).all(), f'{name}:{key} has a non-finite gradient'
                diff = grad - expected
                scale = float(expected.abs().max())
                max_err = float(diff.abs().max())
                rel_l2 = float(diff.norm() / expected.norm().clamp_min(1e-30))
                # Scale-aware checks: rel_l2 catches fully dropped/zeroed gradients at any scale,
                # max_err catches a single bad element (measured worst: rel_l2 5.3e-4).
                assert max_err <= 2e-6 + 5e-4 * scale and rel_l2 <= 1e-3, (
                    f'{name}:{key} grad max_err={max_err:.3e} (scale={scale:.3e}) rel_l2={rel_l2:.3e}')
        record['error'] = None
    except Exception as exc:  # noqa: BLE001 -- surfaced to the parent as the measurement
        record['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        from megatron.core import parallel_state as ps

        if ps.model_parallel_is_initialized():
            ps.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


def test_glm_loop_cp2_matches_cp1_on_padded_and_packed_batches(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip('requires 2 CUDA devices')
    if int(os.environ.get('WORLD_SIZE', '1')) > 1:
        pytest.skip('single-launcher test; torchrun uses test_parallel_*')
    ref_path = str(tmp_path / 'cp_ref.pt')
    mp.spawn(_cp1_worker, args=(str(tmp_path / 'cp1-init'), ref_path), nprocs=1, join=True)
    manager = mp.Manager()
    record = manager.dict()
    mp.spawn(_cp2_worker, args=(2, str(tmp_path / 'cp2-init'), ref_path, record), nprocs=2, join=True)
    assert record.get('error') is None, f'CP2 worker failed: {record.get("error")}'


# --- GLM-5.4 multimodal context-parallel check (padded and packed image batches) ---


def _mm_hf_config():
    from test_glm_loop_multimodal import _TOKENS, _TinyVisionConfig

    config = _TinyGlmConfig(name_or_path='')
    config.vision_config = _TinyVisionConfig()
    for key, value in _TOKENS.items():
        setattr(config, key, value)
    return config


def _build_mm_model(cp_size):
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    from mcore_bridge.config import MLAModelConfig
    from mcore_bridge.config.parser import hf_to_mcore_config
    from mcore_bridge.model.register import get_mcore_model

    model_parallel_cuda_manual_seed(123)
    values = hf_to_mcore_config(_mm_hf_config())
    values.update(
        params_dtype=torch.float32,
        pipeline_dtype=torch.float32,
        bf16=False,
        fp16=False,
        perform_initialization=True,
        use_cpu_initialization=False,
        overlap_p2p_comm=False,
        language_model_only=False,
        context_parallel_size=cp_size,
        cp_comm_type='allgather',
        recompute_granularity=None)
    cfg = MLAModelConfig(**values)
    (model, ) = get_mcore_model(cfg)
    return model.cuda()


def _mm_fixtures():
    from megatron.core.packed_seq_params import PackedSeqParams
    from test_glm_loop_multimodal import _PATCH_DIM, _rope_index

    generator = torch.Generator(device='cpu').manual_seed(11)
    pixels = torch.randn(16, _PATCH_DIM, generator=generator).cuda()
    grid = torch.tensor([[1, 4, 4]], device='cuda')
    probe_gen = torch.Generator(device='cpu').manual_seed(5)
    padded_ids = torch.tensor([[10, 11, 202, 200, 200, 200, 200, 203, 12, 13, 14, 15]], device='cuda')
    padded_types = torch.zeros_like(padded_ids)
    padded_types[padded_ids == 200] = 1
    padded_pos = _rope_index(padded_ids.cpu(), padded_types.cpu(), image_grid_thw=grid.cpu()).cuda()
    padded_probe = torch.randn(1, 12, 256, generator=probe_gen).cuda()

    doc0_ids = torch.tensor([[10, 202, 200, 200, 200, 200, 11, 12]], device='cuda')
    doc0_types = torch.zeros_like(doc0_ids)
    doc0_types[doc0_ids == 200] = 1
    doc0_pos = _rope_index(doc0_ids.cpu(), doc0_types.cpu(), image_grid_thw=grid.cpu())
    doc1_ids = torch.tensor([[20, 21, 22, 23, 24, 25, 26, 27]], device='cuda')
    doc1_types = torch.zeros_like(doc1_ids)
    doc1_pos = torch.arange(8).view(1, 1, 8).expand(3, 1, 8)
    packed_ids = torch.cat([doc0_ids, doc1_ids], dim=1)
    packed_types = torch.cat([doc0_types, doc1_types], dim=1)
    packed_pos = torch.cat([doc0_pos, doc1_pos], dim=2).cuda()
    packed_probe = torch.randn(1, 16, 256, generator=probe_gen).cuda()
    cu = torch.tensor([0, 8, 16], dtype=torch.int32, device='cuda')
    packed = PackedSeqParams(qkv_format='thd', cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=8, max_seqlen_kv=8)
    return {
        'padded':
        dict(
            ids=padded_ids,
            types=padded_types,
            pos=padded_pos,
            probe=padded_probe,
            pixel_values=pixels,
            grid=grid,
            packed=None),
        'packed':
        dict(
            ids=packed_ids,
            types=packed_types,
            pos=packed_pos,
            probe=packed_probe,
            pixel_values=pixels,
            grid=grid,
            packed=packed),
    }


def _mm_forward(model, ids, pos, types, pixel_values, grid, packed):
    out = model(
        ids,
        pos,
        None,
        packed_seq_params=packed,
        mm_token_type_ids=types,
        pixel_values=pixel_values,
        image_grid_thw=grid)
    return out[0] if isinstance(out, tuple) else out


def _mm_cp1_worker(rank, init_file, ref_path):
    try:
        torch.cuda.set_device(0)
        dist.init_process_group('nccl', init_method=f'file://{init_file}', rank=rank, world_size=1)
        from megatron.core import parallel_state

        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1)
        model = _build_mm_model(1)
        _init_weights(model)
        state = {key: value.cpu() for key, value in model.state_dict().items() if not key.endswith('._extra_state')}
        ref = {'state': state}
        for name, fx in _mm_fixtures().items():
            ids, pos, types = fx['ids'], fx['pos'], fx['types']
            model.eval()
            with torch.no_grad():
                logits = _mm_forward(model, ids, pos, types, fx['pixel_values'], fx['grid'], fx['packed'])
            model.train()
            for param in model.parameters():
                param.grad = None
            out = _mm_forward(model, ids, pos, types, fx['pixel_values'], fx['grid'], fx['packed'])
            loss = (out.float() * fx['probe']).sum()
            loss.backward()
            grads = {
                key: param.grad.detach().cpu()
                for key, param in model.named_parameters() if param.requires_grad and param.grad is not None
            }
            ref[name] = {'logits': logits.detach().cpu(), 'grads': grads}
        torch.save(ref, ref_path)
    finally:
        from megatron.core import parallel_state as ps

        if ps.model_parallel_is_initialized():
            ps.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


def _mm_cp2_worker(rank, world_size, init_file, ref_path, record):
    try:
        torch.cuda.set_device(rank)
        dist.init_process_group('nccl', init_method=f'file://{init_file}', rank=rank, world_size=world_size)
        from megatron.core import parallel_state
        from megatron.core.transformer.experimental_attention_variant.dsa_layout import build_zigzag_cp_local_positions

        from mcore_bridge.utils import split_cp_inputs

        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=world_size)
        model = _build_mm_model(world_size)
        ref = torch.load(ref_path, weights_only=False)
        missing, unexpected = model.load_state_dict(ref['state'], strict=False)
        missing = [key for key in missing if not key.endswith('._extra_state')]
        assert not missing and not unexpected, (missing, unexpected)
        for name, fx in _mm_fixtures().items():
            ids, pos, types, probe = fx['ids'], fx['pos'], fx['types'], fx['probe']
            packed = fx['packed']
            if packed is None:
                local_idx = build_zigzag_cp_local_positions(ids.shape[1], world_size, rank, ids.device)
                local_ids = ids[:, local_idx]
                local_types = types[:, local_idx]
                local_pos = pos[:, :, local_idx]
                local_probe = probe[:, local_idx]
            else:
                cu = packed.cu_seqlens_q
                local_idx = split_cp_inputs(torch.arange(ids.shape[1], device='cuda').unsqueeze(0), cu, -1)[0]
                local_ids = split_cp_inputs(ids, cu, -1)
                local_types = split_cp_inputs(types, cu, -1)
                local_pos = split_cp_inputs(pos, cu, -1)
                local_probe = split_cp_inputs(probe, cu, 1)

            model.eval()
            with torch.no_grad():
                logits = _mm_forward(model, local_ids, local_pos, local_types, fx['pixel_values'], fx['grid'], packed)
            expected = ref[name]['logits'][:, local_idx.cpu()]
            diff = float((logits.float().cpu() - expected.float()).abs().max())
            print(f'[rank{rank}] {name} image logits max diff {diff:.3e}', flush=True)
            torch.testing.assert_close(logits.float().cpu(), expected.float(), atol=1e-5, rtol=1e-5, msg=name)

            model.train()
            for param in model.parameters():
                param.grad = None
            out = _mm_forward(model, local_ids, local_pos, local_types, fx['pixel_values'], fx['grid'], packed)
            loss = (out.float() * local_probe).sum()
            loss.backward()
            cp2_grads = {}
            for key, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                has_grad = param.grad is not None
                grad = param.grad.detach().clone() if has_grad else torch.zeros_like(param)
                dist.all_reduce(grad, op=dist.ReduceOp.SUM)
                flag = torch.tensor([int(has_grad)], dtype=torch.int32, device=grad.device)
                dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                cp2_grads[key] = grad.cpu() if int(flag.item()) else None
            ref_grads = ref[name]['grads']
            assert set(cp2_grads) == set(ref_grads), (name, sorted(set(cp2_grads) ^ set(ref_grads)))
            for key, expected_grad in ref_grads.items():
                grad = cp2_grads[key]
                assert grad is not None, f'{name}:{key} is missing a gradient on a CP rank'
                assert torch.isfinite(grad).all(), f'{name}:{key} has a non-finite gradient'
                diff = grad - expected_grad
                scale = float(expected_grad.abs().max())
                max_err = float(diff.abs().max())
                rel_l2 = float(diff.norm() / expected_grad.norm().clamp_min(1e-30))
                # Packed image batches exercise different TE fp32 (TF32) GEMM shapes; measured
                # worst is rel_l2 ~2.5e-4 / max_err ~6e-4 * scale.
                assert max_err <= 2e-6 + 1e-3 * scale and rel_l2 <= 1.5e-3, (
                    f'{name}:{key} grad max_err={max_err:.3e} (scale={scale:.3e}) rel_l2={rel_l2:.3e}')
        record['error'] = None
    except Exception as exc:  # noqa: BLE001 -- surfaced to the parent as the measurement
        record['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        from megatron.core import parallel_state as ps

        if ps.model_parallel_is_initialized():
            ps.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


def test_glm_loop_cp2_matches_cp1_on_image_batches(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip('requires 2 CUDA devices')
    if int(os.environ.get('WORLD_SIZE', '1')) > 1:
        pytest.skip('single-launcher test; torchrun uses test_parallel_*')
    ref_path = str(tmp_path / 'mm_cp_ref.pt')
    mp.spawn(_mm_cp1_worker, args=(str(tmp_path / 'mm-cp1-init'), ref_path), nprocs=1, join=True)
    manager = mp.Manager()
    record = manager.dict()
    mp.spawn(_mm_cp2_worker, args=(2, str(tmp_path / 'mm-cp2-init'), ref_path, record), nprocs=2, join=True)
    assert record.get('error') is None, f'CP2 image worker failed: {record.get("error")}'
