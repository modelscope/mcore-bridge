# Copyright (c) ModelScope Contributors. All rights reserved.
"""Single-GPU checks for GLM-5.4 (`glm_loop`): export/reload, backward, recompute, MTP, guards.

The HF ``glm_loop`` architecture is not in released transformers; these tests exercise the
mcore-bridge path with self-contained tiny configs.
"""
import os
import pytest
import torch
import torch.distributed as dist
import uuid
from contextlib import contextmanager
from safetensors.torch import load_file
from transformers import PretrainedConfig

from mcore_bridge.config import MLAModelConfig
from mcore_bridge.config.parser import hf_to_mcore_config
from mcore_bridge.model.register import get_mcore_model


def _glm_loop_mcore_available():
    from megatron.core.transformer.transformer_config import TransformerConfig

    return 'dsa_kernel_backend' in TransformerConfig.__dataclass_fields__


pytestmark = [
    pytest.mark.accel(1),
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


@contextmanager
def _parallel_context():
    if not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        pytest.skip('this file runs in the single-rank pytest slot')
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')))
    created_group = False
    if not dist.is_initialized():
        init_method = f'file:///tmp/glm-loop-test-{uuid.uuid4().hex}'
        dist.init_process_group('nccl', init_method=init_method, rank=0, world_size=1)
        created_group = True
    initialized = False
    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1)
        initialized = True
    try:
        model_parallel_cuda_manual_seed(123)
        yield
    finally:
        if initialized:
            parallel_state.destroy_model_parallel()
        from mcore_bridge.bridge import gpt_bridge
        gpt_bridge.EP_PP_GROUP = gpt_bridge.EP_PP_RANK = gpt_bridge.EP_PP_SIZE = None
        if created_group and dist.is_initialized():
            dist.destroy_process_group()


def _values(hf_config=None, **overrides):
    hf_config = hf_config or _TinyGlmConfig(name_or_path='')
    values = hf_to_mcore_config(hf_config)
    values.update(
        params_dtype=torch.float32,
        pipeline_dtype=torch.float32,
        bf16=False,
        fp16=False,
        perform_initialization=True,
        use_cpu_initialization=False,
        overlap_p2p_comm=False,
        language_model_only=True)
    values.update(overrides)
    return values


def _build_model(**overrides):
    cfg = MLAModelConfig(**_values(**overrides))
    (model, ) = get_mcore_model(cfg)
    return cfg, model.cuda()


def _lm(model):
    return model.language_model if hasattr(model, 'language_model') else model


def _forward(model, inputs):
    out = model(inputs['input_ids'], inputs['position_ids'], None)
    return out[0] if isinstance(out, tuple) else out


def _exported_state(cfg, model, path):
    cfg.bridge.save_weights([model], str(path))
    state = {}
    for file in sorted(path.glob('*.safetensors')):
        state.update(load_file(str(file)))
    return state


def _inputs():
    torch.manual_seed(0)
    return dict(
        input_ids=torch.randint(0, 256, (1, 24), device='cuda'),
        position_ids=torch.arange(24, device='cuda').unsqueeze(0))


def test_tiny_forward_backward_export_and_reload(tmp_path):
    with _parallel_context():
        cfg, model = _build_model()
        model.train()
        inputs = _inputs()
        logits = _forward(model, inputs)
        assert torch.isfinite(logits).all()
        loss = logits.float().square().mean()
        loss.backward()

        gates = _lm(model).decoder.loop_gates
        assert all(g.weight.grad is not None and g.weight.grad.norm() > 0 for g in gates)
        expert_grads = [p.grad for n, p in model.named_parameters() if '.layers.2.mlp.experts.' in n]
        assert any(g is not None and g.norm() > 0 for g in expert_grads)
        assert all(not p.requires_grad for n, p in model.named_parameters() if '.indexer.' in n)
        router = _lm(model).decoder.layers[2].mlp.router
        assert float(router.local_tokens_per_expert.sum()) > 0

        save_dir = tmp_path / 'hf'
        saved = _exported_state(cfg, model, save_dir)
        assert 'loop_region_gate_1_0.weight' in saved and 'loop_region_gate_1_1.bias' in saved
        assert any('.mlp.experts.' in key for key in saved)
        assert any('.indexer.wk.weight' in key for key in saved)
        assert not any('.layers.3.self_attn.indexer.' in key for key in saved)
        assert not any('.layers.6.' in key for key in saved)

        # Fresh, differently seeded model must reload every exported tensor and reproduce logits.
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        model_parallel_cuda_manual_seed(999)
        cfg2, model2 = _build_model()
        cfg2.bridge.load_weights([model2], str(save_dir))
        model.eval()
        model2.eval()
        with torch.no_grad():
            logits2 = _forward(model2, inputs)
        torch.testing.assert_close(logits2.float(), logits.detach().float(), atol=1e-5, rtol=1e-5)


def test_bf16_full_recompute_matches_plain(tmp_path):
    with _parallel_context():
        inputs = _inputs()
        plain_dir = tmp_path / 'plain'

        def run(recompute, save_dir=None, load_dir=None):
            overrides = dict(
                params_dtype=torch.bfloat16,
                pipeline_dtype=torch.bfloat16,
                bf16=True,
                recompute_granularity=recompute,
                recompute_method='uniform' if recompute else None,
                recompute_num_layers=1 if recompute else None)
            cfg, model = _build_model(**overrides)
            if save_dir is not None:
                cfg.bridge.save_weights([model], str(save_dir))
            if load_dir is not None:
                cfg.bridge.load_weights([model], str(load_dir))
            model.train()
            router = _lm(model).decoder.layers[2].mlp.router
            before = router.local_tokens_per_expert.detach().clone()
            out = _forward(model, inputs)
            after_fwd = router.local_tokens_per_expert.detach().clone()
            loss = out.float().square().mean()
            loss.backward()
            after_bwd = router.local_tokens_per_expert.detach().clone()
            grads = {}
            for name, p in model.named_parameters():
                if p.requires_grad and p.grad is not None and any(
                        key in name for key in ('loop_gates', 'layers.2.mlp.experts', 'layers.2.mlp.router',
                                                'self_attention.linear_proj')):
                    grads[name] = p.grad.detach().float().clone()
            return out.detach().float(), grads, before, after_fwd, after_bwd

        plain = run(None, save_dir=plain_dir)
        recompute = run('full', load_dir=plain_dir)
        torch.testing.assert_close(recompute[0], plain[0], atol=1e-5, rtol=1e-5)
        assert plain[1].keys() == recompute[1].keys()
        assert plain[1], 'no sampled gradients'
        for name in plain[1]:
            torch.testing.assert_close(recompute[1][name], plain[1][name], atol=1e-5, rtol=1e-5)
        for counts in (plain[2:], recompute[2:]):
            before, after_fwd, after_bwd = counts
            assert float((after_fwd - before).abs().max()) > 0
            assert float((after_bwd - after_fwd).abs().max()) == 0


def test_mtp_layer_export_and_reload(tmp_path):
    with _parallel_context():
        cfg, model = _build_model(mtp_num_layers=1)
        model.eval()
        logits = _forward(model, _inputs())
        assert torch.isfinite(logits).all()
        saved = _exported_state(cfg, model, tmp_path / 'mtp')
        mtp_keys = [key for key in saved if '.layers.6.' in key]
        assert mtp_keys
        assert any('.layers.6.eh_proj.weight' in key for key in saved)
        assert any('.layers.6.mlp.experts.' in key for key in saved)


def test_config_guards():
    with _parallel_context():
        with pytest.raises(NotImplementedError, match='selective'):
            MLAModelConfig(**_values(recompute_granularity='selective'))
        with pytest.raises(NotImplementedError, match='fp32'):
            MLAModelConfig(**_values(recompute_granularity='full'))
        with pytest.raises(NotImplementedError, match='pipeline_model_parallel_size=1'):
            MLAModelConfig(**_values(pipeline_model_parallel_size=2))
        # Context parallelism derives its DSA CP protocol and zigzag layout from the loop layers.
        cp_cfg = MLAModelConfig(**_values(context_parallel_size=2))
        assert cp_cfg.context_parallel_size == 2
        assert cp_cfg.cp_comm_type == 'allgather'
        assert cp_cfg.cp_partition_mode == 'zigzag'
        assert cp_cfg.attention_cp_layout == 'zigzag'
        assert cp_cfg.linear_cp_layout == 'zigzag'
        forced_cfg = MLAModelConfig(**_values(
            context_parallel_size=2,
            cp_comm_type='p2p',
            cp_partition_mode='contiguous',
            attention_cp_layout='contiguous',
            linear_cp_layout='contiguous'))
        assert forced_cfg.cp_comm_type == 'allgather'
        assert forced_cfg.cp_partition_mode == 'zigzag'
        assert forced_cfg.attention_cp_layout == 'zigzag'
        assert forced_cfg.linear_cp_layout == 'zigzag'
        with pytest.raises(ValueError, match='hetereogenous_dist_checkpoint'):
            MLAModelConfig(**_values(hetereogenous_dist_checkpoint=False))
        with pytest.raises(ValueError, match='dsa_kernel_backend'):
            MLAModelConfig(**_values(dsa_kernel_backend=None))
        with pytest.raises(ValueError, match='disable_parameter_transpose_cache'):
            MLAModelConfig(**_values(disable_parameter_transpose_cache=False))
        assert cp_cfg.disable_parameter_transpose_cache is True

        hf_config = _TinyGlmConfig(name_or_path='')
        hf_config.quantization_config = {'quant_method': 'mxfp8'}
        cfg = MLAModelConfig(**_values(hf_config))
        with pytest.raises(NotImplementedError, match='mxfp8'):
            get_mcore_model(cfg)
