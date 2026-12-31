# Copyright (c) ModelScope Contributors. All rights reserved.
"""Single-GPU checks for GLM-5.4 (`glm_loop`): export/reload, backward, recompute, MTP, guards.

The HF ``glm_loop`` architecture is not in released transformers; these tests exercise the
mcore-bridge path with self-contained tiny configs.
"""
import os
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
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


def _exported_state(cfg, model, path, peft_format=False):
    cfg.bridge.save_weights([model], str(path), peft_format=peft_format)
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
        assert cp_cfg.disable_parameter_transpose_cache is True
        assert cp_cfg.hetereogenous_dist_checkpoint is True
        assert cp_cfg.dsa_kernel_backend == 'none'

        hf_config = _TinyGlmConfig(name_or_path='')
        hf_config.quantization_config = {'quant_method': 'mxfp8'}
        cfg = MLAModelConfig(**_values(hf_config))
        with pytest.raises(NotImplementedError, match='mxfp8'):
            get_mcore_model(cfg)


def _wide_expert_config():
    """Small-width GLM-5.4 with the real 256 routed experts (keeps TE/expert-count limits observable)."""
    config = _TinyGlmConfig(name_or_path='')
    text = config.text_config
    text.hidden_size = 64
    text.intermediate_size = 64
    text.moe_intermediate_size = 16
    text.num_attention_heads = 4
    text.num_key_value_heads = 4
    text.q_lora_rank = 32
    text.kv_lora_rank = 32
    text.qk_nope_head_dim = 16
    text.qk_rope_head_dim = 16
    text.v_head_dim = 16
    text.index_n_heads = 2
    text.index_head_dim = 32
    text.index_topk = 8
    text.n_routed_experts = 256
    text.n_shared_experts = 1
    text.num_experts_per_tok = 8
    text.rope_parameters = {
        'mrope_section': [2, 3, 3],
        'rope_theta': 1000000,
        'rope_type': 'default',
        'partial_rotary_factor': 1.0,
    }
    text.max_position_embeddings = 1024
    text.mlp_layer_types = ['dense', 'dense', 'sparse', 'sparse', 'sparse', 'sparse']
    text.indexer_types = ['full', 'full', 'full', 'shared', 'shared', 'full']
    return config


def test_expert_bias_full_state_and_lora_freeze(tmp_path):
    """ETLB ``expert_bias`` must be saved/restored as non-parameter state and frozen under LoRA."""
    from megatron.core import parallel_state
    from megatron.core.distributed.finalize_model_grads import _update_router_expert_bias
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from peft import LoraConfig, get_peft_model

    with _parallel_context():
        cfg, model = _build_model()
        routers = [m for n, m in model.named_modules() if n.endswith('.mlp.router')]
        assert len(routers) == 4
        for index, router in enumerate(routers):
            assert 'expert_bias' in router._buffers and router.expert_bias.dtype == torch.float32
            assert not any(name.endswith('expert_bias') for name, _ in router.named_parameters())
            values = torch.linspace(-0.1, 0.2, router.expert_bias.numel(), device='cuda') + index
            router.expert_bias.data.copy_(values)
        inputs = _inputs()
        model.train()
        logits = _forward(model, inputs)
        loss = logits.float().square().mean()
        loss.backward()
        assert all(float(router.local_tokens_per_expert.sum()) > 0 for router in routers)
        before_update = [router.expert_bias.detach().clone() for router in routers]
        _update_router_expert_bias([model], cfg, tp_dp_cp_group=parallel_state.get_tensor_model_parallel_group())
        for router, before in zip(routers, before_update):
            assert float((router.expert_bias - before).abs().max()) > 0, 'expert_bias did not update'
        updated = [router.expert_bias.detach().clone() for router in routers]

        save_dir = tmp_path / 'full'
        saved = _exported_state(cfg, model, save_dir)
        exported_bias = {
            int(key.split('.layers.')[1].split('.')[0]): value
            for key, value in saved.items() if key.endswith('.mlp.gate.e_score_correction_bias')
        }
        assert sorted(exported_bias) == [2, 3, 4, 5]
        for layer_index, expected in zip((2, 3, 4, 5), updated):
            torch.testing.assert_close(exported_bias[layer_index], expected.cpu(), atol=1e-6, rtol=1e-6)

        model_parallel_cuda_manual_seed(999)
        cfg2, model2 = _build_model()
        cfg2.bridge.load_weights([model2], str(save_dir))
        routers2 = [m for n, m in model2.named_modules() if n.endswith('.mlp.router')]
        for router, expected in zip(routers2, updated):
            torch.testing.assert_close(router.expert_bias, expected, atol=0, rtol=0)

        model_parallel_cuda_manual_seed(123)
        cfg3, model3 = _build_model()
        peft_model = get_peft_model(
            model3,
            LoraConfig(r=2, lora_alpha=4, target_modules=['linear_q_up_proj', 'linear_kv_up_proj'], lora_dropout=0.))
        routers3 = [m for n, m in peft_model.named_modules() if n.endswith('.mlp.router')]
        frozen_bias = [router.expert_bias.detach().clone() for router in routers3]
        for router in routers3:
            assert router.frozen_expert_bias is True
            assert float(router.local_tokens_per_expert.sum()) == 0
        peft_model.train()
        out = _forward(peft_model, inputs)
        out.float().square().mean().backward()
        for router, before in zip(routers3, frozen_bias):
            torch.testing.assert_close(router.expert_bias, before, atol=0, rtol=0)
            assert float(router.local_tokens_per_expert.sum()) == 0
        adapter_dir = tmp_path / 'adapter'
        adapter_saved = _exported_state(cfg3, peft_model, adapter_dir, peft_format=True)
        assert adapter_saved and not any('e_score_correction_bias' in key for key in adapter_saved)


def test_glm_loop_lora_with_real_expert_count_small_width(tmp_path):
    """256 routed experts with small hidden width: grouped-expert LoRA attach/backward/export."""
    from peft import LoraConfig, get_peft_model

    with _parallel_context():
        cfg = MLAModelConfig(**_values(_wide_expert_config()))
        (model, ) = get_mcore_model(cfg)
        model = model.cuda()
        peft_model = get_peft_model(
            model,
            LoraConfig(
                r=2,
                lora_alpha=4,
                target_modules=['linear_q_up_proj', 'linear_kv_up_proj', 'linear_fc1', 'linear_fc2'],
                lora_dropout=0.))
        lora_params = [(n, p) for n, p in peft_model.named_parameters() if 'lora_' in n and p.requires_grad]
        routed = [(n, p) for n, p in lora_params if '.mlp.experts.' in n]
        # 4 sparse layers x 2 grouped linears x 256 experts x (A, B)
        assert len(routed) == 4 * 2 * 256 * 2
        inputs = _inputs()
        peft_model.train()
        out = _forward(peft_model, inputs)
        loss = out.float().square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for _, p in routed)
        assert any(p.grad.abs().sum() > 0 for _, p in routed)
        adapter_dir = tmp_path / 'adapter'
        saved = _exported_state(cfg, peft_model, adapter_dir, peft_format=True)
        expert_saved = [key for key in saved if '.mlp.experts.' in key]
        routed_fc1_a = [n for n, _ in routed if '.linear_fc1.' in n and '.lora_A.' in n]
        # HF's separate gate_proj/up_proj layout duplicates each fused fc1 lora_A and splits lora_B.
        assert len(expert_saved) == len(routed) + 2 * len(routed_fc1_a)


def test_glm_loop_one_step_save_and_lora_merge(tmp_path):
    """One optimizer step of full-parameter LM training round-trips; LoRA merge matches forward."""
    import torch.nn.functional as F
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from peft import LoraConfig, get_peft_model

    with _parallel_context():
        cfg, model = _build_model()
        inputs = _inputs()
        labels = torch.randint(0, 256, inputs['input_ids'].shape, device='cuda')
        model.train()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        with torch.no_grad():
            before = _forward(model, inputs).float()
        logits = _forward(model, inputs).float()
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            after = _forward(model, inputs).float()
        assert not torch.allclose(after, before, atol=1e-7)
        full_dir = tmp_path / 'full'
        _exported_state(cfg, model, full_dir)
        model_parallel_cuda_manual_seed(999)
        cfg2, model2 = _build_model()
        cfg2.bridge.load_weights([model2], str(full_dir))
        model2.eval()
        with torch.no_grad():
            reloaded = _forward(model2, inputs).float()
        torch.testing.assert_close(reloaded, after, atol=1e-5, rtol=1e-5)

        model_parallel_cuda_manual_seed(123)
        cfg3, model3 = _build_model()
        with torch.no_grad():
            base_logits = _forward(model3, inputs).float()
        peft_model = get_peft_model(
            model3,
            LoraConfig(
                r=2,
                lora_alpha=4,
                target_modules=['linear_q_up_proj', 'linear_kv_up_proj', 'linear_fc1', 'linear_fc2'],
                lora_dropout=0.))
        for name, parameter in peft_model.named_parameters():
            if 'lora_B' in name:
                torch.nn.init.normal_(parameter, std=0.05)
        peft_model.eval()
        short_inputs = {'input_ids': inputs['input_ids'][:, :12], 'position_ids': inputs['position_ids'][:, :12]}
        with torch.no_grad():
            pre_merge = _forward(peft_model, short_inputs).float()
        lora_layers = [m for m in peft_model.modules() if type(m).__name__ == 'LoraParallelLinear']
        before_weights = []
        expected_deltas = []
        for layer in lora_layers:
            base = layer.base_layer
            if hasattr(base, 'weight'):
                weights = [base.weight.detach().clone()]
            else:
                weights = [getattr(base, f'weight{i}').detach().clone() for i in range(base.num_gemms)]
            before_weights.append(weights)
            lora_a, lora_b = layer.lora_A['default'], layer.lora_B['default']
            if hasattr(base, 'weight'):
                a_weights, b_weights = [lora_a.weight], [lora_b.weight]
            else:
                a_weights = [getattr(lora_a, f'weight{i}') for i in range(lora_a.num_gemms)]
                b_weights = [getattr(lora_b, f'weight{i}') for i in range(lora_b.num_gemms)]
            scaling = layer.scaling['default']
            expected_deltas.append([(b.float() @ a.float()) * scaling for a, b in zip(a_weights, b_weights)])
        peft_model.merge_adapter()
        for layer, weights, deltas in zip(lora_layers, before_weights, expected_deltas):
            base = layer.base_layer
            merged_weights = [base.weight] if hasattr(
                base, 'weight') else [getattr(base, f'weight{i}') for i in range(base.num_gemms)]
            for merged_weight, before, delta in zip(merged_weights, weights, deltas):
                torch.testing.assert_close(merged_weight.detach() - before, delta, atol=1e-6, rtol=1e-5)
        with torch.no_grad():
            merged = _forward(peft_model, short_inputs).float()
        # Sequence < index_topk avoids top-k boundary flips; the remaining diff is TF32 GEMM rounding.
        torch.testing.assert_close(merged, pre_merge, atol=1e-3, rtol=1e-3)
        merged_dir = tmp_path / 'merged'
        _exported_state(cfg3, peft_model, merged_dir, peft_format=False)
        model_parallel_cuda_manual_seed(999)
        cfg4, model4 = _build_model()
        cfg4.bridge.load_weights([model4], str(merged_dir))
        model4.eval()
        with torch.no_grad():
            merged_reloaded = _forward(model4, short_inputs).float()
        torch.testing.assert_close(merged_reloaded, pre_merge, atol=1e-3, rtol=1e-3)
        assert not torch.allclose(base_logits[:, :12], pre_merge, atol=1e-5)


def _lora_fresh_reload_worker(rank, init_file, base_dir, adapter_dir, out_path):
    try:
        torch.cuda.set_device(0)
        dist.init_process_group('nccl', init_method=f'file://{init_file}', rank=rank, world_size=1)
        from megatron.core import parallel_state
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from peft import PeftConfig, get_peft_model

        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1)
        model_parallel_cuda_manual_seed(123)
        cfg, model = _build_model()
        cfg.bridge.load_weights([model], base_dir)
        reloaded = get_peft_model(model, PeftConfig.from_pretrained(adapter_dir))
        cfg.bridge.load_weights([reloaded], adapter_dir, peft_format=True)
        reloaded.eval()
        with torch.no_grad():
            logits = _forward(reloaded, _inputs())
        torch.save(logits.detach().cpu(), out_path)
    finally:
        from megatron.core import parallel_state as ps

        if ps.model_parallel_is_initialized():
            ps.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


def test_lora_adapter_reloads_in_fresh_process(tmp_path):
    """Save a trained LoRA step to disk; a fresh process reloads base + adapter and matches logits."""
    from peft import LoraConfig, get_peft_model

    with _parallel_context():
        cfg, model = _build_model()
        inputs = _inputs()
        with torch.no_grad():
            base_logits = _forward(model, inputs).float()
        peft_model = get_peft_model(
            model,
            LoraConfig(
                r=2,
                lora_alpha=4,
                target_modules=['linear_q_up_proj', 'linear_kv_up_proj', 'linear_fc1', 'linear_fc2'],
                lora_dropout=0.))
        for name, parameter in peft_model.named_parameters():
            if 'lora_B' in name:
                torch.nn.init.normal_(parameter, std=0.05)
        base_before = {
            name: parameter.detach().clone()
            for name, parameter in peft_model.named_parameters() if 'lora_' not in name
        }
        lora_before = {
            name: parameter.detach().clone()
            for name, parameter in peft_model.named_parameters() if 'lora_' in name and parameter.requires_grad
        }
        assert lora_before
        optimizer = torch.optim.SGD([
            parameter
            for name, parameter in peft_model.named_parameters() if 'lora_' in name and parameter.requires_grad
        ],
                                    lr=0.1)
        peft_model.train()
        loss = _forward(peft_model, inputs).float().square().mean()
        loss.backward()
        lora_params = [
            parameter for name, parameter in peft_model.named_parameters()
            if 'lora_' in name and parameter.requires_grad
        ]
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in lora_params)
        optimizer.step()
        for name, parameter in peft_model.named_parameters():
            if name in base_before:
                torch.testing.assert_close(parameter, base_before[name], atol=0, rtol=0)
        assert any(not torch.equal(p.detach(), lora_before[n]) for n, p in peft_model.named_parameters()
                   if n in lora_before)
        peft_model.eval()
        with torch.no_grad():
            expected = _forward(peft_model, inputs).float()
        assert not torch.allclose(expected, base_logits, atol=1e-7)

        base_dir = tmp_path / 'base'
        adapter_dir = tmp_path / 'adapter'
        base_model = peft_model.base_model.model
        _exported_state(cfg, base_model, base_dir, peft_format=False)
        adapter_saved = _exported_state(cfg, peft_model, adapter_dir, peft_format=True)
        peft_model.peft_config['default'].save_pretrained(str(adapter_dir))
        fc1_a_count = sum(1 for name in lora_before if '.linear_fc1.' in name and '.lora_A.' in name)
        assert len(adapter_saved) == len(lora_before) + 2 * fc1_a_count
        torch.save(expected.detach().cpu(), tmp_path / 'expected.pt')

    out_path = tmp_path / 'actual.pt'
    mp.spawn(
        _lora_fresh_reload_worker,
        args=(str(tmp_path / 'init'), str(base_dir), str(adapter_dir), str(out_path)),
        nprocs=1,
        join=True)
    actual = torch.load(out_path, weights_only=False).float()
    torch.testing.assert_close(actual, expected.detach().cpu(), atol=1e-5, rtol=1e-5)
