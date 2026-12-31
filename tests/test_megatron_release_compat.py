# Copyright (c) ModelScope Contributors. All rights reserved.
"""Release-boundary contracts for the megatron-core >=0.18,<0.22 compatibility range."""
import copy
import inspect
import pytest
import torch

pytest.importorskip('megatron.core')


def test_glm_loop_import_survives_megatron_without_dsa_masking():
    """megatron-core 0.18 lacks dsa_masking and DSA._run_sparse_attention (GLM-5.4 rejects <0.21
    in config validation), but importing the model package must stay usable for other families."""
    import mcore_bridge.model  # noqa: F401
    from mcore_bridge.model.constant import ModelType

    assert ModelType.glm_loop == 'glm_loop'


class _BombCP:

    def size(self):
        raise AssertionError('mrope forward sliced position embeddings by CP')


def _mrope_reference(pos, section, head_dim, interleaved=False, rotary_interleaved=False):
    inv_freq = 1.0 / (10000**(torch.arange(0, head_dim, 2, dtype=torch.float64, device=pos.device) / head_dim))
    freqs = pos.to(torch.float64)[..., None] * inv_freq
    if interleaved:
        freqs_t = freqs[0].clone()
        for dim, offset in enumerate((1, 2), start=1):
            freqs_t[..., offset:section[dim] * 3:3] = freqs[dim, ..., offset:section[dim] * 3:3]
        emb = torch.cat((freqs_t, freqs_t), dim=-1)
    elif rotary_interleaved:
        emb = torch.cat([part[i % 3] for i, part in enumerate(freqs.split(section, dim=-1))], dim=-1)
        emb = emb.repeat_interleave(2, dim=-1)
    else:
        emb = torch.cat((freqs, freqs), dim=-1)
        emb = torch.cat([part[i % 3] for i, part in enumerate(emb.split([s * 2 for s in section], dim=-1))], dim=-1)
    return emb[..., None, :].transpose(0, 1).contiguous()


def _make_mrope(rotary_interleaved=False, interpolation=None):
    from megatron.core.models.common.embeddings.rotary_pos_embedding import MultimodalRotaryEmbedding

    kwargs = dict(
        kv_channels=16,
        rotary_percent=1.0,
        rotary_interleaved=rotary_interleaved,
        seq_len_interpolation_factor=interpolation,
        rotary_base=10000,
    )
    if 'cp_group' in inspect.signature(MultimodalRotaryEmbedding.__init__).parameters:
        kwargs['cp_group'] = _BombCP()
    return MultimodalRotaryEmbedding(**kwargs).cuda()


@pytest.mark.accel(1)
def test_mrope_wrapper_call_forms_and_numerics():
    from megatron.core.models.common.embeddings.rotary_pos_embedding import MultimodalRotaryEmbedding

    import mcore_bridge  # noqa: F401  -- installs the wrapper

    section = [2, 2, 4]
    batch, seq = 2, 5
    pos = torch.arange(seq, device='cuda').view(1, 1, seq).expand(3, batch, seq).clone() + 20000
    cp = _BombCP()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        emb = _make_mrope()
        forward = MultimodalRotaryEmbedding.forward
        assert list(inspect.signature(forward).parameters)[:5] == [
            'self', 'position_ids', 'mrope_section', 'packed_seq', 'cp_group'
        ]
        expected = _mrope_reference(pos, section, 16)
        forms = [
            lambda: forward(emb, pos, section),
            # 0.18-0.20 callers pass cp_group by keyword (the old positional slot is still accepted).
            lambda: forward(emb, pos, section, cp),
            lambda: forward(emb, pos, section, cp_group=cp),
            # 0.21 upstream positional form: packed_seq, then cp_group.
            lambda: forward(emb, pos, section, True),
            lambda: forward(emb, pos, section, True, cp),
            lambda: forward(emb, pos, section, packed_seq=True, cp_group=cp),
            lambda: forward(emb, pos, mrope_section=section, mrope_interleaved=False),
        ]
        for call in forms:
            out = call()
            assert out.shape == (seq, batch, 1, 16)
            torch.testing.assert_close(out.double(), expected, atol=1e-4, rtol=1e-5)

        interleaved = forward(emb, pos, section, mrope_interleaved=True)
        torch.testing.assert_close(
            interleaved.double(), _mrope_reference(pos, section, 16, interleaved=True), atol=1e-4, rtol=1e-5)
        rotary = _make_mrope(rotary_interleaved=True)
        out = forward(rotary, pos, section)
        assert out.shape == (seq, batch, 1, 16)
        torch.testing.assert_close(
            out.double(), _mrope_reference(pos, section, 16, rotary_interleaved=True), atol=1e-4, rtol=1e-5)
        interp = _make_mrope(interpolation=2.0)
        out = forward(interp, pos, section)
        torch.testing.assert_close(out.double(), _mrope_reference(pos.float() / 2, section, 16), atol=1e-4, rtol=1e-5)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


def test_glm5_unapplied_021_patch_is_rejected_at_glm_boundary(monkeypatch):
    from mcore_bridge.model.mm_gpts.glm5_next import require_glm5_hybrid
    from mcore_bridge.tools import apply_megatron_patch

    try:
        from megatron.core.ssm.kda_layer_config import KDALayerConfig  # noqa: F401
    except ImportError:
        pytest.skip('GLM-5.3 requires megatron-core 0.21')
    root = apply_megatron_patch.megatron_root()
    if apply_megatron_patch.is_dev_tree(root):
        pytest.skip('Megatron-LM dev trees are not a supported GLM target')
    monkeypatch.setattr(apply_megatron_patch, 'is_applied', lambda root: False)
    with pytest.raises(ImportError, match='apply_megatron_patch'):
        require_glm5_hybrid()


def test_glm5_rejects_megatron_dev_tree(monkeypatch):
    from mcore_bridge.model.mm_gpts.glm5_next import require_glm5_hybrid
    from mcore_bridge.tools import apply_megatron_patch

    try:
        from megatron.core.ssm.kda_layer_config import KDALayerConfig  # noqa: F401
    except ImportError:
        pytest.skip('GLM-5.3 requires megatron-core 0.21')
    monkeypatch.setattr(apply_megatron_patch, 'is_dev_tree', lambda root: True)
    with pytest.raises(ImportError, match='0.21 release only'):
        require_glm5_hybrid()


def test_masked_router_replay_uses_call_topk_idx_only_for_replay():
    from megatron.core.transformer.moe.router_replay import RouterReplay, RouterReplayAction

    from mcore_bridge.model.modules.router_replay import MaskedRouterReplay

    before = list(RouterReplay.global_router_replay_instances)
    try:
        replay = MaskedRouterReplay()
        scores = torch.tensor([[0.1, 0.5, 0.2, 0.9, 0.3], [0.4, 0.1, 0.8, 0.2, 0.5]])
        call_idx = torch.tensor([[3, 1], [2, 0]])
        native_idx = torch.tensor([[1, 3], [2, 0]])
        native_scores = scores.gather(1, native_idx)
        calls = []

        def default_topk(s, k, num_groups=None, group_topk=None):
            calls.append(1)
            return native_scores, native_idx

        replay.router_replay_action = RouterReplayAction.REPLAY_FORWARD
        replay.call_topk_idx = call_idx
        probs, indices = replay.get_replay_topk(scores, 2, default_compute_topk=default_topk)
        assert torch.equal(indices, call_idx) and torch.allclose(probs, scores.gather(1, call_idx)) and not calls

        replay.router_replay_action = RouterReplayAction.REPLAY_BACKWARD
        _, indices = replay.get_replay_topk(scores, 2, default_compute_topk=default_topk)
        assert torch.equal(indices, call_idx)

        replay.router_replay_action = RouterReplayAction.RECORD
        recorded = []
        replay.record_indices = lambda idx: recorded.append(idx)
        _, indices = replay.get_replay_topk(scores, 2, default_compute_topk=default_topk)
        assert torch.equal(indices, native_idx) and len(recorded) == 1

        replay.router_replay_action = RouterReplayAction.REPLAY_FORWARD
        replay.call_topk_idx = None
        replay.target_topk_idx = torch.tensor([[4, 0], [1, 2]])
        replay.target_replay_mask = torch.tensor([True, False])
        replay.replay_backward_list = []
        replay.replay_backward_mask_list = []
        _, indices = replay.get_replay_topk(scores, 2, default_compute_topk=default_topk)
        assert torch.equal(indices[0], torch.tensor([4, 0])) and torch.equal(indices[1], native_idx[1])
    finally:
        RouterReplay.global_router_replay_instances[:] = before


@pytest.mark.accel(1)
def test_topk_router_preserves_mtp_replay_tag():
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer import TransformerConfig
    from megatron.core.transformer.moe.router import TopKRouter as McoreTopKRouter
    from megatron.core.transformer.moe.router_replay import RouterReplay
    from test_glm5_next import _parallel_context

    from mcore_bridge.model.modules.router_replay import MaskedRouterReplay
    from mcore_bridge.model.modules.topk_router import TopKRouter

    with _parallel_context(needs_glm_patch=False):
        pg = ProcessGroupCollection.use_mpu_process_groups()
        base = dict(
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_router_load_balancing_type='none',
            perform_initialization=True,
            moe_enable_routing_replay=True,
        )
        router_has_tag = 'is_mtp_layer' in inspect.signature(McoreTopKRouter.__init__).parameters
        replay_has_tag = 'is_mtp_layer' in inspect.signature(RouterReplay.__init__).parameters
        before = list(RouterReplay.global_router_replay_instances)
        try:
            for is_mtp in (False, True):
                kwargs = {'pg_collection': pg}
                if router_has_tag:
                    kwargs['is_mtp_layer'] = is_mtp
                router = TopKRouter(TransformerConfig(**base), **kwargs)
                assert isinstance(router.router_replay, MaskedRouterReplay)
                if replay_has_tag:
                    assert router.router_replay.is_mtp_layer is is_mtp
                    assert router.router_replay in RouterReplay.get_instances(is_mtp_layer=is_mtp)
                    assert router.router_replay not in RouterReplay.get_instances(is_mtp_layer=not is_mtp)
                else:
                    assert not hasattr(router.router_replay, 'is_mtp_layer')
        finally:
            RouterReplay.global_router_replay_instances[:] = before


@pytest.mark.accel(1)
def test_forked_transformer_layer_and_te_graph_registration():
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_layer import TransformerLayer as McoreTransformerLayer
    from test_glm5_next import _parallel_context

    from mcore_bridge.config import ModelConfig
    from mcore_bridge.model.gpts.glm4 import Glm4MLP
    from mcore_bridge.model.modules.transformer_layer import TransformerLayer

    with _parallel_context(needs_glm_patch=False):
        pg = ProcessGroupCollection.use_mpu_process_groups()
        submodules = copy.deepcopy(get_gpt_layer_with_transformer_engine_spec().submodules)
        mlp_spec = submodules.mlp
        mlp_sub = mlp_spec.submodules if isinstance(mlp_spec, ModuleSpec) else mlp_spec.keywords['submodules']
        submodules.mlp = ModuleSpec(module=Glm4MLP, submodules=mlp_sub)
        base = dict(
            num_layers=1,
            hidden_size=64,
            ffn_hidden_size=128,
            num_attention_heads=4,
            num_query_groups=4,
            padded_vocab_size=128,
            params_dtype=torch.bfloat16,
            bf16=True,
            perform_initialization=True,
            use_cpu_initialization=False,
            sequence_parallel=False,
            add_bias_linear=False,
            gated_linear_unit=True,
            swiglu=True,
            hf_model_type='glm4',
            llm_model_type='glm4',
            mcore_model_type='glm4',
        )
        layer = TransformerLayer(
            ModelConfig(**base), copy.deepcopy(submodules), layer_number=1, pg_collection=pg).cuda()
        assert type(layer.mlp) is Glm4MLP
        hidden = torch.randn(3, 1, 64, device='cuda', dtype=torch.bfloat16)
        mask = torch.triu(torch.ones(1, 1, 3, 3, device='cuda', dtype=torch.bool), diagonal=1)
        with torch.no_grad():
            output = layer(hidden, attention_mask=mask)
        if isinstance(output, tuple):
            output = output[0]
        assert output.shape == hidden.shape and torch.isfinite(output).all()
        if not hasattr(McoreTransformerLayer, 'register_te_cuda_graph'):
            return
        te_config = ModelConfig(**base, cuda_graph_impl='transformer_engine', cuda_graph_modules=['attn'])
        te_layer = TransformerLayer(te_config, copy.deepcopy(submodules), layer_number=1, pg_collection=pg).cuda()
        assert te_layer.te_cuda_graphs == []
        assert te_layer._te_cuda_graph_padding_mask_shape_seen is None
        assert te_layer._te_cuda_graph_padding_mask_shape is None
        assert te_layer._te_cuda_graph_pair_link is None


def test_v41_unavailable_without_callable_stack_spec():
    from megatron.core.models.hybrid import hybrid_layer_specs
    from megatron.core.transformer.spec_utils import ModuleSpec

    from mcore_bridge.model import register
    from mcore_bridge.model.mm_gpts import deepseek_v41

    spec = getattr(hybrid_layer_specs, 'hybrid_dsv4_stack_spec', None)
    usable = (
        callable(spec) and not isinstance(spec, ModuleSpec)
        and getattr(deepseek_v41, 'HyperConnectionHybridLayer', None) is not None)
    assert deepseek_v41._HYBRID_MODEL_AVAILABLE is usable
    assert ('deepseek_v41' in register.MODEL_MAPPING) is usable
    if not usable:
        assert deepseek_v41.hybrid_dsv4_stack_spec is None


def test_cp_partition_mode_mirrors_to_core_cp_layouts():
    from megatron.core.transformer import TransformerConfig
    from test_glm5_next import _parallel_context

    from mcore_bridge.config import ModelConfig

    base = dict(
        num_layers=1,
        hidden_size=64,
        ffn_hidden_size=128,
        num_attention_heads=4,
        num_query_groups=4,
        padded_vocab_size=128,
        params_dtype=torch.bfloat16,
        bf16=True,
        sequence_parallel=False,
        hf_model_type='glm4',
        llm_model_type='glm4',
        mcore_model_type='glm4',
    )
    with _parallel_context(needs_glm_patch=False):
        cfg = ModelConfig(**base, cp_partition_mode='contiguous')
        if 'attention_cp_layout' in TransformerConfig.__dataclass_fields__:
            # The batch is cut in linear_cp_layout, so it follows the one knob as well.
            assert cfg.attention_cp_layout == 'contiguous'
            assert cfg.linear_cp_layout == 'contiguous'
        assert cfg.cp_partition_mode == 'contiguous'
        if 'attention_cp_layout' in TransformerConfig.__dataclass_fields__:
            canonical = ModelConfig(**base, attention_cp_layout='contiguous')
            assert canonical.cp_partition_mode == 'contiguous'
            by_data_layout = ModelConfig(**base, linear_cp_layout='contiguous')
            assert by_data_layout.cp_partition_mode == 'contiguous'
            assert by_data_layout.attention_cp_layout == 'contiguous'
        # Untouched: the default stays zigzag on every spelling.
        assert ModelConfig(**base).cp_partition_mode == 'zigzag'
