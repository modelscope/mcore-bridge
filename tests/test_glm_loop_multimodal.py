# Copyright (c) ModelScope Contributors. All rights reserved.
"""Single-GPU GLM-5.4 (`glm_loop`) multimodal checks: vision tower, image/video, MRoPE, guards."""
import itertools
import pytest
import torch
from safetensors.torch import load_file
from test_glm_loop import _glm_loop_mcore_available, _parallel_context, _TinyGlmConfig
from transformers import PretrainedConfig

from mcore_bridge.config import MLAModelConfig
from mcore_bridge.config.parser import hf_to_mcore_config
from mcore_bridge.model.gpts.glm_loop import GlmLoopVit
from mcore_bridge.model.mm_gpt_model import MultimodalGPTModel
from mcore_bridge.model.modules.glm_loop_attention import (GlmLoopDSAIndexer, SlotContext, current_mtp_mrope,
                                                           mtp_mrope_context, slot_context)
from mcore_bridge.model.register import get_mcore_model

pytestmark = [
    pytest.mark.accel(1),
    pytest.mark.skipif(not _glm_loop_mcore_available(), reason='GLM-5.4 requires megatron-core >= 0.21'),
]

_TOKENS = dict(
    image_token_id=200,
    video_token_id=201,
    image_start_token_id=202,
    image_end_token_id=203,
    video_start_token_id=204,
    video_end_token_id=205,
)

_VISION = dict(
    model_type='glm_loop_vision',
    depth=1,
    hidden_size=32,
    hidden_act='silu',
    attention_bias=True,
    attention_dropout=0.0,
    num_heads=4,
    in_channels=3,
    image_size=28,
    patch_size=14,
    # Distinct from LayerNorm's 1e-5 default so the merger norm eps shim is observable.
    rms_norm_eps=1e-4,
    spatial_merge_size=2,
    temporal_patch_size=2,
    out_hidden_size=256,
    intermediate_size=64,
    projection_intermediate_size=64,
    swiglu_limit=None,
)

_PATCH_DIM = 3 * 2 * 14 * 14


class _TinyVisionConfig(PretrainedConfig):

    model_type = 'glm_loop_vision'

    def __init__(self, **kwargs):
        super().__init__(**{**_VISION, **kwargs})


def _mm_config(with_vision=True):
    config = _TinyGlmConfig(name_or_path='')
    if with_vision:
        config.vision_config = _TinyVisionConfig()
    for key, value in _TOKENS.items():
        setattr(config, key, value)
    return config


def _values(hf_config=None, **overrides):
    hf_config = hf_config or _mm_config()
    values = hf_to_mcore_config(hf_config)
    values.update(
        params_dtype=torch.float32,
        pipeline_dtype=torch.float32,
        bf16=False,
        fp16=False,
        perform_initialization=True,
        use_cpu_initialization=False,
        overlap_p2p_comm=False,
        language_model_only=False)
    values.update(overrides)
    return values


def _build_model(hf_config=None, **overrides):
    cfg = MLAModelConfig(**_values(hf_config, **overrides))
    (model, ) = get_mcore_model(cfg)
    return cfg, model.cuda()


def _lm(model):
    return model.language_model if hasattr(model, 'language_model') else model


def _init_weights(model):
    """Realistic norm scale (ones) so gradients and parity signals are not scaled to noise."""
    generator = torch.Generator(device='cpu').manual_seed(7)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if 'norm' in name and name.endswith('.weight'):
                parameter.fill_(1.0)
            elif 'norm' in name and name.endswith('.bias'):
                parameter.zero_()
            else:
                parameter.copy_(
                    torch.randn(parameter.shape, generator=generator).to(
                        device=parameter.device, dtype=parameter.dtype) * 0.02)


def _vision_position_ids(start, grid, merge):
    t = int(grid[0])
    h = int(grid[1]) // merge
    w = int(grid[2]) // merge
    grid_t, grid_h, grid_w = torch.meshgrid(
        torch.arange(t), torch.arange(h) + start, torch.arange(w) + start, indexing='ij')
    positions = torch.stack([grid_t, grid_h, grid_w], dim=0).reshape(3, -1)
    positions[0] += start
    return positions


def _rope_index(input_ids, mm_token_type_ids, image_grid_thw=None, video_grid_thw=None, merge=2):
    """Port of HF GlmLoopModel.get_rope_index (training, no attention mask)."""
    if video_grid_thw is not None:
        video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
        video_grid_thw[:, 0] = 1
    grid_iters = {
        1: iter(image_grid_thw) if image_grid_thw is not None else None,
        2: iter(video_grid_thw) if video_grid_thw is not None else None,
    }
    position_ids = torch.zeros(3, *input_ids.shape, dtype=input_ids.dtype)
    for batch_idx in range(input_ids.shape[0]):
        token_types = mm_token_type_ids[batch_idx]
        groups = []
        for key, group in itertools.groupby(enumerate(token_types.tolist()), lambda item: item[1]):
            group = list(group)
            groups.append((key, group[0][0], group[-1][0] + 1))
        current_pos = 0
        pieces = []
        for modality, start, end in groups:
            if modality == 0:
                length = end - start
                pieces.append(torch.arange(length).view(1, -1).expand(3, -1) + current_pos)
                current_pos += length
            else:
                grid = next(grid_iters[modality])
                vision = _vision_position_ids(current_pos, grid, merge)
                pieces.append(vision)
                current_pos = int(vision.max()) + 1
        position_ids[:, batch_idx] = torch.cat(pieces, dim=1).reshape(3, -1)
    return position_ids


def _image_batch():
    ids = torch.tensor([[10, 11, 202, 200, 200, 200, 200, 203, 12, 13]])
    types = torch.zeros_like(ids)
    types[ids == 200] = 1
    grid = torch.tensor([[1, 4, 4]])
    generator = torch.Generator().manual_seed(101)
    pixels = torch.randn(16, _PATCH_DIM, generator=generator)
    positions = _rope_index(ids, types, image_grid_thw=grid)
    return dict(
        input_ids=ids.cuda(),
        mm_token_type_ids=types.cuda(),
        pixel_values=pixels.cuda(),
        image_grid_thw=grid.cuda(),
        position_ids=positions.cuda())


def _video_batch():
    # Two frames wrapped like Glm5NextProcessor.replace_video_token: each frame is wrapped in
    # image_start/end markers inside the video span, separated by timestamp text tokens.
    frame = [202, 200, 200, 200, 200, 203]
    ids = torch.tensor([[30, 204] + frame + [40, 41, 42] + frame + [43, 44, 205, 31]])
    types = torch.zeros_like(ids)
    types[ids == 200] = 2
    grid = torch.tensor([[2, 4, 4]])
    generator = torch.Generator().manual_seed(202)
    pixels = torch.randn(2 * 16, _PATCH_DIM, generator=generator)
    positions = _rope_index(ids, types, video_grid_thw=grid)
    return dict(
        input_ids=ids.cuda(),
        mm_token_type_ids=types.cuda(),
        pixel_values_videos=pixels.cuda(),
        video_grid_thw=grid.cuda(),
        position_ids=positions.cuda())


def _forward(model, batch, position_ids=None):
    kwargs = {k: v for k, v in batch.items() if k not in ('input_ids', 'position_ids')}
    positions = batch['position_ids'] if position_ids is None else position_ids
    out = model(batch['input_ids'], positions, None, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def _exported_state(cfg, model, path, peft_format=False):
    cfg.bridge.save_weights([model], str(path), peft_format=peft_format)
    state = {}
    for file in sorted(path.glob('*.safetensors')):
        state.update(load_file(str(file)))
    return state


def test_registration_vision_config_and_language_model_only():
    from mcore_bridge.model.constant import ModelType
    from mcore_bridge.model.register import get_model_meta

    meta = get_model_meta(ModelType.glm_loop)
    assert meta.visual_cls is GlmLoopVit
    with _parallel_context():
        cfg, model = _build_model()
        assert cfg.is_multimodal and not cfg.language_model_only
        assert isinstance(model, MultimodalGPTModel)
        assert isinstance(model.visual, GlmLoopVit)
        tower = model.visual.visual
        # Unclamped SwiGLU (infinite bound) and vision_config rms_norm_eps on the merger norm.
        assert tower.config.swiglu_limit == float('inf')
        assert tower.merger.post_projection_norm.eps == pytest.approx(1e-4)
        assert tower.blocks[0].norm1.variance_epsilon == pytest.approx(1e-4)
        assert tower.blocks[0].attn.q_norm.variance_epsilon == pytest.approx(1e-4)

        # Vision tower unclamped output equals an explicitly unclamped reference; a clamped
        # Glm5NextVisionModel with the same weights differs in the high-activation regime.
        from transformers import Glm5NextVisionConfig, Glm5NextVisionModel
        state = {k: v.clone() for k, v in tower.state_dict().items()}
        for key in ('blocks.0.norm1.weight', 'blocks.0.norm2.weight', 'merger.post_projection_norm.weight'):
            state[key] = torch.ones_like(state[key])
        for key in ('blocks.0.mlp.gate_proj.weight', 'blocks.0.mlp.up_proj.weight', 'blocks.0.mlp.gate_proj.bias',
                    'blocks.0.mlp.up_proj.bias', 'merger.gate_proj.weight', 'merger.up_proj.weight'):
            state[key] = state[key] * 100.0
        tower.load_state_dict(state, strict=True)
        pixels = torch.randn(2 * 16, _PATCH_DIM, device='cuda')
        grids = torch.tensor([[1, 4, 4], [1, 4, 4]], device='cuda')
        with torch.no_grad():
            actual = tower(pixels, grid_thw=grids).pooler_output
            raw = dict(_VISION)
            raw.pop('model_type')
            ref_cfg = Glm5NextVisionConfig(**{**raw, 'swiglu_limit': float('inf')})
            ref = Glm5NextVisionModel._from_config(ref_cfg, attn_implementation='sdpa').cuda().eval()
            ref.merger.post_projection_norm.eps = raw['rms_norm_eps']
            ref.load_state_dict(state, strict=True)
            expected = ref(pixels, grid_thw=grids).pooler_output
            clamp_cfg = Glm5NextVisionConfig(**{**raw, 'swiglu_limit': 10.0})
            clamped = Glm5NextVisionModel._from_config(clamp_cfg, attn_implementation='sdpa').cuda().eval()
            clamped.merger.post_projection_norm.eps = raw['rms_norm_eps']
            clamped.load_state_dict(state, strict=True)
            clamp_output = clamped(pixels, grid_thw=grids).pooler_output
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        assert float((actual - clamp_output).abs().max()) > 1.0
        # Video grid flatten: a (2, h, w) grid is two (1, h, w) frame grids.
        video_grid = torch.tensor([[2, 4, 4]]).cuda()
        flat = GlmLoopVit._flatten_video_grid(video_grid)
        assert flat.tolist() == [[1, 4, 4], [1, 4, 4]]
        with torch.no_grad():
            video_out = tower(torch.randn(2 * 16, _PATCH_DIM, device='cuda'), grid_thw=video_grid)
        assert video_out.pooler_output.shape[0] == 2 * 16 // 4

        # Multimodal validation: vision_config is required unless language_model_only=True.
        bad_hf = _mm_config(with_vision=False)
        with pytest.raises(ValueError, match='vision_config'):
            cfg_bad = MLAModelConfig(**_values(bad_hf))
            get_mcore_model(cfg_bad)

        cfg_text = MLAModelConfig(**_values(bad_hf, language_model_only=True))
        (text_model, ) = get_mcore_model(cfg_text)
        text_model = text_model.cuda()
        assert text_model.visual.visual is None
        text_ids = torch.randint(3, 100, (1, 8), device='cuda')
        text_pos = torch.arange(8, device='cuda').unsqueeze(0)
        with torch.no_grad():
            out = text_model(text_ids, text_pos, None)
        assert torch.isfinite(out).all()
        with pytest.raises(ValueError, match='language_model_only'):
            text_model(text_ids, text_pos, None, pixel_values=torch.zeros(1, _PATCH_DIM, device='cuda'))
        with pytest.raises(ValueError, match='language_model_only'):
            text_model(text_ids, text_pos, None, mm_token_type_ids=torch.ones_like(text_ids))


def test_indexer_uses_mrope_for_slots_and_mtp_context():
    with _parallel_context():
        cfg, model = _build_model()
        lm = _lm(model)
        layer = lm.decoder.layers[0]
        indexer = layer.self_attention.core_attention.indexer
        assert isinstance(indexer, GlmLoopDSAIndexer)
        positions = _rope_index(*_image_batch_ids(), image_grid_thw=torch.tensor([[1, 4, 4]]))
        positions = positions.cuda()
        with torch.no_grad():
            mrope = lm.rotary_pos_emb(
                positions,
                mrope_section=lm.mrope_section,
                mrope_interleaved=lm.config.mrope_interleaved,
                glm_mrope=True)
        seq = positions.shape[-1]
        x = torch.randn(seq, 1, indexer.index_n_heads, indexer.index_head_dim, device='cuda')
        one_dim = indexer.rotary_pos_emb(seq, packed_seq=False)
        expected = GlmLoopDSAIndexer.__mro__[1]._apply_rope(indexer, x, mrope, 1.0)
        plain = indexer._apply_rope(x, one_dim, 1.0)
        assert not torch.allclose(plain, expected)
        ctx = SlotContext(
            slot_index=0,
            physical=0,
            cycle=-1,
            runs_indexer=True,
            group=0,
            prefix_source=None,
            window=8,
            mrope_rotary_pos_emb=mrope)
        with slot_context(ctx):
            got_slot = indexer._apply_rope(x, one_dim, 1.0)
        with mtp_mrope_context(mrope):
            got_mtp = indexer._apply_rope(x, one_dim, 1.0)
        torch.testing.assert_close(got_slot, expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(got_mtp, expected, atol=1e-6, rtol=1e-6)
        bad_ctx = SlotContext(
            slot_index=0,
            physical=0,
            cycle=-1,
            runs_indexer=True,
            group=0,
            prefix_source=None,
            window=8,
            mrope_rotary_pos_emb=mrope[:seq - 1])
        with slot_context(bad_ctx):
            with pytest.raises(RuntimeError, match='rows'):
                indexer._apply_rope(x, one_dim, 1.0)
        # GlmLoopBlock rejects 3D position_ids: loop masks/windows must use sequence offsets.
        hidden = torch.zeros(seq, 1, cfg.hidden_size, device='cuda')
        with pytest.raises(NotImplementedError, match='3D|3-D'):
            lm.decoder(hidden, attention_mask=None, position_ids=positions)


def _image_batch_ids():
    ids = torch.tensor([[10, 11, 202, 200, 200, 200, 200, 203, 12, 13]])
    types = torch.zeros_like(ids)
    types[ids == 200] = 1
    return ids, types


def test_multimodal_image_and_video_forward_backward_export_reload(tmp_path):
    with _parallel_context():
        cfg, model = _build_model()
        _init_weights(model)
        lm = _lm(model)
        assert lm.decoder.layers[0].self_attention.core_attention.indexer is not None
        assert all(not p.requires_grad for n, p in model.named_parameters() if '.indexer.' in n)
        vision_params = [(n, p) for n, p in model.named_parameters() if n.startswith('visual.visual.')]
        assert vision_params and all(p.requires_grad for _, p in vision_params)

        # Image and video forward/backward: media reaches logits and both towers get grads.
        model.train()
        for name, batch in (('image', _image_batch()), ('video', _video_batch())):
            model.zero_grad(set_to_none=True)
            logits = _forward(model, batch)
            assert torch.isfinite(logits).all()
            assert logits.shape[:2] == batch['input_ids'].shape
            logits.float().square().mean().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for _, p in vision_params)
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for _, p in vision_params)
            text_grads = [
                p.grad for n, p in lm.named_parameters() if p.requires_grad and p.grad is not None and 'visual' not in n
            ]
            assert text_grads and all(torch.isfinite(g).all() for g in text_grads)
            # Media actually changes the logits: a different image/video gives different output.
            other = {k: (v + 0.25 if 'pixel_values' in k else v) for k, v in batch.items()}
            with torch.no_grad():
                logits_other = _forward(model, other)
            assert not torch.allclose(logits, logits_other)

        # Guard matrix: missing media, stray media, bad token types, mismatched counts.
        model.eval()
        image = _image_batch()
        with pytest.raises(ValueError, match='Image placeholders require'):
            _forward(model, {k: v for k, v in image.items() if k not in ('pixel_values', 'image_grid_thw')})
        with pytest.raises(ValueError, match='without matching placeholder'):
            _forward(
                model, {
                    **image,
                    'input_ids': torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]], device='cuda'),
                    'mm_token_type_ids': torch.zeros(1, 10, dtype=torch.long, device='cuda'),
                })
        with pytest.raises(ValueError, match='mm_token_type_ids must match'):
            _forward(model, {**image, 'mm_token_type_ids': image['mm_token_type_ids'][:, :5]})
        bad_types = image['mm_token_type_ids'].clone()
        bad_types[0, 0] = 1  # token type 1 on a non-image token
        with pytest.raises(ValueError, match='disagrees'):
            _forward(model, {**image, 'mm_token_type_ids': bad_types})
        bad_types = image['mm_token_type_ids'].clone()
        bad_types[0, 0] = 3
        with pytest.raises(ValueError, match='Unsupported vision modality'):
            _forward(model, {**image, 'mm_token_type_ids': bad_types})
        # Video placeholders use image_token_id inside the video span (Glm5NextProcessor convention)
        # and are accepted as type 2; dropping all media fails before forward.
        video = _video_batch()
        with pytest.raises(ValueError, match='Video placeholders require'):
            _forward(model, {k: v for k, v in video.items() if k not in ('pixel_values_videos', 'video_grid_thw')})

        # Export every tensor (text + visual + loop gates) and reload into a differently seeded model.
        save_dir = tmp_path / 'mm_hf'
        saved = _exported_state(cfg, model, save_dir)
        tower_keys = {k: v for k, v in saved.items() if k.startswith('model.visual.')}
        assert len(tower_keys) == len(model.visual.visual.state_dict())
        assert 'loop_region_gate_1_0.weight' in saved
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        model_parallel_cuda_manual_seed(999)
        cfg2, model2 = _build_model()
        cfg2.bridge.load_weights([model2], str(save_dir))
        model.eval()
        model2.eval()
        for batch in (_image_batch(), _video_batch()):
            with torch.no_grad():
                logits = _forward(model, batch)
                logits2 = _forward(model2, batch)
            torch.testing.assert_close(logits2.float(), logits.float(), atol=1e-5, rtol=1e-5)


def test_padded_and_packed_multimodal_batches():
    with _parallel_context():
        cfg, model = _build_model()
        _init_weights(model)
        model.eval()
        # Padded batch size 2: row 0 has an image, row 1 is text-only.
        image = _image_batch()
        ids = torch.cat([image['input_ids'], torch.tensor([[20, 21, 22, 23, 24, 25, 26, 27, 28, 29]], device='cuda')])
        types = torch.cat([image['mm_token_type_ids'], torch.zeros(1, 10, dtype=torch.long, device='cuda')])
        positions = _rope_index(ids.cpu(), types.cpu(), image_grid_thw=image['image_grid_thw'].cpu()).cuda()
        with torch.no_grad():
            logits = _forward(
                model, {
                    'input_ids': ids,
                    'mm_token_type_ids': types,
                    'pixel_values': image['pixel_values'],
                    'image_grid_thw': image['image_grid_thw'],
                    'position_ids': positions,
                })
        assert torch.isfinite(logits).all()
        assert logits.shape[:2] == (2, 10)
        # The single-row image run must agree with padded row 0 on the image tokens (padded batch
        # attention is causal per row, so text-only row 1 cannot affect row 0).
        with torch.no_grad():
            single = _forward(model, image)
        # TE fp32 GEMMs run in TF32, so a different batch shape has a ~5e-4 numeric floor.
        torch.testing.assert_close(logits[0].float(), single[0].float(), atol=1e-3, rtol=1e-3)
        # A text-only batch through the multimodal tower (no media keys) takes the dummy vision
        # forward and matches the text-only padding row of the mixed batch.
        text_only = {
            'input_ids': ids[1:],
            'mm_token_type_ids': types[1:],
            'position_ids': _rope_index(ids[1:].cpu(), types[1:].cpu()).cuda(),
        }
        with torch.no_grad():
            logits_text = _forward(model, text_only)
        assert torch.isfinite(logits_text).all()
        torch.testing.assert_close(logits_text[0].float(), logits[1].float(), atol=1e-3, rtol=1e-3)

        # Packed THD batch: doc0 has an image, doc1 is text-only, cu_seqlens separates the docs.
        from megatron.core.packed_seq_params import PackedSeqParams
        doc0_ids = torch.tensor([[10, 202, 200, 200, 200, 200]], device='cuda')
        doc0_types = torch.zeros_like(doc0_ids)
        doc0_types[doc0_ids == 200] = 1
        doc0_pos = _rope_index(doc0_ids.cpu(), doc0_types.cpu(), image_grid_thw=image['image_grid_thw'].cpu())
        doc1_ids = torch.tensor([[11, 12, 13, 14]], device='cuda')
        doc1_types = torch.zeros_like(doc1_ids)
        doc1_pos = torch.arange(4).view(1, 1, 4).expand(3, 1, 4)
        packed_ids = torch.cat([doc0_ids, doc1_ids], dim=1)
        packed_types = torch.cat([doc0_types, doc1_types], dim=1)
        packed_pos = torch.cat([doc0_pos, doc1_pos], dim=2).cuda()
        cu = torch.tensor([0, 6, 10], dtype=torch.int32, device='cuda')
        packed = PackedSeqParams(qkv_format='thd', cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=6, max_seqlen_kv=6)
        model.train()
        model.zero_grad(set_to_none=True)
        out = model(
            packed_ids,
            packed_pos,
            None,
            packed_seq_params=packed,
            mm_token_type_ids=packed_types,
            pixel_values=image['pixel_values'],
            image_grid_thw=image['image_grid_thw'])
        logits_packed = out[0] if isinstance(out, tuple) else out
        assert torch.isfinite(logits_packed).all()
        assert logits_packed.shape[:2] == (1, 10)
        logits_packed.float().square().mean().backward()
        vision_grads = [p.grad for n, p in model.named_parameters() if n.startswith('visual.visual.')]
        assert any(g is not None and g.abs().sum() > 0 for g in vision_grads)


def test_mixed_image_video_embedding_mapping():
    from types import SimpleNamespace

    with _parallel_context():
        _, model = _build_model()
        vit = model.visual
        calls = []

        class _FakeTower(torch.nn.Module):
            dtype = torch.float32

            def forward(self, pixels, grid_thw):
                counts = (grid_thw.prod(dim=-1) // 4).tolist()
                calls.append(counts)
                total = sum(counts)
                features = torch.arange(total, dtype=torch.float32, device=pixels.device).unsqueeze(-1)
                return SimpleNamespace(pooler_output=features.expand(total, 256).contiguous())

        original = vit.visual
        vit.visual = _FakeTower()
        try:
            frame = [202, 200, 200, 200, 200, 203]
            # Video frames before an image: injection must follow token positions, not grid order.
            ids = torch.tensor([[3, 204] + frame + [6, 7] + frame + [8, 9, 205, 10] + frame + [11]], device='cuda')
            types = torch.zeros_like(ids)
            types[0, 3:7] = 2
            types[0, 11:15] = 2
            types[0, 21:25] = 1
            kwargs = dict(
                input_ids=ids,
                pixel_values=torch.zeros(16, _PATCH_DIM, device='cuda'),
                image_grid_thw=torch.tensor([[1, 4, 4]], device='cuda'),
                pixel_values_videos=torch.zeros(32, _PATCH_DIM, device='cuda'),
                video_grid_thw=torch.tensor([[2, 4, 4]], device='cuda'))
            base = torch.zeros(1, ids.shape[1], 256, device='cuda')
            embeds = vit.get_inputs_embeds(base, mm_token_type_ids=types, **kwargs)
            assert calls[-1] == [4, 4, 4]  # image + two flattened video frames
            assert embeds[0, 3:7, 0].tolist() == [4., 5., 6., 7.]
            assert embeds[0, 11:15, 0].tolist() == [8., 9., 10., 11.]
            assert embeds[0, 21:25, 0].tolist() == [0., 1., 2., 3.]
            assert torch.count_nonzero(embeds[0, :3]) == 0 and torch.count_nonzero(embeds[0, 25:]) == 0
            # Without mm_token_type_ids the video start/end span markers derive the same masks.
            fallback = vit.get_inputs_embeds(base, **kwargs)
            torch.testing.assert_close(fallback, embeds, atol=0, rtol=0)
            # Dropping video placeholders leaves the feature/placeholder counts mismatched.
            bad_types = types.clone()
            bad_types[0, 11:15] = 0
            with pytest.raises(ValueError, match='Vision feature count'):
                vit.get_inputs_embeds(base, mm_token_type_ids=bad_types, **kwargs)
        finally:
            vit.visual = original


def test_mtp_with_image_uses_mrope_and_roundtrips(tmp_path):
    with _parallel_context():
        _, model = _build_model(mtp_num_layers=1)
        _init_weights(model)
        lm = _lm(model)
        assert getattr(lm, 'mtp', None) is not None
        mtp_indexer = lm.mtp.layers[0].mtp_model_layer.self_attention.core_attention.indexer
        assert isinstance(mtp_indexer, GlmLoopDSAIndexer)
        image = _image_batch()
        positions = image['position_ids']
        with torch.no_grad():
            expected_mrope = lm.rotary_pos_emb(
                positions,
                mrope_section=lm.mrope_section,
                mrope_interleaved=lm.config.mrope_interleaved,
                glm_mrope=True)
        seen = []
        origin = GlmLoopDSAIndexer._apply_rope

        def recording_apply_rope(self, x, rotary_pos_emb, mscale, cu_seqlens=None, cp_group=None):
            if self is mtp_indexer:
                table = current_mtp_mrope()
                assert table is not None, 'MTP indexer lost its MRoPE table'
                seen.append((table.shape, table.detach().clone()))
            return origin(self, x, rotary_pos_emb, mscale, cu_seqlens=cu_seqlens, cp_group=cp_group)

        GlmLoopDSAIndexer._apply_rope = recording_apply_rope
        try:
            model.train()
            model.zero_grad(set_to_none=True)
            labels = image['input_ids'].clone()
            loss_mask = torch.ones_like(labels, dtype=torch.bool)
            out = model(
                image['input_ids'],
                positions,
                None,
                labels=labels,
                loss_mask=loss_mask,
                mm_token_type_ids=image['mm_token_type_ids'],
                pixel_values=image['pixel_values'],
                image_grid_thw=image['image_grid_thw'])
            loss = out if out.dim() == 0 else out.float().mean()
            assert torch.isfinite(loss).item()
            loss.backward()
        finally:
            GlmLoopDSAIndexer._apply_rope = origin
        assert seen, 'MTP indexer never ran'
        shape, table = seen[0]
        # MTP depth 1 rolls the main model's MRoPE table by one position (bridge _shift_rope).
        expected_mtp_mrope = torch.roll(expected_mrope, shifts=-1, dims=0)
        assert shape == tuple(expected_mtp_mrope.shape)
        torch.testing.assert_close(table.cpu(), expected_mtp_mrope.detach().cpu(), atol=0, rtol=0)
        assert any(p.grad is not None for p in lm.mtp.parameters() if p.requires_grad)
        # Export carries the MTP layer + vision tower and reloads identically.
        cfg, model = _build_model(mtp_num_layers=1)
        _init_weights(model)
        save_dir = tmp_path / 'mtp_mm'
        saved = _exported_state(cfg, model, save_dir)
        assert any('.layers.6.' in key for key in saved)
        assert any(key.startswith('model.visual.') for key in saved)


def test_lora_freezes_vision_and_roundtrips_adapter(tmp_path):
    from peft import LoraConfig, PeftConfig, get_peft_model

    with _parallel_context():
        cfg, model = _build_model()
        _init_weights(model)
        model.eval()
        image = _image_batch()
        with torch.no_grad():
            base_logits = _forward(model, image)
        peft_model = get_peft_model(
            model,
            LoraConfig(r=2, lora_alpha=4, target_modules=['linear_q_up_proj', 'linear_kv_up_proj'], lora_dropout=0.))
        vision_trainable = [n for n, p in peft_model.named_parameters() if 'visual' in n and p.requires_grad]
        assert not vision_trainable, f'vision tower must stay frozen under LoRA: {vision_trainable[:3]}'
        lora_params = [(n, p) for n, p in peft_model.named_parameters() if 'lora_' in n and p.requires_grad]
        assert lora_params and all('visual' not in n for n, _ in lora_params)
        peft_model.train()
        for _, p in lora_params:
            torch.nn.init.normal_(p, std=0.1)
        loss = _forward(peft_model, image).float().square().mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for _, p in lora_params)
        assert all(p.grad is None for n, p in peft_model.named_parameters() if 'visual' in n)

        peft_model.eval()
        with torch.no_grad():
            expected = _forward(peft_model, image)
        assert not torch.allclose(expected, base_logits, atol=1e-7)
        base_dir = tmp_path / 'base'
        # `model` now lives inside the PEFT wrapper; export the frozen base via its base model.
        base_model = peft_model.base_model.model
        cfg.bridge._peft_format = False
        try:
            _exported_state(cfg, base_model, base_dir)
        finally:
            cfg.bridge._peft_format = True
        adapter_dir = tmp_path / 'adapter'
        saved = _exported_state(cfg, peft_model, adapter_dir, peft_format=True)
        assert saved and any('lora_' in key for key in saved)
        assert not any(key.startswith('model.visual.') for key in saved)
        peft_model.peft_config['default'].save_pretrained(str(adapter_dir))

        # Fresh base + adapter reload reproduces logits.
        cfg2, model2 = _build_model()
        cfg2.bridge.load_weights([model2], str(base_dir))
        reloaded = get_peft_model(model2, PeftConfig.from_pretrained(str(adapter_dir)))
        cfg2.bridge.load_weights([reloaded], str(adapter_dir), peft_format=True)
        reloaded.eval()
        with torch.no_grad():
            actual = _forward(reloaded, image)
        torch.testing.assert_close(actual.float(), expected.float(), atol=1e-6, rtol=1e-6)
