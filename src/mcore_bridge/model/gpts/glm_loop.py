# Copyright (c) ModelScope Contributors. All rights reserved.
"""GLM-5.4 LoopLM (HF ``glm_loop``): bridge, loader, vision tower and registration.

The checkpoint stores its text tower under ``model.language_model.`` (multimodal layout) with
the vision tower under ``model.visual.`` and the MTP head as decoder layer index ``num_layers``.
The vision tower reuses the GLM-5.3-Flash layout with ordinary unclamped SwiGLU; text-only runs
use ``language_model_only=True`` and ignore ``model.visual.*`` with a warning. The physical
decoder layers run through :class:`GlmLoopBlock`.
"""
import torch
import torch.distributed as dist
from copy import deepcopy
from functools import partial
from megatron.core.extensions.transformer_engine import TEColumnParallelLinear
from megatron.core.transformer.experimental_attention_variant.dsa import DSAttention as McoreDSAttention
from megatron.core.transformer.multi_token_prediction import get_mtp_num_layers_to_build
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules

from mcore_bridge.bridge import MultimodalGPTBridge
from mcore_bridge.config import MLAModelConfig
from mcore_bridge.config.model_config import validate_glm_loop_cp_config
from mcore_bridge.utils import get_logger

from ..constant import ModelType
from ..mm_gpts.utils import HuggingFaceVit
from ..modules.glm_loop_attention import GlmLoopDSAIndexer, GlmLoopDSAttention, glm_loop_dsa_hooks, mtp_mrope_context
from ..modules.glm_loop_block import GlmLoopBlock, GlmLoopHybridRMSNorm
from ..register import ModelLoader, ModelMeta, register_model

logger = get_logger()


class GlmLoopVit(HuggingFaceVit):
    """GLM-5.4 vision tower (GLM-5.3-Flash layout, ordinary unclamped SwiGLU)."""

    module_mapping = {'model.visual': 'visual'}
    _vision_tower = ['visual']
    _aligner = ['visual.merger']
    media_input_keys = ('pixel_values', 'pixel_values_videos')

    def prepare_model(self, hf_config):
        from transformers import Glm5NextVisionConfig, Glm5NextVisionModel

        vision_config = getattr(hf_config, 'vision_config', None)
        if vision_config is None:
            raise ValueError('GLM-5.4 multimodal requires hf_config.vision_config; pass '
                             'language_model_only=True for a text-only run.')
        if hasattr(vision_config, 'to_dict'):
            raw = vision_config.to_dict()
        else:
            raw = dict(vision_config)
        eps = float(raw.get('rms_norm_eps', 1e-5))
        for key in ('model_type', 'transformers_version', '_name_or_path'):
            raw.pop(key, None)
        # GLM-5.4 vision MLP/merger use plain SwiGLU; Glm5NextVisionConfig defaults to a 10.0
        # clamp, so disable it with an infinite bound (exact no-op clamp in the model's forward).
        raw['swiglu_limit'] = float('inf')
        config = Glm5NextVisionConfig(**raw)
        self.visual = Glm5NextVisionModel._from_config(config, attn_implementation='sdpa')
        self.visual.merger.post_projection_norm.eps = eps

    def prepare_language_model(self, hf_config):
        self.visual = None

    def get_inputs_embeds_language_model(self, inputs_embeds, **kwargs):
        if kwargs.get('pixel_values') is not None or kwargs.get('pixel_values_videos') is not None:
            raise ValueError('GLM-5.4 language_model_only=True rejects image/video inputs; '
                             'set language_model_only=False for multimodal training.')
        token_types = kwargs.get('mm_token_type_ids')
        if token_types is not None and bool((token_types != 0).any()):
            raise ValueError('GLM-5.4 language_model_only=True rejects multimodal placeholders.')
        return inputs_embeds

    def _modality_masks(self, input_ids, kwargs):
        image_token_id = getattr(self.hf_config, 'image_token_id', None)
        video_token_id = getattr(self.hf_config, 'video_token_id', None)
        video_start = getattr(self.hf_config, 'video_start_token_id', None)
        video_end = getattr(self.hf_config, 'video_end_token_id', None)
        token_types = kwargs.get('mm_token_type_ids')
        if token_types is not None:
            if token_types.shape != input_ids.shape:
                raise ValueError('mm_token_type_ids must match input_ids for vision embedding.')
            token_types = token_types.to(device=input_ids.device)
            if bool(((token_types != 0) & (token_types != 1) & (token_types != 2)).any()):
                raise ValueError('Unsupported vision modality type in mm_token_type_ids.')
            image_mask = token_types == 1
            video_mask = token_types == 2
            if image_token_id is not None and bool((image_mask & (input_ids != image_token_id)).any()):
                raise ValueError('Image modality type disagrees with the image placeholder token id.')
            if image_token_id is not None or video_token_id is not None:
                allowed = torch.zeros_like(video_mask)
                if image_token_id is not None:
                    allowed |= input_ids == image_token_id
                if video_token_id is not None:
                    allowed |= input_ids == video_token_id
                if bool((video_mask & ~allowed).any()):
                    raise ValueError('Video modality type disagrees with the placeholder token id.')
            return image_mask, video_mask
        if image_token_id is None:
            raise ValueError('GLM-5.4 vision embedding requires hf_config.image_token_id.')
        mm_mask = input_ids == image_token_id
        if video_token_id is not None:
            video_mask = input_ids == video_token_id
        else:
            video_mask = torch.zeros_like(mm_mask)
        if video_start is not None and video_end is not None:
            in_video = (input_ids == video_start).cumsum(-1) > (input_ids == video_end).cumsum(-1)
            video_mask = video_mask | (mm_mask & in_video)
            image_mask = mm_mask & ~in_video
        else:
            image_mask = mm_mask
        return image_mask, video_mask

    @staticmethod
    def _flatten_video_grid(video_grid_thw):
        # GLM-5.4 separates video frames with timestamps: each frame is its own (1, h, w) grid.
        t = video_grid_thw[:, 0]
        hw = video_grid_thw[:, 1:]
        flattened_hw = torch.repeat_interleave(hw, t, dim=0)
        ones = video_grid_thw.new_ones(flattened_hw.shape[0], 1)
        return torch.cat([ones, flattened_hw], dim=1)

    def get_inputs_embeds(self, inputs_embeds, **kwargs):
        input_ids = kwargs.get('input_ids')
        if input_ids is None:
            raise ValueError('GLM-5.4 vision embedding requires input_ids.')
        image_mask, video_mask = self._modality_masks(input_ids, kwargs)
        pixel_values = kwargs.get('pixel_values')
        pixel_values_videos = kwargs.get('pixel_values_videos')
        image_grid_thw = kwargs.get('image_grid_thw')
        video_grid_thw = kwargs.get('video_grid_thw')
        has_image = bool(image_mask.any())
        has_video = bool(video_mask.any())
        if has_image and (pixel_values is None or image_grid_thw is None):
            raise ValueError('Image placeholders require pixel_values and image_grid_thw.')
        if has_video and (pixel_values_videos is None or video_grid_thw is None):
            raise ValueError('Video placeholders require pixel_values_videos and video_grid_thw.')
        if (pixel_values is not None and not has_image) or (pixel_values_videos is not None and not has_video):
            raise ValueError('Vision media provided without matching placeholder tokens.')
        dtype = self.visual.dtype
        if not has_image and not has_video:
            vision_config = self._get_vision_config(self.hf_config)
            hidden_size = vision_config.in_channels * vision_config.temporal_patch_size * vision_config.patch_size**2
            dummy = torch.zeros(16 * 16, hidden_size, dtype=dtype, device=input_ids.device)
            features = self.visual(dummy, grid_thw=input_ids.new_tensor([[1, 16, 16]]))
            if hasattr(features, 'pooler_output'):
                features = features.pooler_output
            return inputs_embeds + features.mean().to(device=inputs_embeds.device) * 0.
        grids = []
        pixels = []
        if has_image:
            grids.append(image_grid_thw)
            pixels.append(pixel_values)
        if has_video:
            grids.append(self._flatten_video_grid(video_grid_thw))
            pixels.append(pixel_values_videos)
        grid_thw = torch.cat(grids, dim=0)
        pixel_mixed = pixels[0] if len(pixels) == 1 else torch.cat(pixels, dim=0)
        embeds = self.visual(pixel_mixed.type(dtype), grid_thw=grid_thw)
        if hasattr(embeds, 'pooler_output'):
            embeds = embeds.pooler_output
        merge = getattr(self.hf_config.vision_config, 'spatial_merge_size', 2)**2
        n_image = int(image_mask.sum().item())
        n_video = int(video_mask.sum().item())
        expected = int((grid_thw.prod(dim=-1) // merge).sum().item())
        if embeds.shape[0] != expected or expected != n_image + n_video:
            raise ValueError(f'Vision feature count {embeds.shape[0]} (grid {expected}) does not match '
                             f'placeholder counts image={n_image}, video={n_video}.')
        if has_image and has_video:
            image_embeds = embeds[:n_image]
            video_embeds = embeds[n_image:]
        elif has_image:
            image_embeds, video_embeds = embeds, None
        else:
            image_embeds, video_embeds = None, embeds
        if image_embeds is not None:
            mask = image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(device=inputs_embeds.device)
            inputs_embeds = inputs_embeds.masked_scatter(
                mask, image_embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype))
        if video_embeds is not None:
            mask = video_mask.unsqueeze(-1).expand_as(inputs_embeds).to(device=inputs_embeds.device)
            inputs_embeds = inputs_embeds.masked_scatter(
                mask, video_embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype))
        return inputs_embeds


class GlmLoopBridge(MultimodalGPTBridge):
    """HF<->Megatron weight mapping for GLM-5.4.

    Inherits the ``model.language_model.*`` prefix layout from :class:`MultimodalGPTBridge`; the
    MTP head lives at decoder layer index ``num_layers`` of the same prefix. Loop gates sit at
    the top level as ``loop_region_gate_1_{cycle}.{weight,bias}``.
    """
    hf_mtp_prefix = 'model.language_model.layers'

    def _set_layer_mlp(self, mg_layer, hf_state_dict, layer_idx, to_mcore, is_mtp=False):
        mg_mlp = None if mg_layer is None else mg_layer.mlp
        is_moe = True if hasattr(mg_mlp, 'experts') else False
        if not to_mcore:
            is_moe = torch.tensor([is_moe], dtype=torch.bool, device='cuda')
            if self.pp_size > 1:
                dist.all_reduce(is_moe, group=self.pp_group)
        if is_moe:
            hf_state_dict.update(
                self._set_moe_state(
                    mg_mlp, hf_state_dict, f'{self.hf_mlp_prefix}.', layer_idx, to_mcore, is_mtp=is_mtp))
        else:
            hf_state_dict.update(
                self._set_mlp_state(mg_mlp, hf_state_dict, f'{self.hf_mlp_prefix}.', layer_idx, to_mcore))
        # Dense MLP keeps a standalone pre-MLP RMSNorm (its fc1 is a plain TEColumnParallelLinear),
        # so the weight lives on the layer, not on `mlp.linear_fc1.layer_norm_weight`.
        self._set_state_dict(mg_layer, 'pre_mlp_layernorm.weight', hf_state_dict, self.hf_post_attention_layernorm_key,
                             to_mcore)
        return hf_state_dict

    def _convert_additional_layers(self, mg_model, hf_state_dict, hf_prefix, to_mcore, is_pp_last_stage):
        """Map the top-level loop region gates. They are full-parameter only: PEFT adapters neither
        load nor export them."""
        if self._peft_format:
            return
        lm_model = mg_model.language_model if self.is_multimodal else mg_model
        gates = getattr(getattr(lm_model, 'decoder', None), 'loop_gates', None)
        if gates is None:
            raise RuntimeError('GLM-5.4 loop gates require the GlmLoopBlock decoder.')
        if to_mcore:
            for cycle, gate in enumerate(gates):
                for leaf in ('weight', 'bias'):
                    self._set_state_dict(gate, leaf, hf_state_dict, f'loop_region_gate_1_{cycle}.{leaf}', to_mcore)
            return
        mapping = {}
        for cycle, gate in enumerate(gates):
            for leaf in ('weight', 'bias'):
                self._set_state_dict(gate, leaf, mapping, f'loop_region_gate_1_{cycle}.{leaf}', to_mcore)
        yield from self._add_prefix(mapping, hf_prefix).items()

    def _filter_mtp_layer(self, hf_state_dict):
        """Drop the MTP-only decoder layer (index == num_layers) when MTP is not built."""
        hf_num_layers = self.config.num_layers
        layer_prefix = f'{self.hf_layers_prefix}.{hf_num_layers}.'
        prefixes = (layer_prefix, layer_prefix.removeprefix('model.'), f'layers.{hf_num_layers}.')
        ignored = [key for key in hf_state_dict if key.startswith(prefixes)]
        if ignored:
            logger.warning_once(
                f'Ignoring {len(ignored)} MTP tensors under decoder layer {hf_num_layers}: this run builds no '
                'MTP module (mtp_num_layers=0). Pass --mtp_num_layers 1 to train the MTP head.')
            hf_state_dict = {key: value for key, value in hf_state_dict.items() if not key.startswith(prefixes)}
        return hf_state_dict

    def _convert_hf_state_dict(self, hf_state_dict, to_mcore):
        if to_mcore:
            if getattr(self.config, 'language_model_only', False):
                visual_keys = [key for key in hf_state_dict if key.startswith(('model.visual.', 'visual.'))]
                if visual_keys:
                    logger.warning_once(f'Ignoring {len(visual_keys)} vision tower tensors (model.visual.*): '
                                        'language_model_only=True builds the text tower only.')
                    hf_state_dict = {
                        key: value
                        for key, value in hf_state_dict.items() if not key.startswith(('model.visual.', 'visual.'))
                    }
            if not getattr(self.config, 'mtp_num_layers', None):
                hf_state_dict = self._filter_mtp_layer(hf_state_dict)
        return super()._convert_hf_state_dict(hf_state_dict, to_mcore)


def _bind_mtp_mrope(mtp_layer) -> None:
    """Hand the main model's 3-D MRoPE table to the MTP head's DSA indexer.

    The MTP layer is a plain DSA layer (not a loop slot), so its indexer receives no slot
    context. Wrap the projection + transformer-layer call, whose ``rotary_pos_emb`` argument is
    replayed by activation recompute too, and expose that table via ``mtp_mrope_context``.
    """
    if getattr(mtp_layer, '_glm_loop_mrope_bound', False) or not hasattr(mtp_layer, '_proj_and_transformer_layer'):
        return
    origin = mtp_layer._proj_and_transformer_layer

    def proj_and_transformer_layer(*args, **kwargs):
        mrope = kwargs.get('rotary_pos_emb')
        if mrope is None and len(args) > 6:
            mrope = args[6]
        if mrope is None:
            raise RuntimeError('GLM-5.4 MTP layer requires a rotary_pos_emb (3-D MRoPE table).')
        with mtp_mrope_context(mrope), glm_loop_dsa_hooks():
            return origin(*args, **kwargs)

    mtp_layer._proj_and_transformer_layer = proj_and_transformer_layer
    mtp_layer._glm_loop_mrope_bound = True


class GlmLoopLoader(ModelLoader):
    transformer_block = GlmLoopBlock
    final_layer_norm_cls = GlmLoopHybridRMSNorm

    def _validate_config(self):
        config = self.config
        quant = getattr(getattr(config, 'hf_config', None), 'quantization_config', None)
        if isinstance(quant, dict) and quant.get('quant_method') not in (None, 'none'):
            raise NotImplementedError(
                f"GLM-5.4 loop V1 trains BF16/FP32 weights and cannot load a {quant.get('quant_method')!r} "
                'quantized checkpoint: use the BF16 release (e.g. ZhipuAI/GLM-5.4-BF16) or dequantize first.')
        if config.experimental_attention_variant != 'dsa':
            raise NotImplementedError(
                "GLM-5.4 loop requires experimental_attention_variant='dsa' (set by the glm_loop parser branch).")
        if not config.multi_latent_attention:
            raise NotImplementedError('GLM-5.4 loop requires multi_latent_attention=True.')
        if config.normalization != 'RMSNorm':
            raise NotImplementedError(f"GLM-5.4 loop requires normalization='RMSNorm', got {config.normalization!r}.")
        if config.position_embedding_type != 'mrope':
            raise NotImplementedError("GLM-5.4 loop requires position_embedding_type='mrope' (GLM interleaved MRoPE).")
        if (config.fp8 or config.fp4 or getattr(config, 'fp8_param', False) or getattr(config, 'fp4_param', False)):
            raise NotImplementedError(
                'GLM-5.4 loop V1 supports BF16/FP32 only; disable fp8/fp4 and fp8_param/fp4_param.')
        if getattr(config, 'is_multimodal', False) and not getattr(config, 'language_model_only', False):
            vision_config = getattr(getattr(config, 'hf_config', None), 'vision_config', None)
            if vision_config is None:
                raise ValueError('GLM-5.4 multimodal requires hf_config.vision_config; pass '
                                 'language_model_only=True for a text-only run.')
            required_vision = ('hidden_size', 'depth', 'out_hidden_size', 'spatial_merge_size', 'patch_size',
                               'temporal_patch_size', 'image_size')
            missing_vision = [name for name in required_vision if getattr(vision_config, name, None) is None]
            if missing_vision:
                raise ValueError(f'GLM-5.4 vision_config is missing required fields {missing_vision}.')
        if config.dsa_indexer_loss_coeff:
            raise NotImplementedError(
                'GLM-5.4 loop V1 has no DSA indexer auxiliary loss; use dsa_indexer_loss_coeff=0.')
        if config.pipeline_model_parallel_size > 1:
            raise NotImplementedError(
                'GLM-5.4 loop requires pipeline_model_parallel_size=1: loop regions and cross-cycle KV banks '
                'do not cross pipeline stages.')
        validate_glm_loop_cp_config(config)
        if (getattr(config, 'enable_hyper_connections', False) or getattr(config, 'enable_mhc_connections', False)
                or (getattr(config, 'hc_count', 0) or 0) > 1 or getattr(config, 'runtime_generic_hc', False)):
            raise NotImplementedError('GLM-5.4 loop does not support hyper-connections / mHC; disable them.')
        if getattr(config, 'cpu_offloading', False):
            raise NotImplementedError(
                'GLM-5.4 loop calls its slot layers directly and does not offload activations; disable cpu_offloading.')
        if config.recompute_granularity not in (None, 'full'):
            raise NotImplementedError(
                "GLM-5.4 loop supports recompute_granularity in ('full', None); selective recompute would "
                'replay slots without the slot context.')
        mtp_num_layers = config.mtp_num_layers or 0
        if mtp_num_layers and (mtp_num_layers > 1 or config.mtp_shared_weights
                               or getattr(config, 'mtp_use_repeated_layer', False) or
                               (getattr(config, 'mtp_unroll_steps', None) or 1) > 1):
            raise NotImplementedError('GLM-5.4 loop V1 supports at most one non-shared MTP step (mtp_num_layers=1); '
                                      'disable multi-step MTP / mtp_shared_weights.')
        if (len(config.glm_loop_indexer_types) != config.num_layers
                or len(config.glm_loop_mlp_layer_types) != config.num_layers):
            raise ValueError('glm_loop indexer_types / mlp_layer_types must list every physical layer.')

    def _replace_dsa_indexer(self, layer_specs):
        # Use Megatron-Core's DSAIndexer behavior (rotate_activation / scoring_relu / k_norm_fp32 /
        # weights_proj dtype / interleaved rope) through our subclass, which also applies the
        # layer's GLM MRoPE rotary table when a loop slot context is active.
        for layer_spec in layer_specs:
            core_attention = layer_spec.submodules.self_attention.submodules.core_attention
            core_submodules = getattr(core_attention, 'submodules', None)
            if core_submodules is not None and getattr(core_submodules, 'indexer', None) is not None:
                core_submodules.indexer.module = GlmLoopDSAIndexer

    def _build_decoder_layer_specs(self):
        self._validate_config()
        layer_specs = super()._build_decoder_layer_specs()
        for layer_spec in layer_specs:
            submodules = layer_spec.submodules
            submodules.input_layernorm = GlmLoopHybridRMSNorm
            submodules.pre_mlp_layernorm = GlmLoopHybridRMSNorm
            attn_submodules = submodules.self_attention.submodules
            attn_submodules.q_layernorm = GlmLoopHybridRMSNorm
            attn_submodules.kv_layernorm = GlmLoopHybridRMSNorm
            core_attention = attn_submodules.core_attention
            if hasattr(core_attention, 'module') and issubclass(core_attention.module, McoreDSAttention):
                core_attention.module = GlmLoopDSAttention
            mlp_builder = submodules.mlp
            mlp_submodules = (
                mlp_builder.keywords.get('submodules') if isinstance(mlp_builder, partial) else getattr(
                    mlp_builder, 'submodules', None))
            if mlp_submodules is not None and hasattr(mlp_submodules, 'linear_fc1'):
                # Dense layer: GLM applies a standalone pre-MLP RMSNorm, so fc1 must not fuse it.
                mlp_submodules.linear_fc1 = TEColumnParallelLinear
        return layer_specs

    def get_mtp_block_spec(self, transformer_layer_spec, vp_stage=None):
        if get_mtp_num_layers_to_build(self.config, vp_stage=vp_stage) == 0:
            return None
        layer_specs = transformer_layer_spec.layer_specs or self.decoder_layer_specs()
        template_idx = next((i for i, (
            indexer_kind,
            mlp_kind) in enumerate(zip(self.config.glm_loop_indexer_types, self.config.glm_loop_mlp_layer_types))
                             if indexer_kind == 'full' and mlp_kind == 'sparse'), None)
        if template_idx is None:
            raise NotImplementedError('GLM-5.4 loop MTP requires a full-indexer sparse decoder layer template.')
        template = TransformerBlockSubmodules(
            layer_specs=[deepcopy(layer_specs[template_idx])], layer_norm=transformer_layer_spec.layer_norm)
        return super().get_mtp_block_spec(template, vp_stage=vp_stage)

    def _patch_mtp_block_spec(self, mtp_block_spec):
        if mtp_block_spec is not None:
            for layer_spec in mtp_block_spec.layer_specs:
                submodules = layer_spec.submodules
                submodules.enorm = GlmLoopHybridRMSNorm
                submodules.hnorm = GlmLoopHybridRMSNorm
                submodules.layer_norm = GlmLoopHybridRMSNorm
                inner_submodules = submodules.mtp_model_layer.submodules
                core_attention = inner_submodules.self_attention.submodules.core_attention
                if getattr(core_attention, 'module', None) is GlmLoopDSAttention:
                    # The MTP head is a plain full-indexer DSA layer, not a loop slot.
                    core_attention.module = McoreDSAttention
        return mtp_block_spec

    def post_build_model(self, model) -> None:
        config = self.config
        lm_model = model.language_model if config.is_multimodal else model
        decoder = getattr(lm_model, 'decoder', None)
        if not isinstance(decoder, GlmLoopBlock):
            raise RuntimeError('GLM-5.4 loop model must build a GlmLoopBlock decoder.')
        indexer_types = config.glm_loop_indexer_types
        for layer in decoder.layers:
            physical = layer.layer_number - 1
            if not 0 <= physical < len(indexer_types):
                raise ValueError(f'decoder layer_number {layer.layer_number} is outside the '
                                 f'{len(indexer_types)}-layer GLM-5.4 loop layout.')
            core = layer.self_attention.core_attention
            if not isinstance(core, GlmLoopDSAttention):
                raise RuntimeError(
                    f'decoder layer {layer.layer_number} must use GlmLoopDSAttention, got {type(core).__name__}.')
            expects_indexer = indexer_types[physical] == 'full'
            if (core.indexer is not None) != expects_indexer:
                state = 'present' if core.indexer is not None else 'absent'
                raise RuntimeError(f'decoder layer {layer.layer_number} indexer mismatch: indexer_types[{physical}]='
                                   f'{indexer_types[physical]!r} but the indexer module is {state}.')
            if core.indexer is not None:
                # HF runs the indexer under no_grad: it selects top-k without an auxiliary loss.
                # Freezing keeps it out of DDP grad buckets and the optimizer's weight decay.
                core.indexer.requires_grad_(False)
        mtp = getattr(lm_model, 'mtp', None)
        if mtp is not None:
            for mtp_layer in mtp.layers:
                inner = mtp_layer.mtp_model_layer
                core = inner.self_attention.core_attention
                if (not isinstance(core, McoreDSAttention) or isinstance(core, GlmLoopDSAttention)
                        or core.indexer is None):
                    raise RuntimeError(
                        'GLM-5.4 MTP inner layer must use plain Megatron DSAttention with its own indexer.')
                core.indexer.requires_grad_(False)
                _bind_mtp_mrope(mtp_layer)
        super().post_build_model(model)


register_model(
    ModelMeta(
        ModelType.glm_loop,
        ['glm_loop'],
        bridge_cls=GlmLoopBridge,
        visual_cls=GlmLoopVit,
        loader=GlmLoopLoader,
        config_cls=MLAModelConfig,
        mtp_prefix='model.layers',
        lora_exclude_modules=('loop_gates', '.indexer', 'linear_wk', 'linear_wq_b', 'linear_weights_proj'),
    ))
