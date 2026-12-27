# Copyright (c) ModelScope Contributors. All rights reserved.
"""GLM-5.4 LoopLM (HF ``glm_loop``): bridge, loader and registration.

The checkpoint stores its text tower under ``model.language_model.`` (multimodal layout) with
the vision tower under ``model.visual.`` and the MTP head as decoder layer index ``num_layers``.
V1 builds the text tower only (``visual_cls`` is unset), ignores ``model.visual.*`` with a
warning, and runs the physical decoder layers through :class:`GlmLoopBlock`.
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
from mcore_bridge.utils import get_logger

from ..constant import ModelType
from ..modules.glm_loop_attention import GlmLoopDSAttention
from ..modules.glm_loop_block import GlmLoopBlock, GlmLoopHybridRMSNorm
from ..register import ModelLoader, ModelMeta, register_model

logger = get_logger()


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
            visual_keys = [key for key in hf_state_dict if key.startswith(('model.visual.', 'visual.'))]
            if visual_keys:
                logger.warning_once(
                    f'Ignoring {len(visual_keys)} vision tower tensors (model.visual.*): GLM-5.4 V1 supports the '
                    'text tower only.')
                hf_state_dict = {
                    key: value
                    for key, value in hf_state_dict.items() if not key.startswith(('model.visual.', 'visual.'))
                }
            if not getattr(self.config, 'mtp_num_layers', None):
                hf_state_dict = self._filter_mtp_layer(hf_state_dict)
        return super()._convert_hf_state_dict(hf_state_dict, to_mcore)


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
        if config.dsa_indexer_loss_coeff:
            raise NotImplementedError(
                'GLM-5.4 loop V1 has no DSA indexer auxiliary loss; use dsa_indexer_loss_coeff=0.')
        if config.pipeline_model_parallel_size > 1:
            raise NotImplementedError(
                'GLM-5.4 loop requires pipeline_model_parallel_size=1: loop regions and cross-cycle KV banks '
                'do not cross pipeline stages.')
        if config.context_parallel_size > 1:
            raise NotImplementedError(
                'GLM-5.4 loop requires context_parallel_size=1: two-bank window attention and slot top-k '
                'sharing are not wired under context parallelism.')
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
        # Keep Megatron-Core's DSAIndexer: it honors rotate_activation / scoring_relu /
        # k_norm_fp32 / weights_proj dtype / interleaved rope, whereas the bridge DSAIndexer
        # hardcodes its own GLM-5.3 (no-Hadamard, fp32 weights_proj) indexer contract.
        return None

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
        super().post_build_model(model)


register_model(
    ModelMeta(
        ModelType.glm_loop,
        ['glm_loop'],
        bridge_cls=GlmLoopBridge,
        loader=GlmLoopLoader,
        config_cls=MLAModelConfig,
        mtp_prefix='model.layers',
        lora_exclude_modules=('loop_gates', '.indexer', 'linear_wk', 'linear_wq_b', 'linear_weights_proj'),
    ))
