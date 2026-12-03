# Copyright (c) ModelScope Contributors. All rights reserved.
import copy
import math
import os
from collections import OrderedDict
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from megatron.core import mpu, parallel_state
from megatron.core.config_logger import has_config_logger_enabled, log_config_to_disk
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.extensions.transformer_engine import TELinear
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.models.gpt import GPTModel as McoreGPTModel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
    reduce_from_tensor_model_parallel_region,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.multi_token_prediction import (MTPLossAutoScaler, MTPLossLoggingHelper,
                                                              tie_word_embeddings_state_dict)
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.utils import ensure_metadata_has_dp_cp_group
from megatron.core.utils import WrappedTensor, deprecate_inference_params

from mcore_bridge.config import ModelConfig
from mcore_bridge.utils import get_logger, roll_tensor
from .rope import dynamic_rope_update, get_rope_inv_freq

logger = get_logger()


class OutputLayerLinear(TELinear):

    def forward(self, hidden_states, *args, **kwargs):
        return super().forward(hidden_states)

    def sharded_state_dict(
            self,
            prefix: str = '',
            sharded_offsets: Tuple[Tuple[int, int, int]] = (),
            metadata: Optional[dict] = None,
    ) -> ShardedStateDict:
        res = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        for k, v in res.items():
            if k.endswith('._extra_state'):
                if v.data is not None and v.data.numel() == 0:
                    v.data = None
        return res


class PeftHeadShardedStateDictMixin:
    """``sharded_state_dict`` for a language model whose head may not be a bare ``output_layer.weight``.

    ``LanguageModule.sharded_state_dict`` (and the GPT / Hybrid wrappers above it) indexes that bare
    key. It is absent for ``task_type == 'embedding'`` (we set ``self.output_layer = None``) and
    whenever peft wraps the head -- a LoRA-targeted seq_cls score head moves its weight under
    ``.base_layer``, and a modules_to_save copy under ``.modules_to_save.<adapter>``. Both cases
    bypass those branches by calling ``MegatronModule`` directly, while preserving the MTP embedding
    tying behavior from ``LanguageModule``. Shared by ``GPTModel`` and ``HybridModel`` so the fix
    cannot drift between the two backbones.
    """

    def sharded_state_dict(
            self,
            prefix: str = '',
            sharded_offsets: tuple = (),
            metadata: Optional[dict] = None,
    ) -> ShardedStateDict:
        output_layer = getattr(self, 'output_layer', None)
        has_bare_weight = output_layer is not None and 'weight' in dict(
            output_layer.named_parameters(recurse=False))
        if has_bare_weight:
            return super().sharded_state_dict(prefix, sharded_offsets, metadata)

        assert not sharded_offsets, 'Unexpected sharded offsets'
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        kwargs = {'tp_group': self.tp_group, 'dp_cp_group': metadata['dp_cp_group']}
        # Skip LanguageModule.sharded_state_dict to avoid KeyError on output_layer.weight.
        sharded_state_dict = MegatronModule.sharded_state_dict(self, prefix, sharded_offsets, metadata)

        # LanguageModule sets this on the bare weight/bias keys it indexes; a peft-wrapped head keeps
        # the same padding-vs-checkpoint shape rule under its own subkeys (base_layer / modules_to_save).
        output_layer_prefix = f'{prefix}output_layer.'
        for key, tensor in sharded_state_dict.items():
            if key.startswith(output_layer_prefix) and hasattr(tensor, 'allow_shape_mismatch'):
                tensor.allow_shape_mismatch = True

        # Preserve MTP embedding tying behavior from LanguageModule.
        if getattr(self, 'mtp_process', False) and not self.pre_process:
            first_stage_word_emb_key = f'{prefix}embedding.word_embeddings.weight'
            emb_weight = self.embedding.word_embeddings.weight
            tie_word_embeddings_state_dict(
                sharded_state_dict,
                emb_weight,
                first_stage_word_emb_key,
                **kwargs,
            )
        return sharded_state_dict


class GPTModel(PeftHeadShardedStateDictMixin, McoreGPTModel):
    config: ModelConfig
    extra_forward_keys = []

    def __init__(
        self,
        config: ModelConfig,
        transformer_layer_spec: ModuleSpec,
        pre_process: bool = True,
        post_process: bool = True,
        mtp_block_spec: Optional[ModuleSpec] = None,
        vp_stage: Optional[int] = None,
    ):
        vocab_size = math.ceil(
            config.padded_vocab_size / config.tensor_model_parallel_size) * config.tensor_model_parallel_size
        self.hf_rope_scaling = config.rope_scaling
        if config.multi_latent_attention:
            config.rope_type = 'rope'  # use transformers implementation
            # Set default value, the following content will not be used. (dummy)
            config.mscale_all_dim = 0.
            config.cache_mla_latents = False
            config.rotary_scaling_factor = 40
            self._init_mla_softmax_scale(config)
        # Only causal_lm / generative_reranker tie their LM head to the vocab embedding. A seq_cls head is a
        # distinct [num_labels, hidden] classifier (built below) that is NEVER tied -- if the tie flag stays
        # True for a tied base checkpoint, super().__init__ registers the vocab embedding as
        # output_layer.weight and the forward feeds [vocab, hidden] into the [num_labels, hidden] head, so
        # every score is garbage/inf (and the bridge load would reshape [vocab,hidden]->[num_labels,hidden]
        # and crash). Force the tie off for seq_cls so the head keeps its own initialized weight.
        _share_embed_output = not config.untie_embeddings_and_output_weights and config.task_type != 'seq_cls'
        super().__init__(
            config,
            transformer_layer_spec,
            vocab_size,
            config.max_position_embeddings,
            pre_process=pre_process,
            post_process=post_process,
            share_embeddings_and_output_weights=_share_embed_output,
            position_embedding_type=config.position_embedding_type,
            rotary_base=config.rotary_base,
            mtp_block_spec=mtp_block_spec,
            vp_stage=vp_stage,
        )
        if config.multi_latent_attention:
            self.rotary_pos_emb = RotaryEmbedding(
                kv_channels=config.qk_pos_emb_head_dim,
                rotary_percent=1,
                rotary_interleaved=config.rotary_interleaved,
                rotary_base=config.rotary_base,
                use_cpu_initialization=config.use_cpu_initialization,
            )
            # save memory
            for i in range(len(self.decoder.layers)):
                if hasattr(self.decoder.layers[i].self_attention, 'rotary_pos_emb'):
                    del self.decoder.layers[i].self_attention.rotary_pos_emb
        self._set_inv_freq()
        if self.config.task_type == 'seq_cls' and self.post_process:
            self.output_layer = OutputLayerLinear(
                config.hidden_size,
                self.config.num_labels,
                config=config,
                init_method=config.init_method,
                bias=False,
                skip_bias_add=False,
                parallel_mode='duplicated',
                skip_weight_param_allocation=False,
            )
            # mcore-bridge builds with perform_initialization=False (every weight is normally loaded straight
            # from the HF checkpoint), so this freshly allocated head is UNINITIALIZED memory. A causal_lm
            # base checkpoint has no score.weight, so the bridge load leaves it untouched and its garbage
            # (~1e38) flows straight into the scores -> inf/nan loss. Initialize it here with config.init_method
            # (the same normal init mcore would apply), mirroring transformers randomly initializing
            # *ForSequenceClassification.score when built from a causal_lm base. When the checkpoint DOES
            # carry score.weight, the bridge load below overwrites this.
            if config.init_method is not None and self.output_layer.weight is not None:
                with torch.no_grad():
                    config.init_method(self.output_layer.weight)
        elif self.config.task_type == 'embedding' and self.post_process:
            self.output_layer = None

        if config.attention_scaling != 1 and config.apply_rope_fusion:
            config.apply_rope_fusion = False
            logger.warning(f'`apply_rope_fusion` does not support `attention_scaling`. '
                           f'Setting `config.apply_rope_fusion`: {config.apply_rope_fusion}')
        if getattr(self, 'mtp', None) is not None:
            for layer in self.mtp.layers:
                # compat megatron-core main branch
                if not hasattr(layer, 'transformer_layer'):

                    def _value(self):
                        return self.mtp_model_layer

                    layer.__class__.transformer_layer = property(_value)
                attention = layer.transformer_layer.self_attention
                attention.config = copy.copy(attention.config)
                attention.config.apply_rope_fusion = False
            if config.mtp_freeze:
                self._freeze_mtp()

    def _freeze_mtp(self):
        """Drop the MTP layers out of the optimizer while keeping them loadable and exportable.

        ``self.mtp`` owns only the MTP-specific parameters -- enorm / hnorm / eh_proj / the inner
        transformer layer / final_layernorm. The embedding and the output layer it reads are the
        main model's, reached through the ``embedding=`` argument and
        ``shared_embedding_or_output_weight()``, so nothing shared is frozen here.
        """
        frozen = 0
        for param in self.mtp.parameters():
            if param.requires_grad:
                param.requires_grad = False
                frozen += 1
        logger.info(f'mtp_freeze: {frozen} MTP parameters excluded from the optimizer.')

    def _init_mla_softmax_scale(self, config):
        if self.hf_rope_scaling and self.hf_rope_scaling['rope_type'] == 'yarn':
            # softmax_scale
            config.mscale = self.hf_rope_scaling['mscale']
            config.mscale_all_dim = self.hf_rope_scaling['mscale_all_dim']
            config.rotary_scaling_factor = self.hf_rope_scaling['factor']

    def _preprocess(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        decoder_input: torch.Tensor = None,
        inference_context: BaseInferenceContext = None,
        packed_seq_params: PackedSeqParams = None,
    ):
        """Preprocesses inputs for the transformer decoder.

        Applies embeddings to input tokens, or uses `decoder_input` from a previous
        pipeline stage. Also sets up rotary positional embeddings.
        """
        # If decoder_input is provided (not None), then input_ids and position_ids are ignored.
        # Otherwise, apply embedding layer on input_ids and position_ids to get decoder_input.
        in_inference_mode = inference_context is not None and not self.training

        # Decoder embedding.
        if decoder_input is not None:
            pass
        elif self.pre_process:
            decoder_input = self.embedding(input_ids=input_ids, position_ids=position_ids)
        else:
            # intermediate stage of pipeline
            # decoder will get hidden_states from encoder.input_tensor
            decoder_input = None

        if decoder_input is not None and self.training and torch.is_grad_enabled() and not decoder_input.requires_grad:
            # fix LoRA incompatibility with gradient checkpointing
            decoder_input = decoder_input.requires_grad_(True)

        mtp_decoder_input = decoder_input
        if self.config.is_multimodal and self.config.mtp_num_layers and decoder_input is None:
            input_tensor = self.get_input_tensor()
            input_tensor, mtp_decoder_input = input_tensor.chunk(2, dim=0)
            # Pipeline communication carries a single tensor, so models whose backbone keeps
            # multiple hidden streams pad the H-wide embedding to the n*H transport width.
            # The padding is transport-only and must not enter the MTP projection.
            if mtp_decoder_input.shape[-1] != self.config.hidden_size:
                mtp_decoder_input = mtp_decoder_input[..., :self.config.hidden_size].contiguous()
            self.set_input_tensor(input_tensor)

        rotary_pos_emb, rotary_pos_cos, rotary_pos_sin = self._get_rotary_pos_emb(
            decoder_input, position_ids, packed_seq_params=packed_seq_params)

        if (in_inference_mode and ((self.config.enable_cuda_graph and self.config.cuda_graph_scope != 'full_iteration')
                                   or self.config.flash_decode) and rotary_pos_cos is not None
                and inference_context.is_static_batching()):
            current_batch_size = input_ids.shape[0]
            sequence_len_offset = torch.tensor(
                [inference_context.sequence_len_offset] * current_batch_size,
                dtype=torch.int32,
                device=rotary_pos_cos.device,  # Co-locate this with the rotary tensors
            )
        else:
            sequence_len_offset = None

        # Wrap decoder_input to allow the decoder (TransformerBlock) to delete the
        # reference held by this caller function, enabling early garbage collection for
        # inference. Skip wrapping if decoder_input is logged after decoder completion.
        if in_inference_mode and not has_config_logger_enabled(self.config):
            decoder_input = WrappedTensor(decoder_input)

        return decoder_input, mtp_decoder_input, rotary_pos_emb, rotary_pos_cos, rotary_pos_sin, sequence_len_offset

    def _set_inv_freq(self):
        if getattr(self, 'rotary_pos_emb', None) is None:
            return
        new_inv_freq, self.config.attention_scaling = get_rope_inv_freq(self.config)
        self.rotary_pos_emb.inv_freq = new_inv_freq.to(self.rotary_pos_emb.inv_freq.device)

    def _get_rotary_pos_emb(self, decoder_input, position_ids, packed_seq_params, inference_context=None):
        # Rotary positional embeddings (embedding is None for PP intermediate devices)
        rotary_pos_emb = None
        rotary_pos_cos = None
        rotary_pos_sin = None
        if self.position_embedding_type in {'rope', 'mrope'}:
            if not self.training and self.config.flash_decode and inference_context:
                assert (inference_context.is_static_batching()
                        ), 'GPTModel currently only supports static inference batching.'
                # Flash decoding uses precomputed cos and sin for RoPE
                max_sequence_length = inference_context.max_sequence_length
                if max_sequence_length not in self.rotary_pos_emb_cache:
                    self.rotary_pos_emb_cache[max_sequence_length] = self.rotary_pos_emb.get_cos_sin(
                        max_sequence_length)
                rotary_pos_cos, rotary_pos_sin = self.rotary_pos_emb_cache[max_sequence_length]
            else:
                rotary_seq_len = RotaryEmbedding.get_rotary_seq_len(self, inference_context, self.decoder,
                                                                    decoder_input, self.config, packed_seq_params)
                if self.hf_rope_scaling is not None:
                    attention_scaling = dynamic_rope_update(self, self.rotary_pos_emb.inv_freq, rotary_seq_len)
                    if attention_scaling is not None and attention_scaling != self.config.attention_scaling:
                        raise ValueError('Currently does not support changing attention_scaling during training. '
                                         f'config.attention_scaling: {self.config.attention_scaling}, '
                                         f'current_attention_scaling: {attention_scaling}.')
                if self.position_embedding_type == 'mrope':
                    rotary_pos_emb = self.rotary_pos_emb(
                        position_ids,
                        mrope_section=self.mrope_section,
                        mrope_interleaved=self.config.mrope_interleaved,
                    )
                else:
                    packed_seq = packed_seq_params is not None and packed_seq_params.qkv_format == 'thd'
                    rotary_pos_emb = self.rotary_pos_emb(
                        rotary_seq_len,
                        packed_seq=packed_seq,
                    )
        return rotary_pos_emb, rotary_pos_cos, rotary_pos_sin

    # Code borrowed from NVIDIA/Megatron-LM
    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
        decoder_input: torch.Tensor = None,
        labels: torch.Tensor = None,
        inference_context: BaseInferenceContext = None,
        packed_seq_params: PackedSeqParams = None,
        extra_block_kwargs: dict = None,
        runtime_gather_output: Optional[bool] = None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
        loss_mask: Optional[torch.Tensor] = None,
        mtp_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward function of the GPT Model This function passes the input tensors
        through the embedding layer, and then the decoeder and finally into the post
        processing layer (optional).

        It either returns the Loss values if labels are given  or the final hidden units

        Args:
            runtime_gather_output (bool): Gather output at runtime. Default None means
                `parallel_output` arg in the constructor will be used.
            mtp_labels: Targets for the Multi-Token Prediction heads only, in the same
                already-shifted layout as ``labels`` (``target[i]`` is the token predicted at
                position ``i``). Exists so a caller that computes its main loss outside the model
                -- every RL trainer, which needs per-token log-probs and therefore passes
                ``labels=None`` -- can still train the MTP heads. Ignored when ``labels`` is given,
                since the MTP heads then already have their targets.
        """
        if self.config.position_embedding_type == 'mrope' and position_ids.ndim == 2:  # qwen3_asr
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        inference_context = deprecate_inference_params(inference_context, inference_params)

        # There is a difference in whether rotary_pos_emb can be fused between the decoder and MTP.
        decoder_input, mtp_decoder_input, rotary_pos_emb, rotary_pos_cos, rotary_pos_sin, sequence_len_offset = (
            self._preprocess(
                input_ids=input_ids,
                position_ids=position_ids,
                decoder_input=decoder_input,
                inference_context=inference_context,
                packed_seq_params=packed_seq_params,
            ))
        decoder_rotary_pos_emb = rotary_pos_emb
        packed_seq = packed_seq_params is not None and packed_seq_params.qkv_format == 'thd'
        if self.position_embedding_type == 'rope' and packed_seq and not self.config.apply_rope_fusion:
            assert position_ids.shape[0] == 1, f'position_ids.shape: {position_ids.shape}'
            if isinstance(rotary_pos_emb, dict):
                for k, v in rotary_pos_emb.items():
                    decoder_rotary_pos_emb[k] = v[position_ids[0]]
            else:
                decoder_rotary_pos_emb = rotary_pos_emb[position_ids[0]]

        extra_block_kwargs = extra_block_kwargs or {}
        full_attention_mask = attention_mask
        if isinstance(full_attention_mask, dict):
            full_attention_mask = full_attention_mask['full_attention']
        if full_attention_mask is not None:
            assert packed_seq_params is None
            padding_mask = full_attention_mask.all(dim=(1, 2))
            # The dense mask arrives ALREADY CP-sharded: the data pipeline (twinkle
            # InputProcessor.split_cp, 33cfa33e) cuts it with the same zigzag on the query and key
            # axis as input_ids, so padding_mask derived from it is CP-local too. Re-splitting it
            # here (the dd87143-era cut, added when the pipeline still delivered a full mask) is a
            # DOUBLE split: it halves an already-local sequence and crashes whenever the local
            # length is not itself divisible by 2*cp (e.g. full 44 -> local 22 -> view [2,4,5]).
            tp_size = self.config.tensor_model_parallel_size
            if self.config.sequence_parallel and tp_size > 1:
                assert padding_mask.shape[1] % tp_size == 0, f'padding_mask.shape: {padding_mask.shape}'
                padding_mask = torch.chunk(padding_mask, tp_size, dim=1)[mpu.get_tensor_model_parallel_rank()]
            extra_block_kwargs['padding_mask'] = padding_mask.contiguous()

        if self.config.moe_n_hash_layers > 0 or getattr(self.config, 'ple_layer_ids', None) \
                or getattr(self.config, 'moe_router_enable_vl_bias', False):
            extra_block_kwargs['input_ids'] = input_ids
        if getattr(self.config, 'indexer_n_heads', None) is not None:
            extra_block_kwargs['position_ids'] = position_ids

        # Run decoder.
        decoder_output = self.decoder(
            hidden_states=decoder_input,
            attention_mask=attention_mask,
            inference_context=inference_context,
            rotary_pos_emb=decoder_rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
            **extra_block_kwargs,
        )

        # When mHC + MTP, the decoder returns (contracted, multi-stream).
        # MTP needs multi-stream; lm_head needs contracted.
        if isinstance(decoder_output, tuple):
            hidden_states, extra_block_kwargs['mhc_multistream'] = decoder_output
        else:
            hidden_states = decoder_output

        # MTP: https://github.com/NVIDIA/Megatron-LM/issues/1661
        extra_block_kwargs.pop('input_ids', None)
        # self.mtp below takes position_ids explicitly; leaving it here would
        # collide with the explicit kwarg.
        extra_block_kwargs.pop('position_ids', None)
        return self._postprocess(
            hidden_states=hidden_states,
            input_ids=input_ids,
            position_ids=position_ids,
            labels=labels,
            mtp_labels=mtp_labels,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            loss_mask=loss_mask,
            decoder_input=mtp_decoder_input,
            attention_mask=attention_mask,
            inference_params=inference_params,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
            runtime_gather_output=runtime_gather_output,
            extra_block_kwargs=extra_block_kwargs,
            inference_context=inference_context,
        )

    def _forward_output_layer(self, hidden_states, *args, **kwargs):
        return self.output_layer(hidden_states, *args, **kwargs)[0]

    def _init_reranker_cache(self, weight):
        """One-time initialization of generative reranker constants."""
        positive_token = os.environ.get('GENERATIVE_RERANKER_POSITIVE_TOKEN', 'yes')
        negative_token = os.environ.get('GENERATIVE_RERANKER_NEGATIVE_TOKEN', 'no')
        positive_token_id = self.tokenizer.convert_tokens_to_ids(positive_token)
        negative_token_id = self.tokenizer.convert_tokens_to_ids(negative_token)

        token_ids = torch.tensor([positive_token_id, negative_token_id], dtype=torch.long, device=weight.device)
        self._reranker_tp_size = parallel_state.get_tensor_model_parallel_world_size()

        if self._reranker_tp_size > 1:
            tp_rank = parallel_state.get_tensor_model_parallel_rank()
            vocab_per_partition = weight.shape[0]
            vocab_start = tp_rank * vocab_per_partition

            # Compute local indices; clamp remote tokens to 0 (masked out later)
            local_indices = token_ids - vocab_start
            mask = ((local_indices >= 0) & (local_indices < vocab_per_partition)).unsqueeze(-1)
            local_indices = local_indices.clamp(0, vocab_per_partition - 1)

            self.register_buffer('_reranker_local_indices', local_indices, persistent=False)
            self.register_buffer('_reranker_mask', mask, persistent=False)  # [2, 1]
        else:
            self.register_buffer('_reranker_token_ids', token_ids, persistent=False)

    def _forward_generative_reranker(self, hidden_states, output_weight):
        """Compute reranker score by only calculating logits for positive/negative tokens.

        Instead of computing logits over the full vocabulary, this method selects only
        the output weight rows for the two target tokens and performs a small matmul,
        with proper gradient handling under Tensor Parallelism.

        Returns:
            Tensor of shape [s, b, 1]: positive_logit - negative_logit.
        """
        weight = output_weight if output_weight is not None else self.output_layer.weight

        if not hasattr(self, '_reranker_tp_size'):
            self._init_reranker_cache(weight)

        if self._reranker_tp_size > 1:
            if self.config.sequence_parallel:
                # fwd: all-gather seq dim [s/tp, b, h] → [s, b, h]
                # bwd: reduce-scatter [s, b, h] → [s/tp, b, h] (sums grad across TP ranks)
                hidden_states_parallel = gather_from_sequence_parallel_region(hidden_states)
            else:
                # fwd: identity; bwd: all-reduce (sums grad across TP ranks)
                hidden_states_parallel = copy_to_tensor_model_parallel_region(hidden_states)

            # Select weight rows for target tokens; mask zeros out remote tokens.
            # weight[indices] maintains autograd to weight; mask keeps hidden_states_parallel
            # in the graph even when both tokens are remote (prevents backward deadlock).
            selected_weight = weight[self._reranker_local_indices] * self._reranker_mask  # [2, h]
            logits = F.linear(hidden_states_parallel, selected_weight)  # [s, b, 2]

            # reduce_from_tensor_model_parallel_region: fwd=all_reduce, bwd=identity
            logits = reduce_from_tensor_model_parallel_region(logits)
        else:
            logits = F.linear(hidden_states, weight[self._reranker_token_ids])  # [s, b, 2]

        return (logits[..., 0] - logits[..., 1])[..., None]

    def _postprocess(self,
                     hidden_states,
                     input_ids,
                     position_ids,
                     labels,
                     rotary_pos_emb,
                     rotary_pos_cos,
                     rotary_pos_sin,
                     loss_mask=None,
                     decoder_input=None,
                     attention_mask=None,
                     inference_params=None,
                     packed_seq_params=None,
                     sequence_len_offset=None,
                     runtime_gather_output=None,
                     extra_block_kwargs=None,
                     inference_context=None,
                     mtp_labels=None,
                     **kwargs):
        """Postprocesses decoder hidden states to generate logits or compute loss.

        Applies Multi-Token Prediction if enabled, generates output logits through
        the output layer, and computes language model loss when labels are provided.

        ``mtp_labels`` drives the MTP heads when the main loss is *not* computed here. See
        :meth:`forward` for the layout; it is ignored once ``labels`` is available.
        """
        if not self.post_process:
            if self.config.is_multimodal and self.config.mtp_num_layers:
                # Pipeline P2P sends one tensor. Hyper-connection backbones can expose n*H
                # hidden states while the embedding retained for MTP is only H wide, so pad
                # the embedding for transport and slice it back in _preprocess on the next stage.
                hidden_width = hidden_states.shape[-1]
                decoder_width = decoder_input.shape[-1]
                assert decoder_width <= hidden_width, (
                    f'MTP pipeline transport requires decoder width <= hidden width, got '
                    f'{decoder_width} and {hidden_width}.')
                if decoder_width != hidden_width:
                    decoder_input = F.pad(decoder_input, (0, hidden_width - decoder_width))
                return torch.concat([hidden_states, decoder_input], dim=0)
            else:
                return hidden_states
        if self.config.task_type != 'causal_lm':
            # A classification / embedding head has no next-token target, so neither the main loss
            # nor the MTP heads have anything to train against.
            labels = None
            mtp_labels = None
        in_inference_mode = inference_context is not None and not self.training
        if in_inference_mode:
            assert runtime_gather_output, 'Inference must always gather TP logits'

        # logits and loss
        output_weight = None
        if self.share_embeddings_and_output_weights:
            output_weight = self.shared_embedding_or_output_weight()

        # The MTP heads take their targets from ``labels`` when the main loss is computed here
        # (SFT), and from ``mtp_labels`` when it is not (RL). Reading only ``labels``, as this did
        # before, meant an RL trainer -- which computes the policy loss from logits and so passes
        # ``labels=None`` -- built, loaded, exported and weight-synced MTP layers that never
        # received a single gradient, with no error and no mtp_loss in the logs to show it.
        mtp_targets = labels if labels is not None else mtp_labels
        if self.mtp_process and mtp_targets is not None and not in_inference_mode:
            # Extract bridge-specific params from extra_block_kwargs before
            # forwarding to the MTP block.
            ebk = dict(extra_block_kwargs or {})
            mhc_multistream = ebk.pop('mhc_multistream', None)
            padding_mask = ebk.pop('padding_mask', None)

            hidden_states = self.mtp(
                input_ids=input_ids,
                position_ids=position_ids,
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                inference_params=inference_params,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                embedding=self.embedding,
                decoder_input=decoder_input if self.config.is_multimodal else None,
                padding_mask=padding_mask,
                mhc_multistream=mhc_multistream,
                **ebk,
            )

            mtp_labels = mtp_targets.clone()
            hidden_states_list = torch.chunk(hidden_states, 1 + self.config.mtp_unroll_steps, dim=0)
            hidden_states = hidden_states_list[0]
            if loss_mask is None:
                # if loss_mask is not provided, use all ones as loss_mask
                loss_mask = torch.ones_like(mtp_labels)
            # Capture pre-roll token count so calculate_per_token_loss=True can
            # re-normalize MTP gradients against the main-loss token count.
            original_num_tokens = (loss_mask & (mtp_labels != -100)).sum()
            for mtp_layer_number in range(self.config.mtp_unroll_steps):
                # output
                mtp_logits = self._forward_output_layer(
                    hidden_states_list[mtp_layer_number + 1],
                    weight=output_weight,
                    runtime_gather_output=runtime_gather_output,
                )
                # Calc loss for the current Multi-Token Prediction (MTP) layers.
                mtp_labels, _ = roll_tensor(
                    mtp_labels,
                    shifts=-1,
                    dims=-1,
                    cp_group=self.cp_group,
                    packed_seq_params=packed_seq_params,
                )
                loss_mask, _ = roll_tensor(
                    loss_mask,
                    shifts=-1,
                    dims=-1,
                    cp_group=self.cp_group,
                    packed_seq_params=packed_seq_params,
                )
                mtp_loss = self.compute_language_model_loss(mtp_labels, mtp_logits)
                loss_mask_ = (loss_mask & (mtp_labels != -100))
                num_tokens = loss_mask_.sum()
                mtp_loss = loss_mask_ * mtp_loss
                if self.training:
                    mtp_loss_for_log = (
                        torch.sum(mtp_loss) / num_tokens if num_tokens > 0 else mtp_loss.new_tensor(0.0))
                    avg_group = parallel_state.get_data_parallel_group(with_context_parallel=True)
                    if hasattr(MTPLossLoggingHelper, 'save_metrics_to_tracker'):
                        # mcore >= 0.19 main branch: save_metrics_to_tracker with correct/total
                        from megatron.core.transformer.multi_token_prediction import _compute_mtp_acceptance_counts
                        correct, total = _compute_mtp_acceptance_counts(
                            mtp_logits, mtp_labels, loss_mask_, output_layer=None, runtime_gather_output=True)
                        MTPLossLoggingHelper.save_metrics_to_tracker(
                            mtp_loss_for_log,
                            correct,
                            total,
                            mtp_layer_number,
                            self.config.mtp_unroll_steps,
                            avg_group=avg_group)
                    else:
                        # mcore < 0.19: original signature
                        MTPLossLoggingHelper.save_loss_to_tracker(
                            mtp_loss_for_log, mtp_layer_number, self.config.mtp_unroll_steps, avg_group=avg_group)
                mtp_loss_scale = self.config.mtp_loss_scaling_factor / self.config.mtp_unroll_steps
                # Clamp to avoid 0/0=NaN when a CP rank's tokens are all rolled out of range.
                safe_num_tokens = num_tokens.clamp(min=1)
                if self.config.calculate_per_token_loss:
                    # finalize_model_grads divides all grads by main-loss total_num_tokens;
                    # MTP has fewer valid tokens after rolling, so rescale by original_num_tokens.
                    hidden_states = MTPLossAutoScaler.apply(
                        hidden_states, mtp_loss_scale * mtp_loss * (original_num_tokens / safe_num_tokens))
                else:
                    hidden_states = MTPLossAutoScaler.apply(hidden_states, mtp_loss_scale * mtp_loss / safe_num_tokens)
        sequence_parallel_override = False
        if in_inference_mode and inference_context.materialize_only_last_token_logits:
            if inference_context.is_static_batching():
                hidden_states = hidden_states[-1:, :, :]
            else:
                if self.output_layer.sequence_parallel:
                    # Perform the sequence parallel gather here instead of after the output layer
                    # because we need to slice the last token logits from the full view of the
                    # packed logits across all requests.
                    # TODO(ksanthanam): Make the equivalent change in the `MambaModel` code after
                    # merging in !3722.
                    hidden_states = gather_from_sequence_parallel_region(hidden_states, group=self.pg_collection.tp)
                    self.output_layer.sequence_parallel = False
                    sequence_parallel_override = True

                # Reshape [B, 1, H] to [1, B, H] → extract each sample’s true last‐token hidden
                # state ([B, H]) → unsqueeze back to [1, B, H]
                # (so that the output layer, which expects S×B×H, receives only the final token)
                hidden_states = inference_context.last_token_logits(hidden_states.squeeze(1).unsqueeze(0)).unsqueeze(1)

        if self.config.task_type == 'embedding':
            logits = F.normalize(hidden_states, p=2, dim=-1)
        elif self.config.task_type == 'generative_reranker':
            logits = self._forward_generative_reranker(hidden_states, output_weight)
        else:
            logits = self._forward_output_layer(
                hidden_states, weight=output_weight, runtime_gather_output=runtime_gather_output)
        if self.config.task_type in {'seq_cls', 'embedding'
                                     } and self.config.sequence_parallel and self.config.tensor_model_parallel_size > 1:
            logits = gather_from_sequence_parallel_region(logits, tensor_parallel_output_grad=False)

        # Restore sequence parallel execution to the output layer if necessary.
        if sequence_parallel_override:
            assert (in_inference_mode and inference_context.is_dynamic_batching()
                    and inference_context.materialize_only_last_token_logits)
            self.output_layer.sequence_parallel = True

        if has_config_logger_enabled(self.config):
            payload = OrderedDict({
                'input_ids': input_ids,
                'position_ids': position_ids,
                'attention_mask': attention_mask,
                'decoder_input': decoder_input,
                'logits': logits,
            })
            log_config_to_disk(self.config, payload, prefix='input_and_logits')

        if labels is None:
            # [s b h] => [b s h]
            return logits.transpose(0, 1).contiguous()

        loss = self.compute_language_model_loss(labels, logits)

        return loss

    def get_input_tensor(self):
        return self.decoder.input_tensor
