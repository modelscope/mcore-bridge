# Copyright (c) ModelScope Contributors. All rights reserved.
import copy
import torch
import transformer_engine.pytorch as te
from contextlib import contextmanager
from functools import partial
from megatron.core import tensor_parallel
from megatron.core.models.common.embeddings.rope_utils import apply_rotary_pos_emb
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from transformers.utils import is_torch_npu_available

from mcore_bridge.bridge import GPTBridge
from mcore_bridge.model.v41_fake_quant import (store_mxfp4_in_nvfp4_param, v41_fake_qat_enabled, v41_grouped_wo_a_fp32,
                                               v41_mxfp8_activation_qdq, v41_mxfp8_kv_qdq)
from mcore_bridge.utils import Fp8Dequantizer, fp4_to_fp8

from ..constant import ModelType
from ..gpt_model import GPTModel
from ..modules.compressor import Compressor, CSAIndexer
from ..register import ModelLoader, ModelMeta, register_model
from ..rope import get_rope_inv_freq

try:
    from megatron.core.pipeline_parallel.fine_grained_activation_offload import \
        FineGrainedActivationOffloadingInterface as off_interface
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import \
        DSv4HybridSelfAttention as McoreDSv4HybridSelfAttention
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import _q_rms_norm
    from megatron.core.typed_torch import apply_module
except ImportError:
    McoreDSv4HybridSelfAttention = object
    _q_rms_norm = None
    apply_module = None
    off_interface = None

try:
    from megatron.core.models.gpt.experimental_attention_variant_module_specs import \
        get_transformer_layer_with_experimental_attention_variant_spec as _build_all_layer_specs
except ImportError:  # megatron-core 0.18: block-level entry point only
    _build_all_layer_specs = None


@contextmanager
def _patch_YarnRotaryEmbedding(config):
    """Temporarily set missing rope scaling attrs (beta_fast/beta_slow/mscale/mscale_all_dim)
    on config for YarnRotaryEmbedding init; removed on exit.
    """
    defaults = {
        'original_max_position_embeddings': 4096,
        'beta_fast': 32.0,
        'beta_slow': 1.0,
        'mscale': 1.0,
        'mscale_all_dim': 0.0,
    }
    added = []
    for attr, value in defaults.items():
        if getattr(config, attr, None) is None:
            setattr(config, attr, value)
            added.append(attr)
    try:
        yield config
    finally:
        # Restore: remove attrs that were temporarily added
        for attr in added:
            delattr(config, attr)


def _apply_mla_rope(t, freqs, *, config, cu_seqlens, cp_group, inverse=False, fp32_output=False):
    """Apply DSv4's MLA RoPE to a tensor whose frequencies are already expanded per token.

    `freqs` must be row-aligned with `t` (row i = token i) under every layout, so the multiply is
    purely elementwise; the generic thd path would re-derive positions assuming a zigzag CP split,
    which is wrong for DSv4's contiguous split.
    """
    assert freqs.shape[0] == t.shape[0], (
        f'DSv4 MLA RoPE expects per-token frequencies row-aligned with the input, got '
        f'freqs.shape[0]={freqs.shape[0]} vs tokens={t.shape[0]}. `GPTModel` must pre-index the '
        'rotary table by `position_ids` (requires `apply_rope_fusion=False`), and under CP the '
        '`position_ids` must be split with the same partition mode as the hidden states.')
    # Do not forward cu_seqlens. The packed helper re-derives positions from it and, when
    # cp_size > 1, assumes Megatron's zigzag split. DSv4 uses a contiguous split and already
    # stores the absolute position in row i of `freqs`, so the elementwise bshd path is the
    # one that matches this tensor. The argument stays so existing callers keep working.
    # Packed shared K has shape [tokens, dim], while the pre-indexed table may
    # retain singleton batch/head axes. Align ranks before elementwise rotation
    # so broadcasting cannot introduce another token axis.
    while freqs.ndim > t.ndim and freqs.shape[-2] == 1:
        freqs = freqs.squeeze(-2)
    if fp32_output:
        t = t.float()
    return apply_rotary_pos_emb(
        t,
        freqs,
        config=config,
        cu_seqlens=None,
        cp_group=cp_group,
        mla_rotary_interleaved=True,
        mla_output_remove_interleaving=True,
        inverse=inverse,
    )


class DSv4HybridSelfAttention(McoreDSv4HybridSelfAttention):

    def __init__(self, config, *args, **kwargs):
        if McoreDSv4HybridSelfAttention is object:
            raise ImportError('DeepSeek-V4 requires megatron-core >= 0.20: '
                              '`experimental_attention_variant.deepseek_v4_hybrid_attention` entered the release in '
                              '0.20 (0.18/0.19 only ship the standard GPT skeleton). '
                              'Install `megatron-core>=0.20`, or Megatron-LM@dev.')
        with _patch_YarnRotaryEmbedding(config):
            super().__init__(config, *args, **kwargs)
        # 0.20 renamed the dev-era o_local_groups; upstream owns its TP sharding, so alias rather than recompute.
        if not hasattr(self, 'o_local_groups'):
            self.o_local_groups = self.output_projection_local_groups
        # layer_types is HF-space; on HybridStack HF layer i maps to attention layer 2*i
        # (layer_number 2*i+1), so map back; on the GPT stack layer_number-1 is the HF index.
        if getattr(self.config, 'is_hybrid_model', False):
            hf_layer_idx = (self.layer_number - 1) // 2
        else:
            hf_layer_idx = self.layer_number - 1
        self.layer_type = self.config.hf_config.layer_types[hf_layer_idx]
        self.rope_layer_type = 'main' if self.layer_type == 'sliding_attention' else 'compress'
        if config.fp8_param:
            group_proj_in_size = self.query_projection_size // config.o_groups
            del self.linear_o_group_proj
            self.linear_o_group_proj = te.GroupedLinear(
                num_gemms=config.o_groups,
                in_features=group_proj_in_size,
                out_features=config.o_lora_rank,
                bias=False,
                params_dtype=config.params_dtype,
            )
            self._o_group_proj_is_grouped_linear = True
        else:
            self._o_group_proj_is_grouped_linear = False

    def get_query_key_value_tensors(
        self,
        hidden_states,
        key_value_states=None,
        position_ids=None,
        packed_seq_params=None,
        inference_context=None,
        rotary_pos_emb=None,
        *,
        inference_params=None,
        boundary_hidden=None,
        boundary_rotary_pos_emb=None,
    ):
        """
        Derives `query`, `key` and `value` tensors from `hidden_states`.
        """
        # s = sequence length, b = batch size, h = hidden size, n = num attention heads
        # Attention heads [s, b, n*h]
        assert (hidden_states.ndim == 3), f'hidden_states should be 3D, [s, b, n*h], got {hidden_states.ndim}D'
        if packed_seq_params is not None:
            assert (getattr(packed_seq_params, 'local_cp_size', None)
                    is None), 'dynamic_context_parallel is not supported with MLA yet and is planned for future. \
            Please disable dynamic_context_parallel.'

        assert (inference_context is None
                and inference_params is None), 'Inference is not supported for DSv4HybridSelfAttention.'

        if packed_seq_params is not None and packed_seq_params.qkv_format == 'thd':
            cu_seqlens_q = packed_seq_params.cu_seqlens_q
            cu_seqlens_kv = packed_seq_params.cu_seqlens_kv
        else:
            cu_seqlens_q = cu_seqlens_kv = None

        # QKV down projection and layernorm
        # q_compressed: [s, b, q_lora_rank]
        q_compressed, _ = self.linear_q_down_proj(hidden_states)

        kv_compressed = hidden_states

        if packed_seq_params is not None:
            # TE expects [t, h, d] packed qkv; Megatron produces [t, 1, h, d],
            # so drop the dummy batch axis.
            q_compressed = q_compressed.squeeze(1)
            # The KV latent must drop the dummy batch axis too: the V4.1 CSA2 core attention
            # requires key/value shaped [t, 1, d].
            kv_compressed = kv_compressed.squeeze(1)
            if boundary_hidden is not None:
                boundary_hidden = boundary_hidden.squeeze(1)

        # Apply norm

        if self.config.q_lora_rank is not None:
            # q_compressed: [num_tokens, q_lora_rank]
            q_compressed = apply_module(self.q_layernorm)(q_compressed)

        # QKV up projection and RoPE apply

        def qkv_up_proj_and_rope_apply(q_compressed,
                                       kv_compressed,
                                       rotary_pos_emb,
                                       boundary_kv_compressed=None,
                                       boundary_rotary_pos_emb=None):
            """Apply the up projection and RoPE to the query and key.

            Inputs are [t, ...] when packed, else [s, b, ...]; comments use [num_tokens, ...] for both.
            `rotary_pos_emb` is already expanded per token (row i = token i), so every RoPE call is an
            elementwise multiply; CP boundary rows carry their own frequencies.
            """
            # q_compressed: [num_tokens, q_lora_rank]
            # q: [num_tokens, n * (qk_head_dim + qk_pos_emb_head_dim)]
            q, _ = self.linear_q_up_proj(q_compressed)

            # q: [num_tokens, n, q_head_dim]
            q = q.view(*q.size()[:-1], self.num_attention_heads_per_partition, self.q_head_dim)
            # Per-head query RMS norm is V4-only: V4.1 normalizes the query latent instead,
            # so applying it here would change the attention scores.
            if getattr(self.config, 'dsv4_version', 'v4') == 'v4':
                q = _q_rms_norm(q, self.config.layernorm_epsilon)

            boundary_rows = 0
            if boundary_kv_compressed is not None:
                boundary_rows = boundary_kv_compressed.shape[0]
                kv_projection_input = torch.cat([boundary_kv_compressed, kv_compressed], dim=0)
                # The boundary rows precede this rank's block, so their frequencies must precede
                # too -- keeping kv_rotary_pos_emb row-aligned with kv_projection_input.
                kv_rotary_pos_emb = torch.cat([boundary_rotary_pos_emb, rotary_pos_emb], dim=0)
            else:
                kv_projection_input = kv_compressed
                kv_rotary_pos_emb = rotary_pos_emb

            kv, _ = self.linear_kv_proj(kv_projection_input)
            kv = self.kv_layernorm(kv)
            boundary_kv = None

            # q_no_pe: [num_tokens, n, qk_head_dim]
            # q_pos_emb: [num_tokens, n, qk_pos_emb_head_dim]
            pos_dim = self.config.qk_pos_emb_head_dim
            q_no_pe, q_pos_emb = torch.split(q, [q.shape[-1] - pos_dim, pos_dim], dim=-1)

            # RoPE and query (shared for wkv and latent). vLLM rotates in FP32 with an
            # FP32 cos/sin cache and materializes BF16 afterwards.
            rope_fp32 = v41_fake_qat_enabled(self.config)
            q_pos_emb = _apply_mla_rope(
                q_pos_emb,
                rotary_pos_emb,
                config=self.config,
                cu_seqlens=cu_seqlens_q,
                cp_group=self.pg_collection.cp,
                fp32_output=rope_fp32,
            )
            # query: [num_tokens, n, (qk_head_dim + v_head_dim)]
            if rope_fp32:
                query = torch.cat([q_no_pe.float(), q_pos_emb], dim=-1).to(torch.bfloat16)
            else:
                query = torch.cat([q_no_pe, q_pos_emb], dim=-1)

            kv_no_pe, k_pos_emb = torch.split(kv, [kv.size(-1) - pos_dim, pos_dim], dim=-1)

            # k_pos_emb:[num_tokens, 1, qk_pos_emb_head_dim]
            k_pos_emb = _apply_mla_rope(
                k_pos_emb,
                kv_rotary_pos_emb,
                config=self.config,
                cu_seqlens=cu_seqlens_kv,
                cp_group=self.pg_collection.cp,
                fp32_output=rope_fp32,
            )

            # Single head: key = value = [num_tokens, 1, v_head_dim]
            if rope_fp32:
                kv = torch.cat([kv_no_pe.float(), k_pos_emb], dim=-1).unsqueeze(-2)
            else:
                kv = torch.cat([kv_no_pe, k_pos_emb], dim=-1).unsqueeze(-2)
            if boundary_kv_compressed is not None:
                boundary_kv = kv[:boundary_rows]
                kv = kv[boundary_rows:]
            key = kv
            value = kv

            query = query.contiguous()
            # Sliding-window KV shares the post-RoPE latent, stored in the MXFP8 cache record;
            # vLLM's fused KV insert rounds it through BF16 before picking block scales.
            if rope_fp32:
                key = key.to(torch.bfloat16)
                if boundary_kv is not None:
                    boundary_kv = boundary_kv.to(torch.bfloat16)
            key = v41_mxfp8_kv_qdq(key.contiguous(), self.config)
            value = key
            if boundary_kv is not None:
                boundary_kv = v41_mxfp8_kv_qdq(boundary_kv.contiguous(), self.config)
            if boundary_kv is None:
                return query, key, value
            return query, key, value, boundary_kv

        if self.recompute_up_proj:
            quantization = self.config.fp8 or getattr(self.config, 'fp4', None)
            self.qkv_up_checkpoint = tensor_parallel.CheckpointWithoutOutput(fp8=quantization)
            if boundary_hidden is None:
                query, key, value = self.qkv_up_checkpoint.checkpoint(qkv_up_proj_and_rope_apply, q_compressed,
                                                                      kv_compressed, rotary_pos_emb)
                boundary_kv = None
            else:
                query, key, value, boundary_kv = self.qkv_up_checkpoint.checkpoint(qkv_up_proj_and_rope_apply,
                                                                                   q_compressed, kv_compressed,
                                                                                   rotary_pos_emb, boundary_hidden,
                                                                                   boundary_rotary_pos_emb)
        else:
            if boundary_hidden is None:
                query, key, value = qkv_up_proj_and_rope_apply(q_compressed, kv_compressed, rotary_pos_emb)
                boundary_kv = None
            else:
                query, key, value, boundary_kv = qkv_up_proj_and_rope_apply(q_compressed, kv_compressed, rotary_pos_emb,
                                                                            boundary_hidden, boundary_rotary_pos_emb)

        result = (query, key, value, q_compressed, kv_compressed)
        if boundary_kv is not None:
            return result + (boundary_kv, )
        return result

    def forward(
        self,
        hidden_states,
        attention_mask,
        key_value_states=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        position_ids=None,
        sequence_len_offset=None,
        *,
        inference_params=None,
        csa2_state=None,
    ):
        """Forward pass for DeepSeek-v4 Hybrid Attention"""
        rotary_pos_emb = rotary_pos_emb[self.rope_layer_type]
        assert (attention_bias is None), 'Attention bias should not be passed into DSv4HybridAttention.'
        assert (rotary_pos_cos is None
                and rotary_pos_sin is None), 'DSv4HybridAttention does not support Flash Decoding'
        assert (not rotary_pos_cos_sin), 'Flash-infer rope has not been tested with DSv4HybridAttention.'
        assert (inference_context is None
                and inference_params is None), 'Inference is not supported for DSv4HybridAttention.'

        # Select this microbatch's dynamic CP group (QKV captures it for recompute);
        # restore the static group before returning.
        cp_group = self.pg_collection.cp
        cp_size = cp_group.size()
        qkv_format = packed_seq_params.qkv_format if packed_seq_params is not None else None
        if cp_size > 1 and qkv_format != 'thd':
            raise ValueError("DSv4 Hybrid with CP requires qkv_format='thd'.")
        use_thd_cp = cp_size > 1 and qkv_format == 'thd'
        if use_thd_cp and getattr(packed_seq_params, 'cp_partition_mode', 'zigzag') != 'contiguous':
            raise ValueError('DSv4 THD CP requires a contiguous CP partition.')

        boundary_hidden = None
        boundary_rotary_pos_emb = None
        if use_thd_cp:
            # https://github.com/NVIDIA/Megatron-LM/pull/6372
            try:
                from megatron.core.transformer.experimental_attention_variant.csa_utils import cp_utils
            except ModuleNotFoundError:
                from megatron.core.transformer.experimental_attention_variant import csa_cp_utils as cp_utils
            boundary_hidden = cp_utils.exchange_cp_boundary_hidden(
                hidden_states,
                self._dsv4_compress_ratio,
                self.config.csa_window_size,
                self.pg_collection.cp,
            )
            boundary_rotary_pos_emb = cp_utils.exchange_cp_boundary_hidden(
                rotary_pos_emb,
                self._dsv4_compress_ratio,
                self.config.csa_window_size,
                self.pg_collection.cp,
            )
        # Query, Key, and Value
        qkv = self.get_query_key_value_tensors(
            hidden_states,
            key_value_states,
            position_ids,
            packed_seq_params,
            rotary_pos_emb=rotary_pos_emb,
            inference_context=inference_context,
            boundary_hidden=boundary_hidden,
            boundary_rotary_pos_emb=boundary_rotary_pos_emb,
        )
        if use_thd_cp:
            query, key, value, q_compressed, kv_compressed, boundary_kv = qkv
        else:
            query, key, value, q_compressed, kv_compressed = qkv
            boundary_kv = None

        # TODO: Currently, TE can only accept contiguous tensors for MLA
        query = query.contiguous()
        key = key.contiguous()
        value = value.contiguous()

        # core attention computation
        core_attn_manager = off_interface(self.offload_core_attention and self.training, query, 'core_attn')
        with core_attn_manager as query:
            core_attn_kwargs = {}
            if boundary_hidden is not None:
                core_attn_kwargs['boundary_hidden'] = boundary_hidden
                core_attn_kwargs['boundary_kv'] = boundary_kv
            if csa2_state is not None:
                core_attn_kwargs['csa2_state'] = csa2_state
            # CSA derives its own masking (causal in SBHD, document boundaries from packed_seq_params in THD)
            # and rejects an explicit attention_mask, so twinkle's dense mask must not ride here.
            core_attn_out = self.core_attention(
                query,
                key,
                value,
                None,
                packed_seq_params=packed_seq_params,
                x=hidden_states,
                qr=q_compressed,
                **core_attn_kwargs,
            )
        forced_released_tensors = [query, key, value]
        if boundary_kv is not None:
            forced_released_tensors.append(boundary_kv)
        core_attn_out = core_attn_manager.group_offload(core_attn_out, forced_released_tensors=forced_released_tensors)

        if packed_seq_params is not None and packed_seq_params.qkv_format == 'thd':
            # reshape to unpacked output shape: (t, np, hn) -> (t, b=1, h=np*hn);
            # t = sum(sq_i), batch is a dummy dimension in the packed case
            core_attn_out = core_attn_out.reshape(core_attn_out.size(0), 1, -1)

        if self.recompute_up_proj:
            assert self.qkv_up_checkpoint is not None
            self.qkv_up_checkpoint.discard_output_and_register_recompute(core_attn_out)
            self.qkv_up_checkpoint = None

        # inverse RoPE on last qk_pos_emb_head_dim of each head
        seq_len = core_attn_out.size(0)
        n_heads = self.num_attention_heads_per_partition
        pos_dim = self.config.qk_pos_emb_head_dim
        core_attn_out = core_attn_out.view(seq_len, core_attn_out.size(1), n_heads, -1)
        packed_seq = packed_seq_params is not None and packed_seq_params.qkv_format == 'thd'
        if packed_seq:
            cu_seqlens_kv = (
                packed_seq_params.cu_seqlens_kv_padded
                if packed_seq_params.cu_seqlens_kv_padded is not None else packed_seq_params.cu_seqlens_kv)
        else:
            cu_seqlens_kv = None

        content_part, rot_part = torch.split(core_attn_out, [core_attn_out.size(-1) - pos_dim, pos_dim], dim=-1)
        rope_fp32 = v41_fake_qat_enabled(self.config)
        if packed_seq:
            rot_part_in = rot_part.squeeze(1)
        else:
            rot_part_in = rot_part
        rot_part_out = _apply_mla_rope(
            rot_part_in,
            rotary_pos_emb,
            config=self.config,
            cu_seqlens=cu_seqlens_kv,
            cp_group=self.pg_collection.cp,
            inverse=True,
            fp32_output=rope_fp32,
        )
        if packed_seq:
            rot_part = rot_part_out.unsqueeze(1)
        else:
            rot_part = rot_part_out
        if rope_fp32:
            core_attn_out = torch.cat([content_part.float(), rot_part], dim=-1)
        else:
            core_attn_out = torch.cat([content_part, rot_part], dim=-1)
        core_attn_out = core_attn_out.view(seq_len, core_attn_out.size(1), -1)

        # Grouped output
        if self._o_group_proj_is_grouped_linear:
            s, b = core_attn_out.size(0), core_attn_out.size(1)
            # [s, b, G*D] -> [G, s*b, D] -> [G*s*b, D]
            core_attn_out = core_attn_out.view(s, b, self.o_local_groups, -1)
            # vLLM's mega-attention kernel casts the (inverse-RoPE) output to MXFP8
            # before wo_a consumes it.
            core_attn_out = v41_mxfp8_activation_qdq(core_attn_out, self.config)
            if rope_fp32:
                core_attn_out = core_attn_out.to(torch.bfloat16)
            core_attn_out = core_attn_out.permute(2, 0, 1, 3).contiguous()
            core_attn_out = core_attn_out.reshape(-1, core_attn_out.size(-1))
            m_splits = [s * b] * self.o_local_groups
            core_attn_out = self.linear_o_group_proj(core_attn_out, m_splits)
            # [G*s*b, R] -> [G, s, b, R] -> [s, b, G*R]
            core_attn_out = core_attn_out.view(self.o_local_groups, s, b, -1)
            core_attn_out = core_attn_out.permute(1, 2, 0, 3).contiguous()
            core_attn_out = core_attn_out.reshape(s, b, -1)
        else:
            core_attn_out = core_attn_out.view(core_attn_out.size(0), core_attn_out.size(1), self.o_local_groups, -1)
            core_attn_out = v41_mxfp8_activation_qdq(core_attn_out, self.config)
            if rope_fp32:
                core_attn_out = core_attn_out.to(torch.bfloat16)
            wo_a_weight = self.linear_o_group_proj.view(self.o_local_groups, self.config.o_lora_rank, -1)
            if rope_fp32:
                core_attn_out = v41_grouped_wo_a_fp32(core_attn_out, wo_a_weight)
                if getattr(self.linear_proj, 'lora_A', None) is not None:
                    # With LoRA on wo_b, vLLM's mega-attn einsum emits BF16 z (the
                    # adapter branch needs unquantized input); the base layer quantizes
                    # that BF16 z to MXFP8 itself. Keep the same split here.
                    core_attn_out = core_attn_out.to(torch.bfloat16)
                else:
                    # Without LoRA, vLLM's fp8 einsum quantizes wo_a's FP32 accumulator
                    # straight to wo_b's MXFP8 input, without a BF16 round-trip.
                    core_attn_out = v41_mxfp8_activation_qdq(core_attn_out, self.config).to(torch.bfloat16)
            else:
                core_attn_out = torch.einsum('...gd,grd->...gr', core_attn_out, wo_a_weight)
            core_attn_out = core_attn_out.reshape(*core_attn_out.shape[:-2], -1)

        # Output. [sq, b, h]
        attn_proj_manager = off_interface(self.offload_attn_proj, core_attn_out, 'attn_proj')
        with attn_proj_manager as core_attn_out:
            output, bias = self.linear_proj(core_attn_out)
        output = attn_proj_manager.group_offload(output, forced_released_tensors=[core_attn_out])

        return output, bias


class DeepseekV4GPTModel(GPTModel):
    supports_mhc_mtp_multistream = True

    def _init_mla_softmax_scale(self, config):
        pass

    def _get_rotary_pos_emb(self, decoder_input, position_ids, packed_seq_params, inference_context=None):
        rotary_seq_len = RotaryEmbedding.get_rotary_seq_len(self, inference_context, self.decoder, decoder_input,
                                                            self.config, packed_seq_params)
        packed_seq = packed_seq_params is not None and packed_seq_params.qkv_format == 'thd'
        rotary_pos_emb = self.rotary_pos_emb(rotary_seq_len, packed_seq=packed_seq)
        compress_rotary_pos_emb = self.compress_rotary_pos_emb(rotary_seq_len, packed_seq=packed_seq)
        rotary_pos_emb = {'main': rotary_pos_emb, 'compress': compress_rotary_pos_emb}
        return rotary_pos_emb, None, None

    def _set_inv_freq(self):
        rope_scaling = self.config.rope_scaling
        self.config.rope_scaling = rope_scaling['main']
        new_inv_freq, attention_scaling = get_rope_inv_freq(self.config)
        self.rotary_pos_emb.inv_freq = new_inv_freq.to(self.rotary_pos_emb.inv_freq.device)
        self.config.attention_scaling = attention_scaling
        # compress
        self.compress_rotary_pos_emb = copy.copy(self.rotary_pos_emb)
        self.config.rope_scaling = rope_scaling['compress']
        new_inv_freq, attention_scaling = get_rope_inv_freq(self.config)
        self.compress_rotary_pos_emb.inv_freq = new_inv_freq
        self.config.compress_attention_scaling = attention_scaling

        self.config.rope_scaling = rope_scaling


class DeepseekV4Loader(ModelLoader):
    model_cls = DeepseekV4GPTModel

    def get_mtp_block_spec(self, transformer_layer_spec, vp_stage=None):
        if self.config.mtp_num_layers:
            hf_config = getattr(self.config, 'hf_config', None)
            text_config = getattr(hf_config, 'text_config', hf_config)
            if getattr(text_config, 'dspark_block_size', None):
                raise NotImplementedError(
                    'This DeepSeek-V4 checkpoint stores a DSpark draft stack under mtp.*, not standard '
                    'MTP weights. Disable mtp_num_layers and use the DSpark path.')
            from mcore_bridge.model.mtp import get_mtp_capabilities
            if get_mtp_capabilities().mhc_needs_hybrid_contract:
                raise NotImplementedError(
                    'DeepSeek-V4 standard mHC MTP requires Megatron-Core dev; megatron-core 0.20 does '
                    'not provide the split e_proj/h_proj MTP path for GPTModel. Install Megatron-Core '
                    'from the dev branch, or disable mtp_num_layers.')
        return super().get_mtp_block_spec(transformer_layer_spec, vp_stage=vp_stage)

    def _build_decoder_layer_specs(self):
        if _build_all_layer_specs is None or McoreDSv4HybridSelfAttention is object:
            raise NotImplementedError(
                'DeepSeek-V4 requires megatron-core >= 0.20: it needs both the layer-level '
                'experimental entry point and `experimental_attention_variant.deepseek_v4_hybrid_attention`.')
        return self._patch_dsv4_layer_specs([copy.deepcopy(spec) for spec in _build_all_layer_specs(self.config)])

    def _patch_dsv4_layer_specs(self, layer_specs):

        def get_submodules(builder):
            # MCore dev uses partial builders; older releases use ModuleSpec.
            return builder.keywords['submodules'] if isinstance(builder, partial) else builder.submodules

        def replace_module(builder, module):
            if isinstance(builder, partial):
                return partial(module, *builder.args, **builder.keywords)
            builder.module = module
            return builder

        for layer_spec in layer_specs:
            layer_spec.submodules.self_attention.module = DSv4HybridSelfAttention
            core_attention_submodules = get_submodules(layer_spec.submodules.self_attention.submodules.core_attention)
            if getattr(core_attention_submodules, 'compressor', None) is not None:
                core_attention_submodules.compressor = replace_module(core_attention_submodules.compressor, Compressor)
            if getattr(core_attention_submodules, 'indexer', None) is not None:
                indexer_submodules = get_submodules(core_attention_submodules.indexer)
                indexer_submodules.compressor = replace_module(indexer_submodules.compressor, Compressor)
                core_attention_submodules.indexer = replace_module(core_attention_submodules.indexer, CSAIndexer)
        return layer_specs


class DeepseekV4Bridge(GPTBridge):
    hf_mtp_prefix = 'model.mtp'
    hf_embed_key = 'model.embed.weight'
    hf_attn_prefix = 'attn'
    hf_mlp_prefix = 'ffn'
    hf_lm_head_key = 'model.head.weight'
    hf_score_key = 'model.score.weight'
    hf_input_layernorm_key = 'attn_norm.weight'
    hf_post_attention_layernorm_key = 'ffn_norm.weight'
    hf_expert_bias_key = 'gate.bias'

    def _normalize_missing_weight_key(self, key: str) -> str:
        # Native checkpoints use `mtp.*` while Megatron exports `model.mtp.*`; treat them as one
        # identity so save_missing_weights never writes both namespaces into the same checkpoint.
        return key[len('model.'):] if key.startswith('model.mtp.') else key

    def _set_o_group_proj_grouped(self, mg_attn, hf_state_dict, to_mcore):
        """Handle GroupedLinear state dict for linear_o_group_proj in fp8 mode.

        HF stores a single wo_a.weight of shape [G*R, D].
        GroupedLinear stores per-gemm weight{i} each of shape [R, D].
        """
        o_groups = self.config.o_groups
        if (not to_mcore and self._include_module_names is not None
                and 'linear_o_group_proj' not in self._include_module_names):
            return
        if to_mcore:
            hf_weight = hf_state_dict['wo_a.weight'].load()
            hf_scale_inv = None
            if 'wo_a.weight_scale_inv' in hf_state_dict:
                hf_scale_inv = hf_state_dict['wo_a.weight_scale_inv'].load()
            weights = hf_weight.chunk(o_groups, dim=0)
            scale_invs = hf_scale_inv.chunk(o_groups, dim=0) if hf_scale_inv is not None else [None] * o_groups
            for i, (w, s) in enumerate(zip(weights, scale_invs)):
                param = getattr(mg_attn.linear_o_group_proj, f'weight{i}')
                self._set_param(param, w, s)
        else:
            if mg_attn is None:
                mg_weight = None
            else:
                mg_weight = [getattr(mg_attn.linear_o_group_proj, f'weight{i}') for i in range(o_groups)]
            weight, scale_inv = self._get_weight(mg_weight, 'linear_o_group_proj.weight0')
            if weight is not None:
                hf_state_dict['wo_a.weight'] = weight
            if scale_inv is not None:
                hf_state_dict['wo_a.weight_scale_inv'] = scale_inv

    def _convert_hf_state_dict(self, hf_state_dict, to_mcore):
        res = super()._convert_hf_state_dict(hf_state_dict, to_mcore)
        if to_mcore:
            res = self._add_prefix(res, 'model.')
            new_res = {}
            for k, v in res.items():
                if k.endswith('.scale'):
                    k = k[:-len('.scale')] + '.weight_scale_inv'
                new_res[k] = v
            res = new_res
        else:
            res = self._remove_prefix(res, 'model.')
            new_res = {}
            for k, v in res.items():
                if k.endswith('.weight_scale_inv'):
                    k = k[:-len('.weight_scale_inv')] + '.scale'
                new_res[k] = v
            res = new_res
        return res

    def _set_moe_state(
        self,
        mg_mlp,
        hf_state_dict,
        hf_prefix: str,
        layer_idx: int,
        to_mcore: bool,
        is_mtp: bool = False,
    ):
        if to_mcore:
            hf_state_dict = {
                k.replace('.w1.', '.gate_proj.').replace('.w3.', '.up_proj.').replace('.w2.', '.down_proj.'): v
                for k, v in hf_state_dict.items()
            }
        hf_state_dict = super()._set_moe_state(mg_mlp, hf_state_dict, hf_prefix, layer_idx, to_mcore, is_mtp)
        if not to_mcore:
            hf_state_dict = {
                k.replace('.gate_proj.', '.w1.').replace('.up_proj.', '.w3.').replace('.down_proj.', '.w2.'): v
                for k, v in hf_state_dict.items()
            }
        return hf_state_dict

    def _set_mla_attn_state(
        self,
        mg_attn,
        hf_state_dict,
        hf_prefix: str,
        layer_idx: int,
        to_mcore: bool,
    ):
        if to_mcore:
            hf_state_dict = self._remove_prefix(hf_state_dict, hf_prefix)
        else:
            hf_state_dict = {}
        self._set_state_dict(mg_attn, 'linear_proj.weight', hf_state_dict, 'wo_b.weight', to_mcore)
        if self.config.fp8_param:
            self._set_o_group_proj_grouped(mg_attn, hf_state_dict, to_mcore)
        else:
            self._set_state_dict(mg_attn, 'linear_o_group_proj', hf_state_dict, 'wo_a.weight', to_mcore)
        self._set_state_dict(mg_attn, 'linear_q_down_proj.weight', hf_state_dict, 'wq_a.weight', to_mcore)
        self._set_state_dict(mg_attn, 'linear_q_up_proj.weight', hf_state_dict, 'wq_b.weight', to_mcore)
        self._set_state_dict(mg_attn, 'linear_kv_proj.weight', hf_state_dict, 'wkv.weight', to_mcore)
        self._set_state_dict(mg_attn, 'core_attention.attn_sink', hf_state_dict, 'attn_sink', to_mcore)
        if self.config.qk_layernorm:
            self._set_state_dict(mg_attn, 'q_layernorm.weight', hf_state_dict, 'q_norm.weight', to_mcore)
            self._set_state_dict(mg_attn, 'kv_layernorm.weight', hf_state_dict, 'kv_norm.weight', to_mcore)
        has_compressor = False if mg_attn is None else mg_attn.core_attention.compressor is not None
        has_indexer = False if mg_attn is None else mg_attn.core_attention.indexer is not None
        has_compressor = self._reduce_tensor_pp_group(has_compressor, to_mcore)
        has_indexer = self._reduce_tensor_pp_group(has_indexer, to_mcore)
        if has_compressor:
            for mg_key, hf_key in zip(['ape', 'linear_wkv.weight', 'linear_wgate.weight', 'norm.weight'],
                                      ['ape', 'wkv.weight', 'wgate.weight', 'norm.weight']):
                self._set_state_dict(mg_attn, f'core_attention.compressor.{mg_key}', hf_state_dict,
                                     f'compressor.{hf_key}', to_mcore)
        if has_indexer:
            for mg_key, hf_key in zip(['linear_wq_b.weight', 'linear_weights_proj.weight'],
                                      ['wq_b.weight', 'weights_proj.weight']):
                self._set_state_dict(mg_attn, f'core_attention.indexer.{mg_key}', hf_state_dict, f'indexer.{hf_key}',
                                     to_mcore)
            for mg_key, hf_key in zip(['ape', 'linear_wkv.weight', 'linear_wgate.weight', 'norm.weight'],
                                      ['ape', 'wkv.weight', 'wgate.weight', 'norm.weight']):
                self._set_state_dict(mg_attn, f'core_attention.indexer.compressor.{mg_key}', hf_state_dict,
                                     f'indexer.compressor.{hf_key}', to_mcore)

        if to_mcore:
            hf_state_dict = {}
        else:
            hf_state_dict = self._add_prefix(hf_state_dict, hf_prefix)
        return hf_state_dict

    def _set_final_layernorm(self, lm_model, hf_state_dict, to_mcore):
        super()._set_final_layernorm(lm_model, hf_state_dict, to_mcore)
        for key in ['hc_head_base', 'hc_head_fn', 'hc_head_scale']:
            self._set_state_dict(lm_model, f'decoder.{key}', hf_state_dict, f'model.{key}', to_mcore)

    def _set_router(self, mg_mlp, hf_state_dict, to_mcore, **kwargs):
        is_hash_layer = False if mg_mlp is None else mg_mlp.router.is_hash_layer
        is_hash_layer = self._reduce_tensor_pp_group(is_hash_layer, to_mcore)
        if is_hash_layer:
            self._set_state_dict(mg_mlp, 'router.tid2eid', hf_state_dict, 'gate.tid2eid', to_mcore)
            kwargs['moe_router_enable_expert_bias'] = False
        super()._set_router(mg_mlp, hf_state_dict, to_mcore, **kwargs)

    def _convert_mtp_extra(self, mtp_layer, hf_state_dict, to_mcore, origin_hf_state_dict):
        for key in ['enorm.weight', 'hnorm.weight', 'e_proj.weight', 'h_proj.weight']:
            self._set_state_dict(mtp_layer, key, hf_state_dict, key, to_mcore)
        self._set_state_dict(mtp_layer, 'final_layernorm.weight', hf_state_dict, 'norm.weight', to_mcore)
        for key in ['hc_head_base', 'hc_head_fn', 'hc_head_scale']:
            self._set_state_dict(mtp_layer, key, hf_state_dict, key, to_mcore)

    def _convert_mtp_embeds(self, lm_model, hf_state_dict, to_mcore):
        if not to_mcore:
            self._set_state_dict(lm_model, 'embedding.word_embeddings.weight', hf_state_dict, 'emb.tok_emb.weight',
                                 to_mcore)
            if self.config.untie_embeddings_and_output_weights:
                self._set_state_dict(lm_model, 'output_layer.weight', hf_state_dict, 'head.weight', to_mcore)

    def _set_param(self, param, tensor, scale_inv):
        is_fp4 = tensor.dtype == torch.int8 and tensor.shape[-1] * 2 == param.shape[-1]
        if not is_fp4:
            return super()._set_param(param, tensor, scale_inv)
        if tensor.device.type == 'cpu' and param.device.type not in ('cpu', 'meta') and not is_torch_npu_available():
            # The dequantizer expands the packed rows to fp32; on the CPU that dominated checkpoint
            # load time (~50 s per hybrid layer). Each call is one expert matrix, so staging it on
            # the device costs a few tens of MiB and is two orders of magnitude faster.
            device = param.device
            tensor = tensor.to(device)
            scale_inv = scale_inv.to(device)
        if self._is_nvfp4_param(param) and v41_fake_qat_enabled(self.config):
            store_mxfp4_in_nvfp4_param(param, tensor, scale_inv)
            return
        tensor = fp4_to_fp8(tensor)
        tensor = tensor.reshape(*param.shape)
        scale_inv = scale_inv.reshape(-1, scale_inv.shape[-1])
        tensor = Fp8Dequantizer(block_size='auto').convert(tensor, scale_inv)
        if self._is_nvfp4_param(param):
            # NVFP4 primary weight: TE quantizes on copy from high precision. The stash is only
            # consumed by the optimizer for trainable params; frozen ones get theirs cleared after
            # load, otherwise fp4 would carry a bf16 copy and cost more than bf16 alone.
            tensor = tensor.to(torch.bfloat16)
            param.data.copy_(tensor)
            if getattr(param, '_high_precision_init_val', None) is not None:
                param._high_precision_init_val.copy_(tensor)
            return
        if self._is_fp8_param(param):
            param._high_precision_init_val.copy_(tensor)
        param.data.copy_(tensor)


register_model(
    ModelMeta(
        ModelType.deepseek_v4,
        ['deepseek_v4'],
        bridge_cls=DeepseekV4Bridge,
        loader=DeepseekV4Loader,
        mtp_prefix='model.mtp',
    ))
