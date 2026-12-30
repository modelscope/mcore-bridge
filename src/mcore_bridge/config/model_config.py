# Copyright (c) ModelScope Contributors. All rights reserved.
import copy
import os
import re
import torch
import torch.nn.functional as F
from dataclasses import dataclass
from megatron.core import mpu
from megatron.core.fusions.fused_bias_geglu import quick_gelu
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.transformer_config import MLATransformerConfig
from transformers import PretrainedConfig
from transformers.utils import is_torch_npu_available
from typing import List, Literal, Optional, Union

from mcore_bridge.utils import get_logger, json_parse_to_dict

logger = get_logger()


# code borrowed from NVIDIA/Megatron-LM
def _eval_pattern(pattern):
    """ Validate and evaluate a string containing a Python list expression """
    assert isinstance(pattern, str)

    # validate input, only allow comma, digits, [, ], (, ), +, and *
    if bool(re.compile(r'[^,\d\[\]\(\)\+\*]').search(pattern)):
        raise ValueError(f'Invalid pattern: {pattern}')

    return eval(pattern)


# code borrowed from NVIDIA/Megatron-LM
def no_rope_freq_type(x):
    """ Controls which layers to skip performing Rotary Position Embedding.
    - An integer N: Represents a 1:N ratio, meaning RoPE is skipped every N-1 layers.
    - A string "N": Same as above, but provided as a string
    - A string containing a Python list expression that defines a custom pattern, e.g.:
      "([0]*3+[1]*1)*3" evaluates to [0,0,0,1,0,0,0,1,0,0,0,1]
      where 1 indicates rope is skipped on the layer.
      This allows defining arbitrary patterns of rope skipping.
      The pattern length must match the total number of transformer layers.
      Examples:
          "([1]+[0]*23)": Only first layer has rope skipped for a 24-layer network.
          "([0]*3+[1]*1)*2": Every 4 layers the rope is skipped on the last layer. Repeat twice.
    """
    if x is None or isinstance(x, int):
        return x
    assert isinstance(x, str)
    if '[' in x:
        # it's a custom pattern
        return _eval_pattern(x)
    else:
        # it's a single int but in str
        return int(x)


def linear_attn_freq_type(x):
    """Frequency between LA (linear attention) layers and SDPA (scaled dot-product attention) layers.

    Accepts either:
    - An integer N: Represents a (N-1):N ratio, meaning (N-1) LA layers for every 1 SDPA layer
    - A string "N": Same as above, but provided as a string
    - A string containing a Python list expression that defines a custom pattern, e.g.:
      "([1]*3+[0]*1)*3" evaluates to [1,1,1,0,1,1,1,0,1,1,1,0]
      where 1 indicates an LA layer and 0 indicates a SDPA layer.
      This allows defining arbitrary patterns of LA and SDPA layers.
      The pattern length must match the total number of transformer layers.
      Examples:
          "([0]+[1]*23)": 1 SDPA layer followed by 23 LA layers
          "([1]*3+[0]*2)*2": Three LA layers followed by two SDPA layers, repeated twice.
    """
    return no_rope_freq_type(x)


# code borrowed from NVIDIA/Megatron-LM
def moe_freq_type(x):
    """Frequency between MoE layers and Dense layers.

    Accepts either:
    - An integer N: Represents a 1:N ratio, meaning one expert layer for every N-1 dense layers
    - A string "N": Same as above, but provided as a string
    - A string containing a Python list expression that defines a custom pattern, e.g.:
      "([1]*3+[0]*1)*3" evaluates to [1,1,1,0,1,1,1,0,1,1,1,0]
      where 1 indicates an expert layer and 0 indicates a dense layer.
      This allows defining arbitrary patterns of expert and dense layers.
      The pattern length must match the total number of transformer layers.
      Examples:
          "([0]+[1]*23)": 1 dense layer followed by 23 experts layers
          "([1]*3+[0]*2)*2": Three expert layers followed by two dense layers, repeated twice.
    """
    if isinstance(x, int):
        return x
    assert isinstance(x, str)
    if '[' in x:
        # it's a custom pattern
        return _eval_pattern(x)
    else:
        # it's a single int but in str
        return int(x)


# code borrowed from NVIDIA/Megatron-LM
def tuple_type(x):
    """
    Convert a string to a tuple of integers.
    Examples:
        "1,2,3" -> (1, 2, 3)
        "(1,2,3)" -> (1, 2, 3)
    """
    if x is None or isinstance(x, tuple):
        return x
    assert isinstance(x, str)
    return tuple(int(i) for i in x.strip('()').split(','))


def validate_glm_loop_cp_config(config) -> None:
    """Validate the context-parallel settings GLM-5.4's loop and DSA attention support.

    Megatron-Core's DSA context parallelism gathers keys across CP ranks and expects the
    zigzag token layout; the loop's slot state (cycle-0 key/top-k) is stacked along the batch
    dim before that gather, so it rides the same all-gather path.
    """
    if int(getattr(config, 'context_parallel_size', 1) or 1) <= 1:
        return
    cp_comm_type = getattr(config, 'cp_comm_type', None)
    comm_types = cp_comm_type if isinstance(cp_comm_type, (list, tuple)) else [cp_comm_type]
    if not comm_types or not all(
            isinstance(kind, str) and kind.replace('_', '').lower() == 'allgather' for kind in comm_types):
        raise NotImplementedError(
            "GLM-5.4 loop context parallelism requires cp_comm_type='allgather': megatron-core's DSA CP "
            f'gathers keys across CP ranks; got cp_comm_type={cp_comm_type!r}.')
    # Mirror ModelConfig's cp layout alias sync: one non-default spelling wins, so an early
    # validation sees the effective layout rather than the stale default of the other spelling.
    layouts = {
        layout
        for layout in (getattr(config, 'attention_cp_layout', None), getattr(config, 'cp_partition_mode', None))
        if layout is not None and layout != 'zigzag'
    }
    if layouts:
        raise NotImplementedError("GLM-5.4 loop context parallelism supports attention_cp_layout='zigzag' only "
                                  f"(megatron-core DSA's CP layout); got {sorted(layouts)}.")


def _resolve_dsa_kernel_backend() -> str:
    """The fused backend megatron auto-selects for dsv4_hybrid, or the PyTorch fallback it documents.

    flash_mla and cudnn-frontend's DSA are optional kernel packages, so a release image may lack
    them; megatron then rejects the config instead of falling back on its own.
    """
    try:
        from megatron.core.utils import _missing_cudnn_dsa_kernel_dependencies
    except ImportError:
        _missing_cudnn_dsa_kernel_dependencies = None
    if _missing_cudnn_dsa_kernel_dependencies is not None:
        missing = _missing_cudnn_dsa_kernel_dependencies()
    else:
        # Pre-0.20 ships no helper: probe the same two optional kernel packages.
        missing = []
        try:
            from flash_mla import flash_mla_sparse_fwd  # noqa: F401
        except ImportError:
            missing.append('flash_mla')
        try:
            from cudnn import DSA  # noqa: F401
        except ImportError:
            missing.append('cudnn-frontend DSA')
    if missing:
        get_logger().warning_once(
            f'DSA fused kernels unavailable ({", ".join(missing)}); using dsa_kernel_backend=none '
            '(the PyTorch fallback). Packed DSv4 attention requires dsa_kernel_backend=cudnn, so '
            'keep packing off until those packages are installed.')
        return 'none'
    return 'cudnn'


@dataclass
class ModelConfig(TransformerConfig):
    mcore_model_type: Optional[str] = None  # Inferred from hf_model_type by default
    hf_model_type: Optional[str] = None
    llm_model_type: Optional[str] = None
    padded_vocab_size: Optional[int] = None
    rope_scaling: Optional[Union[dict, str]] = None
    attention_scaling: float = 1.

    # model
    num_layers: Optional[int] = None
    hidden_size: Optional[int] = None
    ffn_hidden_size: Optional[int] = None
    num_attention_heads: Optional[int] = None
    num_query_groups: Optional[int] = None
    softmax_type: Literal['vanilla', 'off-by-one', 'learnable'] = 'vanilla'
    window_size: Optional[str] = None
    window_attn_skip_freq: Optional[str] = None
    max_position_embeddings: Optional[int] = None

    position_embedding_type: Literal['learned_absolute', 'rope', 'mrope', 'none'] = 'rope'
    rotary_base: int = 10000
    rotary_percent: float = 1.
    rotary_interleaved: bool = False
    original_max_position_embeddings: Optional[int] = None
    partial_rotary_factor: Optional[float] = None
    mrope_section: Optional[List[int]] = None
    # qwen3_vl, qwen3_omni
    mrope_interleaved: bool = False

    normalization: Literal['LayerNorm', 'RMSNorm'] = 'RMSNorm'
    layernorm_epsilon: float = 1e-5
    attention_latent_norm_epsilon: Optional[float] = None
    swiglu: bool = True
    quick_geglu: bool = False
    activation_func_clamp_value: Optional[float] = None
    glu_linear_offset: float = 0.
    untie_embeddings_and_output_weights: bool = True
    add_bias_linear: bool = False
    add_qkv_bias: bool = True
    attention_dropout: float = 0.
    hidden_dropout: float = 0.
    kv_channels: Optional[int] = None
    qk_layernorm: bool = False
    qk_l2_norm: bool = False
    no_rope_freq: Optional[int] = None
    moe_apply_probs_on_input: Optional[bool] = None

    # moe
    num_moe_experts: Optional[int] = None
    moe_layer_freq: str = '1'
    moe_ffn_hidden_size: Optional[int] = None
    moe_shared_expert_intermediate_size: Optional[int] = None

    moe_router_topk: int = 2
    moe_router_num_groups: Optional[int] = None
    moe_router_group_topk: Optional[int] = None
    moe_router_pre_softmax: bool = False
    moe_router_score_function: Literal['sigmoid', 'softmax'] = 'softmax'
    moe_router_bias_update_rate: float = 1e-3
    moe_router_enable_expert_bias: bool = False
    # Model-specific VL routing belongs to mcore-bridge rather than Megatron-Core.
    # DeepSeek-V4.1 selects a separately checkpointed correction bias for image tokens.
    moe_router_enable_vl_bias: bool = False
    image_token_id: Optional[int] = None
    moe_router_topk_scaling_factor: Optional[float] = None
    # 'aux_loss', 'seq_aux_loss', 'global_aux_loss', 'sinkhorn', 'none'
    moe_router_load_balancing_type: Union[str, List[str]] = 'aux_loss'
    moe_shared_expert_gate: bool = False

    # mla
    multi_latent_attention: bool = False
    q_lora_rank: Optional[int] = None
    kv_lora_rank: int = 32
    qk_head_dim: int = 128
    qk_pos_emb_head_dim: int = 64
    v_head_dim: int = 128

    # qwen3_next/qwen3_5
    linear_attention_freq: Optional[str] = None
    linear_num_key_heads: Optional[int] = None
    linear_num_value_heads: Optional[int] = None
    linear_key_head_dim: Optional[int] = None
    linear_value_head_dim: Optional[int] = None
    linear_conv_kernel_dim: Optional[int] = None
    layernorm_zero_centered_gamma: bool = False
    attention_output_gate: bool = False
    linear_decoupled_in_proj: bool = False

    # glm5_next: KDA linear attention (`linear_*` are HF's own field names) + k-pool DSA indexer
    # + mHC. `hc_count` / `mhc_sinkhorn_iterations` / `num_residual_streams` are reused as-is.
    linear_num_heads: Optional[int] = None
    linear_head_dim: Optional[int] = None
    linear_lower_bound: Optional[float] = None
    hc_eps: float = 1e-6
    index_kpool: Optional[int] = None

    # qwen3.8-flash-next (HC + PLE + QSA)
    hc_count: Optional[int] = None
    hc_lowrank: Optional[int] = None
    ple_layer_ids: Optional[List[int]] = None
    ple_embed_dim: Optional[int] = None
    ple_conv_kernel_size: Optional[int] = None
    ngram_size: Optional[int] = None
    heads_per_ngram: Optional[int] = None
    ngram_vocab_size_base: Optional[int] = None
    make_ngram_vocab_size_divisible_by: Optional[int] = None
    split_ngram_parts: Optional[int] = None
    ple_seed: Optional[int] = None
    eos_token_id: Optional[int] = None
    indexer_n_heads: Optional[int] = None
    indexer_kv_heads: Optional[int] = None
    indexer_head_dim: Optional[int] = None
    indexer_budget: Optional[int] = None
    indexer_compress_ratio: Optional[int] = None
    output_gate_type: Optional[str] = None

    # nemotron_h (hybrid mamba2 + attention + moe)
    hybrid_layer_pattern: Optional[str] = None

    # mimo_v2 (hybrid full/SWA attention, asymmetric QK/V head dims, per-layer KV heads)
    attention_value_scale: Optional[float] = None
    swa_rope_theta: Optional[float] = None
    swa_num_key_value_heads: Optional[int] = None

    # dsa
    experimental_attention_variant: Optional[Literal['gated_delta_net', 'dsa', 'dsv4_hybrid']] = None
    dsa_indexer_n_heads: Optional[int] = None
    dsa_indexer_head_dim: Optional[int] = None
    dsa_indexer_topk: Optional[int] = None
    dsa_indexer_loss_coeff: float = 0.
    dsa_indexer_use_sparse_loss: bool = False
    dsa_indexer_rotary_interleaved: bool = False
    dsa_indexer_topk_freq: int = 1
    dsa_indexer_skip_topk_offset: int = 0

    # glm_loop: P + L + C physical layers run as P + K*L + C slots; see glm_loop_layout.py.
    glm_loop_prelude_layers: Optional[int] = None
    glm_loop_layers: Optional[int] = None
    glm_loop_cycles: Optional[int] = None
    glm_loop_coda_layers: Optional[int] = None
    glm_loop_swa_window: Optional[int] = None
    glm_loop_indexer_types: Optional[List[str]] = None
    glm_loop_mlp_layer_types: Optional[List[str]] = None
    glm_loop_mrope: bool = False

    # deepseek-v4
    csa_window_size: int = 128
    csa_compress_ratios: Optional[List[int]] = None
    csa_compress_rotary_base: float = 40000.0
    # deepseek_v41 / CSA2 source-layer routing (parser emits these; derive_hybrid_layer_config reads them).
    csa2_kv_source_layers: Optional[List[int]] = None
    csa2_index_source_layers: Optional[List[int]] = None
    csa2_candidate_source_layer: Optional[int] = None
    # Parser-emitted fields the base TransformerConfig lacks (deepseek_v41 DSA / mHC). mscale /
    # mscale_all_dim mirror MLATransformerConfig defaults so MLAModelConfig MRO stays consistent.
    dsv4_version: str = 'v4'
    mscale: float = 1.0
    mscale_all_dim: float = 0.0
    mhc_single_pass: bool = False
    o_groups: int = 8
    o_lora_rank: int = 1024

    # Canonical names consumed by TransformerConfig.__post_init__ since the main->dev sync (0.20+);
    # `o_groups` / `o_lora_rank` remain the dev-era aliases and are reconciled against these.
    output_projection_groups: int = 8
    output_projection_lora_rank: int = 1024
    enable_hyper_connections: bool = False
    num_residual_streams: int = 4
    mhc_sinkhorn_iterations: int = 20
    mhc_init_gating_factor: float = 0.01
    moe_n_hash_layers: int = 0

    # deepseek-v4.1 engram (HF layer IDs are 0-based); declared here so the bridge
    # stays importable without NVIDIA's optional Engram extension.
    engram_enabled: bool = False
    engram_layer_ids: Optional[List[int]] = None
    engram_num_embeddings: Optional[List[int]] = None
    engram_max_ngram_size: Optional[int] = None
    engram_vocab_size: Optional[int] = None
    engram_n_heads: Optional[int] = None
    engram_head_dim: Optional[int] = None
    engram_pad_token_id: Optional[int] = None
    engram_compressed_vocab_size: Optional[int] = None
    engram_tokenizer_map: Optional[str] = None

    # DeepSeek-V4.1 DSpark, intentionally separate from mtp_num_layers: it drafts a block in
    # parallel with Markov/confidence heads, unlike Megatron's autoregressive MTP.
    dspark_num_layers: Optional[int] = None
    dspark_block_size: int = 0
    dspark_noise_token_id: Optional[int] = None
    dspark_target_layer_ids: Optional[List[int]] = None
    dspark_markov_rank: Optional[int] = None
    dspark_num_experts: Optional[int] = None
    dspark_router_topk: Optional[int] = None

    # mtp
    mtp_decoder_input_detach: bool = False
    # Allow a full-finetune checkpoint that carries no MTP weights to random-init them.
    # Off by default: a missing MTP key set is usually a wrong path/name, not intent.
    mtp_allow_random_init: bool = False
    mtp_shared_weights: bool = False
    #: Keep MTP layers out of the optimizer (still built/loaded/exported); otherwise the DDP
    #: buffer zero-fills missing grads and weight decay silently decays the MTP weights.
    #: Default False: a positive mtp_num_layers means built, loaded AND trained.
    mtp_freeze: bool = False

    # visual
    language_model_only: bool = False
    hf_config: Optional[PretrainedConfig] = None
    vit_attn_impl: Optional[str] = None  # e.g. 'flash_attention_2'

    # Override
    perform_initialization: bool = False
    apply_query_key_layer_scaling: Optional[bool] = None
    moe_router_dtype: Literal['none', 'fp32', 'fp64'] = 'fp32'
    moe_token_dispatcher_type: Literal['allgather', 'alltoall', 'flex'] = 'alltoall'
    moe_grouped_gemm: bool = True
    variable_seq_lengths: bool = True

    overlap_p2p_comm: bool = True
    persist_layer_norm: bool = True
    deallocate_pipeline_outputs: bool = True
    cp_comm_type: str = 'p2p'
    cp_partition_mode: Literal['zigzag', 'contiguous'] = 'zigzag'

    # other
    task_type: Literal['causal_lm', 'seq_cls', 'embedding', 'generative_reranker'] = 'causal_lm'
    num_labels: Optional[int] = None
    mlp_padding_free: bool = False

    def __post_init__(self):
        from mcore_bridge.model import get_mcore_model_type, get_model_meta
        self._format_config()
        if (self.hf_model_type in ('deepseek_v41', 'deepseek_v41_text')
                or self.llm_model_type in ('deepseek_v41', 'deepseek_v41_text')):
            # V4.1 has no MLA masked-softmax / down-proj fusion, and standalone TE SwiGLU cannot
            # carry the required clamp; model constraints win over generic bridge defaults.
            self.masked_softmax_fusion = False
            if hasattr(self, 'mla_down_proj_fusion'):
                self.mla_down_proj_fusion = False
            if hasattr(self, 'apply_dsa_kernel_fusion'):
                self.apply_dsa_kernel_fusion = False
            self.use_te_activation_func = False
        if self.hf_model_type == 'glm5_next':
            from mcore_bridge.model.mm_gpts.glm5_next import require_glm5_hybrid
            require_glm5_hybrid()
        if self.hf_model_type == 'glm_loop' or self.llm_model_type in ('glm_loop', 'glm_loop_text'):
            self._validate_glm_loop_config()
        if isinstance(self.moe_router_dtype, str) and self.moe_router_dtype.lower() == 'none':
            self.moe_router_dtype = None
        if self.moe_shared_expert_intermediate_size == 0:
            self.moe_shared_expert_intermediate_size = None
        if self.num_moe_experts is not None:
            if self.moe_ffn_hidden_size is None:
                self.moe_ffn_hidden_size = self.ffn_hidden_size
        if self.moe_router_enable_vl_bias:
            if not self.moe_router_enable_expert_bias:
                raise ValueError('VL expert bias requires moe_router_enable_expert_bias.')
            if self.image_token_id is None:
                raise ValueError('VL expert bias requires image_token_id.')
        if self.rope_scaling is not None:
            self.rope_scaling = json_parse_to_dict(self.rope_scaling)
            if 'type' in self.rope_scaling and 'rope_type' not in self.rope_scaling:
                self.rope_scaling['rope_type'] = self.rope_scaling['type']

        if self.add_bias_linear:
            self.add_qkv_bias = True
        self.actual_vocab_size = self.padded_vocab_size
        if self.overlap_p2p_comm:
            self.batch_p2p_comm = False
        if self.swiglu:
            self.activation_func = F.silu
            self.gated_linear_unit = True
        if self.quick_geglu:
            assert not self.swiglu
            self.gated_linear_unit = True
            self.activation_func = quick_gelu
        if self.pipeline_dtype is None:
            self.pipeline_dtype = self.params_dtype
        if self.apply_query_key_layer_scaling is None:
            self.apply_query_key_layer_scaling = self.fp16
        if self.apply_query_key_layer_scaling:
            os.environ['NVTE_APPLY_QK_LAYER_SCALING'] = '1'
        # mtp_num_layers is the logical depth; mtp_shared_weights maps to mtp_use_repeated_layer.
        # Never collapse mtp_num_layers to 1: the upstream loop and forward chunking read it.
        if isinstance(self.mtp_num_layers, str):
            raise TypeError('mtp_num_layers must be an int or None; '
                            'use resolve_mtp_config() to resolve "auto".')
        if self.mtp_shared_weights:
            assert self.mtp_num_layers is not None and self.mtp_num_layers > 0
            self.mtp_use_repeated_layer = True
        self.mtp_unroll_steps = self.mtp_num_layers
        if self.mtp_num_layers is None:
            # Reject rather than ignore: silently dropping these knobs leaves a run with no MTP
            # loss or export while the command line says otherwise.
            assert not self.mtp_freeze, 'mtp_freeze requires mtp_num_layers'
        # num_nextn_predict_layers covers both standard MTP and DSpark; dspark_block_size
        # is what actually marks a DSpark checkpoint.
        if not self.dspark_block_size:
            self.dspark_num_layers = None
        if self.dspark_block_size:
            required_dspark = {
                'dspark_num_layers': self.dspark_num_layers,
                'dspark_block_size': self.dspark_block_size,
                'dspark_noise_token_id': self.dspark_noise_token_id,
                'dspark_target_layer_ids': self.dspark_target_layer_ids,
                'dspark_markov_rank': self.dspark_markov_rank,
            }
            missing_dspark = [name for name, value in required_dspark.items() if value is None]
            if missing_dspark:
                raise ValueError(f'DSpark config is missing required fields: {missing_dspark}.')
            if self.dspark_num_layers <= 0 or self.dspark_block_size <= 0 or self.dspark_markov_rank <= 0:
                raise ValueError('DSpark layer count, block size and Markov rank must all be positive.')
            if not self.dspark_target_layer_ids:
                raise ValueError('DSpark requires at least one target layer ID.')
            if len(set(self.dspark_target_layer_ids)) != len(self.dspark_target_layer_ids):
                raise ValueError('DSpark target layer IDs must be unique.')
            if min(self.dspark_target_layer_ids) < 0 or max(self.dspark_target_layer_ids) >= self.num_layers:
                raise ValueError('DSpark target layer IDs must refer to decoder layers.')
            if self.dspark_noise_token_id < 0 or self.dspark_noise_token_id >= self.padded_vocab_size:
                raise ValueError('DSpark noise token ID must be inside the padded vocabulary.')
            # The draft stack's expert counts are optional; when omitted its draft layers
            # reuse the backbone's MoE shape.
            if self.dspark_num_experts is not None and self.dspark_router_topk is not None:
                if self.dspark_num_experts <= 0 or not 0 < self.dspark_router_topk <= self.dspark_num_experts:
                    raise ValueError('DSpark router top-k must be positive and no larger than its expert count.')
        if self.csa_compress_ratios is not None and self.mtp_num_layers is not None:
            self.csa_compress_ratios += [0] * self.mtp_num_layers
        if self.multi_latent_attention:
            if self.attention_latent_norm_epsilon is None:
                self.attention_latent_norm_epsilon = self.layernorm_epsilon
            # multi_latent_attention uses interleave (is_neox_style=False).
            # deepseek-v32 indexer: non-interleave; glm-5 indexer: interleave.
            self.rotary_interleaved = False
        # megatron 0.20 builds linear_proj from output_projection_* while the conversion reads the
        # dev-era o_* aliases, so both spellings must carry whichever value the caller set.
        for alias, canonical in (('o_groups', 'output_projection_groups'), ('o_lora_rank',
                                                                            'output_projection_lora_rank')):
            default = self.__dataclass_fields__[alias].default
            alias_value, canonical_value = getattr(self, alias), getattr(self, canonical)
            if alias_value == canonical_value:
                continue
            if alias_value == default:
                setattr(self, alias, canonical_value)
            elif canonical_value == default:
                setattr(self, canonical, alias_value)
            else:
                raise ValueError(f'{alias}={alias_value} and {canonical}={canonical_value} are the same knob '
                                 'under two names; set only one of them.')
        # Megatron-Core 0.20 renamed cp_partition_mode to attention_cp_layout; keep both spellings
        # in sync so bridge/swift callers that pass the dev-era field still select contiguous CP.
        if 'attention_cp_layout' in TransformerConfig.__dataclass_fields__:
            default = self.__dataclass_fields__['cp_partition_mode'].default
            alias_value, canonical_value = self.cp_partition_mode, self.attention_cp_layout
            if alias_value != canonical_value:
                if alias_value == default:
                    self.cp_partition_mode = canonical_value
                elif canonical_value == default:
                    self.attention_cp_layout = alias_value
                else:
                    raise ValueError(f'cp_partition_mode={alias_value} and attention_cp_layout='
                                     f'{canonical_value} are the same knob under two names; '
                                     'set only one of them.')
        elif self.cp_partition_mode != 'zigzag':
            raise ValueError(
                f"cp_partition_mode={self.cp_partition_mode!r} requires megatron-core with attention_cp_layout "
                '(>= 0.20); older cores only support zigzag layout.')
        # megatron 0.20 auto-selects the fused cuDNN DSA backend and then rejects the config when its
        # optional kernels are absent; resolve an unset choice to one this environment can run. Dev
        # also exposes apply_dsa_kernel_fusion, and setting both knobs raises there, so leave dev alone.
        if (self.experimental_attention_variant == 'dsv4_hybrid'
                and 'dsa_kernel_backend' in TransformerConfig.__dataclass_fields__
                and 'apply_dsa_kernel_fusion' not in TransformerConfig.__dataclass_fields__
                and self.dsa_kernel_backend is None):
            self.dsa_kernel_backend = _resolve_dsa_kernel_backend()
        super().__post_init__()

        # TE disables FlashAttention for non-vanilla softmax (sink attention), and a flash-only backend also
        # zeroes the fused/unfused backends; fall back to auto so TE picks one that supports sinks.
        from megatron.core.transformer.enums import AttnBackend
        if self.softmax_type != 'vanilla' and self.attention_backend == AttnBackend.flash:
            logger.warning(
                f'softmax_type={self.softmax_type!r} (sink attention) is unsupported by FlashAttention; '
                'attention_backend=flash would disable every backend. Falling back to attention_backend=auto.')
            self.attention_backend = AttnBackend.auto

        self._check_npu()
        self._check_fp4()
        if self.mcore_model_type is None:
            self.mcore_model_type = get_mcore_model_type(self.hf_model_type)
        self.model_meta = get_model_meta(self.mcore_model_type)
        self.is_multimodal = self.model_meta.visual_cls is not None
        if self.is_multimodal and not self.language_model_only:
            self.test_mm_type = getattr(self.model_meta.visual_cls, 'test_mm_type', 'image')
        else:
            self.test_mm_type = 'text'
        # VL expert bias needs input_ids in the router; a language-model-only run threads none, so disable VL
        # routing there (multimodal runs keep it, enabled from vision_config by the parser).
        if self.language_model_only:
            self.moe_router_enable_vl_bias = False
        if self.is_multimodal and self.hf_config is None:
            raise ValueError('Multimodal model must specify hf_config.')
        self.is_moe_model = self.num_moe_experts is not None
        self.bridge = self.model_meta.bridge_cls(self)

    def _validate_glm_loop_config(self):
        required = {
            'glm_loop_prelude_layers': self.glm_loop_prelude_layers,
            'glm_loop_layers': self.glm_loop_layers,
            'glm_loop_cycles': self.glm_loop_cycles,
            'glm_loop_coda_layers': self.glm_loop_coda_layers,
            'glm_loop_swa_window': self.glm_loop_swa_window,
            'glm_loop_indexer_types': self.glm_loop_indexer_types,
            'glm_loop_mlp_layer_types': self.glm_loop_mlp_layer_types,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(f'glm_loop config is missing required fields: {missing}.')
        if self.experimental_attention_variant != 'dsa':
            raise NotImplementedError(
                "GLM-5.4 loop requires experimental_attention_variant='dsa' (set by the glm_loop parser branch).")
        if not self.multi_latent_attention:
            raise NotImplementedError('GLM-5.4 loop requires multi_latent_attention=True.')
        if self.normalization != 'RMSNorm':
            raise NotImplementedError(f"GLM-5.4 loop requires normalization='RMSNorm', got {self.normalization!r}.")
        if self.position_embedding_type != 'mrope':
            raise NotImplementedError("GLM-5.4 loop requires position_embedding_type='mrope' (GLM interleaved MRoPE).")
        if (self.fp8 or self.fp4 or getattr(self, 'fp8_param', False) or getattr(self, 'fp4_param', False)):
            raise NotImplementedError(
                'GLM-5.4 loop V1 supports BF16/FP32 only; disable fp8/fp4 and fp8_param/fp4_param.')
        if self.dsa_indexer_loss_coeff:
            raise NotImplementedError(
                'GLM-5.4 loop V1 has no DSA indexer auxiliary loss; use dsa_indexer_loss_coeff=0.')
        if (getattr(self, 'enable_hyper_connections', False) or getattr(self, 'enable_mhc_connections', False)
                or (getattr(self, 'hc_count', 0) or 0) > 1 or getattr(self, 'runtime_generic_hc', False)):
            raise NotImplementedError('GLM-5.4 loop does not support hyper-connections / mHC; disable them.')
        if getattr(self, 'cpu_offloading', False):
            raise NotImplementedError(
                'GLM-5.4 loop calls its slot layers directly and does not offload activations; disable cpu_offloading.')
        prelude, loop = self.glm_loop_prelude_layers, self.glm_loop_layers
        cycles, coda = self.glm_loop_cycles, self.glm_loop_coda_layers
        if not (prelude >= 0 and loop > 0 and cycles >= 2 and coda >= 0):
            raise ValueError(f'invalid GLM Loop layout P={prelude} L={loop} K={cycles} C={coda}.')
        if prelude + loop + coda != self.num_layers:
            raise ValueError(f'GLM Loop P+L+C={prelude + loop + coda} must equal num_layers={self.num_layers}.')
        if self.glm_loop_swa_window <= 0:
            raise ValueError('glm_loop_swa_window must be positive.')
        indexer_types = self.glm_loop_indexer_types
        if len(indexer_types) != self.num_layers:
            raise ValueError('glm_loop_indexer_types must list every physical layer.')
        if any(kind not in ('full', 'shared') for kind in indexer_types):
            raise ValueError('glm_loop_indexer_types entries must be "full" or "shared".')
        if indexer_types[0] != 'full':
            raise ValueError('the first GLM Loop layer must run the indexer (indexer_types[0] == "full").')
        mlp_types = self.glm_loop_mlp_layer_types
        if len(mlp_types) != self.num_layers:
            raise ValueError('glm_loop_mlp_layer_types must list every physical layer.')
        if any(kind not in ('dense', 'sparse') for kind in mlp_types):
            raise ValueError('glm_loop_mlp_layer_types entries must be "dense" or "sparse".')
        dense_count = mlp_types.count('dense')
        if any(kind == 'dense' for kind in mlp_types[dense_count:]):
            raise ValueError('glm_loop_mlp_layer_types must have every dense layer as a prefix.')
        if isinstance(self.moe_layer_freq, list) and list(
                self.moe_layer_freq) != [0 if kind == 'dense' else 1 for kind in mlp_types]:
            raise ValueError('moe_layer_freq must mirror glm_loop_mlp_layer_types (0 dense, 1 sparse).')
        mrope_section = self.mrope_section
        if (not isinstance(mrope_section, (list, tuple)) or len(mrope_section) != 3
                or any(section <= 0 for section in mrope_section)):
            raise ValueError('glm_loop requires a three-axis positive mrope_section.')
        if 2 * sum(mrope_section) != self.qk_pos_emb_head_dim:
            raise ValueError(f'2 * sum(mrope_section)={2 * sum(mrope_section)} must equal '
                             f'qk_pos_emb_head_dim={self.qk_pos_emb_head_dim}.')
        if self.dsa_indexer_topk is None or self.dsa_indexer_topk <= 0:
            raise ValueError(f'glm_loop requires a positive dsa_indexer_topk, got {self.dsa_indexer_topk}.')
        if (self.dsa_indexer_head_dim < self.qk_pos_emb_head_dim
                or self.dsa_indexer_head_dim & (self.dsa_indexer_head_dim - 1)):
            raise ValueError('glm_loop index_head_dim must be a power of two covering qk_rope_head_dim '
                             f'(got index_head_dim={self.dsa_indexer_head_dim}, '
                             f'qk_rope_head_dim={self.qk_pos_emb_head_dim}).')
        if self.moe_router_num_groups not in (None, 1) or self.moe_router_group_topk not in (None, 1):
            raise ValueError('glm_loop requires moe_router_num_groups and moe_router_group_topk to be 1.')
        indexer_knobs = {
            'dsa_indexer_rotate_activation': True,
            'dsa_indexer_scoring_relu': True,
            'dsa_indexer_k_norm_epsilon': 1e-6,
            'dsa_indexer_k_norm_fp32': True,
            'dsa_indexer_weights_proj_use_quantization': False,
            'dsa_indexer_weights_proj_output_dtype': 'fp32',
            'dsa_indexer_rope_interleaved': bool(self.dsa_indexer_rotary_interleaved),
        }
        missing_knobs = [name for name in indexer_knobs if not hasattr(self, name)]
        if missing_knobs:
            raise NotImplementedError(
                f'GLM-5.4 loop requires megatron-core DSA indexer options {missing_knobs}; upgrade megatron-core.')
        wrong_knobs = {
            name: getattr(self, name)
            for name, expected in indexer_knobs.items() if getattr(self, name) != expected
        }
        if wrong_knobs:
            raise ValueError(f'GLM-5.4 loop requires DSA indexer options {indexer_knobs}; got {wrong_knobs}.')
        if getattr(self, 'mscale', 1.0) != 1.0 or getattr(self, 'mscale_all_dim', 0.0) != 0.0:
            raise ValueError('glm_loop requires unscaled RoPE (mscale=1.0, mscale_all_dim=0.0).')
        for name, expected in (('hetereogenous_dist_checkpoint', True), ('dsa_kernel_backend', 'none')):
            if not hasattr(self, name):
                raise NotImplementedError(
                    f'GLM-5.4 loop requires megatron-core >= 0.21 TransformerConfig field {name!r}; '
                    'upgrade megatron-core.')
            value = getattr(self, name)
            if value != expected:
                raise ValueError(f'GLM-5.4 loop requires {name}={expected!r}, got {value!r}.')
        if self.recompute_granularity not in (None, 'full'):
            raise NotImplementedError(
                "GLM-5.4 loop supports recompute_granularity in ('full', None); selective recompute is "
                'not wired to the slot scheduler.')
        if self.recompute_granularity == 'full' and self.params_dtype == torch.float32:
            raise NotImplementedError('GLM-5.4 loop fp32 attention cannot be recomputed with early_stop=False; '
                                      'use recompute_granularity=None for fp32 audits.')
        if self.pipeline_model_parallel_size > 1:
            raise NotImplementedError(
                'GLM-5.4 loop requires pipeline_model_parallel_size=1: loop regions and cross-cycle KV banks '
                'do not cross pipeline stages.')
        if not hasattr(self, 'disable_parameter_transpose_cache'):
            raise NotImplementedError('GLM-5.4 loop requires megatron-core >= 0.21 TransformerConfig field '
                                      "'disable_parameter_transpose_cache'; upgrade megatron-core.")
        if not self.disable_parameter_transpose_cache:
            raise ValueError(
                'GLM-5.4 loop requires disable_parameter_transpose_cache=True: a loop layer runs twice in one '
                'forward, and Transformer Engine would overwrite its weight gradient instead of accumulating it.')
        mtp_num_layers = self.mtp_num_layers or 0
        if mtp_num_layers and (mtp_num_layers > 1 or self.mtp_shared_weights
                               or getattr(self, 'mtp_use_repeated_layer', False) or
                               (getattr(self, 'mtp_unroll_steps', None) or 1) > 1):
            raise NotImplementedError('GLM-5.4 loop V1 supports at most one non-shared MTP step (mtp_num_layers=1); '
                                      'disable multi-step MTP / mtp_shared_weights.')
        # Run here so the error names the GLM-5.4 constraint before megatron's own assertions; the
        # helper resolves the cp aliases itself.
        validate_glm_loop_cp_config(self)

    def _format_config(self):
        if self.window_size is not None:
            self.window_size = tuple_type(self.window_size)
        if self.window_attn_skip_freq is not None:
            self.window_attn_skip_freq = moe_freq_type(self.window_attn_skip_freq)
        if self.no_rope_freq is not None:
            self.no_rope_freq = no_rope_freq_type(self.no_rope_freq)
        if self.moe_layer_freq is not None:
            self.moe_layer_freq = moe_freq_type(self.moe_layer_freq)
        if self.linear_attention_freq is not None:
            self.linear_attention_freq = linear_attn_freq_type(self.linear_attention_freq)
            if isinstance(self.linear_attention_freq, int):
                self.linear_attention_freq = [
                    0 if ((i + 1) % self.linear_attention_freq == 0) else 1 for i in range(self.num_layers)
                ]

    def _check_fp4(self):
        """Surface FP4 environment preconditions megatron checks late or not at all.

        The TE version is otherwise only checked on the first microbatch; NVFP4 GEMMs need
        Blackwell (compute capability 10.0+), warned here rather than raised since TE owns
        kernel support.
        """
        if not self.fp4:
            return
        from megatron.core.utils import is_te_min_version

        # Same predicate megatron itself uses in fp4_utils, so the two cannot disagree about which
        # TE versions carry NVFP4BlockScaling.
        assert is_te_min_version('2.7.0.dev0'), (
            'fp4 training requires transformer-engine >= 2.7.0.dev0 for the NVFP4BlockScaling recipe.')
        import torch
        if torch.cuda.is_available() and torch.cuda.get_device_capability() < (10, 0):
            name = torch.cuda.get_device_name()
            logger.warning(f'{">" * 20} WARNING {"<" * 20}\n'
                           f'fp4={self.fp4!r} was requested, but {name} reports compute capability '
                           f'{".".join(map(str, torch.cuda.get_device_capability()))}. NVFP4 GEMMs require '
                           'Blackwell (10.0+); on an older architecture this run is expected to fail inside '
                           'Transformer Engine.')

    def _check_npu(self):
        MAX_NPU_EXPERTS_PER_EP = 128
        num_experts = self.num_moe_experts
        expert_model_parallel_size = mpu.get_expert_model_parallel_world_size()
        if is_torch_npu_available() and num_experts and num_experts > MAX_NPU_EXPERTS_PER_EP:
            required_ep = (num_experts + MAX_NPU_EXPERTS_PER_EP - 1) // MAX_NPU_EXPERTS_PER_EP
            if expert_model_parallel_size < required_ep:
                logger.warning(f'{">" * 20} WARNING {"<" * 20}\n'
                               f'NPU grouped matmul supports up to {MAX_NPU_EXPERTS_PER_EP} experts per EP group. '
                               f'num_experts={num_experts}, '
                               f'expert_model_parallel_size={expert_model_parallel_size}. '
                               f'Please set expert_model_parallel_size (EP) to {required_ep} '
                               f'(num_experts / {MAX_NPU_EXPERTS_PER_EP}) or higher.')

    def __deepcopy__(self, memo):
        cls = self.__class__
        new_obj = cls.__new__(cls)
        memo[id(self)] = new_obj
        for k, v in self.__dict__.items():
            if k == 'bridge':
                setattr(new_obj, k, v)
            else:
                setattr(new_obj, k, copy.deepcopy(v, memo))
        return new_obj


@dataclass
class MLAModelConfig(ModelConfig, MLATransformerConfig):
    """ModelConfig variant for models requiring native Megatron MLA semantics."""
