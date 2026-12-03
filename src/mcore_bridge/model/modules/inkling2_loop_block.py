# Copyright (c) ModelScope Contributors. All rights reserved.
import math
import os
import torch
import torch.nn.functional as F
import warnings
from copy import deepcopy
from functools import partial
from megatron.core import mpu
from megatron.core.extensions.transformer_engine import (TEColumnParallelGroupedLinear, TELinear,
                                                         TERowParallelGroupedLinear)
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.experts import GroupedMLPSubmodules, TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.utils import (ensure_metadata_has_dp_cp_group, make_sharded_tensors_for_checkpoint,
                                             sharded_state_dict_default)
from torch import nn
from torch.utils.checkpoint import checkpoint
from types import SimpleNamespace

from mcore_bridge.tuners.lora import LoraParallelLinear
from mcore_bridge.utils import get_logger

try:
    from torch.nn.attention.flex_attention import AuxRequest, create_block_mask, flex_attention
except ImportError:  # torch without flex attention: only the materialized reference path is available
    AuxRequest = create_block_mask = flex_attention = None

logger = get_logger(__name__)


def _flex_forward(query, key, value, score_mod, block_mask, enable_gqa):
    return flex_attention(
        query,
        key,
        value,
        score_mod=score_mod,
        block_mask=block_mask,
        scale=1.,
        enable_gqa=enable_gqa,
        return_aux=AuxRequest(lse=True))


_rounded_kernel_warned = False


def _warn_missing_rounded_kernel():
    """The BF16 kernel needs Triton; without it the reference path runs instead (same bits)."""
    global _rounded_kernel_warned
    if _rounded_kernel_warned:
        return
    _rounded_kernel_warned = True
    warnings.warn(
        'Inkling-2-Mini could not import the Triton BF16 attention kernel; '
        'falling back to the eager-equivalent reference path.',
        RuntimeWarning,
        stacklevel=3)


ATTENTION_PROJECTIONS = (
    'q_proj.linear',
    'k_proj.linear',
    'v_proj.linear',
    'relative_position_bias.linear',
    'o_proj.gate_proj',
    'o_proj.linear',
)


def require_mark_keep_in_fp32():
    """Only Megatron's FP32-buffer marker is needed; the HF decoder implementation is not used."""
    try:
        from megatron.core.transformer.module import mark_keep_in_fp32
    except ImportError as error:
        raise ImportError('Inkling-2-Mini requires Megatron mark_keep_in_fp32.') from error
    return mark_keep_in_fp32


def _patch_bounded_fused_adam():
    from transformer_engine.pytorch.optimizers import fused_adam

    original = fused_adam.multi_tensor_applier
    if getattr(original, '_bounded_inkling_adam', False):
        return

    def bounded_apply(operation, noop_flag, tensor_lists, *args):
        count = len(tensor_lists[0])
        chunk_size = 1024
        if count <= chunk_size:
            return original(operation, noop_flag, tensor_lists, *args)
        if any(len(tensors) != count for tensors in tensor_lists):
            raise ValueError('FusedAdam tensor lists must be aligned before chunking.')
        # Keep the Adam group step unchanged while chunking lists to respect TE's handle limit.
        for start in range(0, count, chunk_size):
            original(operation, noop_flag, [tensors[start:start + chunk_size] for tensors in tensor_lists], *args)

    bounded_apply._bounded_inkling_adam = True
    fused_adam.multi_tensor_applier = bounded_apply


def _apply_with_fp32_buffers(module, apply, fn, recurse):
    buffers = [(child, name, buffer) for child in module.modules()
               for name, buffer in child.named_buffers(recurse=False) if getattr(buffer, 'keep_in_fp32', False)]
    result = apply(fn, recurse=recurse)
    mark_keep_in_fp32 = require_mark_keep_in_fp32()
    for child, name, buffer in buffers:
        device = child._buffers[name].device
        child._buffers[name] = mark_keep_in_fp32(buffer.to(device=device, dtype=torch.float32))
    return result


def _sharded_children(module, prefix, sharded_offsets, metadata):
    metadata = ensure_metadata_has_dp_cp_group(metadata)
    own_state = {name: parameter for name, parameter in module.named_parameters(recurse=False)}
    own_state.update({
        name: buffer
        for name, buffer in module.named_buffers(recurse=False) if name not in module._non_persistent_buffers_set
    })
    result = make_sharded_tensors_for_checkpoint(
        own_state,
        prefix, {},
        sharded_offsets,
        tp_group=mpu.get_tensor_model_parallel_group(),
        dp_cp_group=metadata['dp_cp_group'])
    for name, child in module.named_children():
        child_prefix = f'{prefix}{name}.'
        if hasattr(child, 'sharded_state_dict'):
            result.update(sharded_state_dict_default(child, child_prefix, sharded_offsets, metadata))
        else:
            result.update(_sharded_children(child, child_prefix, sharded_offsets, metadata))
    return result


def _reference_attention() -> bool:
    """The materialized attention is for fp32 audits and tiny configs, not a user switch."""
    return os.environ.get('INKLING2_REFERENCE_ATTENTION') == '1'


class Inkling2LoopLoraLinear(LoraParallelLinear):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mark_keep_in_fp32 = require_mark_keep_in_fp32()
        for factor in (self.lora_A, self.lora_B):
            for parameter in factor.parameters():
                mark_keep_in_fp32(parameter)
        self._unmerged_weight = None

    def get_delta_weights(self, adapter):
        device_type = self.get_base_layer().weight.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            delta = self.lora_B[adapter].weight.float() @ self.lora_A[adapter].weight.float()
            if self.fan_in_fan_out:
                delta = delta.T
            return [delta * self.scaling[adapter]]

    def merge(self, safe_merge=False, adapter_names=None):
        weight = self.get_base_layer().weight
        original_storage = weight.data
        if not self.merged:
            self._unmerged_weight = weight.detach().clone()
        try:
            super().merge(safe_merge=safe_merge, adapter_names=adapter_names)
        except Exception:
            self.unmerge()
            self._unmerged_weight = None
            raise
        finally:
            if weight.data_ptr() != original_storage.data_ptr():
                with torch.no_grad():
                    original_storage.copy_(weight.data)
                weight.data = original_storage
        if not self.merged:
            self._unmerged_weight = None

    def unmerge(self):
        if not self.merged:
            return
        # Restore the pre-merge weight exactly; BF16 addition and subtraction are not reversible.
        with torch.no_grad():
            weight = self.get_base_layer().weight
            weight.copy_(self._unmerged_weight.to(weight.device))
        self.merged_adapters.clear()
        self._unmerged_weight = None


class Inkling2LoopLinear(TELinear):
    lora_cls = Inkling2LoopLoraLinear


class Inkling2TensorLinear(MegatronModule):

    def __init__(self, input_size, output_size, config):
        super().__init__(config)
        self.linear = Inkling2LoopLinear(
            input_size,
            output_size,
            config=config,
            parallel_mode='duplicated',
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False)

    @property
    def weight(self):
        return self.linear.weight

    @property
    def in_features(self):
        return self.linear.in_features

    @property
    def out_features(self):
        return self.linear.out_features

    def forward(self, hidden_states):
        output, bias = self.linear(hidden_states)
        if bias is not None:
            output = output + bias
        return output


def _parameter_device(config):
    return torch.device('cpu') if config.use_cpu_initialization else torch.cuda.current_device()


class _Inkling2NativeModule(MegatronModule):
    """Megatron module that declares its own leaves for distributed checkpointing."""

    def sharded_state_dict(self, prefix='', sharded_offsets=(), metadata=None):
        return _sharded_children(self, prefix, sharded_offsets, metadata)


class Inkling2RMSNorm(_Inkling2NativeModule):
    """Eager-equivalent RMSNorm: FP32 statistics, parameter in the model dtype."""

    def __init__(self, hidden_size, eps, config):
        super().__init__(config)
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=config.params_dtype, device=_parameter_device(config)))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)


class Inkling2UnweightedRMSNorm(_Inkling2NativeModule):
    """RMSNorm without a learned weight (used by the value projection and the block residual)."""

    def __init__(self, eps, config):
        super().__init__(config)
        self.eps = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        hidden_states = hidden_states * torch.rsqrt(hidden_states.square().mean(-1, keepdim=True) + self.eps)
        return hidden_states.to(input_dtype)


class Inkling2L2Clip(_Inkling2NativeModule):
    """Scales each head vector down to `threshold` when its L2 norm is larger."""

    def __init__(self, threshold, config):
        super().__init__(config)
        self.threshold = threshold

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        norm = torch.linalg.vector_norm(hidden_states, dim=-1, keepdim=True)
        return (hidden_states * (self.threshold / (norm + 1e-6)).clamp(max=1.0)).to(input_dtype)


class Inkling2ScaledL2Clip(Inkling2L2Clip):
    """`Inkling2L2Clip` applied after a learned per-head scale."""

    def __init__(self, num_heads, head_dim, threshold, config):
        super().__init__(threshold, config)
        self.scale = nn.Parameter(
            torch.ones(num_heads, head_dim, dtype=config.params_dtype, device=_parameter_device(config)))

    def forward(self, hidden_states, position_ids=None):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float() * self.scale.float()
        norm = torch.linalg.vector_norm(hidden_states, dim=-1, keepdim=True)
        return (hidden_states * (self.threshold / (norm + 1e-6)).clamp(max=1.0)).to(input_dtype)


class Inkling2LogScale(_Inkling2NativeModule):
    """Per-position log scaling: `1 + alpha * log(max((position + 1) / floor, 1))`."""

    def __init__(self, config):
        super().__init__(config)
        text_config = config.hf_config.text_config
        self.log_scaling_alpha = text_config.log_scaling_alpha
        self.log_scaling_n_floor = text_config.log_scaling_n_floor

    def forward(self, hidden_states, position_ids):
        input_dtype = hidden_states.dtype
        scale = 1.0 + self.log_scaling_alpha * torch.log(
            ((position_ids + 1).float() / self.log_scaling_n_floor).clamp(min=1.0))
        return (hidden_states.float() * scale[..., None, None]).to(input_dtype)


class Inkling2LogScaledL2Clip(_Inkling2NativeModule):
    """`Inkling2ScaledL2Clip` followed by `Inkling2LogScale`."""

    def __init__(self, config, num_heads, head_dim, threshold):
        super().__init__(config)
        self.scale = nn.Parameter(
            torch.ones(num_heads, head_dim, dtype=config.params_dtype, device=_parameter_device(config)))
        self.l2_clip = Inkling2L2Clip(threshold, config)
        self.log_scale = Inkling2LogScale(config)

    def forward(self, hidden_states, position_ids):
        input_dtype = hidden_states.dtype
        hidden_states = self.l2_clip(hidden_states.float() * self.scale.float()).to(input_dtype)
        return self.log_scale(hidden_states, position_ids)


class Inkling2ShortConvolution(_Inkling2NativeModule):
    """Depthwise causal short convolution with FP32 taps, a residual and a 1/sqrt(k+1) scale."""

    def __init__(self, hidden_size, conv_kernel_size, config):
        super().__init__(config)
        self.conv_kernel_size = conv_kernel_size
        self.conv1d = nn.Conv1d(
            hidden_size,
            hidden_size,
            conv_kernel_size,
            groups=hidden_size,
            padding=conv_kernel_size - 1,
            bias=False,
            device=_parameter_device(config),
            dtype=torch.float32)
        mark_keep_in_fp32 = require_mark_keep_in_fp32()
        mark_keep_in_fp32(self.conv1d.weight)
        with torch.no_grad():
            config.init_method(self.conv1d.weight)

    def forward(self, hidden_states, conv_mask=None, seq_idx=None, **kwargs):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        residual = hidden_states
        if conv_mask is not None:
            hidden_states = hidden_states * conv_mask.unsqueeze(-1)
        hidden_states = hidden_states.transpose(1, 2)
        if seq_idx is None:
            hidden_states = causal_conv1d(hidden_states, self.conv1d.weight, self.conv_kernel_size)
        else:
            hidden_states = _document_conv1d(hidden_states, self.conv1d.weight, self.conv_kernel_size, seq_idx)
        hidden_states = hidden_states.transpose(1, 2)
        hidden_states = (hidden_states + residual) / math.sqrt(self.conv_kernel_size + 1)
        return hidden_states.to(dtype=input_dtype)


class Inkling2DynamicShortConvolution(_Inkling2NativeModule):
    """Short convolution whose taps add per-token weights projected from the layer input."""

    def __init__(self, hidden_size, input_size, num_heads, conv_kernel_size, config):
        super().__init__(config)
        self.num_heads = num_heads
        self.conv_kernel_size = conv_kernel_size
        # Tap index is the backward distance: `static_weight[0]` weights the current token.
        self.static_weight = nn.Parameter(
            torch.zeros(conv_kernel_size, hidden_size, dtype=config.params_dtype, device=_parameter_device(config)))
        self.weight_proj = Inkling2TensorLinear(input_size, num_heads * conv_kernel_size, config)

    def forward(self, hidden_states, dynamic_input, conv_mask=None, seq_idx=None, **kwargs):
        input_dtype = hidden_states.dtype
        batch_size, seq_len, channels = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, self.conv_kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, self.conv_kernel_size) + dynamic_weights

        hidden_states = hidden_states.float()
        residual = hidden_states
        context = hidden_states
        if conv_mask is not None:
            context = context * conv_mask.unsqueeze(-1)
        context = context.transpose(1, 2)
        context = F.pad(context, (self.conv_kernel_size - 1, 0))[..., -(seq_len + self.conv_kernel_size - 1):]
        # windows[..., lag] is the token `lag` steps back.
        windows = context.unfold(-1, self.conv_kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, self.conv_kernel_size)
        if seq_idx is not None:
            seq_idx = seq_idx.to(windows.device)
            context_seq_idx = torch.cat([seq_idx[:, :1].expand(-1, self.conv_kernel_size - 1), seq_idx], dim=1)
            window_seq_idx = context_seq_idx.unfold(-1, self.conv_kernel_size, 1).flip(-1)
            windows = windows * (window_seq_idx == seq_idx[..., None])[:, :, None, None, :]
        hidden_states = (windows * weights).sum(-1).reshape(batch_size, seq_len, channels)
        hidden_states = (hidden_states + residual) / math.sqrt(2 * self.conv_kernel_size + 1)
        return hidden_states.to(input_dtype)


def causal_conv1d(hidden_states, weight, kernel_size):
    """`F.conv1d` restricted to the causal window; `hidden_states` is `[batch, channels, length]`."""
    length = hidden_states.shape[-1]
    output = F.conv1d(
        hidden_states.to(weight.dtype), weight, None, padding=kernel_size - 1, groups=hidden_states.shape[1])
    return output[..., :length]


def _document_conv1d(hidden_states, weight, kernel_size, seq_idx):
    """Causal depthwise convolution that drops taps reaching into the previous document."""
    batch, channels, length = hidden_states.shape
    context = F.pad(hidden_states, (kernel_size - 1, 0))
    # windows[..., lag] is the token `lag` steps back; the current token is the last tap.
    windows = context.unfold(-1, kernel_size, 1).flip(-1)
    seq_idx = seq_idx.to(windows.device)
    context_seq_idx = torch.cat([seq_idx[:, :1].expand(-1, kernel_size - 1), seq_idx], dim=1)
    window_seq_idx = context_seq_idx.unfold(-1, kernel_size, 1).flip(-1)
    windows = windows * (window_seq_idx == seq_idx[..., None])[:, None]
    taps = weight.squeeze(1).flip(-1)
    return (windows * taps[None, :, None, :]).sum(-1)


class Inkling2BlockAttentionResidual(_Inkling2NativeModule):
    """Retrieves one message per query from the accumulated block states."""

    def __init__(self, config, num_queries=1):
        super().__init__(config)
        text_config = config.hf_config.text_config
        shape = (text_config.hidden_size, ) if num_queries == 1 else (num_queries, text_config.hidden_size)
        mark_keep_in_fp32 = require_mark_keep_in_fp32()
        self.query = mark_keep_in_fp32(
            nn.Parameter(torch.zeros(*shape, dtype=torch.float32, device=_parameter_device(config))))
        # The residual norm keeps HuggingFace's default epsilon, not the model epsilon.
        self.norm = Inkling2UnweightedRMSNorm(1e-6, config)
        self.scaling = text_config.hidden_size**-0.5

    def forward(self, block_states, partial_block_states):
        stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
        stacked_states = self.norm(stacked_states)
        hidden_size = stacked_states.shape[-1]
        query_states = self.query.float().view(-1, hidden_size).expand(*stacked_states.shape[:-2], -1, -1)
        weights = torch.softmax(torch.matmul(query_states, stacked_states.transpose(-1, -2)) * self.scaling, dim=-1)
        return torch.matmul(weights, stacked_states).unbind(-2)


class Inkling2MessageAttentionResidual(_Inkling2NativeModule):
    """Retrieves the four per-layer messages (query, key, value, mlp) of the previous loop pass."""

    def __init__(self, config):
        super().__init__(config)
        text_config = config.hf_config.text_config
        shape = (text_config.loop_layer_index_end - text_config.loop_layer_index_start, 4, text_config.hidden_size)
        mark_keep_in_fp32 = require_mark_keep_in_fp32()
        self.query = mark_keep_in_fp32(
            nn.Parameter(torch.zeros(*shape, dtype=torch.float32, device=_parameter_device(config))))
        self.norm = Inkling2UnweightedRMSNorm(1e-6, config)
        self.scaling = text_config.hidden_size**-0.5

    def forward(self, block_states, partial_block_states, loop_layer_idx):
        stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
        stacked_states = self.norm(stacked_states)
        query_states = self.query[loop_layer_idx].float().expand(*stacked_states.shape[:-2], -1, -1)
        weights = torch.softmax(torch.matmul(query_states, stacked_states.transpose(-1, -2)) * self.scaling, dim=-1)
        return torch.matmul(weights, stacked_states)


class Inkling2MessageGate(_Inkling2NativeModule):
    """Mixes hidden states and a message: `(1 - forget_gate) * hidden + message_gate * message`."""

    def __init__(self, config):
        super().__init__(config)
        text_config = config.hf_config.text_config
        self.norm = Inkling2UnweightedRMSNorm(text_config.rms_norm_eps, config)
        self.down_proj = Inkling2TensorLinear(2 * text_config.hidden_size, text_config.loop_gate_rank, config)
        mark_keep_in_fp32 = require_mark_keep_in_fp32()
        device = _parameter_device(config)
        self.forget_gate_proj = nn.Linear(
            text_config.loop_gate_rank, text_config.hidden_size, bias=False, dtype=torch.float32, device=device)
        self.message_gate_proj = nn.Linear(
            text_config.loop_gate_rank, text_config.hidden_size, bias=False, dtype=torch.float32, device=device)
        mark_keep_in_fp32(self.forget_gate_proj.weight)
        mark_keep_in_fp32(self.message_gate_proj.weight)
        with torch.no_grad():
            config.init_method(self.forget_gate_proj.weight)
            config.init_method(self.message_gate_proj.weight)

    def forward(self, hidden_states, message):
        hidden_states, message = hidden_states.float(), message.float()
        gate_input = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
        gate_input = self.down_proj(gate_input.to(self.down_proj.weight.dtype)).float()
        forget_gate = torch.tanh(self.forget_gate_proj(gate_input))
        message_gate = torch.tanh(self.message_gate_proj(gate_input))
        return (1 - forget_gate) * hidden_states + message_gate * message


class Inkling2RelativeBias(_Inkling2NativeModule):
    """Hidden-state-conditioned relative position bias, returned as per-distance logits.

    The `[B, H, Q, K]` bias is never materialized: attention gathers `rel_logits` by
    `positions[q] - kv` inside the score function.
    """

    def __init__(self, config, num_heads, rel_extent, log_scaling):
        super().__init__(config)
        text_config = config.hf_config.text_config
        self.num_heads = num_heads
        self.rel_extent = rel_extent
        self.linear = Inkling2TensorLinear(text_config.hidden_size, num_heads * text_config.d_rel, config)
        self.norm = (
            Inkling2LogScaledL2Clip(config, num_heads, text_config.d_rel,
                                    text_config.rel_l2_clip_threshold) if log_scaling else Inkling2ScaledL2Clip(
                                        num_heads, text_config.d_rel, text_config.rel_l2_clip_threshold, config))
        mark_keep_in_fp32 = require_mark_keep_in_fp32()
        self.proj = mark_keep_in_fp32(
            nn.Parameter(
                torch.empty(text_config.d_rel, rel_extent, dtype=torch.float32, device=_parameter_device(config))))
        with torch.no_grad():
            nn.init.normal_(self.proj, mean=0.0, std=text_config.initializer_range)

    def forward(self, hidden_states, position_ids):
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # Store FP32 master weights but multiply in the activation dtype, as the reference does.
        return (relative_states @ self.proj.to(relative_states.dtype)).transpose(1, 2)


class Inkling2SoftcappedSwiGLU(nn.Module):

    def __init__(self, config):
        super().__init__()
        text_config = config.hf_config.text_config
        self.gate_softcap = text_config.mlp_gate_softcap
        self.up_softcap = text_config.mlp_up_softcap

    def forward(self, hidden_states):
        dtype = hidden_states.dtype
        gate, up = hidden_states.float().chunk(2, dim=-1)
        gate_factor = torch.tanh(gate / self.gate_softcap) * self.gate_softcap
        up_factor = torch.tanh(up / self.up_softcap) * self.up_softcap
        return (gate_factor * torch.sigmoid(gate) * up_factor).to(dtype)


class Inkling2Experts(TEGroupedMLP):
    """Grouped experts with the release's soft-capped activation.

    Expert LoRA is applied by peft on `linear_fc1`/`linear_fc2` (one factor per expert weight), so
    this class adds no adapter module of its own.
    """

    def forward(self, hidden_states, tokens_per_expert, permuted_probs, output_buffer=None, grad_input_buffer=None):
        if output_buffer is not None or grad_input_buffer is not None:
            raise ValueError('Inkling-2-Mini does not support fused expert output buffers.')
        counts = tokens_per_expert.tolist() if isinstance(tokens_per_expert, torch.Tensor) else tokens_per_expert
        hidden_states, bias = self.linear_fc1(hidden_states, counts)
        if bias is not None:
            raise ValueError('Inkling-2-Mini experts must be bias-free.')
        inner_ckpt = self.activation_recompute and os.environ.get('INKLING2_INNER_ACT_CKPT') != '0'
        if self.training and inner_ckpt and torch.is_grad_enabled():
            hidden_states = checkpoint(self.activation_func, hidden_states, use_reentrant=False)
        else:
            hidden_states = self.activation_func(hidden_states)
        output, bias = self.linear_fc2(hidden_states, counts)
        if bias is not None:
            raise ValueError('Inkling-2-Mini experts must be bias-free.')
        # Apply routing weights after the down projection and accumulate outputs in FP32.
        return output.float() * permuted_probs.reshape(-1, 1).float(), None


class Inkling2Router(TopKRouter):

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        mark_keep_in_fp32 = require_mark_keep_in_fp32()
        self.weight.data = self.weight.data.float()
        mark_keep_in_fp32(self.weight)
        self.register_buffer('e_score_correction_bias', torch.zeros(config.num_moe_experts, dtype=torch.float32))
        mark_keep_in_fp32(self.e_score_correction_bias)

    def _apply(self, fn, recurse=True):
        return _apply_with_fp32_buffers(self, super()._apply, fn, recurse)

    def routing(self, logits, padding_mask=None):
        scores = torch.sigmoid(logits.float().reshape(-1, self.config.num_moe_experts))
        indices = torch.topk(
            scores + self.e_score_correction_bias.to(scores.device), self.config.moe_router_topk, dim=-1,
            sorted=False).indices
        selected_scores = scores.gather(1, indices)
        selected_scores = selected_scores / (selected_scores.sum(dim=-1, keepdim=True) + 1e-20)
        selected_scores = selected_scores * self.config.moe_router_topk_scaling_factor
        probabilities = torch.zeros_like(scores).scatter(1, indices, selected_scores)
        routing_map = torch.zeros_like(scores, dtype=torch.bool).scatter(1, indices, True)
        if padding_mask is not None:
            valid = ~padding_mask.reshape(-1, 1)
            probabilities = probabilities * valid
            routing_map = routing_map & valid
        return probabilities, routing_map

    def gating(self, input):
        return F.linear(input.float(), self.weight.float())

    def forward(self, input, padding_mask=None, **kwargs):
        return self.routing(self.gating(input), padding_mask)


class Inkling2TokenDispatcher(MoEAlltoAllTokenDispatcher):

    def combine_postprocess(self, tokens):
        routing_map = self.routing_map
        token_ids = self.reversed_local_input_permutation_mapping
        slots = (routing_map.cumsum(dim=-1).T.contiguous()[routing_map.T] - 1).long()
        num_tokens, hidden = self.hidden_shape_before_permute
        topk = self.config.moe_router_topk
        flat_ids = token_ids * topk + slots
        # Every (token, top-k slot) pair must appear exactly once: `index_copy` silently drops the
        # duplicates otherwise, which shows up as noise-level gradients rather than a crash.
        if flat_ids.unique().numel() != flat_ids.numel():
            raise RuntimeError(f'Inkling-2-Mini MoE combine expects unique flat ids, got {flat_ids.numel()} ids '
                               f'with {flat_ids.unique().numel()} distinct.')
        ordered = tokens.new_zeros((num_tokens * topk, hidden)).index_copy(0, flat_ids, tokens)
        ordered = ordered.view(num_tokens, topk, hidden)
        output = tokens.new_zeros((num_tokens, hidden))
        # Match the official eager expert accumulation order in FP32.
        for slot in range(topk):
            output = output + ordered[:, slot]
        return output.view(self.hidden_shape)


class Inkling2TensorMoE(MegatronModule):

    def __init__(self, config, layer_number, pg_collection):
        super().__init__(config)
        if pg_collection is None:
            from megatron.core.transformer.moe.moe_layer import get_default_pg_collection

            pg_collection = get_default_pg_collection()
        expert_submodules = GroupedMLPSubmodules(
            linear_fc1=TEColumnParallelGroupedLinear,
            linear_fc2=TERowParallelGroupedLinear,
            activation_func=Inkling2SoftcappedSwiGLU)
        experts = partial(Inkling2Experts, submodules=expert_submodules)
        self.native = MoELayer(
            config=config,
            submodules=MoESubmodules(experts=experts, router=Inkling2Router),
            layer_number=layer_number,
            pg_collection=pg_collection)
        self.native.token_dispatcher = Inkling2TokenDispatcher(
            self.native.num_local_experts, self.native.local_expert_indices, config=config, pg_collection=pg_collection)

    def forward(self, hidden_states):
        output, bias = self.native(hidden_states.transpose(0, 1).contiguous())
        if bias is not None:
            output = output + bias
        return output.to(hidden_states.dtype).transpose(0, 1).contiguous()


class Inkling2QueryProjection(_Inkling2NativeModule):

    def __init__(self, config, num_heads, head_dim, log_scaling):
        super().__init__(config)
        text_config = config.hf_config.text_config
        self.head_dim = head_dim
        self.linear = Inkling2TensorLinear(text_config.hidden_size, num_heads * head_dim, config)
        self.norm = (
            Inkling2LogScaledL2Clip(config, num_heads, head_dim, text_config.qk_l2_clip_threshold)
            if log_scaling else Inkling2ScaledL2Clip(num_heads, head_dim, text_config.qk_l2_clip_threshold, config))

    def forward(self, hidden_states, position_ids):
        states = self.linear(hidden_states)
        states = states.view(*states.shape[:-1], -1, self.head_dim)
        return self.norm(states, position_ids).transpose(1, 2)


class Inkling2KeyValueProjection(_Inkling2NativeModule):

    def __init__(self, config, num_heads, head_dim, is_key, dynamic):
        super().__init__(config)
        text_config = config.hf_config.text_config
        self.head_dim = head_dim
        self.linear = Inkling2TensorLinear(text_config.hidden_size, num_heads * head_dim, config)
        self.sconv = (
            Inkling2DynamicShortConvolution(num_heads * head_dim, text_config.hidden_size, num_heads,
                                            text_config.sconv_kernel_size, config)
            if dynamic else Inkling2ShortConvolution(num_heads * head_dim, text_config.sconv_kernel_size, config))
        self.norm = (
            Inkling2L2Clip(text_config.qk_l2_clip_threshold, config) if is_key else Inkling2UnweightedRMSNorm(
                text_config.rms_norm_eps, config))

    def forward(self, hidden_states, conv_mask=None, seq_idx=None, cp_layout=None):
        states = self.linear(hidden_states)
        if isinstance(self.sconv, Inkling2DynamicShortConvolution):
            states = self.sconv(states, hidden_states, conv_mask=conv_mask, seq_idx=seq_idx, cp_layout=cp_layout)
        else:
            states = self.sconv(states, conv_mask=conv_mask, seq_idx=seq_idx, cp_layout=cp_layout)
        states = states.view(*states.shape[:-1], -1, self.head_dim)
        return self.norm(states).transpose(1, 2)


class Inkling2GatedOutputProjection(_Inkling2NativeModule):
    """Output projection applied after gating the attention output with the layer input."""

    def __init__(self, config, num_heads, head_dim):
        super().__init__(config)
        text_config = config.hf_config.text_config
        self.gate_proj = Inkling2TensorLinear(text_config.hidden_size, num_heads * head_dim, config)
        self.linear = Inkling2TensorLinear(num_heads * head_dim, text_config.hidden_size, config)

    def forward(self, attn_output, hidden_states):
        gate = torch.sigmoid(self.gate_proj(hidden_states).float())
        attn_output = (attn_output.float() * gate).to(attn_output.dtype)
        return self.linear(attn_output)


class Inkling2AttentionLayout:
    """Causal / document / window / padding description shared by all layers of one forward pass.

    Query and key indices are positions in the *local* sequence; `positions[i]` is the global
    position of token `i`, so `positions[q] - kv` is the relative distance the bias is gathered
    with (identical for the packed and the plain layout).
    """

    _static_block_masks = {}

    def __init__(self, positions, documents, valid, attention_mask=None, identity_positions=False, static=False):
        if documents.shape != valid.shape or documents.shape[1] != positions.shape[0]:
            raise ValueError('Inkling attention layout expects documents/valid of shape [batch, length].')
        self.positions = positions
        self.documents = documents
        self.valid = valid
        self.attention_mask = attention_mask
        # `positions[i] == i` lets the score function use `q_idx - kv_idx`; indexing `positions`
        # with a tensor makes Inductor lose the index bounds and refuse to compile.
        self.identity_positions = identity_positions
        # Static layout: one document, every token valid, no external mask. The block mask then
        # only depends on (batch, length, window) and is reused across steps.
        self.static = static
        self._block_masks = {}

    @property
    def local_valid(self):
        return self.valid

    def block_mask(self, window):
        if window in self._block_masks:
            return self._block_masks[window]
        positions, documents, valid, external = self.positions, self.documents, self.valid, self.attention_mask
        length = positions.shape[0]
        cache_key = (valid.shape[0], length, window, positions.device) if self.static else None
        if cache_key is not None and cache_key in self._static_block_masks:
            self._block_masks[window] = self._static_block_masks[cache_key]
            return self._block_masks[window]

        def mask_mod(b, h, q_idx, kv_idx):
            distance = q_idx - kv_idx if self.identity_positions else positions[q_idx] - positions[kv_idx]
            keep = (distance >= 0) & (documents[b, q_idx] == documents[b, kv_idx])
            keep = keep & valid[b, q_idx] & valid[b, kv_idx]
            if window is not None:
                keep = keep & (distance < window)
            if external is not None:
                keep = keep & ~external[b, 0, q_idx, kv_idx]
            # Give padding queries one finite normalization row, then discard their output.
            keep = torch.where(valid[b, q_idx], keep, q_idx == kv_idx)
            return keep

        self._block_masks[window] = create_block_mask(
            mask_mod,
            valid.shape[0],
            None,
            length,
            length,
            device=positions.device,
            # `torch.compile` here is incompatible with `checkpoint(early_stop=False)` (Dynamo sees a
            # torch.Stream); the eager mask builder is numerically identical.
            _compile=os.environ.get('INKLING2_FLEX_MASK_COMPILE') != '0')
        if cache_key is not None:
            self._static_block_masks[cache_key] = self._block_masks[window]
            while len(self._static_block_masks) > 8:
                self._static_block_masks.pop(next(iter(self._static_block_masks)))
        return self._block_masks[window]

    def additive_mask(self, key_length, window, dtype):
        """Dense additive mask for the reference path; the main path never builds it."""
        positions, documents, valid, external = self.positions, self.documents, self.valid, self.attention_mask
        distance = positions[:, None] - torch.arange(key_length, device=positions.device)[None, :]
        keep = (distance >= 0) & (documents[:, :, None] == documents[:, None, :])
        keep = keep & valid[:, None, :]
        if window is not None:
            keep = keep & (distance < window)
        if external is not None:
            keep = keep & ~external[:, 0]
        keep = torch.where(valid[:, :, None], keep, distance == 0)
        return torch.zeros(
            keep.shape, dtype=dtype, device=positions.device).masked_fill(~keep[:, None],
                                                                          torch.finfo(dtype).min)

    def kernel_view(self):
        """Fields `inkling2_rounded_sink_attention.rounded_sink_attention` expects.

        The kernel indexes documents by *global position* (one partition shared by the batch) and
        reads `valid`/`external` as `[batch, length]` / `[batch, length, length]`.
        """
        if not self.identity_positions:
            raise NotImplementedError('The BF16 rounded kernel needs `positions == arange`; '
                                      'context-parallel layouts arrive with M4.')
        external = None if self.attention_mask is None else self.attention_mask[:, 0].contiguous()
        return SimpleNamespace(
            local_index=self.positions,
            documents=self.documents[0].contiguous(),
            valid=self.valid.contiguous(),
            attention_mask=external)


class Inkling2CoreAttention(_Inkling2NativeModule):
    """Causal attention with relative-position bias and a per-token softmax sink.

    The flex path gathers the bias from ``[B, H, Q, rel_extent]`` inside ``score_mod`` and folds
    the sink as ``output *= sigmoid(lse - sink)``; both stay differentiable. The materialized
    path builds the full ``[B, H, Q, K]`` bias and exists only as a short-sequence reference.
    """

    def __init__(self, config, scaling, window, rel_extent, num_key_value_groups):
        super().__init__(config)
        self.scaling = scaling
        self.window = window
        self.rel_extent = rel_extent
        self.num_key_value_groups = num_key_value_groups
        # The reference path is a debugging aid (fp32 audits, tiny configs), not a user switch.
        self.reference = _reference_attention()

    def forward(self, query, key, value, rel_logits, sink, layout):
        if self.reference:
            output = self._materialized_attention(query, key, value, rel_logits, sink, layout)
        elif query.dtype == torch.bfloat16:
            # BF16 is chaotic end to end (one weight ulp moves the logits by ~4), so the production
            # BF16 path reproduces the eager rounding chain bit for bit instead of approximating it.
            output = self._rounded_attention(query, key, value, rel_logits, sink, layout)
        else:
            output = self._flex_attention(query, key, value, rel_logits, sink, layout)
        return output * layout.local_valid[:, None, :, None]

    def _rounded_attention(self, query, key, value, rel_logits, sink, layout):
        if query.shape[-1] < 16:
            # Triton `tl.dot` requires K >= 16; only tiny synthetic configs go below that, and the
            # reference path produces the same bits for them.
            return self._materialized_attention(query, key, value, rel_logits, sink, layout)
        try:
            from .inkling2_rounded_sink_attention import rounded_sink_attention
        except ImportError:
            _warn_missing_rounded_kernel()
            return self._materialized_attention(query, key, value, rel_logits, sink, layout)
        output = rounded_sink_attention(query.contiguous(), key.contiguous(),
                                        value.contiguous(), rel_logits.contiguous(), sink.contiguous(),
                                        layout.kernel_view(), self.scaling, self.window)
        return output.float()

    def _flex_attention(self, query, key, value, rel_logits, sink, layout):
        if flex_attention is None:
            raise RuntimeError('Inkling-2-Mini main attention requires torch flex attention; '
                               'set INKLING2_REFERENCE_ATTENTION=1 to use the reference path.')
        positions, extent, scaling = layout.positions, self.rel_extent, self.scaling
        identity_positions = getattr(layout, 'identity_positions', False)
        score_dtype = query.dtype

        def score_mod(score, b, h, q_idx, kv_idx):
            distance = q_idx - kv_idx if identity_positions else positions[q_idx] - kv_idx
            bias = rel_logits[b, h, q_idx, distance.clamp(0, extent - 1)]
            bias = torch.where((distance >= 0) & (distance < extent), bias, 0.)
            # Round the score exactly where the reference implementation does; FP32 is a no-op.
            score = (score.to(score_dtype) * scaling).to(score_dtype)
            return (score + bias.to(score_dtype)).float()

        output, aux = _flex_forward(
            query,
            key,
            value,
            score_mod=score_mod,
            block_mask=layout.block_mask(self.window),
            enable_gqa=query.shape[1] != key.shape[1])
        return output.float() * torch.sigmoid(aux.lse - sink.float()).unsqueeze(-1)

    def gather_bias(self, rel_logits, distance):
        """`[B, H, Q, rel_extent]` x `[Q, K]` -> `[B, H, Q, K]`, zero outside `[0, rel_extent)`.

        `_flex_attention.score_mod` applies the same rule elementwise inside the kernel; this
        tensor form is what the reference path (and the boundary tests) use.
        """
        index = distance.clamp(0, self.rel_extent - 1).expand(*rel_logits.shape[:2], -1, -1)
        return rel_logits.gather(-1, index).masked_fill((distance < 0) | (distance >= self.rel_extent), 0.)

    def _materialized_attention(self, query, key, value, rel_logits, sink, layout):
        key_length = key.shape[2]
        distance = layout.positions[:, None] - torch.arange(key_length, device=query.device)[None, :]
        position_bias = self.gather_bias(rel_logits, distance)
        key_states = repeat_kv(key, self.num_key_value_groups)
        value_states = repeat_kv(value, self.num_key_value_groups)
        scores = torch.matmul(query, key_states.transpose(2, 3)) * self.scaling + position_bias
        scores = scores + layout.additive_mask(key_length, self.window, scores.dtype)
        logits = torch.cat([scores, sink.float().unsqueeze(-1)], dim=-1)
        attn_weights = torch.softmax(logits, dim=-1)[..., :-1].to(query.dtype)
        return torch.matmul(attn_weights, value_states)


class Inkling2LoopAttention(_Inkling2NativeModule):

    def __init__(self, config, layer_number):
        super().__init__(config)
        text_config = config.hf_config.text_config
        self.is_sliding = text_config.layer_types[layer_number - 1] == 'hybrid_sliding'
        self.head_dim = text_config.swa_head_dim if self.is_sliding else text_config.head_dim
        self.num_heads = (text_config.swa_num_attention_heads if self.is_sliding else text_config.num_attention_heads)
        self.num_key_value_heads = (
            text_config.swa_num_key_value_heads if self.is_sliding else text_config.num_key_value_heads)
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.window = text_config.sliding_window_size if self.is_sliding else None
        self.rel_extent = text_config.sliding_window_size if self.is_sliding else text_config.rel_extent
        self.scaling = self.head_dim**-0.5
        self.q_proj = Inkling2QueryProjection(config, self.num_heads, self.head_dim, log_scaling=not self.is_sliding)
        self.k_proj = Inkling2KeyValueProjection(
            config, self.num_key_value_heads, self.head_dim, is_key=True, dynamic=not self.is_sliding)
        self.v_proj = Inkling2KeyValueProjection(
            config, self.num_key_value_heads, self.head_dim, is_key=False, dynamic=not self.is_sliding)
        self.o_proj = Inkling2GatedOutputProjection(config, self.num_heads, self.head_dim)
        self.sink_proj = Inkling2TensorLinear(text_config.hidden_size, self.num_heads, config)
        self.relative_position_bias = Inkling2RelativeBias(
            config, self.num_heads, self.rel_extent, log_scaling=not self.is_sliding)
        self.core_attention = Inkling2CoreAttention(config, self.scaling, self.window, self.rel_extent,
                                                    self.num_key_value_groups)

    def forward(self,
                hidden_states,
                key_hidden_states=None,
                value_hidden_states=None,
                position_ids=None,
                layout=None,
                conv_mask=None,
                seq_idx=None,
                cp_layout=None):
        key_hidden_states = hidden_states if key_hidden_states is None else key_hidden_states
        value_hidden_states = hidden_states if value_hidden_states is None else value_hidden_states
        query = self.q_proj(hidden_states, position_ids)
        key = self.k_proj(key_hidden_states, conv_mask=conv_mask, seq_idx=seq_idx, cp_layout=cp_layout)
        value = self.v_proj(value_hidden_states, conv_mask=conv_mask, seq_idx=seq_idx, cp_layout=cp_layout)
        if cp_layout is not None:
            # Queries stay local; K/V are gathered across the CP group. The gather runs in FP32 so
            # the reduce-scatter sums FP32 partials (SS7 of the plan); Q never gathers.
            key = cp_layout.gather_fp32(key, dim=2)
            value = cp_layout.gather_fp32(value, dim=2)
        rel_logits = self.relative_position_bias(hidden_states, position_ids)
        sink = self.sink_proj(hidden_states).transpose(1, 2)
        attn_output = self.core_attention(query, key, value, rel_logits, sink, layout)
        attn_output = attn_output.transpose(1, 2).reshape(*hidden_states.shape[:-1], -1).contiguous()
        return self.o_proj(attn_output.to(hidden_states.dtype), hidden_states)


def repeat_kv(hidden_states, n_rep):
    if n_rep == 1:
        return hidden_states
    batch, num_key_value_heads, length, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, length, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, length, head_dim)


class Inkling2LoopLayer(_Inkling2NativeModule):
    """One decoder layer; loop layers additionally accept the messages of the previous pass."""

    def __init__(self, config, layer_number, pg_collection=None, vp_stage=None, name=None):
        super().__init__(config)
        text_config = config.hf_config.text_config
        index = layer_number - 1
        self.layer_number = layer_number
        self.attention_type = ('sliding_attention'
                               if text_config.layer_types[index] == 'hybrid_sliding' else 'full_attention')
        text_config = config.hf_config.text_config
        self.is_loop_layer = text_config.loop_layer_index_start <= index < text_config.loop_layer_index_end
        self.is_block_boundary = index % text_config.n_layers_per_attn_res_block == 0
        hidden_size, eps = text_config.hidden_size, text_config.rms_norm_eps
        if self.attention_type == 'sliding_attention':
            self.input_layernorm = Inkling2RMSNorm(hidden_size, eps, config)
            self.attention_input = Inkling2BlockAttentionResidual(config) if index > 0 else None
        else:
            self.q_input_layernorm = Inkling2RMSNorm(hidden_size, eps, config)
            self.k_input_layernorm = Inkling2RMSNorm(hidden_size, eps, config)
            self.v_input_layernorm = Inkling2RMSNorm(hidden_size, eps, config)
            self.attention_input = Inkling2BlockAttentionResidual(config, num_queries=3) if index > 0 else None
        self.mlp_input = Inkling2BlockAttentionResidual(config)
        self.self_attn = Inkling2LoopAttention(config, layer_number)
        self.mlp = Inkling2TensorMoE(config, layer_number, pg_collection)
        self.post_attention_layernorm = Inkling2RMSNorm(hidden_size, eps, config)
        self.post_attention_convolution = Inkling2ShortConvolution(hidden_size, text_config.conv_kernel_size, config)
        self.post_mlp_convolution = Inkling2ShortConvolution(hidden_size, text_config.conv_kernel_size, config)
        if self.is_loop_layer:
            self.q_message_gate = Inkling2MessageGate(config)
            self.k_message_gate = Inkling2MessageGate(config)
            self.v_message_gate = Inkling2MessageGate(config)
            self.mlp_message_gate = Inkling2MessageGate(config)

    def _attention_inputs(self, hidden_states, block_states, messages):
        if self.attention_type == 'sliding_attention':
            hidden_states = (
                self.attention_input(block_states, hidden_states)[0]
                if self.attention_input is not None else hidden_states)
            if messages is None:
                return self.input_layernorm(hidden_states), None, None
            query_message, key_message, value_message, mlp_message = messages.unbind(-2)
            query_states = self.input_layernorm(self.q_message_gate(hidden_states, query_message))
            key_states = self.input_layernorm(self.k_message_gate(hidden_states, key_message))
            value_states = self.input_layernorm(self.v_message_gate(hidden_states, value_message))
            return query_states, key_states, value_states
        if self.attention_input is None:
            query_states = key_states = value_states = hidden_states
        else:
            query_states, key_states, value_states = self.attention_input(block_states, hidden_states)
        if messages is not None:
            query_message, key_message, value_message, _ = messages.unbind(-2)
            query_states = self.q_message_gate(query_states, query_message)
            key_states = self.k_message_gate(key_states, key_message)
            value_states = self.v_message_gate(value_states, value_message)
        return (
            self.q_input_layernorm(query_states),
            self.k_input_layernorm(key_states),
            self.v_input_layernorm(value_states),
        )

    def forward(self,
                hidden_states,
                block_states,
                messages=None,
                position_ids=None,
                layout=None,
                conv_mask=None,
                seq_idx=None,
                cp_layout=None):
        input_dtype = hidden_states.dtype
        block_residual = hidden_states
        query_states, key_states, value_states = self._attention_inputs(hidden_states, block_states, messages)
        hidden_states = self.self_attn(
            hidden_states=query_states.to(input_dtype),
            key_hidden_states=None if key_states is None else key_states.to(input_dtype),
            value_hidden_states=None if value_states is None else value_states.to(input_dtype),
            position_ids=position_ids,
            layout=layout,
            conv_mask=conv_mask,
            seq_idx=seq_idx,
            cp_layout=cp_layout)
        hidden_states = self.post_attention_convolution(
            hidden_states, conv_mask=conv_mask, seq_idx=seq_idx, cp_layout=cp_layout)

        residual = hidden_states = hidden_states.float()
        if self.is_block_boundary:
            block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
        else:
            residual = hidden_states = block_residual.float() + hidden_states

        hidden_states = self.mlp_input(block_states, hidden_states)[0]
        if messages is not None and self.is_loop_layer:
            hidden_states = self.mlp_message_gate(hidden_states, messages.unbind(-2)[3])
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states).to(input_dtype))
        hidden_states = self.post_mlp_convolution(
            hidden_states, conv_mask=conv_mask, seq_idx=seq_idx, cp_layout=cp_layout)
        return (residual + hidden_states).to(input_dtype)


def _packed_document_layout(packed_seq_params, batch, length, device):
    valid = torch.ones((batch, length), dtype=torch.bool, device=device)
    if packed_seq_params is None:
        return torch.zeros((batch, length), dtype=torch.int32, device=device), valid
    cu = packed_seq_params.cu_seqlens_q
    physical = packed_seq_params.cu_seqlens_q_padded
    physical = cu if physical is None else physical
    if batch != 1 or packed_seq_params.qkv_format != 'thd':
        raise ValueError('Inkling packed inputs require THD layout with batch=1.')
    for offsets in (cu, physical):
        if (offsets.ndim != 1 or offsets.numel() < 2 or offsets.dtype not in (torch.int32, torch.int64)
                or offsets[0] != 0 or (offsets[1:] < offsets[:-1]).any()):
            raise ValueError('Packed sequence offsets must be nondecreasing integers starting at zero.')
    cu, physical = cu.to(device), physical.to(device)
    lengths = cu.diff()
    if physical.shape != cu.shape or physical[-1] > length or (lengths > physical.diff()).any():
        raise ValueError('Packed sequence lengths exceed their physical token layout.')
    tokens = torch.arange(length, device=device)
    documents = torch.bucketize(tokens, physical[1:], right=True)
    safe_documents = documents.clamp_max(lengths.numel() - 1)
    # `seq_lens` carries the real (unpadded) length of each document; without it the CP path and
    # this reference disagree on which tokens are padding.
    actual = lengths
    seq_lens = getattr(packed_seq_params, 'seq_lens', None)
    if seq_lens is not None:
        actual = torch.zeros_like(lengths)
        actual[:seq_lens.numel()] = seq_lens.to(device=lengths.device)
    valid = (documents < lengths.numel()) & (tokens - physical[safe_documents] < actual[safe_documents])
    return documents.to(torch.int32).unsqueeze(0), valid.unsqueeze(0)


def get_layer_spec() -> ModuleSpec:
    """The block declares its layer once; every physical layer uses the same spec."""
    return ModuleSpec(module=Inkling2LoopLayer)


class Inkling2LoopBlock(TransformerBlock):

    def __init__(self,
                 config,
                 spec=None,
                 post_layer_norm=True,
                 pre_process=True,
                 post_process=True,
                 pg_collection=None,
                 vp_stage=None,
                 name=None,
                 **kwargs):
        if spec is None:
            spec = TransformerBlockSubmodules(layer_specs=[get_layer_spec()] * config.num_layers)
        # The base builds `self.layers` from the spec, owns `input_tensor`, `pg_collection`
        # and the pipeline bookkeeping; only the looped forward stays ours.
        super().__init__(config, spec, post_layer_norm, pre_process, post_process, pg_collection, vp_stage, name)
        _patch_bounded_fused_adam()
        self.hf_config = deepcopy(config.hf_config.text_config)
        self.hf_config._attn_implementation = 'eager'
        if config.context_parallel_size > 1:
            from .inkling2_cp import prepare_cp_layer

            for layer in self.layers:
                prepare_cp_layer(layer)
        self.embedding_norm = Inkling2RMSNorm(config.hidden_size, self.hf_config.rms_norm_eps, config)
        self.final_layernorm = Inkling2RMSNorm(config.hidden_size, self.hf_config.rms_norm_eps, config)
        self.final_input = Inkling2BlockAttentionResidual(config)
        self.message_input = Inkling2MessageAttentionResidual(config)

    def _run_layer(self, layer, hidden_states, block_states, messages, common_kwargs):
        if os.environ.get('INKLING2_AUDIT_RECOMPUTE') == '1':
            # A captured tensor that requires grad turns the checkpoint into a re-traversal of the
            # upstream graph; these are all masks/indices and must stay detached.
            leaked = [name for name, value in common_kwargs.items() if torch.is_tensor(value) and value.requires_grad]
            if leaked:
                raise RuntimeError(f'checkpoint closure captures grad tensors: {leaked}')

        def run(hidden, blocks, cross_pass):
            return layer(hidden, blocks, **({} if cross_pass is None else {'messages': cross_pass}), **common_kwargs)

        if self.training and self.config.recompute_granularity == 'full' and torch.is_grad_enabled():
            # Non-reentrant checkpoint with `early_stop=False` is the production path: reentrant
            # recompute changes bf16 rounding (1e-3 on the tiny fixture) and is deprecated.
            # `early_stop=True` (PyTorch's default) truncates the recompute of loop-reused segments
            # and drops part of `grad_input` while keeping the parameter gradients right, so the
            # production default is False; `INKLING2_CKPT_EARLY_STOP=1` restores the old (wrong)
            # behaviour for audits only.
            reentrant = os.environ.get('INKLING2_CHECKPOINT_MODE') == 'reentrant'
            if not reentrant and hidden_states.dtype == torch.float32 and not _reference_attention():
                # The fp32 flex path crashes inside Dynamo ("torch.Stream") when the segment is
                # recomputed with early_stop=False; the materialized reference path is clean.
                raise RuntimeError('fp32 + flex attention cannot be recomputed with early_stop=False; run the '
                                   'recompute gate with INKLING2_REFERENCE_ATTENTION=1 or force '
                                   'INKLING2_CHECKPOINT_MODE=reentrant for fp32 audits.')
            return checkpoint(
                run,
                hidden_states,
                block_states,
                messages,
                use_reentrant=reentrant,
                debug=bool(os.environ.get('INKLING2_CKPT_DEBUG')),
                early_stop=os.environ.get('INKLING2_CKPT_EARLY_STOP') == '1')
        return run(hidden_states, block_states, messages)

    def forward(self,
                hidden_states,
                attention_mask=None,
                position_ids=None,
                packed_seq_params=None,
                inference_context=None,
                padding_mask=None,
                image_embeds=None,
                image_mask=None,
                **kwargs):
        if inference_context is not None:
            raise NotImplementedError(
                'Export Inkling-2-Mini to HF for inference; Megatron KV-cache inference is unsupported.')
        hidden_states = hidden_states.transpose(0, 1).contiguous()
        input_dtype = hidden_states.dtype
        hidden_states = self.embedding_norm(hidden_states)
        if image_embeds is not None:
            mask = image_mask.to(device=hidden_states.device).unsqueeze(-1).expand_as(hidden_states)
            hidden_states = hidden_states.masked_scatter(mask, image_embeds.to(hidden_states.device,
                                                                               hidden_states.dtype))
        batch, length = hidden_states.shape[:2]
        if length * self.config.context_parallel_size > self.config.max_position_embeddings:
            raise ValueError('The sequence exceeds the Inkling-2-Mini checkpoint context length.')
        if position_ids is None:
            position_ids = torch.arange(length, device=hidden_states.device).expand(batch, -1)
        if position_ids.shape != (batch, length):
            # With CP the bridge may hand us an already-split shard while `position_ids` still spans
            # the global sequence; the CP branch rebuilds positions from the layout, so accept both.
            global_length = length * self.config.context_parallel_size
            if not (self.config.context_parallel_size > 1 and position_ids.shape == (batch, global_length)):
                raise ValueError(f'Inkling-2-Mini position_ids {tuple(position_ids.shape)} must match '
                                 f'[batch={batch}, sequence={length}] (or the global {global_length} '
                                 'under context parallelism).')
        if self.config.context_parallel_size > 1:
            from .inkling2_cp import get_cp_layout

            group = self.pg_collection.cp if self.pg_collection is not None else mpu.get_context_parallel_group()
            if group.size() != self.config.context_parallel_size:
                raise ValueError('The context-parallel group does not match context_parallel_size.')
            cu = getattr(packed_seq_params, 'cu_seqlens_q', None)
            padded = getattr(packed_seq_params, 'cu_seqlens_q_padded', None)
            seq_lens = getattr(packed_seq_params, 'seq_lens', None)
            # Contract: the embedding patch is the *single* owner of the CP split. `position_ids` is
            # the global sequence, `input_ids`/`decoder_input` are already local, and the block only
            # asserts. Splitting here as well silently produces `local/cp` tokens (see review 3.1).
            # `total` is the *physical* global length owned by this call. Every other source is a
            # check, not a candidate: taking a `max` would let a wrong source (say local
            # `position_ids`) silently win.
            total = length * group.size()
            from .inkling2_cp import check_cp_length_sources

            document_total = check_cp_length_sources(
                total,
                group.size(),
                length,
                position_ids_len=None if position_ids is None else position_ids.shape[1],
                cu=cu,
                padded=padded,
                seq_lens=seq_lens)
            if not getattr(self, '_cp_contract_logged', False):
                self._cp_contract_logged = True
                logger.info(f'[inkling2-cp] rank={group.rank()} '
                            f'position_ids={None if position_ids is None else position_ids.shape[-1]} '
                            f'hidden={length} total={total} cp={group.size()} '
                            f'tail_pad={total - document_total}')
            width = max(self.hf_config.conv_kernel_size, self.hf_config.sconv_kernel_size)
            layout = get_cp_layout(group, length, batch, hidden_states.device, width, packed_seq_params, attention_mask,
                                   getattr(self.config, 'cp_partition_mode', 'zigzag'))
            # Every local query keeps its global position; the halo carries the convolution history.
            self._last_layout = layout
            common = {
                'position_ids': layout.local_index.unsqueeze(0).expand(batch, -1),
                'layout': layout,
                'cp_layout': layout,
                'conv_mask': layout.local_valid,
                'seq_idx': None,
            }
        else:
            seq_idx, valid = _packed_document_layout(packed_seq_params, batch, length, hidden_states.device)
            external_mask = None
            if attention_mask is not None:
                if isinstance(attention_mask, dict):
                    attention_mask = attention_mask['full_attention']
                if attention_mask.ndim == 4:
                    external_mask = attention_mask[:, 0].bool()
                elif attention_mask.ndim == 2:
                    padding_mask = ~attention_mask.bool()
                else:
                    raise ValueError('Inkling-2-Mini expects a 2D padding mask or a 4D Megatron attention mask.')
            if padding_mask is not None:
                valid = valid & ~padding_mask
            positions = torch.arange(length, device=hidden_states.device)
            layout = Inkling2AttentionLayout(
                positions,
                seq_idx,
                valid,
                external_mask,
                identity_positions=True,
                static=packed_seq_params is None and external_mask is None and padding_mask is None)

            conv_seq_idx = seq_idx if (seq_idx[:, 1:] != seq_idx[:, :-1]).any() else None
            common = {
                'position_ids': position_ids,
                'layout': layout,
                'cp_layout': None,
                'conv_mask': valid,
                'seq_idx': conv_seq_idx,
            }
        if (self.training and torch.is_grad_enabled() and getattr(self.hf_config, 'loop_num_passes', 1) > 1
                and self.config.recompute_granularity != 'full'
                and os.environ.get('INKLING2_ALLOW_UNRECOMPUTED_LOOP') != '1'):
            # Memory guard: the loop re-runs `loop_num_passes - 1` extra layer visits, so keeping
            # every activation alive is what recompute exists to avoid. The un-recomputed path is
            # numerically correct (verified bitwise at 4 layers / 2 passes), so this is about
            # memory, not correctness; opt out only for audits.
            raise RuntimeError('loop_num_passes > 1 requires recompute_granularity="full" during training '
                               '(activation memory); set INKLING2_ALLOW_UNRECOMPUTED_LOOP=1 only for audits.')
        block_states = hidden_states.new_zeros(batch, length, 0, self.config.hidden_size)

        def visit(index, hidden, blocks, messages=None):
            layer = self.layers[index]
            output = self._run_layer(layer, hidden, blocks, messages, common)
            if layer.is_block_boundary:
                # `hidden` is also the checkpoint input; detaching here removes the extra consumer of
                # that tensor when auditing alias effects (INKLING2_CLONE_BLOCKS=1).
                source = hidden.detach() if os.environ.get('INKLING2_CLONE_BLOCKS') == '1' else hidden
                blocks = torch.cat((blocks, source.unsqueeze(-2)), dim=-2)
            return output, blocks

        text_config = self.config.hf_config.text_config
        start, end = text_config.loop_layer_index_start, text_config.loop_layer_index_end
        for index in range(start):
            hidden_states, block_states = visit(index, hidden_states, block_states)
        initial_hidden, initial_blocks = hidden_states, block_states
        initial_block_count = block_states.shape[-2]
        for index in range(start, end):
            hidden_states, block_states = visit(index, hidden_states, block_states)
        for _ in range(1, text_config.loop_num_passes):
            previous_blocks = block_states[..., initial_block_count + 1:, :]
            previous_hidden = hidden_states
            hidden_states, block_states = initial_hidden, initial_blocks
            for index in range(start, end):
                messages = self.message_input(previous_blocks, previous_hidden, index - start)
                hidden_states, block_states = visit(index, hidden_states, block_states, messages)
        for index in range(end, self.config.num_layers):
            hidden_states, block_states = visit(index, hidden_states, block_states)
        hidden_states = self.final_input(block_states, hidden_states)[0]
        return self.final_layernorm(hidden_states).to(input_dtype).transpose(0, 1).contiguous()

    def sharded_state_dict(self, prefix='', sharded_offsets=(), metadata=None):
        return _sharded_children(self, prefix, sharded_offsets, metadata)
