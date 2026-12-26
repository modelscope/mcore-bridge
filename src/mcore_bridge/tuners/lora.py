# Copyright (c) ModelScope Contributors. All rights reserved.
import math
import peft
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformer_engine
import warnings
from contextlib import contextmanager, nullcontext
from megatron.core import parallel_state
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.extensions.transformer_engine import (TEColumnParallelGroupedLinear, TEColumnParallelLinear,
                                                         TEGroupedLinear, TELayerNormColumnParallelLinear, TELinear,
                                                         TERowParallelGroupedLinear, TERowParallelLinear)
from megatron.core.models.common.embeddings.language_model_embedding import LanguageModelEmbedding
from megatron.core.parallel_state import get_expert_tensor_parallel_world_size, get_tensor_model_parallel_world_size
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.tensor_parallel.random import get_cuda_rng_tracker, get_expert_parallel_rng_tracker_name
from megatron.core.transformer.mlp import apply_swiglu_sharded_factory
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.router import TopKRouter
from packaging import version
from peft.tuners.lora.layer import LoraLayer
from peft.tuners.tuners_utils import check_adapters_to_merge
from peft.utils.other import transpose
from transformers.utils import is_torch_npu_available
from typing import Any, List, Optional, Tuple

from mcore_bridge.utils import get_current_device, get_logger

from .cuda_grouped_lora import forward_te_grouped_linear
from .npu_lora import NpuGroupedLoraLinear, is_expert_layer
from .utils import tuners_sharded_state_dict

peft_019 = version.parse(peft.__version__) >= version.parse('0.19.0')

logger = get_logger()


def _build_local_te_linear(input_size: int, output_size: int, bias: bool, **kwargs):
    local_kwargs = dict(kwargs)
    local_kwargs.pop('tp_group', None)
    return TELinear(
        input_size=input_size,
        output_size=output_size,
        bias=bias,
        parallel_mode='duplicated',
        skip_weight_param_allocation=False,
        **local_kwargs,
    )


def _get_tensor_parallel_group_for_lora(base_layer):
    """Resolve the tensor-parallel group from the standard TE/MCore contract."""
    tp_group = getattr(base_layer, 'tp_group', None)
    if tp_group is not None:
        return tp_group
    return getattr(base_layer, '_tp_group', None)


def _forward_npu_layernorm_column(base_layer, x, args, kwargs):
    """Run TENPU LayerNormLinear once and retain its normalized activation."""
    original_return_layernorm_output = base_layer.return_layernorm_output
    base_layer.return_layernorm_output = True
    try:
        out = base_layer(x, *args, **kwargs)
    finally:
        base_layer.return_layernorm_output = original_return_layernorm_output

    if base_layer.te_return_bias:
        result, bias, layernorm_output = out
    else:
        (result, layernorm_output), bias = out
    return result, bias, layernorm_output


def _is_replicated_base(base_layer) -> bool:
    """Whether a TELinear base keeps its full weight on every TP rank: Megatron records the
    duplicated layout as ``tensor_model_parallel=False`` on the weight (the tag is gone after
    construction); MindSpeed keeps the original tag.
    """
    if not isinstance(base_layer, TELinear):
        return False
    if getattr(base_layer, 'parallel_mode', None) == 'duplicated':
        return True
    return getattr(getattr(base_layer, 'weight', None), 'tensor_model_parallel', None) is False


class LoraParallelLinear(MegatronModule, LoraLayer):

    def __init__(
        self,
        base_layer,
        adapter_name: str,
        r: Optional[int] = None,
        lora_alpha: Optional[int] = None,
        lora_dropout: Optional[float] = None,
        fan_in_fan_out: Optional[bool] = None,
        init_lora_weights: Optional[bool] = None,
        use_rslora: Optional[bool] = None,
        use_dora: Optional[bool] = None,
        lora_bias: Optional[bool] = None,
        **kwargs,
    ):
        # peft >= 0.19 passes the LoraConfig as config= (older versions: lora_config=)
        # when constructing the layer; explicit arguments take precedence over it.
        lora_config = kwargs.pop('config', None)
        if lora_config is None:
            lora_config = kwargs.pop('lora_config', None)
        else:
            kwargs.pop('lora_config', None)
        if r is None:
            r = getattr(lora_config, 'r', 0)
        if lora_alpha is None:
            lora_alpha = getattr(lora_config, 'lora_alpha', 1)
        if lora_dropout is None:
            lora_dropout = getattr(lora_config, 'lora_dropout', 0.0)
        if fan_in_fan_out is None:
            fan_in_fan_out = getattr(lora_config, 'fan_in_fan_out', False)
        if init_lora_weights is None:
            init_lora_weights = getattr(lora_config, 'init_lora_weights', True)
        if use_rslora is None:
            use_rslora = getattr(lora_config, 'use_rslora', False)
        if use_dora is None:
            use_dora = getattr(lora_config, 'use_dora', False)
        if lora_bias is None:
            lora_bias = getattr(lora_config, 'lora_bias', False)
        config = base_layer.config
        super().__init__(config=config)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            LoraLayer.__init__(self, base_layer=base_layer)

        if use_dora:
            raise ValueError(f'{self.__class__.__name__} does not support DoRA yet, please set it to False')

        self.is_parallel_a = isinstance(base_layer,
                                        (TERowParallelLinear, TERowParallelGroupedLinear, RowParallelLinear))
        self.is_grouped = isinstance(base_layer, TEGroupedLinear)
        self.fan_in_fan_out = fan_in_fan_out
        self._active_adapter = adapter_name
        self.is_expert = is_expert_layer(base_layer)
        self.sequence_parallel = getattr(base_layer, 'sequence_parallel', False)
        if self.is_expert:
            self.tp_size = get_expert_tensor_parallel_world_size()
            # TODO: For TEGroupedLinear under ETP, initialization must use different random seeds
            #       across EP ranks and identical random seeds across ETP ranks.
            # Additionally, a parameter-averaging all_reduce across the ETP group is required.
            # Note that TEGroupedLinear here excludes TEColumnParallelGroupedLinear and TERowParallelGroupedLinear.
            if self.tp_size > 1:
                raise ValueError('Currently, LoRA does not support ETP.')
        else:
            self.tp_size = get_tensor_model_parallel_world_size()
        self.update_layer(
            adapter_name,
            r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            init_lora_weights=init_lora_weights,
            use_rslora=use_rslora,
            lora_bias=lora_bias,
        )

        self.is_target_conv_1d_layer = False

    def get_weight_for_absorption(self) -> torch.Tensor:
        """Effective weight for consumers that read a weight instead of calling ``forward()``.

        Absorbed MLA reshapes ``.weight``, which stays the frozen base by adapter contract. Mirrors
        ``forward()``'s merged/disabled handling. ``lora_bias`` is rejected (an additive term cannot be
        folded into a weight); training-time ``lora_dropout`` is skipped with a one-time warning, since it
        only regularizes activations and aborting training over it is disproportionate.
        """
        if self.is_grouped:
            raise AttributeError(f'{self.__class__.__name__} exposes weight{{i}} per gemm, not a single weight')
        if self.fan_in_fan_out:
            raise NotImplementedError(f'{self.__class__.__name__} stores a transposed weight; absorption needs B @ A')
        if self.disable_adapters and self.merged:
            self.unmerge()  # `forward()` unmerges first, so both paths must start from the base weight
        base = self.get_base_layer().weight
        if self.disable_adapters or self.merged:
            return base
        for adapter in self.active_adapters:
            if adapter not in self.lora_A.keys():
                continue
            bias_a = getattr(self.lora_A[adapter], 'bias', None)
            bias_b = getattr(self.lora_B[adapter], 'bias', None)
            # TE keeps an empty (0,) tensor for `bias=False`, so test numel rather than None.
            if (bias_a is not None and bias_a.numel() > 0) or (bias_b is not None and bias_b.numel() > 0):
                raise NotImplementedError('absorbed MLA represents the adapter as a weight, so a lora_bias term '
                                          'cannot be applied; disable lora_bias for this projection')
            if not self.training or adapter not in self.lora_dropout:
                continue
            dropout = self.lora_dropout[adapter]
            if isinstance(dropout, nn.Dropout) and dropout.p > 0:
                logger.warning_once('absorbed MLA reads a static weight, so lora_dropout is ignored for that '
                                    'projection (it behaves as 0); set lora_dropout=0 to make this explicit.')
        delta = None
        for adapter in self.active_adapters:
            if adapter not in self.lora_A.keys():
                continue
            weight_a, weight_b = self.lora_A[adapter].weight, self.lora_B[adapter].weight
            update = (weight_b.float() @ weight_a.float()) * self.scaling[adapter]
            delta = update if delta is None else delta + update
        if delta is None:
            return base
        # One rounding of the sum, like `merge()`'s `base += delta`: a sub-half-ulp delta is lost either way.
        return (base + delta).to(base.dtype)

    def update_layer(self, adapter_name, r, *, lora_alpha, **kwargs):
        if peft_019 and 'config' in kwargs:
            config = kwargs['config']
            lora_dropout, init_lora_weights, use_rslora, lora_bias = (config.lora_dropout, config.init_lora_weights,
                                                                      config.use_rslora, config.lora_bias)
        else:
            lora_dropout, init_lora_weights, use_rslora, lora_bias = (kwargs['lora_dropout'],
                                                                      kwargs['init_lora_weights'], kwargs['use_rslora'],
                                                                      kwargs['lora_bias'])
        if r <= 0:
            raise ValueError(f'`r` should be a positive integer value but the value passed is {r}')
        self.r[adapter_name] = r
        self.lora_alpha[adapter_name] = lora_alpha
        if lora_dropout > 0.0:
            lora_dropout_layer = nn.Dropout(p=lora_dropout)
        else:
            lora_dropout_layer = nn.Identity()

        self.lora_dropout[adapter_name] = lora_dropout_layer

        replicated_base = _is_replicated_base(self.base_layer)
        # lora needs to be forced to upgrade to 32-bit precision, otherwise it will overflow
        kwargs = {
            'skip_bias_add': False,
            'init_method': self.config.init_method,
            'config': self.config,
            'is_expert': self.is_expert,
        }
        # Grouped TE linears take a `pg_collection`, not a `tp_group`; only the
        # non-grouped adapters forward the base layer's tensor-parallel group.
        if not self.is_grouped:
            tp_group = _get_tensor_parallel_group_for_lora(self.base_layer)
            if tp_group is not None:
                kwargs['tp_group'] = tp_group
        if isinstance(self.base_layer, TopKRouter):
            router_shape = self.base_layer.weight.shape
            lora_a = _build_local_te_linear(router_shape[1], r, lora_bias, **kwargs)
            lora_b = _build_local_te_linear(r, router_shape[0], lora_bias, **kwargs)
        elif self.is_parallel_a:
            in_features = self.in_features * self.tp_size
            if self.is_grouped:
                if is_torch_npu_available():
                    lora_a = NpuGroupedLoraLinear(
                        self.base_layer.num_gemms,
                        in_features,
                        r,
                        config=self.config,
                        bias=False,
                        is_expert=self.is_expert)
                    lora_b = NpuGroupedLoraLinear(
                        self.base_layer.num_gemms,
                        r,
                        self.out_features,
                        config=self.config,
                        bias=lora_bias,
                        is_expert=self.is_expert)
                else:
                    lora_a = TERowParallelGroupedLinear(
                        num_gemms=self.base_layer.num_gemms,
                        input_size=in_features,
                        output_size=r,
                        bias=False,
                        **kwargs,
                    )
                    lora_b = TEGroupedLinear(
                        num_gemms=self.base_layer.num_gemms,
                        input_size=r,
                        output_size=self.out_features,
                        bias=lora_bias,
                        parallel_mode=None,
                        **kwargs,
                    )
            else:
                native_row = isinstance(self.base_layer, RowParallelLinear)
                # TE (including TENPU) expects the global input size; native layers already expose it.
                row_input_size = self.in_features if native_row else in_features
                row_linear_cls = RowParallelLinear if native_row else TERowParallelLinear
                lora_a = row_linear_cls(
                    input_size=row_input_size,
                    output_size=r,
                    bias=False,
                    input_is_parallel=getattr(self.base_layer, 'input_is_parallel', True),
                    **kwargs,
                )
                lora_b = _build_local_te_linear(r, self.out_features, lora_bias, **kwargs)
                lora_a.parallel_mode = getattr(self.base_layer, 'parallel_mode', None)  # fix moe_shared_expert_overlap
        else:
            # PEFT reports local features; MCore's constructor expects the global size.
            out_features = self.out_features * self.tp_size
            if self.is_grouped:
                if is_torch_npu_available():
                    lora_a = NpuGroupedLoraLinear(
                        self.base_layer.num_gemms,
                        self.in_features,
                        r,
                        config=self.config,
                        bias=lora_bias,
                        is_expert=self.is_expert)
                    lora_b = NpuGroupedLoraLinear(
                        self.base_layer.num_gemms,
                        r,
                        out_features,
                        config=self.config,
                        bias=lora_bias,
                        is_expert=self.is_expert)
                else:
                    lora_a = TEGroupedLinear(
                        num_gemms=self.base_layer.num_gemms,
                        input_size=self.in_features,
                        output_size=r,
                        bias=lora_bias,
                        parallel_mode=None,
                        **kwargs)
                    lora_b = TEColumnParallelGroupedLinear(
                        num_gemms=self.base_layer.num_gemms,
                        input_size=r,
                        output_size=out_features,
                        bias=lora_bias,
                        **kwargs,
                    )
            else:
                lora_a = _build_local_te_linear(self.in_features, r, lora_bias, **kwargs)
                if replicated_base:
                    # Match the base layer's replicated output.
                    lora_b = _build_local_te_linear(r, self.out_features, lora_bias, **kwargs)
                else:
                    lora_b = TEColumnParallelLinear(
                        input_size=r,
                        output_size=out_features,
                        bias=lora_bias,
                        gather_output=False,
                        **kwargs,
                    )
                    lora_b.parallel_mode = getattr(self.base_layer, 'parallel_mode',
                                                   None)  # fix moe_shared_expert_overlap
        for lora in [lora_a, lora_b]:
            # parallel_mode=None (moe_shared_expert_overlap): disable UB comm overlap;
            # the framework drives the corresponding collectives externally.
            if isinstance(lora, (TERowParallelLinear, TEColumnParallelLinear)) and lora.parallel_mode is None:
                lora.ub_overlap_rs_fprop = False
                lora.ub_overlap_ag_dgrad = False
                lora.ub_overlap_ag_fprop = False
                lora.ub_overlap_rs_dgrad = False

        # Sequence-parallel inputs need TP reduction for replicated LoRA weights.
        # Both factors are replicated when the base layer is duplicated.
        if (self.tp_size > 1 and not isinstance(self.base_layer, TopKRouter)
                and (getattr(self.config, 'sequence_parallel', False) or self.sequence_parallel)):
            replicated_factors = (lora_a, lora_b) if replicated_base else (lora_b if self.is_parallel_a else lora_a, )
            complete_grads = replicated_base and getattr(
                getattr(self.base_layer, 'weight', None), 'average_gradients_across_tp_domain', False)
            for factor in replicated_factors:
                for p in factor.parameters():
                    if complete_grads:
                        p.sequence_parallel = False
                        p.average_gradients_across_tp_domain = True
                    else:
                        p.sequence_parallel = True
        self.lora_A[adapter_name] = lora_a
        self.lora_B[adapter_name] = lora_b
        if hasattr(self, 'lora_bias'):
            self.lora_bias[adapter_name] = lora_bias
        if use_rslora:
            self.scaling[adapter_name] = lora_alpha / (r**0.5)
        else:
            self.scaling[adapter_name] = lora_alpha / r
        if init_lora_weights:
            self.reset_lora_parameters(adapter_name, init_lora_weights)

        self._move_adapter_to_device_of_base_layer(adapter_name)
        self.set_adapter(self.active_adapters)

    def _get_rng_context(self, lora):
        if not get_cuda_rng_tracker().is_initialized():
            return nullcontext()
        parallel_mode = getattr(lora, 'parallel_mode', None)
        if self.is_expert:
            rng_context = get_cuda_rng_tracker().fork(get_expert_parallel_rng_tracker_name())
        elif parallel_mode in {'duplicated', None}:
            rng_context = nullcontext()
        else:
            rng_context = get_cuda_rng_tracker().fork()
        return rng_context

    def reset_lora_parameters(self, adapter_name, init_lora_weights):
        if init_lora_weights is False:
            return

        if adapter_name in self.lora_A.keys():
            lora_a = self.lora_A[adapter_name]
            lora_b = self.lora_B[adapter_name]
            if isinstance(lora_a, (TEGroupedLinear, NpuGroupedLoraLinear)):
                weights_a = [getattr(lora_a, f'weight{i}') for i in range(lora_a.num_gemms)]
            else:
                weights_a = [lora_a.weight]
            if isinstance(lora_b, (TEGroupedLinear, NpuGroupedLoraLinear)):
                weights_b = [getattr(lora_b, f'weight{i}') for i in range(lora_b.num_gemms)]
            else:
                weights_b = [lora_b.weight]
            with self._get_rng_context(lora_a):
                for weight_a in weights_a:
                    if init_lora_weights is True:
                        # initialize A the same way as the default for nn.Linear and B to zero
                        # https://github.com/microsoft/LoRA/blob/a0a92e0f26c067cf94747bdbf1ce73793fa44d19/loralib/layers.py#L124
                        nn.init.kaiming_uniform_(weight_a, a=math.sqrt(5))
                    elif init_lora_weights.lower() == 'gaussian':
                        nn.init.normal_(weight_a, std=1 / self.r[adapter_name])
                    else:
                        raise ValueError(f'Unknown initialization {init_lora_weights=}')
            for weight_b in weights_b:
                nn.init.zeros_(weight_b)
        if adapter_name in self.lora_embedding_A.keys():
            # Initialize A to zeros and B the same way as the default for nn.Embedding, see:
            # https://github.com/microsoft/LoRA/blob/4c0333854cb905966f8cc4e9a74068c1e507c7b7/loralib/layers.py#L59-L60
            nn.init.zeros_(self.lora_embedding_A[adapter_name])
            nn.init.normal_(self.lora_embedding_B[adapter_name])

    @contextmanager
    def _patch_router_gating(self):
        origin_gating = self.base_layer.__class__.gating

        def gating(_self, x):
            result = origin_gating(_self, x)
            for active_adapter in self.active_adapters:
                if active_adapter not in self.lora_A.keys():
                    continue
                lora_A = self.lora_A[active_adapter]
                lora_B = self.lora_B[active_adapter]
                dropout = self.lora_dropout[active_adapter]
                scaling = self.scaling[active_adapter]
                x = x.to(result.dtype)

                lora_result = F.linear(dropout(x), lora_A.weight.to(result.dtype))
                if isinstance(lora_result, tuple):
                    lora_result = lora_result[0]
                lora_result = F.linear(lora_result, lora_B.weight.to(result.dtype))
                if isinstance(lora_result, tuple):
                    lora_result = lora_result[0]
                lora_result = lora_result * scaling

                result = result + lora_result
            return result

        self.base_layer.__class__.gating = gating
        try:
            yield
        finally:
            self.base_layer.__class__.gating = origin_gating

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any):
        previous_dtype = x.dtype
        if self.disable_adapters and self.merged:
            self.unmerge()

        if isinstance(self.base_layer, TELayerNormColumnParallelLinear):
            if self.disable_adapters or self.merged:
                self.base_layer.return_layernorm_output = False
                result, bias = self.base_layer(x, *args, **kwargs)
            else:
                if is_torch_npu_available():
                    result, bias, x = _forward_npu_layernorm_column(self.base_layer, x, args, kwargs)
                else:
                    self.base_layer.return_layernorm_output = True
                    (result, x), bias = self.base_layer(x, *args, **kwargs)
        elif isinstance(self.base_layer, TEGroupedLinear):
            result, bias = forward_te_grouped_linear(self.base_layer, x, *args, allow_trainable_wgrad=False, **kwargs)
        elif isinstance(self.base_layer, (TELinear, ColumnParallelLinear, RowParallelLinear)):
            result, bias = self.base_layer(x, *args, **kwargs)
        elif isinstance(self.base_layer, TopKRouter):
            with self._patch_router_gating():
                result, bias = self.base_layer(x, *args, **kwargs)
        else:
            raise ValueError(f'Unsupported base layer type: {type(self.base_layer)}')
        if not isinstance(self.base_layer, TopKRouter) and not self.disable_adapters and not self.merged:
            for active_adapter in self.active_adapters:
                if active_adapter not in self.lora_A.keys():
                    continue
                lora_A = self.lora_A[active_adapter]
                lora_B = self.lora_B[active_adapter]
                dropout = self.lora_dropout[active_adapter]
                scaling = self.scaling[active_adapter]
                dtype = lora_A.weight0.dtype if isinstance(lora_A, (TEGroupedLinear,
                                                                    NpuGroupedLoraLinear)) else lora_A.weight.dtype
                x = x.to(dtype)

                # LoRA A/B run in BF16 outside TE quantization; a quantized GEMM rejects BF16 adapters.
                quant_enabled = (
                    getattr(self.config, 'fp8', None) or getattr(self.config, 'fp4', None)
                    or getattr(self.config, 'fp8_param', False) or getattr(self.config, 'fp4_param', False))
                fp8_context = (
                    transformer_engine.pytorch.fp8_autocast(enabled=False) if quant_enabled else nullcontext())
                with fp8_context:
                    if isinstance(lora_A, TEGroupedLinear):
                        lora_result = forward_te_grouped_linear(
                            lora_A, dropout(x), *args, allow_trainable_wgrad=True, **kwargs)
                    elif isinstance(lora_A, NpuGroupedLoraLinear):
                        lora_result = lora_A(dropout(x), *args, **kwargs)
                    else:
                        lora_result = lora_A(dropout(x))
                    if isinstance(lora_result, tuple):
                        lora_result = lora_result[0]
                    if isinstance(lora_B, TEGroupedLinear):
                        lora_result = forward_te_grouped_linear(
                            lora_B, lora_result, *args, allow_trainable_wgrad=True, **kwargs)
                    elif isinstance(lora_B, NpuGroupedLoraLinear):
                        lora_result = lora_B(lora_result, *args, **kwargs)
                    else:
                        lora_result = lora_B(lora_result)
                if isinstance(lora_result, tuple):
                    lora_result = lora_result[0]
                lora_result = lora_result * scaling
                result = result + lora_result

        result = result.to(previous_dtype)
        return result, bias

    def sharded_state_dict(
            self,
            prefix: str = '',
            sharded_offsets: Tuple[Tuple[int, int, int]] = (),
            metadata: Optional[dict] = None,
    ) -> ShardedStateDict:
        sharded_state_dict = tuners_sharded_state_dict(self, prefix, sharded_offsets, metadata)
        if prefix.endswith('linear_fc1.'):
            if isinstance(self.base_layer, TEGroupedLinear) and self.config.gated_linear_unit:
                num_global_experts = (parallel_state.get_expert_model_parallel_world_size() * self.base_layer.num_gemms)
                local_expert_indices_offset = (
                    parallel_state.get_expert_model_parallel_rank() * self.base_layer.num_gemms)
                ep_axis = len(sharded_offsets)
                for i in range(self.base_layer.num_gemms):
                    new_sharded_offsets = (
                        *sharded_offsets,
                        (ep_axis, local_expert_indices_offset + i, num_global_experts),
                    )
                    for k in (f'{prefix}base_layer.weight{i}', f'{prefix}base_layer.bias{i}'):
                        if k in sharded_state_dict:
                            sharded_state_dict[k] = apply_swiglu_sharded_factory(sharded_state_dict[k],
                                                                                 new_sharded_offsets)
            else:
                for k, _v in sharded_state_dict.items():
                    if k in [f'{prefix}base_layer.weight', f'{prefix}base_layer.bias']:
                        sharded_state_dict[k] = apply_swiglu_sharded_factory(sharded_state_dict[k], sharded_offsets)
        return sharded_state_dict

    def get_delta_weights(self, adapter) -> List[torch.Tensor]:
        """
        Compute the delta weight for the given adapter.

        Args:
            adapter (str):
                The name of the adapter for which the delta weight should be computed.
        """
        lora_A = self.lora_A[adapter]
        lora_B = self.lora_B[adapter]
        if self.is_grouped:
            weight_A = [getattr(lora_A, f'weight{i}') for i in range(lora_A.num_gemms)]
            weight_B = [getattr(lora_B, f'weight{i}') for i in range(lora_B.num_gemms)]
        else:
            weight_A = [self.lora_A[adapter].weight]
            weight_B = [self.lora_B[adapter].weight]
        output_tensor = []
        assert len(weight_A) == len(weight_B)
        for i in range(len(weight_B)):
            output_tensor.append(transpose(weight_B[i] @ weight_A[i], self.fan_in_fan_out) * self.scaling[adapter])

        return output_tensor

    def merge(self, safe_merge: bool = False, adapter_names: Optional[list[str]] = None) -> None:
        """
        Merge the active adapter weights into the base weights

        Args:
            safe_merge (`bool`, *optional*):
                If True, the merge operation will be performed in a copy of the original weights and check for NaNs
                before merging the weights. This is useful if you want to check if the merge operation will produce
                NaNs. Defaults to `False`.
            adapter_names (`list[str]`, *optional*):
                The list of adapter names that should be merged. If None, all active adapters will be merged. Defaults
                to `None`.
        """
        adapter_names = check_adapters_to_merge(self, adapter_names)
        if not adapter_names:
            # no adapter to merge
            return

        base_layer = self.get_base_layer()
        origin_device = base_layer.weight0.device if self.is_grouped else base_layer.weight.device
        if origin_device.type == 'cpu':
            self.to(device=get_current_device())
        for active_adapter in adapter_names:
            if active_adapter in self.lora_A.keys():
                if self.is_grouped:
                    orig_weights = [getattr(base_layer, f'weight{i}') for i in range(base_layer.num_gemms)]
                else:
                    orig_weights = [base_layer.weight]
                if safe_merge:
                    # Note that safe_merge will be slower than the normal merge
                    # because of the copy operation.
                    orig_weights = [weight.data.clone() for weight in orig_weights]
                    delta_weights = self.get_delta_weights(active_adapter)
                    for orig_weight, delta_weight in zip(orig_weights, delta_weights):
                        orig_weight.data += delta_weight
                    if not all(torch.isfinite(orig_weights[i]).all() for i in range(len(orig_weights))):
                        raise ValueError(
                            f'NaNs detected in the merged weights. The adapter {active_adapter} seems to be broken')
                    if self.is_grouped:
                        for i in range(base_layer.num_gemms):
                            weight = getattr(base_layer, f'weight{i}')
                            weight.data = orig_weights[i]
                    else:
                        base_layer.weight.data = orig_weights[0]
                else:
                    delta_weights = self.get_delta_weights(active_adapter)
                    for orig_weight, delta_weight in zip(orig_weights, delta_weights):
                        orig_weight.data += delta_weight
                self.merged_adapters.append(active_adapter)
        if origin_device.type == 'cpu':
            self.to(device=origin_device)

    def unmerge(self) -> None:
        """
        Unmerge all merged adapter weights from the base weights.

        This method reverses the merge operation by subtracting the LoRA delta weights
        from the base layer weights, restoring the original base weights.
        """
        if not self.merged:
            # No adapters to unmerge
            return

        base_layer = self.get_base_layer()
        origin_device = base_layer.weight0.device if self.is_grouped else base_layer.weight.device
        if origin_device.type == 'cpu':
            self.to(device=get_current_device())

        for active_adapter in self.merged_adapters:
            if active_adapter in self.lora_A.keys():
                if self.is_grouped:
                    orig_weights = [getattr(base_layer, f'weight{i}') for i in range(base_layer.num_gemms)]
                else:
                    orig_weights = [base_layer.weight]

                delta_weights = self.get_delta_weights(active_adapter)
                for orig_weight, delta_weight in zip(orig_weights, delta_weights):
                    # Subtract the delta weight to unmerge
                    orig_weight.data -= delta_weight

        # Clear the merged adapters list
        self.merged_adapters = []

        if origin_device.type == 'cpu':
            self.to(device=origin_device)
