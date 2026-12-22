# Copyright (c) ModelScope Contributors. All rights reserved.
from megatron.core.extensions.transformer_engine import TEGroupedLinear, TELayerNormColumnParallelLinear, TELinear
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.router import TopKRouter
from peft import LoraModel
from peft.tuners.lora import Linear as LoraLinear
from peft.tuners.lora import model
from peft.tuners.tuners_utils import BaseTunerLayer
from torch import nn
from transformers.utils import is_torch_npu_available
from typing import Optional

from mcore_bridge.utils import patch_deepcopy

from .lora import LoraParallelLinear


def dispatch_megatron(
    target: nn.Module,
    adapter_name: str,
    lora_config=None,
    config=None,
    **kwargs,
) -> Optional[nn.Module]:
    # peft >= 0.19 passes the LoraConfig as config= (older versions: lora_config=).
    # Forward its fields to the layer constructor; explicit kwargs win so that the
    # per-target r/lora_alpha resolved from rank_pattern/alpha_pattern are kept.
    if config is None:
        config = lora_config
    if config is not None:
        for field in ('r', 'lora_alpha', 'lora_dropout', 'fan_in_fan_out', 'init_lora_weights', 'use_rslora',
                      'use_dora', 'lora_bias'):
            if field not in kwargs and hasattr(config, field):
                kwargs[field] = getattr(config, field)
    new_module = None

    if isinstance(target, BaseTunerLayer):
        target_base_layer = target.get_base_layer()
    else:
        target_base_layer = target

    linear_cls = (TELayerNormColumnParallelLinear, TELinear, TEGroupedLinear, TopKRouter)
    if is_torch_npu_available():
        # MindSpeed uses native mcore classes for TE parallel linears.
        linear_cls += (ColumnParallelLinear, RowParallelLinear)
    if isinstance(target_base_layer, linear_cls):
        lora_cls = getattr(target_base_layer, 'lora_cls', LoraParallelLinear)
        new_module = lora_cls(base_layer=target, adapter_name=adapter_name, **kwargs)

    return new_module


model.dispatch_megatron = dispatch_megatron


def _patch_lora_model():
    if hasattr(LoraModel, '_mcore_patched'):
        return

    __origin_init__ = LoraModel.__init__

    def __new_init__(self, *args, **kwargs):
        with patch_deepcopy():
            __origin_init__(self, *args, **kwargs)
        if not isinstance(self.model, MegatronModule):
            return
        for name, m in self.model.named_modules():
            if isinstance(m, TopKRouter) and m.enable_expert_bias and '.modules_to_save.' not in name:
                # Ordinary adapters omit expert bias; only explicitly saved router copies may update it.
                m.frozen_expert_bias = True
                m.local_tokens_per_expert.zero_()
            if isinstance(m, LoraLinear):
                assert not isinstance(m, LoraParallelLinear)
                for p in m.parameters():
                    if p.requires_grad:
                        p.average_gradients_across_tp_domain = True

    LoraModel.__init__ = __new_init__
    LoraModel._mcore_patched = True


_patch_lora_model()
