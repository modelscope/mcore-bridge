# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import math
import os
import re
import torch
import torch.distributed as dist
import torch.nn.functional as F
from contextlib import contextmanager
from megatron.core import mpu
from megatron.core.utils import unwrap_model
from peft import PeftModel
from peft.utils import ModulesToSaveWrapper
from torch.distributed.tensor import DTensor
from tqdm import tqdm
from transformers import PreTrainedModel
from transformers.utils import ContextManagers
from typing import Callable, Dict, List, Optional, Set, Union

from mcore_bridge.config import ModelConfig
from mcore_bridge.tuners import LoraParallelLinear
from mcore_bridge.utils import (Fp8Dequantizer, MxFp4Dequantizer, PackedDequantizer, SafetensorLazyLoader,
                                StreamingSafetensorSaver, deep_getattr, gc_collect, get_logger, is_master)
from mcore_bridge.utils.constants import EXPORT_CHUNK_BYTES
from mcore_bridge.utils.moe_lora_layout import (fuse_packed_expert_lora, has_fused_expert_lora, peft_mount_scope,
                                                split_fused_expert_lora)
from mcore_bridge.utils.safetensors import LazyTensor

logger = get_logger()

EP_PP_SIZE = None
EP_PP_GROUP = None
EP_PP_RANK = None


def _adapter_target_parameters(adapter_dir: str):
    """The parameter targets an adapter file declares; a lone fused expert pair carries no key marker
    that identifies its projection, so the declaration is the only authority."""
    path = os.path.join(adapter_dir, 'adapter_config.json')
    if not os.path.isfile(path):
        return None
    with open(path, encoding='utf-8') as handle:
        return json.load(handle).get('target_parameters')


class GPTBridge:
    _include_module_names = None
    fp8_block_size = 128
    # Bound the per-collective GPU buffer when a full gathered tensor is
    # streamed to CPU (checkpoint save / CPU-offloaded weight sync).
    export_chunk_bytes = EXPORT_CHUNK_BYTES
    hf_layers_prefix = 'model.layers'
    hf_mtp_prefix = 'model.layers'
    hf_embed_key = 'model.embed_tokens.weight'
    hf_final_layernorm_key = 'model.norm.weight'
    hf_mtp_final_layernorm_key = 'shared_head.norm.weight'
    hf_lm_head_key = 'lm_head.weight'
    hf_score_key = 'score.weight'
    hf_state_dict_mapping = {}
    # HF Keys
    hf_q_norm_key = 'q_norm.weight'
    hf_k_norm_key = 'k_norm.weight'
    hf_o_proj_key = 'o_proj'
    hf_attn_prefix = 'self_attn'
    hf_mlp_prefix = 'mlp'
    hf_input_layernorm_key = 'input_layernorm.weight'
    hf_post_attention_layernorm_key = 'post_attention_layernorm.weight'
    hf_gate_key = 'gate.weight'
    hf_shared_expert_key = None
    hf_expert_bias_key = 'gate.e_score_correction_bias'
    additional_dim0_keys = set()
    additional_dim1_keys = set()
    _support_hf_grouped_lora = True
    _only_master_rank = False
    _last_broadcast_dtype = None

    def __deepcopy__(self, memo):
        # Bridges hold process groups; per-layer config copies must share, not copy, them.
        memo[id(self)] = self
        return self

    def __init__(self, config: ModelConfig):
        self.config = config
        self._disable_tqdm = False
        self._target_device = None
        self._only_master_rank = False
        self._last_broadcast_dtype = None
        self._peft_target_modules = set()
        self._peft_modules_to_save = set()
        self._fp8_skip_modules = set()
        self._peft_format = False
        self._adapter_name = 'default'
        self._is_saving = False
        self._source_model_dir = None
        self.model_type = config.hf_model_type
        self.llm_model_type = config.llm_model_type
        self.is_multimodal = config.is_multimodal
        self.module_mapping = config.model_meta.visual_cls.module_mapping if self.is_multimodal else {}
        self.tp_size = self.config.tensor_model_parallel_size
        self.pp_size = self.config.pipeline_model_parallel_size
        self.etp_size = self.config.expert_tensor_parallel_size
        self.ep_size = self.config.expert_model_parallel_size

        self.tp_group = mpu.get_tensor_model_parallel_group()
        self.pp_group = mpu.get_pipeline_model_parallel_group()
        self.etp_group = mpu.get_expert_tensor_parallel_group()
        self.ep_group = mpu.get_expert_model_parallel_group()
        self.tp_rank = mpu.get_tensor_model_parallel_rank()
        self.pp_rank = mpu.get_pipeline_model_parallel_rank()
        self.etp_rank = mpu.get_expert_tensor_parallel_rank()
        self.ep_rank = mpu.get_expert_model_parallel_rank()

        self._fp8_quantizer = None
        self.mxfp4_quantizer = MxFp4Dequantizer()
        quantization_config = getattr(self.config.hf_config, 'quantization_config', None)
        self.packed_quantizer = None
        if isinstance(quantization_config, dict) and quantization_config.get('quant_method') == 'compressed-tensors':
            self.packed_quantizer = PackedDequantizer(quantization_config)

        dp_size = dist.get_world_size() // self.etp_size // self.ep_size // self.pp_size
        expert_decoder_rank_generator = mpu.RankGenerator(
            tp=self.etp_size,
            ep=self.ep_size,
            dp=dp_size,
            pp=self.pp_size,
            cp=1,
            order='tp-cp-ep-dp-pp',
            rank_offset=0,
        )
        rank = dist.get_rank()
        global EP_PP_GROUP, EP_PP_RANK, EP_PP_SIZE
        if EP_PP_GROUP is None:
            for ranks in expert_decoder_rank_generator.get_ranks('ep-pp'):
                group = mpu.create_group(
                    ranks,
                    group_desc='EP-PP-GROUP',
                )
                if rank in ranks:
                    EP_PP_SIZE = self.ep_size * self.pp_size
                    EP_PP_GROUP = group
                    EP_PP_RANK = dist.get_rank(group)
        self.ep_pp_size = EP_PP_SIZE
        self.ep_pp_group = EP_PP_GROUP
        self.ep_pp_rank = EP_PP_RANK

    def _get_tp_split_dim(self, mg_key: Optional[str]) -> Optional[int]:
        if mg_key is None:
            return
        if '.' not in mg_key:
            if mg_key in {'dt_bias', 'A_log'}:
                return 0
            else:
                return
        # ColumnLinear
        dim0_keys = {
            'word_embeddings',
            'linear_qkv',
            'in_proj',
            'in_proj_qkvz',
            'in_proj_ba',
            'conv1d',
            # mla
            'linear_q_proj',
            'linear_q_up_proj',
            'linear_kv_up_proj',
            # mtp
            'eh_proj',
        } | self.additional_dim0_keys
        if self.config.task_type in {'causal_lm', 'generative_reranker'}:
            dim0_keys.add('output_layer')
        # RowLinear
        dim1_keys = {'out_proj', 'linear_proj', 'linear_fc2'} | self.additional_dim1_keys
        if 'lora_A' not in mg_key and 'lora_B' not in mg_key:
            key, suffix = mg_key.rsplit('.', 2)[-2:]
            if suffix == 'layer_norm_weight':
                return
            elif mg_key == 'core_attention.softmax_offset':
                return 0
            elif key in dim0_keys:
                return 0
            elif key in {'linear_fc1'} | dim1_keys and suffix != 'bias':
                # linear_fc1 shape [2, X, Y]
                return 1
        else:
            mg_key_splited = mg_key.rsplit('.', 3)
            key, lora_name = mg_key_splited[:2]
            if lora_name == 'lora_A':
                if key in dim1_keys:
                    return 1
            elif lora_name == 'lora_B':
                if key in dim0_keys:
                    return 0
                elif key in {'linear_fc1'}:
                    return 1

    def _split_tp(self, hf_weight, tp_dim, is_expert, is_embedding: bool):
        tp_size = self.etp_size if is_expert else self.tp_size
        tp_rank = self.etp_rank if is_expert else self.tp_rank
        if is_embedding:
            padding_size = math.ceil(hf_weight.shape[0] / tp_size) * tp_size - hf_weight.shape[0]
            if padding_size > 0:
                new_size = hf_weight.shape[0] + padding_size
                logger.warning(
                    f'Padding embedding from {hf_weight.shape[0]} to {new_size} (padding size: {padding_size})')
                hf_weight = F.pad(hf_weight, (0, 0, 0, padding_size))
        if tp_dim is not None and tp_size > 1:
            tensor = hf_weight.chunk(tp_size, dim=tp_dim)[tp_rank]
        else:
            tensor = hf_weight
        return tensor

    def _set_weight(
        self,
        mg_param: Union[torch.Tensor, List[torch.Tensor]],
        hf_weight: torch.Tensor,
        mg_key: str,
        offset: float = 0,
        is_expert: bool = False,
        *,
        hf_scale_inv: Optional[torch.Tensor] = None,
    ):
        # tp/etp
        tp_dim = self._get_tp_split_dim(mg_key)
        is_embedding = mg_key in {'embedding.word_embeddings.weight', 'output_layer.weight'}
        tensor = self._split_tp(hf_weight, tp_dim, is_expert, is_embedding=is_embedding)
        del hf_weight
        if not isinstance(mg_param, (list, tuple)):
            mg_param = [mg_param]
        if hf_scale_inv is not None:
            hf_scale_inv = self._split_tp(hf_scale_inv, tp_dim, is_expert, is_embedding=is_embedding)
            hf_scale_inv = hf_scale_inv.chunk(len(mg_param), dim=0)
        if offset:
            assert hf_scale_inv is None, f'mg_key: {mg_key}'
            tensor = tensor + offset
        tensor_list = tensor.chunk(len(mg_param), dim=0)
        for i, param in enumerate(mg_param):
            self._set_param(param, tensor_list[i], None if hf_scale_inv is None else hf_scale_inv[i])

    @staticmethod
    def _copy_into_param(param, tensor):
        """Assign a full tensor to a parameter Megatron-FSDP may hold as an uneven ``DTensor``.

        Cut this rank's chunk out using mcore's chunk metadata: ``DTensor.copy_`` rejects a plain
        tensor and ``distribute_tensor`` would re-split evenly.
        """
        data = param.data
        if isinstance(data, DTensor):
            from megatron.core.distributed.fsdp.src.megatron_fsdp.uneven_dtensor import \
                gather_and_compute_chunk_metadata
            meta = gather_and_compute_chunk_metadata(data)
            chunk = tuple(slice(o, o + s) for o, s in zip(meta.offsets, meta.sizes))
            data.to_local().copy_(tensor[chunk])
        else:
            data.copy_(tensor)

    def _set_param(self, param, tensor, hf_scale_inv):
        tensor = tensor.reshape(*param.shape)
        if self._is_nvfp4_param(param):
            # An NVFP4 param never has an hf_scale_inv to pair with: HF stores no NVFP4 layout, so
            # the incoming weight is always high precision and TE quantizes it on assignment.
            assert hf_scale_inv is None, 'NVFP4 parameters cannot be loaded from a quantized HF weight'
            param.data.copy_(tensor)
            # Refresh the stashed high-precision copy too: the distributed optimizer builds its FP32
            # master weights from it. The stash only exists when grad was enabled at build time.
            if hasattr(param, '_high_precision_init_val'):
                param._high_precision_init_val.copy_(tensor)
        elif self._is_fp8_param(param):
            if hf_scale_inv is not None and self._needs_fp8_requantization(param.device, hf_scale_inv):
                # Decode with the original scales before TE chooses new codes and scales together.
                tensor = Fp8Dequantizer().convert(tensor.to(param.device), hf_scale_inv.to(param.device))
                hf_scale_inv = None
            if hf_scale_inv is None:
                param.data.copy_(tensor)
                init_val = getattr(param, '_high_precision_init_val', None)
                if init_val is not None:
                    # Cast before copying the decoded weight back to the CPU optimizer stash.
                    init_val.copy_(tensor.to(init_val.dtype))
            else:
                tensor = tensor.view(torch.uint8)
                param._rowwise_data.data.copy_(tensor)
                self._copy_scale_inv(param, hf_scale_inv)
                # Regenerate columnwise data in-place from freshly-loaded rowwise data
                if hasattr(param, '_create_columnwise') and param._columnwise_data is not None:
                    param._create_columnwise()
                if hasattr(param, 'get_high_precision_init_val'):
                    del param.get_high_precision_init_val
        else:
            if hf_scale_inv is not None:
                fp8_tensor = self.fp8_quantizer.make_empty(tensor.shape)
                fp8_tensor._rowwise_data.copy_(tensor.view(torch.uint8))
                self._copy_scale_inv(fp8_tensor, hf_scale_inv)
                tensor = fp8_tensor
            self._copy_into_param(param, tensor)

    @staticmethod
    def _needs_fp8_requantization(device: torch.device, scale_inv: torch.Tensor) -> bool:
        # TE implements blockwise GEMMs on Blackwell with exponent-only E8M0 scales.
        if device.type != 'cuda' or torch.cuda.get_device_capability(device) < (10, 0):
            return False
        if scale_inv.dtype == getattr(torch, 'float8_e8m0fnu', None):
            return False
        # frexp represents the smallest E8M0 scale (2**-127) as 0.5 * 2**-126.
        mantissa, exponent = torch.frexp(scale_inv.float())
        return not torch.all((mantissa == 0.5) & (exponent >= -126))

    @staticmethod
    def _copy_scale_inv(tensor, scale_inv):
        scale_inv = scale_inv.reshape(-1, scale_inv.shape[-1])
        if scale_inv.shape[-1] < tensor._rowwise_scale_inv.shape[-1]:
            # CUDA cannot concatenate strided E8M0 scales from a TP split.
            scale_inv = scale_inv.to(tensor._rowwise_scale_inv.dtype)
            scale_inv = torch.concat([
                scale_inv,
                scale_inv.new_zeros((scale_inv.shape[0], tensor._rowwise_scale_inv.shape[-1] - scale_inv.shape[1]))
            ],
                                     dim=-1)
        tensor._rowwise_scale_inv.data.copy_(scale_inv)

    @property
    def fp8_quantizer(self):
        if self._fp8_quantizer is None:
            from transformer_engine.pytorch import Float8BlockQuantizer
            from transformer_engine_torch import DType as TE_DType
            self._fp8_quantizer = Float8BlockQuantizer(TE_DType.kFloat8E4M3, rowwise=True, columnwise=True)
        return self._fp8_quantizer

    @staticmethod
    def _is_fp8_param(param):
        try:
            from transformer_engine.pytorch import Float8BlockwiseQTensor
            return isinstance(param, Float8BlockwiseQTensor)
        except ImportError:
            return False

    def _reduce_lora_flag(self, is_lora: bool, is_expert: bool = False) -> bool:
        if not self._peft_format:
            return False
        is_lora = torch.tensor([is_lora], dtype=torch.bool, device='cuda')
        if is_expert and self.ep_pp_size > 1:
            dist.all_reduce(is_lora, group=self.ep_pp_group)
        elif not is_expert and self.pp_size > 1:
            dist.all_reduce(is_lora, group=self.pp_group)
        return bool(is_lora.item())

    def _store_ep_shard(self, hf_state_dict, key: str, shard: torch.Tensor, ep_rank: int):
        """Write one EP shard into its slot of the layer tensor, allocated on first use.

        ``torch.concat`` cannot grow in place, so accumulating shards re-copies every earlier
        one each round; slots make it one copy per shard.
        """
        rows = shard.shape[0]
        slot = hf_state_dict.get(key)
        if slot is None:
            slot = hf_state_dict[key] = shard.new_empty((rows * self.ep_size, *shard.shape[1:]))
        assert slot.shape[1:] == shard.shape[1:], f'{key}: EP shards disagree on shape {shard.shape}'
        slot[ep_rank * rows:(ep_rank + 1) * rows].copy_(shard)

    def _expert_export_mode(self, to_mcore: bool, is_mtp: bool):
        """Pick the one-shot expert export that can build this layer, else ``None``.

        ``'ungrouped'`` slices the gathered buffer (one HF key per expert); ``'grouped'`` converts
        each rank's own shard first, then gathers into the grouped HF layout. Excluded: FP8 /
        NVFP4 packed params, PEFT deltas, CPU export, MTP layers, and expert bias with ETP>1
        (Megatron rejects that combination at config time).
        """
        if to_mcore or is_mtp or self._peft_format or self._target_device is not None:
            return None
        # fp4_param is absent on older megatron builds. NVFP4 experts must be dequantized per
        # shard inside _get_weight first, and this path reads the packed parameters directly.
        if (self.config.num_moe_experts is None or self.config.fp8_param or getattr(self.config, 'fp4_param', False)):
            return None
        if self.config.add_bias_linear and self.etp_size > 1:
            # Megatron rejects this combination at config time ("Bias in Moe is only supported
            # when ETP==1"); kept so the gate stays explicit if that ever changes.
            return None
        hf_grouped, is_gate_up = self._get_hf_experts_attr(is_mtp)
        if hf_grouped and is_gate_up:
            return 'grouped'
        if not hf_grouped and not is_gate_up and not self.config.add_bias_linear:
            return 'ungrouped'
        return None

    def _experts_are_fsdp_sharded(self, mg_experts) -> bool:
        """Whether the expert weights are Megatron-FSDP ``DTensor`` shards."""
        weight0 = getattr(getattr(mg_experts, 'linear_fc1', None), 'weight0', None)
        return weight0 is not None and isinstance(weight0.data, DTensor)

    def _export_experts_ungrouped(self, mg_experts):
        """Export all routed experts with one collective and no per-expert copy.

        Megatron keeps each local expert in its own parameter, so the local concat is
        unavoidable; everything after the gather is a view into the layer buffer.
        """
        num_experts = self.config.num_moe_experts
        fc1 = self._share_experts_across_pp(self._gather_expert_tensor(mg_experts, 'linear_fc1'))
        fc2 = self._share_experts_across_pp(self._gather_expert_tensor(mg_experts, 'linear_fc2'))
        assert fc1 is not None and fc2 is not None, 'the owning stage must hold the layer when pp=1'
        if self._only_master_rank and not is_master():
            return {}
        fc1 = fc1.view(num_experts, 2, -1, fc1.shape[-1])
        fc2 = fc2.view(num_experts, -1, fc2.shape[-1])
        out = {}
        for expert in range(num_experts):
            out[f'experts.{expert}.gate_proj.weight'] = fc1[expert, 0]
            out[f'experts.{expert}.up_proj.weight'] = fc1[expert, 1]
            out[f'experts.{expert}.down_proj.weight'] = fc2[expert]
        return out

    def _export_experts_grouped(self, mg_experts):
        """Export the grouped HF expert tensors; each rank converts its own shard first."""
        out = {
            'experts.gate_up_proj':
            self._share_experts_across_pp(self._gather_expert_tensor(mg_experts, 'linear_fc1', grouped=True)),
            'experts.down_proj':
            self._share_experts_across_pp(self._gather_expert_tensor(mg_experts, 'linear_fc2', grouped=True)),
        }
        if self.config.add_bias_linear:
            out['experts.gate_up_proj_bias'] = self._share_experts_across_pp(
                self._gather_expert_bias(mg_experts, 'linear_fc1', gate_up=True))
            out['experts.down_proj_bias'] = self._share_experts_across_pp(
                self._gather_expert_bias(mg_experts, 'linear_fc2', gate_up=False))
        assert all(value is not None for value in out.values()), 'the owning stage must hold the layer when pp=1'
        if self._only_master_rank and not is_master():
            return {}
        return out

    def _gather_expert_tensor(self, mg_experts, mg_key: str, grouped: bool = False):
        """All experts of one linear, gathered across ETP then EP.

        Returns ``None`` on a pipeline stage that does not own the layer; the caller then
        receives the owning stage's tensor. ``grouped`` applies the HF layout conversion
        (transpose, gpt_oss gate/up interleave) before the EP gather, so the gather output is
        the final tensor rather than a full-size intermediate.
        """
        if mg_experts is None:
            return None
        num_local = self.config.num_moe_experts // self.ep_size
        linear = getattr(mg_experts, mg_key)
        if isinstance(linear, LoraParallelLinear):
            linear = linear.base_layer
        weight0 = linear.weight0
        is_nvfp4 = getattr(self, '_is_nvfp4_param', None)  # defined only on the NVFP4 branch
        assert not (self._is_fp8_param(weight0) or (is_nvfp4 is not None and is_nvfp4(weight0))), \
            f'{mg_key}: packed expert params need the legacy path'
        local = torch.concat([getattr(linear, f'weight{i}').data for i in range(num_local)], dim=0)
        if self.etp_size > 1:
            if mg_key == 'linear_fc1':
                local = local.view(2 * num_local, -1, local.shape[-1])
            local = self._all_gather_tp(local, 1, is_expert=True)
        local = local.view(num_local, -1, local.shape[-1])
        if grouped:
            if self._get_need_transpose():
                local = local.transpose(1, 2)
            local = local.contiguous()
            if self.llm_model_type == 'gpt_oss' and mg_key == 'linear_fc1':
                local = self._interleave_gate_up(local)
        if self.ep_size == 1:
            return local
        gathered = local.new_empty((self.config.num_moe_experts, *local.shape[1:]))
        dist.all_gather_into_tensor(gathered, local, group=self.ep_group)
        return gathered

    def _gather_expert_bias(self, mg_experts, mg_key: str, gate_up: bool):
        """Expert bias counterpart of ``_gather_expert_tensor`` (ETP-sharded bias is excluded)."""
        if mg_experts is None:
            return None
        num_local = self.config.num_moe_experts // self.ep_size
        linear = getattr(mg_experts, mg_key)
        if isinstance(linear, LoraParallelLinear):
            linear = linear.base_layer
        local = torch.concat([getattr(linear, f'bias{i}').data for i in range(num_local)], dim=0)
        local = local.view(num_local, -1)
        if gate_up and self.llm_model_type == 'gpt_oss':
            local = self._interleave_gate_up(local)
        if self.ep_size == 1:
            return local
        gathered = local.new_empty((self.config.num_moe_experts, *local.shape[1:]))
        dist.all_gather_into_tensor(gathered, local, group=self.ep_group)
        return gathered

    def _share_experts_across_pp(self, tensor):
        """Ship the owning stage's expert tensor to the rest (every rank yields every layer)."""
        if self.pp_size == 1:
            return tensor
        return self._broadcast_ep_pp(tensor, is_expert=False)

    @staticmethod
    def _interleave_gate_up(tensor: torch.Tensor) -> torch.Tensor:
        """Turn stacked ``[gate; up]`` into the alternating layout gpt_oss checkpoints use."""
        gate, up = tensor.chunk(2, dim=-1)
        out = torch.empty_like(tensor)
        out[..., ::2] = gate
        out[..., 1::2] = up
        return out

    @staticmethod
    def _is_nvfp4_param(param):
        """Whether a parameter is stored as TE NVFP4 (i.e. the model was built with fp4_param=True)."""
        from megatron.core.fp4_utils import is_nvfp4tensor
        return is_nvfp4tensor(param)

    @staticmethod
    def _dequantize_nvfp4(tensor):
        """NVFP4 parameter -> a plain high-precision tensor.

        HF has no NVFP4 checkpoint layout, so the export contract is to dequantize.
        """
        from megatron.core.fp4_utils import dequantize_fp4_tensor
        return dequantize_fp4_tensor(tensor)

    def _set_module(self, mg_module, hf_state_dict, hf_prefix: str, to_mcore: bool):
        if to_mcore:
            if mg_module is None:
                return {}
            hf_state_dict = {k: v.load() for k, v in self._remove_prefix(hf_state_dict, hf_prefix).items()}
            if self._peft_format:
                new_state_dict = {}
                for k, v in hf_state_dict.items():
                    k = k.replace('.lora_A.', f'.lora_A.{self._adapter_name}.')
                    k = k.replace('.lora_B.', f'.lora_B.{self._adapter_name}.')
                    k = k.replace('.modules_to_save.', f'.modules_to_save.{self._adapter_name}.')
                    new_state_dict[k] = v
                hf_state_dict = new_state_dict
            incompatible_keys = mg_module.load_state_dict(hf_state_dict, strict=False)
            missing_keys = incompatible_keys.missing_keys
            if self._peft_format:
                # In multi-LoRA mode only the current adapter slot is saved/loaded; other idle
                # slots are absent from the checkpoint by design -- only validate the active one.
                missing_keys = [
                    k for k in incompatible_keys.missing_keys if
                    ('.lora_A.' in k or '.lora_B.' in k or '.modules_to_save.' in k) and f'.{self._adapter_name}.' in k
                ]
            assert len(missing_keys) == 0, f'incompatible_keys.missing_keys: {missing_keys}'
            return {}
        else:
            hf_state_dict = None if mg_module is None else mg_module.state_dict()
            if hf_state_dict is not None:
                new_state_dict = {}
                for k, v in hf_state_dict.items():
                    if self._peft_format:
                        # Without adding a leading '.' here (e.g., '.lora_A.'),
                        # we avoid the case where mg_module itself is a linear layer (such as proj1).
                        if ('lora_A.' in k or 'lora_B.' in k
                                or 'modules_to_save.' in k) and f'.{self._adapter_name}.' in k:
                            k = k.replace(f'.{self._adapter_name}.', '.')
                            new_state_dict[k] = v
                            if 'lora_A.' in k or 'lora_B.' in k:
                                parts = k.rsplit('.lora_', 1)
                                name = parts[0].rsplit('.')[-1] if len(parts) > 1 else hf_prefix.rstrip('.').rsplit(
                                    '.')[-1]
                                if name:
                                    self._peft_target_modules.add(name)
                            else:
                                parts = k.rsplit('.modules_to_save.', 1)
                                name = parts[0].rsplit('.')[-1] if len(parts) > 1 else hf_prefix.rstrip('.').rsplit(
                                    '.')[-1]
                                if name:
                                    self._peft_modules_to_save.add(name)
                    else:
                        if 'lora_A.' in k or 'lora_B.' in k or 'original_module.' in k:
                            continue
                        if 'modules_to_save.' in k and f'modules_to_save.{self._adapter_name}.' not in k:
                            continue
                        k = k.replace('base_layer.', '')
                        k = k.replace(f'modules_to_save.{self._adapter_name}.', '')
                        new_state_dict[k] = v
                hf_state_dict = new_state_dict
            if self.pp_size > 1:
                src_rank = torch.tensor([0 if hf_state_dict is None else self.pp_rank],
                                        dtype=torch.int64,
                                        device='cuda')
                dist.all_reduce(src_rank, group=self.pp_group)
                src_rank = dist.get_global_rank(self.pp_group, src_rank.item())
                meta_data = [None] if hf_state_dict is None else [list(hf_state_dict.keys())]
                dist.broadcast_object_list(meta_data, src=src_rank, group=self.pp_group)
                if meta_data[0] is None:
                    return {}
                hf_state_dict = hf_state_dict or {k: None for k in meta_data[0]}
                for k, v in hf_state_dict.items():
                    v, _ = self._get_weight(v, None)
                    hf_state_dict[k] = v
                if not self._keep_export():
                    return {}
            elif hf_state_dict is None or not self._keep_export():
                return {}
            else:
                if self._target_device is not None:
                    for k, v in hf_state_dict.items():
                        hf_state_dict[k] = v.to(self._target_device)
            return self._add_prefix(hf_state_dict, hf_prefix)

    def _keep_export(self) -> bool:
        return not self._only_master_rank or is_master()

    def _keep_tp_gather(self, is_expert: bool) -> bool:
        """Whether this rank must retain TP/ETP-gathered tensors during CPU export.

        Invariant across all members of a given `pp_group` / `ep_pp_group`: true on
        export-keeping ranks and on the PP / EP-PP lane containing global rank 0.
        """
        if self._keep_export():
            return True
        pp_size = self.ep_pp_size if is_expert else self.pp_size
        if pp_size <= 1 or not dist.is_initialized():
            return False
        pp_group = self.ep_pp_group if is_expert else self.pp_group
        return pp_group is None or 0 in dist.get_process_group_ranks(pp_group)

    def _stream_to_cpu(self) -> bool:
        """Whether large gathers/broadcasts should be chunked straight into host memory (CPU export).

        The decision only depends on group-identical properties so every rank runs the same
        collective sequence; ranks that do not keep the export skip host allocation and return `None`."""
        return self._target_device == 'cpu'

    def _chunk_rows(self, shape, elem_size: int) -> int:
        """Rows (along dim0) per broadcast/gather chunk, ~export_chunk_bytes."""
        inner = 1
        for s in shape[1:]:
            inner *= s
        rows = max(1, self.export_chunk_bytes // max(1, inner * elem_size))
        return max(1, min(rows, shape[0]))

    def _chunked_all_gather_tp(self, tensor, tp_dim: int, tp_group, tp_size: int, keep: bool = True):
        """All-gather `tensor` along tp_dim, assembling the result in host memory chunk by chunk.
        The chunk count derives from the local shape (identical on every rank), keeping collectives in sync.
        When `keep=False`, the rank still joins every collective and returns `None`."""
        dim_size = tensor.shape[tp_dim]
        chunk_bytes = max(1, self.export_chunk_bytes // tp_size)
        inner_rows = max(1, chunk_bytes // max(1, tensor.numel() // dim_size * tensor.element_size()))
        out_shape = list(tensor.shape)
        out_shape[tp_dim] = dim_size * tp_size
        output = torch.empty(out_shape, dtype=tensor.dtype, device='cpu') if keep else None
        gathered = None
        for start in range(0, dim_size, inner_rows):
            end = min(dim_size, start + inner_rows)
            local = tensor.narrow(tp_dim, start, end - start).contiguous()
            if gathered is None or gathered[0].shape[tp_dim] != end - start:
                gathered = [torch.empty_like(local) for _ in range(tp_size)]
            dist.all_gather(gathered, local, group=tp_group)
            del local
            if output is not None:
                for j in range(tp_size):
                    dst = tuple(
                        slice(j * dim_size + start, j * dim_size + end) if ax == tp_dim else slice(None)
                        for ax in range(tensor.ndim))
                    output[dst] = gathered[j].cpu()
        del gathered
        return output

    def _all_gather_tp(self, tensor, tp_dim, is_expert):
        tensor = None if tensor is None else tensor.to('cuda')
        tp_size = self.etp_size if is_expert else self.tp_size
        tp_group = self.etp_group if is_expert else self.tp_group
        keep = not self._stream_to_cpu() or self._keep_tp_gather(is_expert)
        if tensor is not None and tp_dim is not None and tp_size > 1:
            if self._stream_to_cpu() and tensor.numel() * tensor.element_size() > self.export_chunk_bytes:
                return self._chunked_all_gather_tp(tensor, tp_dim, tp_group, tp_size, keep=keep)
            if tp_dim == 0:
                # save memory
                tensor_shape = list(tensor.shape)
                tensor_shape[0] *= tp_size
                output = tensor.new_empty(tensor_shape)
                dist.all_gather_into_tensor(
                    output,
                    tensor,
                    group=tp_group,
                )
                tensor = output
            else:
                output = [torch.empty_like(tensor) for _ in range(tp_size)]
                dist.all_gather(
                    output,
                    tensor,
                    group=tp_group,
                )
                tensor = torch.cat(output, dim=tp_dim)
            del output
        if not keep:
            return None
        return tensor

    def _chunked_broadcast_pp(self, tensor, shape, dtype, src_rank: int, pp_group):
        """Chunked pp/ep-pp broadcast streaming into host memory. The holder rank passes `tensor`;
        receivers pass `shape`/`dtype` from the broadcast meta, join every collective, and return
        `None` when not keeping the export. Both sides derive the same chunk count from the meta shape."""
        rows = self._chunk_rows(shape, torch.tensor([], dtype=dtype).element_size())
        if tensor is not None:
            for start in range(0, shape[0], rows):
                end = min(shape[0], start + rows)
                send = tensor[start:end]
                if not send.is_cuda or send.dtype != dtype or not send.is_contiguous():
                    send = send.to(device='cuda', dtype=dtype).contiguous()
                dist.broadcast(send, src=src_rank, group=pp_group)
            return tensor
        output = torch.empty(shape, dtype=dtype, device='cpu') if self._keep_export() else None
        buf = None
        for start in range(0, shape[0], rows):
            end = min(shape[0], start + rows)
            if buf is None or buf.shape[0] != end - start:
                buf = torch.empty([end - start] + list(shape[1:]), device='cuda', dtype=dtype)
            dist.broadcast(buf, src=src_rank, group=pp_group)
            if output is not None:
                output[start:end] = buf.cpu()
        return output

    def _broadcast_ep_pp(self, tensor, is_expert):
        self._last_broadcast_dtype = None if tensor is None else tensor.dtype
        if self._stream_to_cpu() and not self._keep_tp_gather(is_expert):
            self._last_broadcast_dtype = None
            return None
        pp_group = self.ep_pp_group if is_expert else self.pp_group
        pp_size = self.ep_pp_size if is_expert else self.pp_size
        pp_rank = self.ep_pp_rank if is_expert else self.pp_rank
        # pp/ep
        if pp_size > 1:
            src_rank = torch.tensor([0 if tensor is None else pp_rank], dtype=torch.int64, device='cuda')
            dist.all_reduce(src_rank, group=pp_group)
            src_rank = dist.get_global_rank(pp_group, src_rank.item())
            meta_data = torch.zeros(10, dtype=torch.int64, device='cuda')
            # Append NCCL-supported buffer dtypes without renumbering existing metadata.
            dtype_mapping = [
                torch.float64, torch.float32, torch.float16, torch.bfloat16, torch.uint8, torch.int32, torch.int64,
                torch.bool, torch.int8
            ]
            dtype_mapping_r = {v: k for k, v in enumerate(dtype_mapping)}
            if tensor is None:
                dist.broadcast(meta_data, src=src_rank, group=pp_group)
                shape = meta_data[1:1 + meta_data[0]].tolist()
                dtype = dtype_mapping[meta_data[-1].item()]
                self._last_broadcast_dtype = dtype
                numel = math.prod(shape) if shape else 1
                elem_size = torch.empty((), dtype=dtype).element_size()
                if self._stream_to_cpu() and numel * elem_size > self.export_chunk_bytes and len(shape) > 0:
                    tensor = self._chunked_broadcast_pp(None, shape, dtype, src_rank, pp_group)
                else:
                    tensor = torch.empty(shape, device='cuda', dtype=dtype)
                    dist.broadcast(tensor, src=src_rank, group=pp_group)
                    if self._stream_to_cpu() and not self._keep_export():
                        tensor = None
            else:
                meta_data[0] = tensor.ndim
                meta_data[1:1 + tensor.ndim] = torch.tensor(tensor.shape, dtype=torch.int64, device='cuda')
                meta_data[-1] = dtype_mapping_r[tensor.dtype]
                dist.broadcast(meta_data, src=src_rank, group=pp_group)
                if self._stream_to_cpu() and tensor.numel() * tensor.element_size() > (
                        self.export_chunk_bytes) and tensor.ndim > 0:
                    tensor = self._chunked_broadcast_pp(tensor, list(tensor.shape), tensor.dtype, src_rank, pp_group)
                else:
                    dist.broadcast(tensor, src=src_rank, group=pp_group)
                if self._stream_to_cpu() and not self._keep_export():
                    tensor = None
        return tensor

    @staticmethod
    def _whole(tensor: torch.Tensor) -> torch.Tensor:
        """Gather a Megatron-FSDP ``DTensor`` shard into a plain tensor; anything else passes through.

        ``full_tensor`` is collective over the FSDP mesh: every rank must call it for the same keys
        in the same order. Shards can be uneven (flat-buffer alignment), so gather through mcore's
        uneven-aware path rather than torch's even-chunk assumption.
        """
        if not isinstance(tensor, DTensor):
            return tensor
        from megatron.core.distributed.fsdp.src.megatron_fsdp.uneven_dtensor import uneven_dtensor_to_full_tensor
        from torch.distributed.tensor.placement_types import Replicate, Shard, _StridedShard

        if all(isinstance(p, (Shard, _StridedShard, Replicate)) for p in tensor.placements):
            return uneven_dtensor_to_full_tensor(tensor)
        return tensor.full_tensor()

    def _get_weight(
        self,
        mg_weight: Union[torch.Tensor, List[torch.Tensor]],
        mg_key: Optional[str],
        offset: float = 0,
        is_expert: bool = False,
    ):
        # tp/etp
        mg_scale_inv = None
        tensor = mg_weight
        is_scalar = isinstance(tensor, torch.Tensor) and tensor.ndim == 0
        if tensor is not None and not is_scalar:
            if not isinstance(tensor, (list, tuple)):
                tensor = [tensor]
            # Megatron-FSDP hands out DTensor shards: the TP all-gather, the reshape/split layout
            # math and the HF export below are all written for whole tensors, so gather first.
            tensor = [self._whole(t) for t in tensor]
            if self._is_nvfp4_param(tensor[0]):
                # Dequantize per shard before the TP all-gather: NVFP4 packing and block scales are
                # shard-local, and gathering packed bytes would misread them; consumers want a real dtype.
                tensor = [self._dequantize_nvfp4(t) for t in tensor]
            if self._is_fp8_param(tensor[0]):
                mg_scale_inv = [
                    t._rowwise_scale_inv[..., :math.ceil(t._rowwise_data.shape[-1] / self.fp8_block_size)].contiguous()
                    for t in tensor
                ]
                tensor = [t._rowwise_data for t in tensor]
            del mg_weight
            assert isinstance(tensor, (list, tuple)), f'mg_key: {mg_key}'
            # Skip full-size cat copy when single shard (TP==1) to avoid OOM in colocate sync
            tensor = tensor[0] if len(tensor) == 1 else torch.concat(tensor, dim=0)
            if mg_scale_inv is not None:
                mg_scale_inv = mg_scale_inv[0] if len(mg_scale_inv) == 1 else torch.concat(mg_scale_inv, dim=0)
        num_local_experts = self.config.num_moe_experts // self.ep_size if is_expert else 1
        tp_dim = self._get_tp_split_dim(mg_key)
        is_linear_fc1 = (mg_key is not None and mg_key.split('.', 1)[0] == 'linear_fc1' and tp_dim is not None)
        if tensor is not None and is_linear_fc1:
            tensor = tensor.view(num_local_experts * 2, -1, tensor.shape[-1])
            if mg_scale_inv is not None:
                mg_scale_inv = mg_scale_inv.view(num_local_experts * 2, -1, mg_scale_inv.shape[-1])

        local_dtype = None if tensor is None else tensor.dtype
        self._last_broadcast_dtype = None
        tensor = self._all_gather_tp(tensor, tp_dim, is_expert)
        tensor = self._broadcast_ep_pp(tensor, is_expert)
        tensor_dtype = self._last_broadcast_dtype if tensor is None else tensor.dtype
        is_fp8 = mg_scale_inv is not None or local_dtype == torch.uint8 or tensor_dtype == torch.uint8
        if is_fp8:
            mg_scale_inv = self._all_gather_tp(mg_scale_inv, tp_dim, is_expert)
            mg_scale_inv = self._broadcast_ep_pp(mg_scale_inv, is_expert)
        if not self._keep_export():
            return None, None
        if is_fp8:
            if mg_scale_inv is not None and mg_scale_inv.device != tensor.device:
                mg_scale_inv = mg_scale_inv.to(tensor.device)
            tensor = tensor.view(torch.float8_e4m3fn)
        assert tensor is not None, f'mg_key: {mg_key}'
        if offset:
            assert mg_scale_inv is None, f'mg_key: {mg_key}'
            tensor = tensor + offset
        is_embedding = mg_key in {'embedding.word_embeddings.weight', 'output_layer.weight'}
        if is_embedding and self.config.actual_vocab_size < tensor.shape[0]:
            tensor = tensor[:self.config.actual_vocab_size]
        if self._target_device is not None:
            tensor = tensor.to(device=self._target_device)
            if mg_scale_inv is not None:
                mg_scale_inv = mg_scale_inv.to(device=self._target_device)
        if is_expert and tensor is not None:
            if mg_key.endswith('bias'):
                tensor = tensor.view(num_local_experts, -1)
            else:
                tensor = tensor.view(num_local_experts, -1, tensor.shape[-1])
                if mg_scale_inv is not None:
                    mg_scale_inv = mg_scale_inv.view(num_local_experts, -1, mg_scale_inv.shape[-1])
        return tensor, mg_scale_inv

    def _export_module_selected(self, module_key: Optional[str]) -> bool:
        if self._include_module_names is None:
            return True
        if not module_key:
            return False
        return module_key.rsplit('.', 1)[-1] in self._include_module_names

    def _set_state_dict(self,
                        mg_module,
                        mg_key: str,
                        hf_state_dict,
                        hf_key: str,
                        to_mcore: bool,
                        *,
                        offset: float = 0,
                        is_expert: bool = False):
        if '.' in mg_key:
            module_key, param_key = mg_key.rsplit('.', 1)
        else:
            module_key, param_key = None, mg_key
        if not to_mcore and not self._export_module_selected(module_key):
            return
        if '.' in hf_key:
            hf_module_key, hf_param_key = hf_key.rsplit('.', 1)
        else:
            hf_module_key, hf_param_key = None, hf_key
        sub_module = mg_module if module_key is None else deep_getattr(mg_module, module_key)
        is_lora = isinstance(sub_module, LoraParallelLinear)
        is_modules_to_save = isinstance(sub_module, ModulesToSaveWrapper)
        if not to_mcore:
            state = torch.tensor([is_lora, is_modules_to_save], dtype=torch.bool, device='cuda')
            if is_expert and self.ep_pp_size > 1:
                dist.all_reduce(state, group=self.ep_pp_group)
            elif not is_expert and self.pp_size > 1:
                dist.all_reduce(state, group=self.pp_group)
            is_lora, is_modules_to_save = state
        if is_lora and self._peft_format and param_key != 'layer_norm_weight':
            if to_mcore:
                # MultiLora pre-wraps every linear, but only target_modules carry LoRA; a missing
                # lora key means the layer was never a target (peft never touches base weights).
                hf_lora_A_key = f'{hf_module_key}.lora_A.{hf_param_key}'
                hf_lora_B_key = f'{hf_module_key}.lora_B.{hf_param_key}'
                if hf_lora_A_key not in hf_state_dict:
                    return
                lora_A_key = f'{module_key}.lora_A.{self._adapter_name}.{param_key}'
                lora_B_key = f'{module_key}.lora_B.{self._adapter_name}.{param_key}'
                mg_lora_A = deep_getattr(mg_module, f'{lora_A_key}')
                mg_lora_B = deep_getattr(mg_module, f'{lora_B_key}')
                hf_lora_A = hf_state_dict[hf_lora_A_key].load()
                hf_lora_B = hf_state_dict[hf_lora_B_key].load()
                self._set_weight(mg_lora_A, hf_lora_A, lora_A_key, offset, is_expert)
                self._set_weight(mg_lora_B, hf_lora_B, lora_B_key, offset, is_expert)
            else:
                lora_A_key = f'{module_key}.lora_A.{self._adapter_name}.{param_key}'
                lora_B_key = f'{module_key}.lora_B.{self._adapter_name}.{param_key}'
                lora_A_tensor = deep_getattr(mg_module, f'{lora_A_key}.data')
                lora_B_tensor = deep_getattr(mg_module, f'{lora_B_key}.data')
                hf_lora_A_key = f'{hf_module_key}.lora_A.{hf_param_key}'
                hf_lora_B_key = f'{hf_module_key}.lora_B.{hf_param_key}'
                lora_A, _ = self._get_weight(lora_A_tensor, lora_A_key, offset, is_expert)
                lora_B, _ = self._get_weight(lora_B_tensor, lora_B_key, offset, is_expert)
                if lora_A is not None:
                    self._peft_target_modules.add(hf_module_key)
                    hf_state_dict[hf_lora_A_key] = lora_A
                    hf_state_dict[hf_lora_B_key] = lora_B
        elif not self._peft_format or is_modules_to_save:
            if is_lora:
                mg_param = deep_getattr(sub_module, f'base_layer.{param_key}')
            else:
                mg_param = deep_getattr(sub_module, param_key)
            if to_mcore:
                assert mg_param is not None, f'mg_module: {mg_module}, mg_key: {mg_key}'
                hf_weight = hf_state_dict[hf_key].load()
                if hf_weight.shape[0] < self.config.padded_vocab_size and (module_key == 'embedding.word_embeddings'
                                                                           or module_key == 'output_layer'
                                                                           and self.config.task_type != 'seq_cls'):
                    hf_weight = F.pad(hf_weight, (0, 0, 0, self.config.padded_vocab_size - hf_weight.shape[0]))
                hf_scale_inv = None
                if f'{hf_key}_scale_inv' in hf_state_dict:
                    hf_scale_inv = hf_state_dict[f'{hf_key}_scale_inv'].load()
                self._set_weight(mg_param, hf_weight, mg_key, offset, is_expert, hf_scale_inv=hf_scale_inv)
            else:
                if is_modules_to_save:
                    self._peft_modules_to_save.add(hf_module_key)
                weight, scale_inv = self._get_weight(None if mg_param is None else mg_param.data, mg_key, offset,
                                                     is_expert)
                if weight is not None:
                    hf_state_dict[hf_key] = weight
                if scale_inv is not None:
                    hf_state_dict[f'{hf_key}_scale_inv'] = scale_inv

    @staticmethod
    def _remove_prefix(state_dict, prefix: str):
        if not prefix:
            return state_dict
        return {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}

    @staticmethod
    def _add_prefix(state_dict, prefix: str):
        if not prefix:
            return state_dict
        return {f'{prefix}{k}': v for k, v in state_dict.items()}

    @staticmethod
    def _filter_prefix(state_dict, prefix: str):
        if not prefix:
            return state_dict
        return {k: v for k, v in state_dict.items() if k.startswith(prefix)}

    def _reduce_tensor_pp_group(self, tensor, to_mcore, dtype=torch.bool, op=dist.ReduceOp.MAX):
        if to_mcore:
            return tensor
        tensor = torch.tensor([tensor], dtype=dtype, device='cuda')
        if self.pp_size > 1:
            dist.all_reduce(tensor, group=self.pp_group, op=op)
        tensor = tensor.item()
        return tensor

    def _set_qkv(self, mg_attn, hf_state_dict, to_mcore: bool, **kwargs):
        # qkv: split along dim=0: [H*{qkv*a}, b]
        # linear_fc1: split along dim=1, [2, x, y]
        config = self.config
        num_query_groups = kwargs.get('num_query_groups')
        if num_query_groups is None:
            num_query_groups = (
                config.num_query_groups if config.num_query_groups is not None else config.num_attention_heads)
        hidden_size_block = config.hidden_size // self.fp8_block_size
        attention_k_eq_v = kwargs.get('attention_k_eq_v', False)
        kv_proj_list = ['k_proj'] if attention_k_eq_v else ['k_proj', 'v_proj']
        kv_channels = kwargs.get('kv_channels')
        if kv_channels is None:
            kv_channels = self.config.kv_channels
        if to_mcore:
            # Missing lora keys mean a non-target layer. Inside fused QKV a PARTIAL member set is legal
            # (missing members contribute zero rows); a member with only one of lora_A/lora_B is corrupt.
            members = ['q_proj'] + kv_proj_list
            present = [name for name in members if f'{name}.lora_A.weight' in hf_state_dict
                       or f'{name}.lora_B.weight' in hf_state_dict] \
                if isinstance(mg_attn.linear_qkv, LoraParallelLinear) else []
            unpaired = [
                name for name in present
                if (f'{name}.lora_A.weight' in hf_state_dict) != (f'{name}.lora_B.weight' in hf_state_dict)
            ]
            if unpaired:
                raise ValueError(f'LoRA adapter members carry only one of lora_A/lora_B: {unpaired}')
            if present:
                lora_A = hf_state_dict[f'{present[0]}.lora_A.weight'].load()
                assert all((lora_A == hf_state_dict[f'{name}.lora_A.weight'].load()).all() for name in present), \
                    'Need to ensure QKV\'s lora_A are consistent'
                reference = hf_state_dict[f'{present[0]}.lora_B.weight'].load()
                rank = reference.shape[-1]
                q_dim = kv_channels * self.config.num_attention_heads // num_query_groups
                if self.config.attention_output_gate:
                    q_dim *= 2
                blocks = []
                for name in members:
                    if name in present:
                        blocks.append(hf_state_dict[f'{name}.lora_B.weight'].load().reshape(
                            (num_query_groups, -1, rank)))
                    else:
                        rows = q_dim if name == 'q_proj' else kv_channels
                        blocks.append(
                            torch.zeros((num_query_groups, rows, rank), dtype=reference.dtype, device=reference.device))
                lora_B = torch.cat(blocks, dim=1).reshape((-1, rank))
                self._set_weight(mg_attn.linear_qkv.lora_A[self._adapter_name].weight, lora_A,
                                 'linear_qkv.lora_A.weight')
                self._set_weight(mg_attn.linear_qkv.lora_B[self._adapter_name].weight, lora_B,
                                 'linear_qkv.lora_B.weight')
            elif not self._peft_format:
                linear_qkv_weight = torch.cat([
                    hf_state_dict[f'{k}.weight'].load().reshape((num_query_groups, -1, config.hidden_size))
                    for k in ['q_proj'] + kv_proj_list
                ],
                                              dim=1).reshape((-1, config.hidden_size))
                qkv_scale_inv = None
                if 'q_proj.weight_scale_inv' in hf_state_dict:
                    qkv_scale_inv = torch.cat([
                        hf_state_dict[f'{k}.weight_scale_inv'].load().reshape((num_query_groups, -1, hidden_size_block))
                        for k in ['q_proj'] + kv_proj_list
                    ],
                                              dim=1).reshape((-1, hidden_size_block))
                self._set_weight(
                    mg_attn.linear_qkv.weight, linear_qkv_weight, 'linear_qkv.weight', hf_scale_inv=qkv_scale_inv)
        else:
            q_dim = kv_channels * self.config.num_attention_heads // num_query_groups
            if self.config.attention_output_gate:
                q_dim *= 2
            kv_dim = kv_channels
            q_block = q_dim // self.fp8_block_size
            kv_block = kv_dim // self.fp8_block_size
            is_lora = self._reduce_lora_flag(False if mg_attn is
                                             None else isinstance(mg_attn.linear_qkv, LoraParallelLinear))
            if is_lora:
                lora_A, _ = self._get_weight(
                    None if mg_attn is None else mg_attn.linear_qkv.lora_A[self._adapter_name].weight.data,
                    f'linear_qkv.lora_A.{self._adapter_name}.weight')
                lora_B, _ = self._get_weight(
                    None if mg_attn is None else mg_attn.linear_qkv.lora_B[self._adapter_name].weight.data,
                    f'linear_qkv.lora_B.{self._adapter_name}.weight')
                if lora_A is not None:
                    self._peft_target_modules.update({'q_proj'} | set(kv_proj_list))
                    for key in ['q_proj'] + kv_proj_list:
                        hf_state_dict[f'{key}.lora_A.weight'] = lora_A.clone()
                    lora_B = lora_B.reshape((num_query_groups, -1, lora_B.shape[-1]))
                    hf_state_dict['q_proj.lora_B.weight'] = lora_B[:, :q_dim, :].reshape(-1, lora_B.shape[-1]).clone()
                    hf_state_dict['k_proj.lora_B.weight'] = lora_B[:, q_dim:q_dim + kv_dim, :].reshape(
                        -1, lora_B.shape[-1]).clone()
                    if not attention_k_eq_v:
                        hf_state_dict['v_proj.lora_B.weight'] = lora_B[:,
                                                                       -kv_dim:, :].reshape(-1,
                                                                                            lora_B.shape[-1]).clone()
            elif not self._peft_format:
                mg_attn_weight, scale_inv = self._get_weight(
                    None if mg_attn is None else mg_attn.linear_qkv.weight.data, 'linear_qkv.weight')
                if mg_attn_weight is not None:
                    mg_attn_weight = mg_attn_weight.reshape((num_query_groups, -1, config.hidden_size))
                    hf_state_dict['q_proj.weight'] = mg_attn_weight[:, :q_dim, :].reshape(-1,
                                                                                          config.hidden_size).clone()
                    hf_state_dict['k_proj.weight'] = mg_attn_weight[:, q_dim:q_dim + kv_dim, :].reshape(
                        -1, config.hidden_size).clone()
                    if not attention_k_eq_v:
                        hf_state_dict['v_proj.weight'] = mg_attn_weight[:, -kv_dim:, :].reshape(
                            -1, config.hidden_size).clone()
                if scale_inv is not None:
                    scale_inv = scale_inv.reshape((num_query_groups, -1, hidden_size_block))
                    hf_state_dict['q_proj.weight_scale_inv'] = scale_inv[:, :q_block, :].reshape(
                        -1, hidden_size_block).clone()
                    hf_state_dict['k_proj.weight_scale_inv'] = scale_inv[:, q_block:q_block + kv_block:, :].reshape(
                        -1, hidden_size_block).clone()
                    if not attention_k_eq_v:
                        hf_state_dict['v_proj.weight_scale_inv'] = scale_inv[:, -kv_block:, :].reshape(
                            -1, hidden_size_block).clone()
                del mg_attn_weight

        # Copy bias
        if (config.add_bias_linear or config.add_qkv_bias) and not self._peft_format:
            if to_mcore:
                linear_qkv_bias = torch.cat([
                    hf_state_dict[f'{k}.bias'].load().reshape((num_query_groups, -1)) for k in ['q_proj'] + kv_proj_list
                ],
                                            dim=1).reshape(-1)
                self._set_weight(mg_attn.linear_qkv.bias, linear_qkv_bias, 'linear_qkv.bias')
            else:
                mg_attn_bias, _ = self._get_weight(None if mg_attn is None else mg_attn.linear_qkv.bias.data,
                                                   'linear_qkv.bias')
                if mg_attn_bias is not None:
                    mg_attn_bias = mg_attn_bias.reshape((num_query_groups, -1))
                    hf_state_dict['q_proj.bias'] = mg_attn_bias[:, :q_dim].reshape(-1).clone()
                    hf_state_dict['k_proj.bias'] = mg_attn_bias[:, q_dim:q_dim + kv_dim].reshape(-1).clone()
                    if not attention_k_eq_v:
                        hf_state_dict['v_proj.bias'] = mg_attn_bias[:, -kv_dim:].reshape(-1).clone()
        return hf_state_dict

    def _set_attn_state(self, mg_attn, hf_state_dict, hf_prefix: str, layer_idx: int, to_mcore: bool):
        if to_mcore:
            hf_state_dict = self._remove_prefix(hf_state_dict, hf_prefix)
        else:
            hf_state_dict = {}
        config = self.config
        hf_state_dict.update(self._set_qkv(mg_attn, hf_state_dict, to_mcore, layer_idx=layer_idx))
        self._set_state_dict(mg_attn, 'linear_proj.weight', hf_state_dict, f'{self.hf_o_proj_key}.weight', to_mcore)
        if config.add_bias_linear:
            self._set_state_dict(mg_attn, 'linear_proj.bias', hf_state_dict, f'{self.hf_o_proj_key}.bias', to_mcore)
        if getattr(config, 'softmax_type', 'vanilla') == 'learnable':
            self._set_state_dict(mg_attn, 'core_attention.softmax_offset', hf_state_dict, 'sinks', to_mcore)
        if config.qk_layernorm:
            self._set_qk_layernorm(mg_attn, hf_state_dict, to_mcore, layer_idx=layer_idx)
        if to_mcore:
            hf_state_dict = {}
        else:
            hf_state_dict = self._add_prefix(hf_state_dict, hf_prefix)
        return hf_state_dict

    def _set_qk_layernorm(self, mg_attn, hf_state_dict, to_mcore, **kwargs):
        self._set_state_dict(mg_attn, 'q_layernorm.weight', hf_state_dict, self.hf_q_norm_key, to_mcore)
        self._set_state_dict(mg_attn, 'k_layernorm.weight', hf_state_dict, self.hf_k_norm_key, to_mcore)

    def _set_router(self, mg_mlp, hf_state_dict, to_mcore, **kwargs):
        moe_router_enable_expert_bias = kwargs.get('moe_router_enable_expert_bias')
        if moe_router_enable_expert_bias is None:
            moe_router_enable_expert_bias = self.config.moe_router_enable_expert_bias
        hf_gate_key = self.hf_gate_key
        if self.llm_model_type == 'gpt_oss':
            hf_gate_key = 'router.weight'
        self._set_state_dict(mg_mlp, 'router.weight', hf_state_dict, hf_gate_key, to_mcore)
        if self.config.add_bias_linear:
            self._set_state_dict(mg_mlp, 'router.bias', hf_state_dict, hf_gate_key.replace('weight', 'bias'), to_mcore)
        if moe_router_enable_expert_bias:
            self._set_state_dict(mg_mlp, 'router.expert_bias', hf_state_dict, self.hf_expert_bias_key, to_mcore)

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
            hf_state_dict = self._remove_prefix(hf_state_dict, hf_prefix)
        else:
            hf_state_dict = {}
        self._set_router(mg_mlp, hf_state_dict, to_mcore)
        if (not to_mcore and self._include_module_names is not None
                and not ({'linear_fc1', 'linear_fc2'} & self._include_module_names)):
            return self._add_prefix(hf_state_dict, hf_prefix)
        if self.config.moe_shared_expert_intermediate_size:
            hf_shared_expert_key = self.hf_shared_expert_key
            if hf_shared_expert_key is None:
                if 'qwen' in self.llm_model_type or self.model_type == 'llama4':
                    hf_shared_expert_key = 'shared_expert'
                else:
                    hf_shared_expert_key = 'shared_experts'
            hf_state_dict.update(
                self._set_mlp_state(None if mg_mlp is None else mg_mlp.shared_experts, hf_state_dict,
                                    f'{hf_shared_expert_key}.', layer_idx, to_mcore))
            if self.config.moe_shared_expert_gate:
                self._set_state_dict(mg_mlp, 'shared_experts.gate_weight', hf_state_dict, 'shared_expert_gate.weight',
                                     to_mcore)
        mode = self._expert_export_mode(to_mcore, is_mtp)
        mg_experts = None if mg_mlp is None else mg_mlp.experts
        if mode is not None and self._experts_are_fsdp_sharded(mg_experts):
            # Megatron-FSDP holds expert weights as (uneven) DTensors; only the legacy path gathers
            # them (through ``_get_weight``), the one-shot export reads plain tensors.
            mode = None
        if mode == 'ungrouped':
            hf_state_dict.update(self._export_experts_ungrouped(mg_experts))
        elif mode == 'grouped':
            hf_state_dict.update(self._export_experts_grouped(mg_experts))
        else:
            for ep_rank in range(self.ep_size):
                mg_experts = None if mg_mlp is None else mg_mlp.experts
                expert_available = ep_rank == self.ep_rank
                if not expert_available:
                    if to_mcore:
                        continue
                    else:
                        mg_experts = None
                hf_state_dict.update(
                    self._set_mlp_state(
                        mg_experts,
                        hf_state_dict,
                        'experts.',
                        layer_idx,
                        to_mcore,
                        ep_rank=ep_rank,
                        is_mtp=is_mtp,
                    ))
        if to_mcore:
            hf_state_dict = {}
        else:
            hf_state_dict = self._add_prefix(hf_state_dict, hf_prefix)
        return hf_state_dict

    def _hf_checkpoint_packs_experts(self, is_mtp: bool = False) -> bool:
        """Whether the HF checkpoint stores a layer's experts as one packed parameter per projection.

        Storage layout, not the converter's module naming: qwen3_5_moe packs its experts while its
        Megatron converter addresses them per expert as gate/up. Does not call _get_hf_experts_attr,
        so a subclass override that delegates to super() cannot recurse.
        """
        if self.model_type == 'qwen3_5_moe':
            return not is_mtp and not self.config.fp8_param
        return self.model_type in {'qwen3_vl_moe', 'llama4', 'gemma4'} or self.llm_model_type in {'gpt_oss'}

    def hf_experts_fused(self, is_mtp: bool = False) -> bool:
        """Whether this bridge publishes expert LoRA in the fused (3D) parameter-target form."""
        return self._get_hf_experts_attr(is_mtp)[0] or self._hf_checkpoint_packs_experts(is_mtp)

    def peft_mount_scope(self, saved_keys) -> Dict[str, List[str]]:
        """The PEFT mount scope of an exported adapter, so the caller records exactly what it holds."""
        # A lone adapted projection leaves no .base_layer marker, so the projections this export
        # actually targeted are what identify the parameter behind such a key.
        return peft_mount_scope(saved_keys, target_parameters=self._peft_target_modules)

    def _get_hf_experts_attr(self, is_mtp: bool = False):
        # return hf_grouped, is_gate_up
        # Keep the original qwen3_5_moe gate: the (False, False) branch below takes precedence over the
        # packed-set elif, so widening this gate to the helper would flip glm4v_moe/kimi_vl x gpt_oss.
        if (self._is_saving and not is_mtp and not self.config.fp8_param and not self._peft_format
                and self.model_type == 'qwen3_5_moe'):
            return True, True
        if self.model_type in {'glm4v_moe', 'kimi_vl', 'qwen3_omni_moe', 'qwen3_5_moe'} or self.llm_model_type in {
                'qwen2_moe', 'qwen3_moe', 'deepseek_v2', 'deepseek_v3', 'kimi_k2', 'dots1', 'ernie4_5_moe', 'glm4_moe',
                'glm4_moe_lite', 'minimax_m2', 'olmoe', 'qwen3_next', 'glm_moe_dsa', 'deepseek_v32', 'deepseek_v4'
        }:
            return False, False
        elif self.model_type in {'qwen3_vl_moe', 'llama4', 'gemma4'} or self.llm_model_type in {'gpt_oss'}:
            return True, True
        else:
            # default
            return False, False

    def _get_need_transpose(self):
        if self.model_type in {'qwen3_vl_moe', 'llama4'} or self.llm_model_type in {'gpt_oss'}:
            return True
        else:
            return False

    def _set_mlp_state(
        self,
        mg_mlp,
        hf_state_dict,
        hf_prefix: str,
        layer_idx: int,
        to_mcore: bool,
        ep_rank: Optional[int] = None,
        is_mtp: bool = False,
    ):
        if not to_mcore and self._include_module_names is not None and not ({'linear_fc1', 'linear_fc2'}
                                                                            & self._include_module_names):
            return {}
        if to_mcore:
            hf_state_dict = self._remove_prefix(hf_state_dict, hf_prefix)
        is_expert = ep_rank is not None
        config = self.config
        num_local_experts = 1 if config.num_moe_experts is None else config.num_moe_experts // self.ep_size
        hf_grouped = False
        is_gate_up = False
        if to_mcore:
            if is_expert:
                pattern = r'\d+\.down_proj'
                hf_grouped = not any(re.match(pattern, k) is not None for k in hf_state_dict.keys())
            is_gate_up = any('gate_up_proj' in k for k in hf_state_dict.keys())
        # transformers 5.0 compatibility
        if not to_mcore and is_expert:
            hf_grouped, is_gate_up = self._get_hf_experts_attr(is_mtp)
        need_transpose = False
        if hf_grouped:
            need_transpose = self._get_need_transpose()

        if hf_grouped and not to_mcore:
            hf_state_dict = self._remove_prefix(hf_state_dict, hf_prefix)
        elif not to_mcore:
            hf_state_dict = {}

        # linear_fc1
        if to_mcore:
            has_scale_inv = any('_scale_inv' in k for k in hf_state_dict.keys())

            # Probe with the SAME key shape the branch consumes (experts prefix the expert index).
            # Partial fc1 member sets are legal; a member with only one of lora_A/lora_B is corrupt.
            def _member_keys(name, part):
                suffix = f'{name}.lora_{part}.weight'
                if is_expert:
                    return [f'{i + ep_rank * num_local_experts}.{suffix}' for i in range(num_local_experts)]
                return [suffix]

            def _present_keys(name, part):
                return [key for key in _member_keys(name, part) if key in hf_state_dict]

            def _counterpart(key):
                # Pair lora_A/lora_B by PRESENCE of the counterpart key, never by comparing key-name
                # lists; keep the expert index prefix and swap only the lora part.
                return key.replace('.lora_A.', '.lora_B.') if '.lora_A.' in key else key.replace('.lora_B.', '.lora_A.')

            members = ('gate_up_proj', ) if is_gate_up else ('gate_proj', 'up_proj')
            present = [name for name in members if _present_keys(name, 'A') or _present_keys(name, 'B')] \
                if isinstance(mg_mlp.linear_fc1, LoraParallelLinear) else []
            unpaired = [
                name for name in present if any(
                    _counterpart(key) not in hf_state_dict
                    for key in _present_keys(name, 'A') + _present_keys(name, 'B'))
            ]
            if unpaired:
                raise ValueError(f'LoRA adapter members carry only one of lora_A/lora_B: {unpaired}')
            if present:
                mg_lora_B = mg_mlp.linear_fc1.lora_B[self._adapter_name]
                mg_lora_B = [getattr(mg_lora_B, f'weight{i}')
                             for i in range(num_local_experts)] if is_expert else mg_lora_B.weight
                if is_gate_up:
                    if is_expert:
                        lora_A = torch.stack([
                            hf_state_dict[f'{i + ep_rank * num_local_experts}.gate_up_proj.lora_A.weight'].load()
                            for i in range(num_local_experts)
                        ])
                        lora_B = torch.concat([
                            hf_state_dict[f'{i + ep_rank * num_local_experts}.gate_up_proj.lora_B.weight'].load()
                            for i in range(num_local_experts)
                        ])
                    else:
                        lora_A = hf_state_dict['gate_up_proj.lora_A.weight'].load()
                        lora_B = hf_state_dict['gate_up_proj.lora_B.weight'].load()
                else:
                    if is_expert:
                        # Probe members PER EXPERT by key presence; gate_proj and up_proj must share
                        # one lora_A inside the fused fc1 (same consistency as the dense branch).
                        a_parts, weight_list = [], []
                        for i in range(num_local_experts):
                            expert = f'{i + ep_rank * num_local_experts}.'
                            member_a = {
                                name: hf_state_dict[f'{expert}{name}.lora_A.weight'].load()
                                for name in ('gate_proj', 'up_proj') if f'{expert}{name}.lora_A.weight' in hf_state_dict
                            }
                            assert member_a, f'expert {expert} carries no lora_A member'
                            ref_a = next(iter(member_a.values()))
                            assert all((ref_a == a).all() for a in member_a.values()), \
                                'Need to ensure lora_A consistency between gate_proj and up_proj'
                            a_parts.append(ref_a)
                            member_b = {
                                name: hf_state_dict[f'{expert}{name}.lora_B.weight'].load()
                                for name in ('gate_proj', 'up_proj') if f'{expert}{name}.lora_B.weight' in hf_state_dict
                            }
                            if not member_b:
                                # An expert that carries lora_A but no lora_B has no adapter to load;
                                # ``next()`` below would stop on an empty dict and name nothing.
                                raise ValueError(f'LoRA adapter expert {expert!r} carries lora_A but no lora_B member '
                                                 '(gate_proj / up_proj)')
                            reference = next(iter(member_b.values()))
                            weight_list.append(
                                torch.stack([
                                    member_b['gate_proj'] if 'gate_proj' in member_b else torch.zeros_like(reference),
                                    member_b['up_proj'] if 'up_proj' in member_b else torch.zeros_like(reference)
                                ],
                                            dim=0))
                        lora_A = torch.concat(a_parts)
                        lora_B = torch.concat(weight_list, dim=0)
                    else:
                        parts = {
                            name: (hf_state_dict[f'{name}.lora_A.weight'].load(),
                                   hf_state_dict[f'{name}.lora_B.weight'].load()) if name in present else (None, None)
                            for name in ('gate_proj', 'up_proj')
                        }
                        lora_A = next(a for a, _ in parts.values() if a is not None)
                        assert all((lora_A == a).all() for a, _ in parts.values() if a is not None), \
                            'Need to ensure lora_A consistency between gate_proj and up_proj'
                        reference = next(b for _, b in parts.values() if b is not None)
                        lora_B = torch.stack([
                            parts['gate_proj'][1] if parts['gate_proj'][1] is not None else torch.zeros_like(reference),
                            parts['up_proj'][1] if parts['up_proj'][1] is not None else torch.zeros_like(reference)
                        ],
                                             dim=0)
                mg_lora_A = mg_mlp.linear_fc1.lora_A[self._adapter_name]
                mg_lora_A = [getattr(mg_lora_A, f'weight{i}')
                             for i in range(num_local_experts)] if is_expert else mg_lora_A.weight
                self._set_weight(
                    mg_lora_A, lora_A, f'linear_fc1.lora_A.{self._adapter_name}.weight', is_expert=is_expert)
                self._set_weight(
                    mg_lora_B, lora_B, f'linear_fc1.lora_B.{self._adapter_name}.weight', is_expert=is_expert)
            elif not self._peft_format:
                fc1_weight = [getattr(mg_mlp.linear_fc1, f'weight{i}')
                              for i in range(num_local_experts)] if is_expert else mg_mlp.linear_fc1.weight
                fc1_bias = None
                if config.add_bias_linear:
                    assert is_expert, 'linear_fc1 bias is only converted for local experts'
                    fc1_bias = [getattr(mg_mlp.linear_fc1, f'bias{i}') for i in range(num_local_experts)]
                gate_up_scale_inv = None
                if is_gate_up:
                    if is_expert:
                        if hf_grouped:
                            if 'gate_up_proj_blocks' in hf_state_dict:
                                blocks = hf_state_dict['gate_up_proj_blocks'].load()
                                scales = hf_state_dict['gate_up_proj_scales'].load()
                                gate_up_proj_weight = self.mxfp4_quantizer.convert(blocks, scales)
                            else:
                                gate_up_proj_weight = hf_state_dict['gate_up_proj'].load()
                            if need_transpose:
                                gate_up_proj_weight = gate_up_proj_weight.transpose(1, 2)
                            gate_up_proj_weight = gate_up_proj_weight[ep_rank * num_local_experts:(ep_rank + 1)
                                                                      * num_local_experts]
                            if has_scale_inv:
                                gate_up_scale_inv = hf_state_dict['gate_up_proj_scale_inv'].load()
                                if need_transpose:
                                    gate_up_scale_inv = gate_up_scale_inv.transpose(1, 2)
                                gate_up_scale_inv = gate_up_scale_inv[ep_rank * num_local_experts:(ep_rank + 1)
                                                                      * num_local_experts]
                            if fc1_bias is not None:
                                gate_up_proj_bias = hf_state_dict['gate_up_proj_bias'].load()
                                gate_up_proj_bias = gate_up_proj_bias[ep_rank * num_local_experts:(ep_rank + 1)
                                                                      * num_local_experts]
                            if self.llm_model_type == 'gpt_oss':
                                gate_proj_weight = gate_up_proj_weight[:, ::2]
                                up_proj_weight = gate_up_proj_weight[:, 1::2]
                                gate_proj_bias, up_proj_bias = gate_up_proj_bias[:, ::2], gate_up_proj_bias[:, 1::2]
                                gate_up_proj_weight = torch.concat([gate_proj_weight, up_proj_weight], dim=1)
                                gate_up_proj_bias = torch.concat([gate_proj_bias, up_proj_bias], dim=1)
                                del gate_proj_weight, up_proj_weight, gate_proj_bias, up_proj_bias
                        else:
                            gate_up_proj_weight = torch.concat([
                                hf_state_dict[f'{i + ep_rank * num_local_experts}.gate_up_proj.weight'].load()
                                for i in range(num_local_experts)
                            ],
                                                               dim=0)
                            if has_scale_inv:
                                gate_up_scale_inv = torch.concat([
                                    hf_state_dict[f'{i + ep_rank * num_local_experts}.gate_up_proj.weight_scale_inv'].
                                    load() for i in range(num_local_experts)
                                ],
                                                                 dim=0)

                        gate_up_proj_weight = gate_up_proj_weight.reshape(num_local_experts * 2, -1,
                                                                          gate_up_proj_weight.shape[-1])
                        if has_scale_inv:
                            gate_up_scale_inv = gate_up_scale_inv.reshape(num_local_experts * 2, -1,
                                                                          gate_up_scale_inv.shape[-1])
                    else:
                        gate_up_proj_weight = hf_state_dict['gate_up_proj.weight'].load()
                        gate_up_proj_weight = gate_up_proj_weight.view(2, -1, gate_up_proj_weight.shape[-1])
                        if has_scale_inv:
                            gate_up_scale_inv = hf_state_dict['gate_up_proj.weight_scale_inv'].load()
                            gate_up_scale_inv = gate_up_scale_inv.view(2, -1, gate_up_scale_inv.shape[-1])
                else:
                    if is_expert:
                        weight_list = []
                        start_idx = ep_rank * num_local_experts
                        for i in range(num_local_experts):
                            if f'{start_idx + i}.gate_proj.weight_packed' in hf_state_dict:
                                weight = []
                                for key in ['gate_proj', 'up_proj']:
                                    weight_packed = hf_state_dict[f'{start_idx + i}.{key}.weight_packed'].load()
                                    weight_scale = hf_state_dict[f'{start_idx + i}.{key}.weight_scale'].load()
                                    weight_shape = hf_state_dict[f'{start_idx + i}.{key}.weight_shape'].load()
                                    weight.append(
                                        self.packed_quantizer.convert(weight_packed, weight_scale, weight_shape))
                            else:
                                gate_proj_weight = hf_state_dict[f'{start_idx + i}.gate_proj.weight'].load()
                                up_proj_weight = hf_state_dict[f'{start_idx + i}.up_proj.weight'].load()
                                weight = [gate_proj_weight, up_proj_weight]
                            weight_list.append(torch.stack(weight, dim=0))
                        gate_up_proj_weight = torch.concat(weight_list, dim=0)
                        del weight_list
                        if has_scale_inv:
                            scale_inv_list = []
                            for i in range(num_local_experts):
                                gate_scale_inv = hf_state_dict[f'{start_idx + i}.gate_proj.weight_scale_inv'].load()
                                up_scale_inv = hf_state_dict[f'{start_idx + i}.up_proj.weight_scale_inv'].load()
                                scale_inv_list.append(torch.stack([gate_scale_inv, up_scale_inv], dim=0))
                            gate_up_scale_inv = torch.concat(scale_inv_list, dim=0)
                    else:
                        gate_proj_weight = hf_state_dict['gate_proj.weight'].load()
                        up_proj_weight = hf_state_dict['up_proj.weight'].load()
                        gate_up_proj_weight = torch.stack([gate_proj_weight, up_proj_weight], dim=0)
                        if has_scale_inv:
                            gate_scale_inv = hf_state_dict['gate_proj.weight_scale_inv'].load()
                            up_scale_inv = hf_state_dict['up_proj.weight_scale_inv'].load()
                            gate_up_scale_inv = torch.stack([gate_scale_inv, up_scale_inv], dim=0)
                self._set_weight(
                    fc1_weight,
                    gate_up_proj_weight,
                    'linear_fc1.weight',
                    is_expert=is_expert,
                    hf_scale_inv=gate_up_scale_inv)
                if fc1_bias is not None:
                    self._set_weight(
                        fc1_bias, gate_up_proj_bias, 'linear_fc1.bias', is_expert=is_expert, hf_scale_inv=None)
        else:
            is_lora = self._reduce_lora_flag(
                False if mg_mlp is None else isinstance(mg_mlp.linear_fc1, LoraParallelLinear), is_expert=is_expert)
            if is_lora:
                if hf_grouped:
                    logger.warning_once(
                        'Since this model\'s transformers and megatron have different expert weight organization '
                        'methods, the LoRA weights of the experts are saved stacked per layer, the way PEFT and vLLM '
                        'load them for a fused-expert model.')
                if mg_mlp is None:
                    lora_A = None
                    lora_B = None
                else:
                    if is_expert:
                        lora_A = [
                            getattr(mg_mlp.linear_fc1.lora_A[self._adapter_name], f'weight{i}')
                            for i in range(num_local_experts)
                        ]
                        lora_B = [
                            getattr(mg_mlp.linear_fc1.lora_B[self._adapter_name], f'weight{i}')
                            for i in range(num_local_experts)
                        ]
                    else:
                        lora_A = mg_mlp.linear_fc1.lora_A[self._adapter_name].weight
                        lora_B = mg_mlp.linear_fc1.lora_B[self._adapter_name].weight
                lora_A, _ = self._get_weight(
                    lora_A, f'linear_fc1.lora_A.{self._adapter_name}.weight', is_expert=is_expert)
                lora_B, _ = self._get_weight(
                    lora_B, f'linear_fc1.lora_B.{self._adapter_name}.weight', is_expert=is_expert)
                if lora_A is not None:
                    if is_gate_up:
                        self._peft_target_modules.update({'gate_up_proj'})
                        if is_expert:
                            for i in range(num_local_experts):
                                hf_i = i + ep_rank * num_local_experts
                                hf_state_dict[f'{hf_i}.gate_up_proj.lora_A.weight'] = lora_A[i].clone()
                                hf_state_dict[f'{hf_i}.gate_up_proj.lora_B.weight'] = lora_B[i].clone()

                        else:
                            hf_state_dict['gate_up_proj.lora_A.weight'] = lora_A.clone()
                            hf_state_dict['gate_up_proj.lora_B.weight'] = lora_B.view(-1, lora_B.shape[-1]).clone()
                    else:
                        self._peft_target_modules.update({'gate_proj', 'up_proj'})
                        if is_expert:
                            lora_B = lora_B.view(num_local_experts, 2, -1, lora_B.shape[-1])
                            for i in range(num_local_experts):
                                hf_i = i + ep_rank * num_local_experts
                                hf_state_dict[f'{hf_i}.gate_proj.lora_A.weight'] = lora_A[i].clone()
                                hf_state_dict[f'{hf_i}.up_proj.lora_A.weight'] = lora_A[i].clone()
                                hf_state_dict[f'{hf_i}.gate_proj.lora_B.weight'] = lora_B[i][0].clone()
                                hf_state_dict[f'{hf_i}.up_proj.lora_B.weight'] = lora_B[i][1].clone()
                        else:
                            lora_B = lora_B.view(2, -1, lora_B.shape[-1])
                            hf_state_dict['gate_proj.lora_A.weight'] = lora_A.clone()
                            hf_state_dict['up_proj.lora_A.weight'] = lora_A.clone()
                            hf_state_dict['gate_proj.lora_B.weight'] = lora_B[0].clone()
                            hf_state_dict['up_proj.lora_B.weight'] = lora_B[1].clone()
            elif not self._peft_format:
                fc1_bias = None
                if mg_mlp is None:
                    fc1_weight = None
                else:
                    if is_expert:
                        linear_fc1 = mg_mlp.linear_fc1
                        if isinstance(linear_fc1, LoraParallelLinear):
                            linear_fc1 = linear_fc1.base_layer
                        fc1_weight = [getattr(linear_fc1, f'weight{i}') for i in range(num_local_experts)]
                        if config.add_bias_linear:
                            fc1_bias = [getattr(linear_fc1, f'bias{i}') for i in range(num_local_experts)]
                    else:
                        fc1_weight = mg_mlp.linear_fc1.weight
                gate_up_proj_weight, scale_inv = self._get_weight(fc1_weight, 'linear_fc1.weight', is_expert=is_expert)
                gate_up_proj_bias = None
                if config.add_bias_linear:
                    gate_up_proj_bias, _ = self._get_weight(fc1_bias, 'linear_fc1.bias', is_expert=is_expert)
                del fc1_weight
                if gate_up_proj_weight is not None:
                    if is_gate_up:
                        if is_expert:
                            if hf_grouped:
                                if need_transpose:
                                    gate_up_proj_weight = gate_up_proj_weight.transpose(1, 2)
                                self._store_ep_shard(hf_state_dict, 'gate_up_proj', gate_up_proj_weight, ep_rank)
                                is_last_ckpt = ((ep_rank + 1) * gate_up_proj_weight.shape[0] == config.num_moe_experts)
                                if self.llm_model_type == 'gpt_oss' and is_last_ckpt:
                                    # Interleave gate/up along the last dim once the tensor is
                                    # complete, exactly like the previous accumulate-then-interleave
                                    # path, so the layout stays bit-identical.
                                    gate_proj_weight, up_proj_weight = hf_state_dict['gate_up_proj'].chunk(2, dim=2)
                                    new_gate_up_proj_weight = torch.empty_like(hf_state_dict['gate_up_proj'])
                                    new_gate_up_proj_weight[..., ::2] = gate_proj_weight
                                    new_gate_up_proj_weight[..., 1::2] = up_proj_weight
                                    hf_state_dict['gate_up_proj'] = new_gate_up_proj_weight
                                    del new_gate_up_proj_weight, gate_proj_weight, up_proj_weight
                                if scale_inv is not None:
                                    if need_transpose:
                                        scale_inv = scale_inv.transpose(1, 2)
                                    self._store_ep_shard(hf_state_dict, 'gate_up_proj_scale_inv', scale_inv, ep_rank)

                                if gate_up_proj_bias is not None:
                                    self._store_ep_shard(hf_state_dict, 'gate_up_proj_bias', gate_up_proj_bias, ep_rank)
                                    if self.llm_model_type == 'gpt_oss' and is_last_ckpt:
                                        gate_proj_bias, up_proj_bias = hf_state_dict['gate_up_proj_bias'].chunk(
                                            2, dim=1)
                                        new_gate_up_proj_bias = torch.empty_like(hf_state_dict['gate_up_proj_bias'])
                                        new_gate_up_proj_bias[:, ::2] = gate_proj_bias
                                        new_gate_up_proj_bias[:, 1::2] = up_proj_bias
                                        hf_state_dict['gate_up_proj_bias'] = new_gate_up_proj_bias
                                        del new_gate_up_proj_bias, gate_proj_bias, up_proj_bias
                            else:
                                for i in range(num_local_experts):
                                    hf_i = i + ep_rank * num_local_experts
                                    hf_state_dict[f'{hf_i}.gate_up_proj.weight'] = gate_up_proj_weight[i].clone()
                                    if scale_inv is not None:
                                        hf_state_dict[f'{hf_i}.gate_up_proj.weight_scale_inv'] = scale_inv[i].clone()
                            del gate_up_proj_weight
                        else:
                            gate_up_proj_weight = gate_up_proj_weight.view(-1, gate_up_proj_weight.shape[-1])
                            hf_state_dict['gate_up_proj.weight'] = gate_up_proj_weight.clone()
                            if scale_inv is not None:
                                scale_inv = scale_inv.view(-1, scale_inv.shape[-1])
                                hf_state_dict['gate_up_proj.weight_scale_inv'] = scale_inv.clone()
                    else:
                        if is_expert:
                            gate_up_proj_weight = gate_up_proj_weight.view(num_local_experts, 2, -1,
                                                                           gate_up_proj_weight.shape[-1])
                            if scale_inv is not None:
                                scale_inv = scale_inv.view(num_local_experts, 2, -1, scale_inv.shape[-1])
                            for i in range(num_local_experts):
                                hf_i = i + ep_rank * num_local_experts
                                hf_state_dict[f'{hf_i}.gate_proj.weight'] = gate_up_proj_weight[i][0].clone()
                                hf_state_dict[f'{hf_i}.up_proj.weight'] = gate_up_proj_weight[i][1].clone()
                                if scale_inv is not None:
                                    hf_state_dict[f'{hf_i}.gate_proj.weight_scale_inv'] = scale_inv[i][0].clone()
                                    hf_state_dict[f'{hf_i}.up_proj.weight_scale_inv'] = scale_inv[i][1].clone()
                            del gate_up_proj_weight
                        else:
                            gate_up_proj_weight = gate_up_proj_weight.view(2, -1, gate_up_proj_weight.shape[-1])
                            hf_state_dict['gate_proj.weight'] = gate_up_proj_weight[0].clone()
                            hf_state_dict['up_proj.weight'] = gate_up_proj_weight[1].clone()
                            if scale_inv is not None:
                                scale_inv = scale_inv.view(2, -1, scale_inv.shape[-1])
                                hf_state_dict['gate_proj.weight_scale_inv'] = scale_inv[0].clone()
                                hf_state_dict['up_proj.weight_scale_inv'] = scale_inv[1].clone()

        # linear_fc2
        if is_expert:
            if to_mcore:
                # MultiLora pre-wraps every linear, but only target_modules carry LoRA; absent
                # expert down_proj lora keys leave this layer untouched.
                fc2_lora_key = f'{ep_rank * num_local_experts}.down_proj.lora_A.weight'
                if isinstance(mg_mlp.linear_fc2, LoraParallelLinear) and fc2_lora_key in hf_state_dict:
                    mg_lora_A = mg_mlp.linear_fc2.lora_A[self._adapter_name]
                    mg_lora_A = [getattr(mg_lora_A, f'weight{i}')
                                 for i in range(num_local_experts)] if is_expert else mg_lora_A.weight
                    mg_lora_B = mg_mlp.linear_fc2.lora_B[self._adapter_name]
                    mg_lora_B = [getattr(mg_lora_B, f'weight{i}')
                                 for i in range(num_local_experts)] if is_expert else mg_lora_B.weight
                    lora_A = torch.concat([
                        hf_state_dict[f'{i + ep_rank * num_local_experts}.down_proj.lora_A.weight'].load()
                        for i in range(num_local_experts)
                    ],
                                          dim=0)
                    lora_B = torch.concat([
                        hf_state_dict[f'{i + ep_rank * num_local_experts}.down_proj.lora_B.weight'].load()
                        for i in range(num_local_experts)
                    ],
                                          dim=0)
                    self._set_weight(
                        mg_lora_A, lora_A, f'linear_fc2.lora_A.{self._adapter_name}.weight', is_expert=is_expert)
                    self._set_weight(
                        mg_lora_B, lora_B, f'linear_fc2.lora_B.{self._adapter_name}.weight', is_expert=is_expert)
                elif not self._peft_format:
                    fc2_weight = [getattr(mg_mlp.linear_fc2, f'weight{i}')
                                  for i in range(num_local_experts)] if is_expert else mg_mlp.linear_fc2.weight
                    fc2_bias = None
                    if config.add_bias_linear:
                        fc2_bias = [getattr(mg_mlp.linear_fc2, f'bias{i}') for i in range(num_local_experts)]
                    down_scale_inv = None
                    if hf_grouped:
                        if 'down_proj_blocks' in hf_state_dict:
                            blocks = hf_state_dict['down_proj_blocks'].load()
                            scales = hf_state_dict['down_proj_scales'].load()
                            down_proj_weight = self.mxfp4_quantizer.convert(blocks, scales)
                        else:
                            down_proj_weight = hf_state_dict['down_proj'].load()
                        if need_transpose:
                            down_proj_weight = down_proj_weight.transpose(1, 2)
                        down_proj_weight = down_proj_weight[ep_rank * num_local_experts:(ep_rank + 1)
                                                            * num_local_experts].reshape(
                                                                -1, down_proj_weight.shape[-1])
                        if has_scale_inv:
                            down_scale_inv = hf_state_dict['down_proj_scale_inv'].load()
                            if need_transpose:
                                down_scale_inv = down_scale_inv.transpose(1, 2)
                            down_scale_inv = down_scale_inv[ep_rank * num_local_experts:(ep_rank + 1)
                                                            * num_local_experts].reshape(-1, down_scale_inv.shape[-1])
                        if fc2_bias is not None:
                            down_proj_bias = hf_state_dict['down_proj_bias'].load()
                            down_proj_bias = down_proj_bias[ep_rank * num_local_experts:(ep_rank + 1)
                                                            * num_local_experts]
                    else:
                        weight_list = []
                        start_idx = ep_rank * num_local_experts
                        for i in range(num_local_experts):
                            if f'{start_idx + i}.down_proj.weight_packed' in hf_state_dict:
                                weight_packed = hf_state_dict[f'{start_idx + i}.down_proj.weight_packed'].load()
                                weight_scale = hf_state_dict[f'{start_idx + i}.down_proj.weight_scale'].load()
                                weight_shape = hf_state_dict[f'{start_idx + i}.down_proj.weight_shape'].load()
                                weight_list.append(
                                    self.packed_quantizer.convert(weight_packed, weight_scale, weight_shape))
                            else:
                                weight_list.append(hf_state_dict[f'{start_idx + i}.down_proj.weight'].load())
                        down_proj_weight = torch.concat(weight_list, dim=0)
                        del weight_list
                        if has_scale_inv:
                            down_scale_inv = torch.concat([
                                hf_state_dict[f'{i + ep_rank * num_local_experts}.down_proj.weight_scale_inv'].load()
                                for i in range(num_local_experts)
                            ],
                                                          dim=0)
                    self._set_weight(
                        fc2_weight,
                        down_proj_weight,
                        'linear_fc2.weight',
                        is_expert=is_expert,
                        hf_scale_inv=down_scale_inv)
                    if fc2_bias is not None:
                        self._set_weight(
                            fc2_bias, down_proj_bias, 'linear_fc2.bias', is_expert=is_expert, hf_scale_inv=None)
            else:
                is_lora = self._reduce_lora_flag(
                    False if mg_mlp is None else isinstance(mg_mlp.linear_fc2, LoraParallelLinear), is_expert=is_expert)
                if is_lora:
                    if hf_grouped:
                        logger.warning_once(
                            'Since this model\'s transformers and megatron have different expert weight organization '
                            'methods, LoRA weights may not be available for inference. It is recommended to set '
                            '`--merge_lora true`. You can also manually merge LoRA weights using the '
                            '`megatron export` command.')
                    if mg_mlp is None:
                        lora_A = None
                        lora_B = None
                    else:
                        lora_A = [
                            getattr(mg_mlp.linear_fc2.lora_A[self._adapter_name], f'weight{i}')
                            for i in range(num_local_experts)
                        ]
                        lora_B = [
                            getattr(mg_mlp.linear_fc2.lora_B[self._adapter_name], f'weight{i}')
                            for i in range(num_local_experts)
                        ]
                    lora_A, _ = self._get_weight(
                        lora_A, f'linear_fc2.lora_A.{self._adapter_name}.weight', is_expert=is_expert)
                    lora_B, _ = self._get_weight(
                        lora_B, f'linear_fc2.lora_B.{self._adapter_name}.weight', is_expert=is_expert)
                    if lora_A is not None:
                        self._peft_target_modules.update({'down_proj'})
                        for i in range(num_local_experts):
                            hf_i = i + ep_rank * num_local_experts
                            hf_state_dict[f'{hf_i}.down_proj.lora_A.weight'] = lora_A[i].clone()
                            hf_state_dict[f'{hf_i}.down_proj.lora_B.weight'] = lora_B[i].clone()
                elif not self._peft_format:
                    fc2_bias = None
                    if mg_mlp is None:
                        fc2_weight = None
                    else:
                        linear_fc2 = mg_mlp.linear_fc2
                        if isinstance(linear_fc2, LoraParallelLinear):
                            linear_fc2 = linear_fc2.base_layer
                        fc2_weight = [getattr(linear_fc2, f'weight{i}') for i in range(num_local_experts)]
                        if config.add_bias_linear:
                            fc2_bias = [getattr(linear_fc2, f'bias{i}') for i in range(num_local_experts)]
                    down_proj_weight, scale_inv = self._get_weight(fc2_weight, 'linear_fc2.weight', is_expert=is_expert)
                    if config.add_bias_linear:
                        down_proj_bias, _ = self._get_weight(fc2_bias, 'linear_fc2.bias', is_expert=is_expert)
                    del fc2_weight, fc2_bias
                    if down_proj_weight is not None:
                        if hf_grouped:
                            if need_transpose:
                                down_proj_weight = down_proj_weight.transpose(1, 2)
                            self._store_ep_shard(hf_state_dict, 'down_proj', down_proj_weight, ep_rank)
                            if scale_inv is not None:
                                if need_transpose:
                                    scale_inv = scale_inv.transpose(1, 2)
                                self._store_ep_shard(hf_state_dict, 'down_proj_scale_inv', scale_inv, ep_rank)
                            if config.add_bias_linear:
                                self._store_ep_shard(hf_state_dict, 'down_proj_bias', down_proj_bias, ep_rank)
                        else:
                            for i in range(num_local_experts):
                                hf_i = i + ep_rank * num_local_experts
                                hf_state_dict[f'{hf_i}.down_proj.weight'] = down_proj_weight[i].clone()
                                if scale_inv is not None:
                                    hf_state_dict[f'{hf_i}.down_proj.weight_scale_inv'] = scale_inv[i].clone()
        else:
            self._set_state_dict(
                mg_mlp, 'linear_fc2.weight', hf_state_dict, 'down_proj.weight', to_mcore, is_expert=is_expert)
        if to_mcore:
            hf_state_dict = {}
        else:
            hf_state_dict = self._add_prefix(hf_state_dict, hf_prefix)
        return hf_state_dict

    def _set_indexer(self, mg_indexer, hf_state_dict, hf_prefix: str, to_mcore: bool):
        if to_mcore:
            hf_state_dict = self._remove_prefix(hf_state_dict, hf_prefix)
        else:
            hf_state_dict = {}
        self._set_state_dict(mg_indexer, 'linear_wq_b.weight', hf_state_dict, 'wq_b.weight', to_mcore)
        self._set_state_dict(mg_indexer, 'linear_wk.weight', hf_state_dict, 'wk.weight', to_mcore)
        self._set_state_dict(mg_indexer, 'k_norm.weight', hf_state_dict, 'k_norm.weight', to_mcore)
        self._set_state_dict(mg_indexer, 'k_norm.bias', hf_state_dict, 'k_norm.bias', to_mcore)
        self._set_state_dict(mg_indexer, 'linear_weights_proj.weight', hf_state_dict, 'weights_proj.weight', to_mcore)
        if to_mcore:
            hf_state_dict = {}
        else:
            hf_state_dict = self._add_prefix(hf_state_dict, hf_prefix)
        return hf_state_dict

    def _set_linear_decoupled_in_proj(self, mg_attn, hf_state_dict, to_mcore: bool):
        config = self.config
        num_key_heads = config.linear_num_key_heads
        key_dim = config.linear_key_head_dim
        value_dim = config.linear_value_head_dim * config.linear_num_value_heads // num_key_heads
        hidden_size_block = config.hidden_size // self.fp8_block_size
        if to_mcore:
            # MultiLora pre-wraps every linear, but only target_modules carry LoRA; a checkpoint
            # without the layer's lora keys means it was never a target.
            if isinstance(mg_attn.in_proj_qkvz, LoraParallelLinear) and \
                    'in_proj_qkv.lora_A.weight' in hf_state_dict:
                lora_A = hf_state_dict['in_proj_qkv.lora_A.weight'].load()
                assert (lora_A == hf_state_dict['in_proj_z.lora_A.weight'].load()).all(), \
                       'Need to ensure QKVZ\'s lora_A are consistent'
                qkv_lora_B = hf_state_dict['in_proj_qkv.lora_B.weight'].load()
                q_lora_B, k_lora_B, v_lora_B = torch.split(
                    qkv_lora_B, [key_dim * num_key_heads, key_dim * num_key_heads, value_dim * num_key_heads], dim=0)
                lora_B = torch.cat([
                    *(x.reshape(num_key_heads, -1, qkv_lora_B.shape[-1]) for x in [q_lora_B, k_lora_B, v_lora_B]),
                    hf_state_dict['in_proj_z.lora_B.weight'].load().reshape(num_key_heads, -1, qkv_lora_B.shape[-1])
                ],
                                   dim=1).reshape(-1, qkv_lora_B.shape[-1])
                self._set_weight(mg_attn.in_proj_qkvz.lora_A[self._adapter_name].weight, lora_A,
                                 'in_proj_qkvz.lora_A.weight')
                self._set_weight(mg_attn.in_proj_qkvz.lora_B[self._adapter_name].weight, lora_B,
                                 'in_proj_qkvz.lora_B.weight')
            elif not self._peft_format:
                qkv = hf_state_dict['in_proj_qkv.weight'].load()
                q, k, v = torch.split(
                    qkv, [key_dim * num_key_heads, key_dim * num_key_heads, value_dim * num_key_heads], dim=0)
                in_proj_weight = torch.cat([
                    *(x.reshape(num_key_heads, -1, config.hidden_size) for x in [q, k, v]),
                    hf_state_dict['in_proj_z.weight'].load().reshape(num_key_heads, -1, config.hidden_size)
                ],
                                           dim=1).reshape((-1, config.hidden_size))
                in_scale_inv = None
                if 'in_proj_qkv.weight_scale_inv' in hf_state_dict:
                    qkv_scale_inv = hf_state_dict['in_proj_qkv.weight_scale_inv'].load()
                    q_si, k_si, v_si = torch.split(
                        qkv_scale_inv,
                        [x * num_key_heads // self.fp8_block_size for x in [key_dim, key_dim, value_dim]],
                        dim=0)
                    in_scale_inv = torch.cat([
                        *(x.reshape(num_key_heads, -1, hidden_size_block) for x in [q_si, k_si, v_si]),
                        hf_state_dict['in_proj_z.weight_scale_inv'].load().reshape(num_key_heads, -1,
                                                                                   hidden_size_block),
                    ],
                                             dim=1).reshape((-1, hidden_size_block))
                self._set_weight(
                    mg_attn.in_proj_qkvz.weight, in_proj_weight, 'in_proj_qkvz.weight', hf_scale_inv=in_scale_inv)
        else:
            qkv_dim = key_dim * 2 + value_dim
            is_lora = self._reduce_lora_flag(False if mg_attn is
                                             None else isinstance(mg_attn.in_proj_qkvz, LoraParallelLinear))
            if is_lora:
                lora_A, _ = self._get_weight(
                    None if mg_attn is None else mg_attn.in_proj_qkvz.lora_A[self._adapter_name].weight.data,
                    f'in_proj_qkvz.lora_A.{self._adapter_name}.weight')
                lora_B, _ = self._get_weight(
                    None if mg_attn is None else mg_attn.in_proj_qkvz.lora_B[self._adapter_name].weight.data,
                    f'in_proj_qkvz.lora_B.{self._adapter_name}.weight')
                if lora_A is not None:
                    lora_B = lora_B.reshape(num_key_heads, -1, lora_B.shape[-1])
                    self._peft_target_modules.update({'in_proj_qkv', 'in_proj_z'})
                    for key in ['in_proj_qkv', 'in_proj_z']:
                        hf_state_dict[f'{key}.lora_A.weight'] = lora_A.clone()
                    q_lora_B = lora_B[:, :key_dim].reshape(-1, lora_B.shape[-1])
                    k_lora_B = lora_B[:, key_dim:2 * key_dim].reshape(-1, lora_B.shape[-1])
                    v_lora_B = lora_B[:, 2 * key_dim:qkv_dim].reshape(-1, lora_B.shape[-1])
                    hf_state_dict['in_proj_qkv.lora_B.weight'] = torch.concat([q_lora_B, k_lora_B, v_lora_B], dim=0)
                    hf_state_dict['in_proj_z.lora_B.weight'] = lora_B[:, qkv_dim:].reshape(-1, lora_B.shape[-1]).clone()
            elif not self._peft_format:
                in_proj_weight, scale_inv = self._get_weight(
                    None if mg_attn is None else mg_attn.in_proj_qkvz.weight.data, 'in_proj_qkvz.weight')
                if in_proj_weight is not None:
                    in_proj_weight = in_proj_weight.reshape(num_key_heads, -1, config.hidden_size)
                    q = in_proj_weight[:, :key_dim].reshape(-1, config.hidden_size)
                    k = in_proj_weight[:, key_dim:2 * key_dim].reshape(-1, config.hidden_size)
                    v = in_proj_weight[:, 2 * key_dim:qkv_dim].reshape(-1, config.hidden_size)
                    hf_state_dict['in_proj_qkv.weight'] = torch.concat([q, k, v], dim=0)
                    hf_state_dict['in_proj_z.weight'] = in_proj_weight[:, qkv_dim:].reshape(-1,
                                                                                            config.hidden_size).clone()
                if scale_inv is not None:
                    key_block = key_dim // self.fp8_block_size
                    qkv_block = qkv_dim // self.fp8_block_size
                    scale_inv = scale_inv.reshape(num_key_heads, -1, hidden_size_block)
                    q = scale_inv[:, :key_block].reshape(-1, hidden_size_block)
                    k = scale_inv[:, key_block:2 * key_block].reshape(-1, hidden_size_block)
                    v = scale_inv[:, 2 * key_block:qkv_block].reshape(-1, hidden_size_block)
                    hf_state_dict['in_proj_qkv.weight_scale_inv'] = torch.concat([q, k, v], dim=0)
                    hf_state_dict['in_proj_z.weight_scale_inv'] = scale_inv[:, qkv_block:].reshape(
                        -1, hidden_size_block).clone()
        if to_mcore:
            # See the in_proj_qkvz guard above: a pre-wrapped but non-target layer carries
            # no LoRA keys, and peft checkpoints leave base weights alone.
            if isinstance(mg_attn.in_proj_ba, LoraParallelLinear) and \
                    'in_proj_b.lora_A.weight' in hf_state_dict:
                lora_A = hf_state_dict['in_proj_b.lora_A.weight'].load()
                assert (lora_A == hf_state_dict['in_proj_a.lora_A.weight'].load()).all(), \
                    'Need to ensure BA\'s lora_A are consistent'
                b_lora_B = hf_state_dict['in_proj_b.lora_B.weight'].load()
                lora_B = torch.cat([
                    b_lora_B.reshape(num_key_heads, -1, b_lora_B.shape[-1]),
                    hf_state_dict['in_proj_a.lora_B.weight'].load().reshape(num_key_heads, -1, b_lora_B.shape[-1]),
                ],
                                   dim=1).reshape(-1, b_lora_B.shape[-1])
                self._set_weight(mg_attn.in_proj_ba.lora_A[self._adapter_name].weight, lora_A,
                                 'in_proj_ba.lora_A.weight')
                self._set_weight(mg_attn.in_proj_ba.lora_B[self._adapter_name].weight, lora_B,
                                 'in_proj_ba.lora_B.weight')
            elif not self._peft_format:
                in_proj_weight = torch.cat([
                    hf_state_dict[f'{key}.weight'].load().reshape(num_key_heads, -1, config.hidden_size)
                    for key in ['in_proj_b', 'in_proj_a']
                ],
                                           dim=1).reshape((-1, config.hidden_size))
                self._set_weight(mg_attn.in_proj_ba.weight, in_proj_weight, 'in_proj_ba.weight')
        else:
            a_dim = config.linear_num_value_heads // num_key_heads
            is_lora = self._reduce_lora_flag(False if mg_attn is
                                             None else isinstance(mg_attn.in_proj_ba, LoraParallelLinear))
            if is_lora:
                lora_A, _ = self._get_weight(
                    None if mg_attn is None else mg_attn.in_proj_ba.lora_A[self._adapter_name].weight.data,
                    f'in_proj_ba.lora_A.{self._adapter_name}.weight')
                lora_B, _ = self._get_weight(
                    None if mg_attn is None else mg_attn.in_proj_ba.lora_B[self._adapter_name].weight.data,
                    f'in_proj_ba.lora_B.{self._adapter_name}.weight')
                if lora_A is not None:
                    lora_B = lora_B.reshape(num_key_heads, -1, lora_B.shape[-1])
                    self._peft_target_modules.update({'in_proj_b', 'in_proj_a'})
                    for key in ['in_proj_b', 'in_proj_a']:
                        hf_state_dict[f'{key}.lora_A.weight'] = lora_A.clone()
                    hf_state_dict['in_proj_b.lora_B.weight'] = lora_B[:, :-a_dim].reshape(-1, lora_B.shape[-1]).clone()
                    hf_state_dict['in_proj_a.lora_B.weight'] = lora_B[:, -a_dim:].reshape(-1, lora_B.shape[-1]).clone()
            elif not self._peft_format:
                in_proj_weight, _ = self._get_weight(None if mg_attn is None else mg_attn.in_proj_ba.weight.data,
                                                     'in_proj_ba.weight')
                if in_proj_weight is not None:
                    in_proj_weight = in_proj_weight.reshape(num_key_heads, -1, config.hidden_size)
                    hf_state_dict['in_proj_b.weight'] = in_proj_weight[:, :-a_dim].reshape(-1,
                                                                                           config.hidden_size).clone()
                    hf_state_dict['in_proj_a.weight'] = in_proj_weight[:, -a_dim:].reshape(-1,
                                                                                           config.hidden_size).clone()
        return hf_state_dict

    def _set_linear_in_proj(self, mg_attn, hf_state_dict, to_mcore: bool):
        config = self.config
        num_key_heads = config.linear_num_key_heads
        key_dim = config.linear_key_head_dim
        value_dim = config.linear_value_head_dim * config.linear_num_value_heads // num_key_heads
        if to_mcore:
            # See the in_proj_qkvz guard above: a pre-wrapped but non-target layer carries
            # no LoRA keys, and peft checkpoints leave base weights alone.
            if isinstance(mg_attn.in_proj, LoraParallelLinear) and \
                    'in_proj_qkv.lora_A.weight' in hf_state_dict:
                lora_A = hf_state_dict['in_proj_qkv.lora_A.weight'].load()
                assert (lora_A == hf_state_dict['in_proj_z.lora_A.weight'].load()).all() and \
                       (lora_A == hf_state_dict['in_proj_b.lora_A.weight'].load()).all() and \
                       (lora_A == hf_state_dict['in_proj_a.lora_A.weight'].load()).all(), \
                       'Need to ensure QKVZBA\'s lora_A are consistent'
                qkv_lora_B = hf_state_dict['in_proj_qkv.lora_B.weight'].load()
                q_lora_B, k_lora_B, v_lora_B = torch.split(
                    qkv_lora_B, [key_dim * num_key_heads, key_dim * num_key_heads, value_dim * num_key_heads], dim=0)
                lora_B = torch.cat([
                    *(x.reshape(num_key_heads, -1, qkv_lora_B.shape[-1]) for x in [q_lora_B, k_lora_B, v_lora_B]),
                    *(hf_state_dict[f'{key}.lora_B.weight'].load().reshape(num_key_heads, -1, qkv_lora_B.shape[-1])
                      for key in ['in_proj_z', 'in_proj_b', 'in_proj_a'])
                ],
                                   dim=1).reshape(-1, qkv_lora_B.shape[-1])
                self._set_weight(mg_attn.in_proj.lora_A[self._adapter_name].weight, lora_A, 'in_proj.lora_A.weight')
                self._set_weight(mg_attn.in_proj.lora_B[self._adapter_name].weight, lora_B, 'in_proj.lora_B.weight')
            elif not self._peft_format:
                qkv = hf_state_dict['in_proj_qkv.weight'].load()
                q, k, v = torch.split(
                    qkv, [key_dim * num_key_heads, key_dim * num_key_heads, value_dim * num_key_heads], dim=0)
                in_proj_weight = torch.cat([
                    *(x.reshape(num_key_heads, -1, config.hidden_size) for x in [q, k, v]),
                    *(hf_state_dict[f'{key}.weight'].load().reshape(num_key_heads, -1, config.hidden_size)
                      for key in ['in_proj_z', 'in_proj_b', 'in_proj_a']),
                ],
                                           dim=1).reshape((-1, config.hidden_size))
                self._set_weight(mg_attn.in_proj.weight, in_proj_weight, 'in_proj.weight')
        else:
            qkv_dim = key_dim * 2 + value_dim
            z_dim = value_dim
            a_dim = config.linear_num_value_heads // num_key_heads
            is_lora = self._reduce_lora_flag(False if mg_attn is
                                             None else isinstance(mg_attn.in_proj, LoraParallelLinear))
            if is_lora:
                lora_A, _ = self._get_weight(
                    None if mg_attn is None else mg_attn.in_proj.lora_A[self._adapter_name].weight.data,
                    f'in_proj.lora_A.{self._adapter_name}.weight')
                lora_B, _ = self._get_weight(
                    None if mg_attn is None else mg_attn.in_proj.lora_B[self._adapter_name].weight.data,
                    f'in_proj.lora_B.{self._adapter_name}.weight')
                if lora_A is not None:
                    lora_B = lora_B.reshape(num_key_heads, -1, lora_B.shape[-1])
                    self._peft_target_modules.update({'in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a'})
                    for key in ['in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a']:
                        hf_state_dict[f'{key}.lora_A.weight'] = lora_A.clone()
                    q_lora_B = lora_B[:, :key_dim].reshape(-1, lora_B.shape[-1])
                    k_lora_B = lora_B[:, key_dim:2 * key_dim].reshape(-1, lora_B.shape[-1])
                    v_lora_B = lora_B[:, 2 * key_dim:qkv_dim].reshape(-1, lora_B.shape[-1])
                    hf_state_dict['in_proj_qkv.lora_B.weight'] = torch.concat([q_lora_B, k_lora_B, v_lora_B], dim=0)
                    hf_state_dict['in_proj_z.lora_B.weight'] = lora_B[:, qkv_dim:qkv_dim + z_dim].reshape(
                        -1, lora_B.shape[-1]).clone()
                    hf_state_dict['in_proj_b.lora_B.weight'] = lora_B[:, qkv_dim + z_dim:-a_dim].reshape(
                        -1, lora_B.shape[-1]).clone()
                    hf_state_dict['in_proj_a.lora_B.weight'] = lora_B[:, -a_dim:].reshape(-1, lora_B.shape[-1]).clone()
            elif not self._peft_format:
                in_proj_weight, _ = self._get_weight(None if mg_attn is None else mg_attn.in_proj.weight.data,
                                                     'in_proj.weight')
                if in_proj_weight is not None:
                    in_proj_weight = in_proj_weight.reshape(num_key_heads, -1, config.hidden_size)
                    q = in_proj_weight[:, :key_dim].reshape(-1, config.hidden_size)
                    k = in_proj_weight[:, key_dim:2 * key_dim].reshape(-1, config.hidden_size)
                    v = in_proj_weight[:, 2 * key_dim:qkv_dim].reshape(-1, config.hidden_size)
                    hf_state_dict['in_proj_qkv.weight'] = torch.concat([q, k, v], dim=0)
                    hf_state_dict['in_proj_z.weight'] = in_proj_weight[:, qkv_dim:(qkv_dim + z_dim)].reshape(
                        -1, config.hidden_size).clone()
                    hf_state_dict['in_proj_b.weight'] = in_proj_weight[:, (qkv_dim + z_dim):-a_dim].reshape(
                        -1, config.hidden_size).clone()
                    hf_state_dict['in_proj_a.weight'] = in_proj_weight[:, -a_dim:].reshape(-1,
                                                                                           config.hidden_size).clone()
        return hf_state_dict

    def _set_linear_attn_state(self, mg_attn, hf_state_dict, hf_prefix: str, layer_idx: int, to_mcore: bool):
        if to_mcore:
            hf_state_dict = self._remove_prefix(hf_state_dict, hf_prefix)
        else:
            hf_state_dict = {}
        config = self.config
        num_key_heads = config.linear_num_key_heads
        key_dim = config.linear_key_head_dim
        value_dim = config.linear_value_head_dim * config.linear_num_value_heads // num_key_heads
        if config.linear_decoupled_in_proj:
            hf_state_dict.update(self._set_linear_decoupled_in_proj(mg_attn, hf_state_dict, to_mcore))
        else:
            hf_state_dict.update(self._set_linear_in_proj(mg_attn, hf_state_dict, to_mcore))
        if not self._peft_format:
            if to_mcore:
                conv1d = hf_state_dict['conv1d.weight'].load()
                q_c, k_c, v_c = torch.split(
                    conv1d, [key_dim * num_key_heads, key_dim * num_key_heads, value_dim * num_key_heads], dim=0)
                conv1d = torch.cat([
                    *(x.reshape(num_key_heads, -1, *conv1d.shape[-2:]) for x in [q_c, k_c, v_c]),
                ],
                                   dim=1).reshape((-1, *conv1d.shape[-2:]))
                self._set_weight(mg_attn.conv1d.weight, conv1d, 'conv1d.weight')
            else:
                conv1d, _ = self._get_weight(None if mg_attn is None else mg_attn.conv1d.weight, 'conv1d.weight')
                if conv1d is not None:
                    conv1d = conv1d.reshape(num_key_heads, -1, *conv1d.shape[-2:])
                    q_c, k_c, v_c = torch.split(conv1d, [key_dim, key_dim, value_dim], dim=1)
                    q_c = q_c.reshape(-1, *q_c.shape[-2:])
                    k_c = k_c.reshape(-1, *k_c.shape[-2:])
                    v_c = v_c.reshape(-1, *v_c.shape[-2:])
                    conv1d = torch.concat([q_c, k_c, v_c], dim=0)
                    hf_state_dict['conv1d.weight'] = conv1d
        self._set_state_dict(mg_attn, 'dt_bias', hf_state_dict, 'dt_bias', to_mcore)
        self._set_state_dict(mg_attn, 'A_log', hf_state_dict, 'A_log', to_mcore)
        self._set_state_dict(mg_attn, 'out_norm.weight', hf_state_dict, 'norm.weight', to_mcore)
        self._set_state_dict(mg_attn, 'out_proj.weight', hf_state_dict, 'out_proj.weight', to_mcore)
        if to_mcore:
            hf_state_dict = {}
        else:
            hf_state_dict = self._add_prefix(hf_state_dict, hf_prefix)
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
        self._set_state_dict(mg_attn, 'linear_proj.weight', hf_state_dict, f'{self.hf_o_proj_key}.weight', to_mcore)
        if self.config.q_lora_rank is None:
            self._set_state_dict(mg_attn, 'linear_q_proj.weight', hf_state_dict, 'q_proj.weight', to_mcore)
        else:
            self._set_state_dict(mg_attn, 'linear_q_down_proj.weight', hf_state_dict, 'q_a_proj.weight', to_mcore)
            self._set_state_dict(mg_attn, 'linear_q_up_proj.weight', hf_state_dict, 'q_b_proj.weight', to_mcore)
        self._set_state_dict(mg_attn, 'linear_kv_down_proj.weight', hf_state_dict, 'kv_a_proj_with_mqa.weight',
                             to_mcore)
        self._set_state_dict(mg_attn, 'linear_kv_up_proj.weight', hf_state_dict, 'kv_b_proj.weight', to_mcore)
        if self.config.qk_layernorm:
            if self.config.experimental_attention_variant == 'dsa':
                if self.config.q_lora_rank is not None:
                    self._set_state_dict(mg_attn, 'q_layernorm.weight', hf_state_dict, 'q_a_layernorm.weight', to_mcore)
                self._set_state_dict(mg_attn, 'kv_layernorm.weight', hf_state_dict, 'kv_a_layernorm.weight', to_mcore)
            else:
                if self.config.q_lora_rank is not None:
                    self._set_state_dict(mg_attn, 'linear_q_up_proj.layer_norm_weight', hf_state_dict,
                                         'q_a_layernorm.weight', to_mcore)
                self._set_state_dict(mg_attn, 'linear_kv_up_proj.layer_norm_weight', hf_state_dict,
                                     'kv_a_layernorm.weight', to_mcore)
        if self.config.experimental_attention_variant == 'dsa':
            has_indexer = False if mg_attn is None else mg_attn.core_attention.indexer is not None
            has_indexer = self._reduce_tensor_pp_group(has_indexer, to_mcore)
            if has_indexer:
                indexer = None if mg_attn is None else mg_attn.core_attention.indexer
                hf_state_dict.update(self._set_indexer(indexer, hf_state_dict, 'indexer.', to_mcore))
        if to_mcore:
            hf_state_dict = {}
        else:
            hf_state_dict = self._add_prefix(hf_state_dict, hf_prefix)
        return hf_state_dict

    def _set_layer_attn(self, mg_layer, hf_state_dict, layer_idx: int, to_mcore: bool):
        mg_attn = None if mg_layer is None else mg_layer.self_attention
        if self.config.multi_latent_attention:
            hf_state_dict.update(
                self._set_mla_attn_state(mg_attn, hf_state_dict, f'{self.hf_attn_prefix}.', layer_idx, to_mcore))
            self._set_state_dict(mg_layer, 'input_layernorm.weight', hf_state_dict, self.hf_input_layernorm_key,
                                 to_mcore)
        else:
            hf_state_dict.update(
                self._set_attn_state(mg_attn, hf_state_dict, f'{self.hf_attn_prefix}.', layer_idx, to_mcore))
            self._set_state_dict(mg_layer, 'self_attention.linear_qkv.layer_norm_weight', hf_state_dict,
                                 self.hf_input_layernorm_key, to_mcore)
        return hf_state_dict

    def _set_layer_mlp(self, mg_layer, hf_state_dict, layer_idx: int, to_mcore: bool, is_mtp: bool = False):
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
            self._set_state_dict(mg_layer, 'pre_mlp_layernorm.weight', hf_state_dict,
                                 self.hf_post_attention_layernorm_key, to_mcore)
        else:
            hf_state_dict.update(
                self._set_mlp_state(mg_mlp, hf_state_dict, f'{self.hf_mlp_prefix}.', layer_idx, to_mcore))
            self._set_state_dict(mg_layer, 'mlp.linear_fc1.layer_norm_weight', hf_state_dict,
                                 self.hf_post_attention_layernorm_key, to_mcore)
        return hf_state_dict

    def _set_hyper_connection(self, mg_layer, hf_state_dict, layer_idx, to_mcore):

        for key, hf_key in zip(['self_attention_hyper_connection', 'mlp_hyper_connection'], ['attn', 'ffn']):
            hyper_connection = None if mg_layer is None else getattr(mg_layer, key)
            self._set_state_dict(hyper_connection, 'mapping_proj.weight', hf_state_dict, f'hc_{hf_key}_fn', to_mcore)
            self._set_state_dict(hyper_connection, 'bias', hf_state_dict, f'hc_{hf_key}_base', to_mcore)
            has_hyper_connection = hyper_connection is not None
            has_hyper_connection = self._reduce_tensor_pp_group(has_hyper_connection, to_mcore)
            # ``alpha_*`` are frozen base params written outside ``_set_state_dict``, so they need
            # the peft guard to stay out of adapter checkpoints (same as the Engram export guard).
            if has_hyper_connection and not self._peft_format:
                if to_mcore:
                    alpha = hf_state_dict[f'hc_{hf_key}_scale'].load()
                    for i, alpha_suffix in enumerate(['pre', 'post', 'res']):
                        getattr(hyper_connection, f'alpha_{alpha_suffix}').data[:] = alpha[i]
                else:
                    alpha = None
                    if hyper_connection is not None:
                        alpha = []
                        for alpha_suffix in ['pre', 'post', 'res']:
                            alpha.append(getattr(hyper_connection, f'alpha_{alpha_suffix}', None))
                        alpha = torch.concat(alpha, dim=0)
                    hf_state_dict[f'hc_{hf_key}_scale'] = self._get_weight(alpha, 'alpha')[0]

    def _set_layer_state(self, mg_layer, hf_state_dict, hf_prefix: str, layer_idx: int, to_mcore: bool):
        hf_prefix = f'{hf_prefix}{layer_idx}.'
        if to_mcore:
            hf_state_dict = self._remove_prefix(hf_state_dict, hf_prefix)
        else:
            hf_state_dict = {}
        hf_state_dict.update(self._set_layer_attn(mg_layer, hf_state_dict, layer_idx, to_mcore))
        hf_state_dict.update(self._set_layer_mlp(mg_layer, hf_state_dict, layer_idx, to_mcore))
        if self.config.enable_hyper_connections:
            self._set_hyper_connection(mg_layer, hf_state_dict, layer_idx, to_mcore)

        if to_mcore:
            hf_state_dict = {}
        else:
            hf_state_dict = self._add_prefix(hf_state_dict, hf_prefix)
        return hf_state_dict

    def _set_word_embeddings(self, mg_model, hf_state_dict, to_mcore):
        lm_model = mg_model.language_model if self.is_multimodal else mg_model
        self._set_state_dict(lm_model, 'embedding.word_embeddings.weight', hf_state_dict, self.hf_embed_key, to_mcore)

    def _convert_pre_process(self, mg_model, hf_state_dict, hf_prefix: str, to_mcore):
        if to_mcore:
            hf_state_dict = self._remove_prefix(hf_state_dict, hf_prefix)
        else:
            hf_state_dict = {}
        self._set_word_embeddings(mg_model, hf_state_dict, to_mcore)
        if self.is_multimodal and not self.config.language_model_only:
            for prefix, mg_prefix in self.module_mapping.items():
                mg_module = deep_getattr(mg_model, f'visual.{mg_prefix}')
                hf_state_dict.update(self._set_module(mg_module, hf_state_dict, f'{hf_prefix}{prefix}.', to_mcore))
            generator = getattr(self.config.model_meta.visual_cls, '_generator', None) or []
            if not self._peft_format and generator and is_master():
                generator_sd = getattr(self, '_generator_sd', None)
                if to_mcore and not generator_sd:
                    self._generator_sd = {
                        k: v.load()
                        for k, v in hf_state_dict.items() if any(k.startswith(gen_key) for gen_key in generator)
                    }
                elif not to_mcore and generator_sd and self._only_master_rank:
                    hf_state_dict.update(self._generator_sd)
        if to_mcore:
            hf_state_dict = {}
        else:
            hf_state_dict = self._add_prefix(hf_state_dict, hf_prefix)
        return hf_state_dict

    def _convert_post_process(self, mg_model, hf_state_dict, hf_prefix: str, to_mcore):
        if to_mcore:
            hf_state_dict = self._remove_prefix(hf_state_dict, hf_prefix)
        else:
            hf_state_dict = {}
        lm_model = mg_model.language_model if self.is_multimodal else mg_model
        if self.config.task_type != 'embedding':
            if self.config.task_type == 'seq_cls':
                # A seq_cls head is NEVER tied to the vocab embedding: load score.weight when present,
                # else initialize it; always export it on save. The tied branch would crash.
                if not to_mcore or self.hf_score_key in hf_state_dict:
                    self._set_state_dict(lm_model, 'output_layer.weight', hf_state_dict, self.hf_score_key, to_mcore)
                else:
                    # A causal_lm checkpoint has no score.weight, so this head has no weight source.
                    # Construction cannot supply one either: ModelConfig.perform_initialization=False
                    # makes TELinear's condition_init_method replace init_method with a no-op. Initialize
                    # explicitly, the same way an absent MTP block is handled.
                    head_weight = lm_model.output_layer.weight
                    if head_weight is not None:
                        self.config.init_method(head_weight.data)
                        logger.info(f'{self.hf_score_key} not found in the checkpoint; '
                                    'randomly initializing the sequence-classification head.')
            elif self.config.untie_embeddings_and_output_weights:
                if not to_mcore or self.hf_lm_head_key in hf_state_dict:
                    self._set_state_dict(lm_model, 'output_layer.weight', hf_state_dict, self.hf_lm_head_key, to_mcore)
            elif to_mcore and lm_model.output_layer.weight is not None:
                self._set_state_dict(lm_model, 'output_layer.weight', hf_state_dict, self.hf_embed_key, to_mcore)
        self._set_final_layernorm(lm_model, hf_state_dict, to_mcore)

        if to_mcore:
            hf_state_dict = {}
        else:
            hf_state_dict = self._add_prefix(hf_state_dict, hf_prefix)
        return hf_state_dict

    def _set_final_layernorm(self, lm_model, hf_state_dict, to_mcore):
        self._set_state_dict(lm_model, 'decoder.final_layernorm.weight', hf_state_dict, self.hf_final_layernorm_key,
                             to_mcore)

    def _convert_additional_layers(self, mg_model, hf_state_dict, hf_prefix, to_mcore, is_pp_last_stage):
        """Extension point for model-specific auxiliary stacks outside standard MTP."""
        return ()

    def patch_export_hf_config(self, hf_config):
        """Extension point to clean model-specific markers on the EXPORTED HF config.

        Called by the host on a deepcopy of the HF config right before it is saved next to
        the exported weights, so mutations never touch the live in-memory config. The base
        implementation is a no-op; models whose source checkpoints carry layout/quantization
        markers that do not describe the exported BF16 weights override this.
        """
        pass

    def _convert_hf_state_dict(self, hf_state_dict, to_mcore):
        res = {}
        for k, v in hf_state_dict.items():
            for old_key, new_key in self.hf_state_dict_mapping.items():
                if not to_mcore:
                    old_key, new_key = new_key, old_key
                if k.startswith(old_key):
                    k = k.replace(old_key, new_key)
                    break
            res[k] = v
        return res

    def _convert(self, mg_models, hf_state_dict, hf_prefix: str, to_mcore: bool, tqdm_desc: str = 'Converting: '):
        self._pending_export_iter = None
        if to_mcore:
            hf_state_dict = self._remove_prefix(hf_state_dict, hf_prefix)
            hf_state_dict = self._convert_hf_state_dict(hf_state_dict, to_mcore)
        else:
            hf_state_dict = {}
        mg_models = iter(mg_models)
        mg_model = next(mg_models)
        is_pp_first_stage = mpu.is_pipeline_first_stage(ignore_virtual=False, vp_stage=mg_model.vp_stage)
        is_pp_last_stage = mpu.is_pipeline_last_stage(ignore_virtual=False, vp_stage=mg_model.vp_stage)
        if not to_mcore or is_pp_first_stage:
            hf_state_dict.update(self._convert_pre_process(mg_model, hf_state_dict, '', to_mcore))
        if to_mcore:
            yield
        else:
            hf_state_dict = self._convert_hf_state_dict(hf_state_dict, to_mcore)
            yield from list(self._add_prefix(hf_state_dict, hf_prefix).items())
            hf_state_dict = {}
        layer_idx = 0
        disable_tqdm = self._disable_tqdm or not is_master()
        prog_bar = tqdm(range(self.config.num_layers), dynamic_ncols=True, desc=tqdm_desc, disable=disable_tqdm)
        while layer_idx < self.config.num_layers:
            lm_model = mg_model.language_model if self.is_multimodal else mg_model
            if len(lm_model.decoder.layers) > 0:
                start_idx = lm_model.decoder.layers[0].layer_number - 1
                mg_layer_available = (start_idx <= layer_idx < lm_model.decoder.layers[-1].layer_number)
            else:
                mg_layer_available = False
            if mg_layer_available:
                mg_layer = lm_model.decoder.layers[layer_idx - start_idx]
            else:
                if to_mcore:
                    layer_idx += 1
                    prog_bar.update()
                    continue
                else:
                    mg_layer = None
            if not to_mcore and self.pp_size > 1:
                has_model = torch.tensor([mg_layer is not None], dtype=torch.bool, device='cuda')
                dist.all_reduce(has_model, group=self.pp_group)
                if not has_model:
                    mg_model = next(mg_models)  # compat vpp
                    continue
            res = self._set_layer_state(mg_layer, hf_state_dict, f'{self.hf_layers_prefix}.', layer_idx, to_mcore)
            layer_idx += 1
            prog_bar.update()
            if to_mcore:
                yield
            else:
                res = self._convert_hf_state_dict(res, to_mcore)
                # Drain staged PLE table shards first: they are produced one at a time so the
                # 100GB-scale table never accumulates in host memory.
                yield from self._drain_pending_export(hf_prefix)
                yield from self._add_prefix(res, hf_prefix).items()
                hf_state_dict = {}

        if (not to_mcore or is_pp_last_stage) and self.config.mtp_num_layers:
            lm_model = mg_model.language_model if self.is_multimodal else mg_model
            if to_mcore and self.pp_rank > 0:
                self._set_state_dict(lm_model, 'embedding.word_embeddings.weight', hf_state_dict, self.hf_embed_key,
                                     to_mcore)
            from mcore_bridge.model.mtp import get_physical_mtp_count
            if not to_mcore:
                phys_count = self._reduce_mtp_physical_count(lm_model)
            else:
                # Import: only the owning (last) stage reaches here.
                phys_count = get_physical_mtp_count(lm_model)
            layer_idx = 0
            while layer_idx < phys_count:
                res = self._convert_mtp_layer(lm_model, hf_state_dict, f'{self.hf_mtp_prefix}.', layer_idx, to_mcore)
                layer_idx += 1
                if to_mcore:
                    yield
                else:
                    res = self._convert_hf_state_dict(res, to_mcore)
                    yield from list(self._add_prefix(res, hf_prefix).items())
                    hf_state_dict = {}
        yield from self._convert_additional_layers(mg_model, hf_state_dict, hf_prefix, to_mcore, is_pp_last_stage)
        if not to_mcore or is_pp_last_stage:
            hf_state_dict.update(self._convert_post_process(mg_model, hf_state_dict, '', to_mcore))
        if to_mcore:
            yield
        else:
            hf_state_dict = self._convert_hf_state_dict(hf_state_dict, to_mcore)
            yield from list(self._add_prefix(hf_state_dict, hf_prefix).items())
        prog_bar.close()

    def _drain_pending_export(self, hf_prefix: str):
        """Yield (and release) the PLE table shards staged by _set_layer_ple."""
        it, self._pending_export_iter = self._pending_export_iter, None
        if it is None:
            return
        for k, v in it:
            if v is None:
                continue
            yield from self._add_prefix(self._convert_hf_state_dict({k: v}, False), hf_prefix).items()

    def _convert_mtp_extra(self, mtp_layer, hf_state_dict, to_mcore, origin_hf_state_dict):
        for key in ['enorm.weight', 'hnorm.weight', 'eh_proj.weight']:
            self._set_state_dict(mtp_layer, key, hf_state_dict, key, to_mcore)
        self._fp8_skip_modules.update({'eh_proj'})
        self._set_state_dict(mtp_layer, 'final_layernorm.weight', hf_state_dict, self.hf_mtp_final_layernorm_key,
                             to_mcore)

    def _reduce_mtp_physical_count(self, lm_model) -> int:
        """PP export: obtain the physical MTP layer count from the owning stage
        so every rank iterates the same number of times (collective safety)."""
        from mcore_bridge.model.mtp import get_physical_mtp_count
        local = get_physical_mtp_count(lm_model)
        if self.pp_size <= 1:
            return local
        t = torch.tensor([local], dtype=torch.long, device='cuda')
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.pp_group)
        return int(t.item())

    def _convert_mtp_layer(self, lm_model, hf_state_dict, hf_prefix: str, layer_idx: int, to_mcore: bool):
        mtp_layer = lm_model.mtp.layers[layer_idx] if hasattr(lm_model, 'mtp') else None
        if self.hf_mtp_prefix == self.hf_layers_prefix:
            hf_layer_idx = layer_idx + self.config.num_layers
        else:
            hf_layer_idx = layer_idx
        hf_prefix = f'{hf_prefix}{hf_layer_idx}.'
        if to_mcore:
            origin_hf_state_dict = hf_state_dict
            hf_state_dict = self._remove_prefix(hf_state_dict, hf_prefix)
            if len(hf_state_dict) == 0:
                if self._peft_format:
                    return {}
                expected = f'{hf_prefix}*'
                if not self.config.mtp_allow_random_init:
                    raise ValueError(f'MTP weights not found under {expected} (expected '
                                     f'{self.config.mtp_num_layers} physical set(s) after the {self.config.num_layers} '
                                     'decoder layers). Set mtp_shared_weights=True to reuse one set across depths, or '
                                     'mtp_allow_random_init=True to train MTP from random init.')
                logger.warning(f'MTP Layer {mtp_layer.layer_number} weights not found under {expected}; '
                               'randomly initializing (mtp_allow_random_init=True).')
                for param in mtp_layer.parameters():
                    if param.ndim == 2:
                        mtp_layer.config.init_method(param.data)
                return {}
        else:
            origin_hf_state_dict = {}
            hf_state_dict = {}
        self._convert_mtp_extra(mtp_layer, hf_state_dict, to_mcore, origin_hf_state_dict)
        transformer_layer = None if mtp_layer is None else mtp_layer.mtp_model_layer
        self._convert_mtp_embeds(lm_model, hf_state_dict, to_mcore)
        hf_state_dict.update(self._set_layer_attn(transformer_layer, hf_state_dict, -1, to_mcore))
        hf_state_dict.update(self._set_layer_mlp(transformer_layer, hf_state_dict, -1, to_mcore, is_mtp=True))
        if self.config.enable_hyper_connections:
            self._set_hyper_connection(transformer_layer, hf_state_dict, -1, to_mcore)

        if to_mcore:
            hf_state_dict = {}
        else:
            hf_state_dict = self._add_prefix(hf_state_dict, hf_prefix)
            hf_state_dict.update(origin_hf_state_dict)
        return hf_state_dict

    def _convert_mtp_embeds(self, lm_model, hf_state_dict, to_mcore):
        if not to_mcore and self.llm_model_type in {'deepseek_v3', 'deepseek_v32', 'glm4_moe', 'glm4_moe_lite'}:
            self._set_state_dict(lm_model, 'embedding.word_embeddings.weight', hf_state_dict, 'embed_tokens.weight',
                                 to_mcore)
            if self.config.untie_embeddings_and_output_weights:
                self._set_state_dict(lm_model, 'output_layer.weight', hf_state_dict, 'shared_head.head.weight',
                                     to_mcore)

    def load_weights(
        self,
        mg_models,
        hf_model_dir: str,
        peft_format: bool = False,
        adapter_name: str = 'default',
        converter: Optional[Callable] = None,
    ):
        """Load weights from safetensors (HuggingFace) format into Megatron model.

        Args:
            mg_models: List of Megatron model instances to export.
            hf_model_dir: Path to the safetensors model directory.
            peft_format: Whether the weights are in PEFT (LoRA, etc.) format. Defaults to False.
                If True, loads LoRA delta weights. If False, loads the full model weights.
            adapter_name: Name of the adapter for PEFT models. Defaults to 'default'.
            converter: Used to perform key-value conversion on the newly loaded state_dict.
        """
        self._peft_format = peft_format
        self._adapter_name = adapter_name
        if not peft_format:
            self._source_model_dir = hf_model_dir
        mg_models = unwrap_model(mg_models)
        self._disable_tqdm = False
        self._is_saving = False
        with torch.no_grad(), SafetensorLazyLoader(hf_model_dir, peft_format=peft_format) as loader:
            state_dict = loader.get_state_dict()
            if peft_format and has_fused_expert_lora(state_dict):
                # An adapter written for PEFT stacks the experts of a layer, so its rows and columns count
                # experts; the model holds one expert segment per rank. Split it before the converter,
                # which sizes a factor by its rank.
                state_dict = split_fused_expert_lora(
                    state_dict, self.config.num_moe_experts, target_parameters=_adapter_target_parameters(hf_model_dir))
            if converter:
                new_state_dict = {}
                for k, v in state_dict.items():
                    kv = converter(k, v)
                    if kv is None:
                        continue
                    k, v = kv
                    new_state_dict[k] = v
                state_dict = new_state_dict
            hf_prefix = 'base_model.model.' if peft_format else ''
            # The expert split and the converter materialize plain tensors, while every import call
            # site below reads through .load(); keep that protocol uniform across the whole dict.
            state_dict = {k: v if hasattr(v, 'load') else LazyTensor(tensor=v) for k, v in state_dict.items()}
            for mg_model in mg_models:
                list(self._convert([mg_model], state_dict, hf_prefix, True, 'Loading: '))

    def export_weights(
        self,
        mg_models,
        target_device=None,
        only_master_rank: bool = False,
        peft_format: bool = False,
        adapter_name: str = 'default',
        converter: Optional[Callable] = None,
        tqdm_desc: str = 'Exporting: ',
        disable_tqdm: bool = True,
        _is_saving: bool = False,
        skip_unsupported_export: bool = False,
        include_module_names: Optional[List[str]] = None,
    ):
        """Export Megatron model weights to safetensors (HuggingFace) format as a generator.

        This method yields weight tensors one by one for streaming save operations or RL weight synchronization,
        preventing all weights from being loaded into memory simultaneously.

        Args:
            mg_models: List of Megatron model instances to export.
            target_device: Target device for exported tensors (e.g., 'cpu'). Defaults to None (current device, cuda).
            only_master_rank: Whether to export only on the master rank in distributed settings. Defaults to False.
            peft_format: Whether to export in PEFT (LoRA, etc.) format. Defaults to False.
                - If True, exports only LoRA delta weights. If False, exports the complete model weights
                (e.g., after merge-lora or full-parameter fine-tuning).
            adapter_name: Name of the adapter for PEFT models. Defaults to 'default'.
            converter: Used to perform key-value conversion on the newly exported state_dict.
            tqdm_desc: Description text for the progress bar. Defaults to 'Exporting: '.
            disable_tqdm: Whether to disable the tqdm progress bar. Defaults to True.
            skip_unsupported_export: When True, weights whose Megatron->HF export is not implemented
                are silently skipped instead of raising (RL weight sync); checkpoint save keeps False.
            include_module_names: Optional leaf module names to export (e.g. LoRA targets for a
                merged delta sync); None exports the whole model, an empty list is rejected.

        Yields:
            Tuple[str, torch.Tensor]: Key-value pairs of parameter names and tensors.
        """
        self._target_device = target_device
        self._only_master_rank = only_master_rank
        self._peft_format = peft_format
        self._adapter_name = adapter_name
        self._disable_tqdm = disable_tqdm
        self._is_saving = _is_saving
        self._skip_unsupported_export = skip_unsupported_export
        if include_module_names is not None and not include_module_names:
            raise ValueError('include_module_names must be non-empty; pass None to export all weights')
        self._include_module_names = set(include_module_names) if include_module_names is not None else None
        self._peft_target_modules = set()
        self._peft_modules_to_save = set()
        self._fp8_skip_modules = set()
        hf_prefix = 'base_model.model.' if peft_format else ''
        mg_models = unwrap_model(mg_models)
        for i, mg_model in enumerate(mg_models):
            if isinstance(mg_model, PeftModel):
                mg_models[i] = mg_model.model
        self.config = mg_models[0].config
        exported = 0

        def _converted():
            nonlocal exported
            for k, v in self._convert(mg_models, {}, hf_prefix, False, tqdm_desc=tqdm_desc):
                if converter and v is not None:
                    kv = converter(k, v)
                    if kv is None:
                        continue
                    k, v = kv
                if v is not None:
                    exported += 1
                yield k, v

        with torch.no_grad():
            if peft_format:
                # The ONE normalization point for both save and weight sync: folding regroups a whole
                # layer, so collect the adapter first (small next to the model). Base weights stream.
                for k, v in fuse_packed_expert_lora(dict(_converted()))[0].items():
                    yield k, v
            else:
                yield from _converted()
        if self._include_module_names is not None and exported == 0:
            raise RuntimeError(f'export_weights matched no weights for include_module_names='
                               f'{sorted(self._include_module_names)}')

    def save_weights(
        self,
        mg_models,
        output_dir: str,
        peft_format: bool = False,
        adapter_name: str = 'default',
        converter: Optional[Callable] = None,
        max_shard_size: str = '5GB',
        save_missing_weights: Union[bool, str] = False,
    ) -> Set[str]:
        """Save Megatron model checkpoint in safetensors (HuggingFace) format.

        This method converts and saves Megatron model weights to safetensors format,
        supporting both full model and PEFT (LoRA, etc.) formats.
        Only the master rank performs the actual save operation in distributed settings.

        Args:
            mg_models: List of Megatron model instances to save.
            output_dir: Directory path to save the model weights.
            peft_format: Whether to save in PEFT (LoRA, etc.) format. Defaults to False.
                If True, saves LoRA delta weights. If False, saves the complete model weights
                (e.g., after merge-lora or full-parameter fine-tuning).
            adapter_name: Name of the adapter for PEFT models. Defaults to 'default'.
            converter: Used to perform key-value conversion on the newly exported state_dict.
            max_shard_size: Maximum size of a single storage file, default is '5GB'.
            save_missing_weights: Whether to copy tensors that exist in the source checkpoint but are
                absent from the exported weights, such as submodules Megatron does not support. Pass a
                path to specify the source checkpoint, otherwise the one recorded by `load_weights` is
                used. Ignored when `peft_format` is True.

        Returns:
            The keys that were written.
        """
        gc_collect()
        saver = StreamingSafetensorSaver(save_dir=output_dir, max_shard_size=max_shard_size, peft_format=peft_format)
        mg_models = unwrap_model(mg_models)
        saved_keys = set()
        exported = self.export_weights(
            mg_models,
            target_device='cpu',
            only_master_rank=True,
            peft_format=peft_format,
            adapter_name=adapter_name,
            converter=converter,
            tqdm_desc='Saving: ',
            disable_tqdm=False,
            _is_saving=True)
        for k, v in exported:
            saver.add_tensor(k, v)
            saved_keys.add(k)
        if save_missing_weights and not peft_format:
            source_model_dir = save_missing_weights if isinstance(save_missing_weights, str) else None
            self._save_missing_weights(saver, saved_keys, source_model_dir)
        saver.finalize()
        dist.barrier()  # Ensure all weights are saved completely
        return saved_keys

    def _normalize_missing_weight_key(self, key: str) -> str:
        """Return the identity used to detect aliases while restoring source-only weights."""
        return key

    def _save_missing_weights(self, saver, saved_keys, source_model_dir=None) -> None:
        """Copy tensors present in the source checkpoint but absent from the exported ones,
        so weights of submodules Megatron does not materialize are not lost from the save.
        """
        source_model_dir = source_model_dir or self._source_model_dir
        if source_model_dir is None or not is_master():
            return
        if not os.path.isdir(source_model_dir):
            logger.warning(f'Source model dir does not exist, skip restoring missing weights: {source_model_dir}')
            return
        with SafetensorLazyLoader(source_model_dir) as loader:
            state_dict = loader.get_state_dict()
            saved_identities = {self._normalize_missing_weight_key(key) for key in saved_keys}
            missing_keys = sorted(
                key for key in state_dict if self._normalize_missing_weight_key(key) not in saved_identities)
            if not missing_keys:
                return
            logger.info(f'Restoring {len(missing_keys)} weights from the source checkpoint '
                        f'that were not exported by Megatron, e.g. {missing_keys[:3]}.')
            for key in missing_keys:
                saver.add_tensor(key, state_dict[key].load())

    @contextmanager
    def _patch_hf_initialize_weight(self):

        _origin_initialize_weight = PreTrainedModel._initialize_weights

        def _initialize_weight(self, *args, **kwargs):
            return

        PreTrainedModel._initialize_weights = _initialize_weight
        try:
            yield
        finally:
            PreTrainedModel._initialize_weights = _origin_initialize_weight

    @contextmanager
    def _patch_device_meta(self, model_cls):
        __origin_init__ = model_cls.__init__

        def __init__(self, *args, **kwargs):
            with torch.device('meta'):
                __origin_init__(self, *args, **kwargs)

        model_cls.__init__ = __init__

        try:
            yield
        finally:
            model_cls.__init__ = __origin_init__

    def _get_meta_model_context(self, ignore_init_model_cls=None):
        ignore_init_model_cls = ignore_init_model_cls or []
        if not isinstance(ignore_init_model_cls, list):
            ignore_init_model_cls = [ignore_init_model_cls]
        context_list = [self._patch_device_meta(model_cls) for model_cls in ignore_init_model_cls]
        context_list.append(self._patch_hf_initialize_weight())
        return ContextManagers(context_list)


class MultimodalGPTBridge(GPTBridge):
    hf_layers_prefix = 'model.language_model.layers'
    hf_embed_key = 'model.language_model.embed_tokens.weight'
    hf_final_layernorm_key = 'model.language_model.norm.weight'
