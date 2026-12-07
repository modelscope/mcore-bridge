# Copyright (c) ModelScope Contributors. All rights reserved.
from .dequantizer import Fp8Dequantizer, MxFp4Dequantizer, PackedDequantizer, dequant_mxfp4, fp4_to_fp8, unpack_e2m1
from .env import get_dist_setting, get_node_setting, is_dist, is_last_rank, is_local_master, is_master
from .import_utils import _LazyModule, is_flash_attn_3_available
from .logger import get_logger
from .megatron_utils import (
                             get_local_layer_specs,
                             get_num_samples,
                             reconstruct_tensor_cp,
                             roll_tensor,
                             set_random_seed,
                             split_cp_inputs,
)
from .quantizer import ceil_to_ue8m0, per_block_cast_to_fp8, per_token_cast_to_mxfp4, quantize_dsv41_export_value
from .safetensors import SafetensorLazyLoader, StreamingSafetensorSaver
from .torch_utils import gc_collect, get_current_device, safe_ddp_context, to_device
from .utils import deep_getattr, get_env_args, json_parse_to_dict, patch_deepcopy, use_ngram_embedding_cpu_offload
