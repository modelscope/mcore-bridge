# Copyright (c) ModelScope Contributors. All rights reserved.
"""Test tiering: unmarked runs on CPU, ``accel(n)`` needs n accelerators (skip when fewer),
``slow`` is daily-only (``pytest -m "not slow"`` on a PR)."""
import ctypes
import importlib.util
import os
import pytest
import sys


def _preload_pip_cudnn():
    """Load the pip cuDNN main library and all sublibraries RTLD_GLOBAL before TE loads.

    Prevents mixing system and pip cuDNN installations (same SONAME); no-op without the pip wheel.
    """
    spec = importlib.util.find_spec('nvidia.cudnn')
    if spec is None or not spec.submodule_search_locations:
        return
    libdir = os.path.join(spec.submodule_search_locations[0], 'lib')
    main = os.path.join(libdir, 'libcudnn.so.9')
    if not os.path.exists(main):
        return
    ctypes.CDLL(main, mode=ctypes.RTLD_GLOBAL)
    for name in sorted(os.listdir(libdir)):
        if name.startswith('libcudnn_') and name.endswith('.so.9'):
            ctypes.CDLL(os.path.join(libdir, name), mode=ctypes.RTLD_GLOBAL)


_preload_pip_cudnn()

#: file stem -> accelerators needed; every other test file stays CPU-tier.
ACCEL_FILES = {
    'test_deepseek_v41_engram': 1,
    'test_deepseek_v41_packing_cp': 2,
    'test_f18_mlp_padding_free_cp': 2,
    'test_gdn_sp_projection_params': 1,
    'test_glm5_hybrid': 1,
    'test_glm5_next': 1,
    'test_hybrid_compat': 1,
    'test_lora_replicated_base': 1,
    'test_llm': 1,
    'test_mllm': 1,
    'test_mtp_checkpoint': 1,
    'test_mtp_runtime': 1,
    'test_nemo_speechlm': 1,
    'test_nemotron_omni': 1,
    'test_ple_cp_grad': 1,
    'test_ple_fp8_scale': 1,
    'test_ple_kernels': 1,
    'test_ple_sp_tp_grad': 1,
    'test_qsa_indexer': 1,
    'test_qsa_packed_documents': 1,
    'test_qsa_sparse_kernels': 1,
    'test_qwen4_exp_mtp': 1,
    'test_qwen4_exp_units': 1,
    # legacy swift export path: MegatronExportArguments initializes an nccl process group.
    'test_save_missing_weights': 1,
}

#: Legacy swift export conversion-precision e2e: real model weights, minutes per model, warm-cache
#: only (each _test_model skips a cold miss). Daily tier, never the PR gate.
SLOW_FILES = {'test_llm', 'test_mllm'}


def _accelerator_count() -> int:
    try:
        import torch
    except ImportError:
        return 0
    if torch.cuda.is_available():
        return torch.cuda.device_count()
    npu = getattr(torch, 'npu', None)
    return npu.device_count() if npu is not None and npu.is_available() else 0


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: daily tier, may run long')
    config.addinivalue_line('markers', 'accel(N): needs at least N accelerators (skip when fewer)')


def pytest_collection_modifyitems(config, items):
    has_megatron = importlib.util.find_spec('megatron.core') is not None
    available = _accelerator_count()
    for item in items:
        if not has_megatron:
            item.add_marker(pytest.mark.skip(reason='megatron-core not installed'))
            continue
        needed = ACCEL_FILES.get(item.path.stem)
        marker = item.get_closest_marker('accel')
        if marker is not None:
            needed = max(needed or 0, marker.args[0] if marker.args else 1)
        if needed is not None:
            item.add_marker(pytest.mark.accel(needed))
            if available < needed:
                item.add_marker(pytest.mark.skip(reason=f'needs {needed} accelerator(s), found {available}'))
        if item.path.stem in SLOW_FILES:
            item.add_marker(pytest.mark.slow)


@pytest.fixture(scope='module', autouse=True)
def isolated_distributed_state():
    import torch.distributed as dist

    if not dist.is_available() or dist.is_initialized():
        yield
        return
    yield
    if dist.is_initialized():
        parallel_state = sys.modules.get('megatron.core.parallel_state')
        if parallel_state is not None and parallel_state.model_parallel_is_initialized():
            parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
