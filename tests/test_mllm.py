# Copyright (c) ModelScope Contributors. All rights reserved.

import os

import pytest


@pytest.fixture(autouse=True)
def _convert_precision_env(monkeypatch):
    # Per-test, not module import: a leaked SWIFT_TEST_CONVERT_PRECISION=1 makes later
    # export suites skip the mcore disk save entirely (silent missing checkpoint).
    monkeypatch.setenv('SWIFT_TEST_CONVERT_PRECISION', '1')


def _test_model(model_id, **kwargs):
    import pytest
    from modelscope import snapshot_download
    from swift import ExportArguments, export_main
    # These conversion-precision e2e ride whatever the warm cache holds; a cold miss skips
    # rather than pulling a 100B+ snapshot into a test run (daily tier, manual warm-up).
    try:
        snapshot_download(model_id, local_files_only=True)
    except Exception as e:
        pytest.skip(f'model not cached locally: {model_id} ({type(e).__name__})')
    if model_id.endswith('mcore') or 'megatron_output' in model_id and 'hf' not in model_id:
        export_main(
            ExportArguments(
                mcore_model=model_id,
                to_hf=True,
                exist_ok=True,
                test_convert_precision=True,
                torch_dtype='bfloat16',
                **kwargs,
            ))
    else:
        export_main(
            ExportArguments(
                model=model_id,
                to_mcore=True,
                exist_ok=True,
                test_convert_precision=True,
                torch_dtype='bfloat16',
                **kwargs,
            ))


def test_qwen2_5_vl():
    os.environ['MAX_PIXELS'] = str(1280 * 28 * 28)
    _test_model('Qwen/Qwen2.5-VL-7B-Instruct')


def test_qwen2_vl():
    os.environ['MAX_PIXELS'] = str(1280 * 28 * 28)
    _test_model('Qwen/Qwen2-VL-7B-Instruct')


def test_qwen2_5_omni():
    os.environ['MAX_PIXELS'] = str(1280 * 28 * 28)
    _test_model('Qwen/Qwen2.5-Omni-7B')


def test_internvl3():
    _test_model('OpenGVLab/InternVL3-8B')
    # _test_model('OpenGVLab/InternVL3-1B')


def test_internvl3_5():
    _test_model('OpenGVLab/InternVL3_5-1B')


def test_internvl3_5_moe():
    # _test_model('OpenGVLab/InternVL3_5-30B-A3B')
    _test_model('OpenGVLab/InternVL3_5-GPT-OSS-20B-A4B-Preview')


def test_internvl3_hf():
    _test_model('OpenGVLab/InternVL3-1B-hf')


def test_internvl3_5_hf():
    _test_model('OpenGVLab/InternVL3_5-1B-HF')


def test_internvl3_5_moe_hf():
    # _test_model('OpenGVLab/InternVL3_5-30B-A3B-HF')
    _test_model('OpenGVLab/InternVL3_5-GPT-OSS-20B-A4B-Preview-HF')


def test_glm4_5v():
    _test_model('ZhipuAI/GLM-4.5V')


def test_glm4_6v_flash():
    _test_model('ZhipuAI/GLM-4.1V-9B-Thinking')
    # _test_model('ZhipuAI/GLM-4.6V-Flash')


def test_ovis2_5():
    _test_model('AIDC-AI/Ovis2.5-2B')


def test_kimi_vl():
    _test_model('moonshotai/Kimi-VL-A3B-Thinking-2506')


def test_qwen3_vl():
    _test_model('Qwen/Qwen3-VL-4B-Instruct')


def test_qwen3_vl_moe():
    _test_model('Qwen/Qwen3-VL-30B-A3B-Instruct')


def test_qwen3_omni():
    _test_model('Qwen/Qwen3-Omni-30B-A3B-Instruct')


def test_llama4():
    _test_model('LLM-Research/Llama-4-Scout-17B-16E-Instruct')


def test_qwen3_5():
    _test_model('Qwen/Qwen3.5-35B-A3B')
    # _test_model('Qwen/Qwen3.5-27B')


def test_llava_onevision1_5():
    _test_model('lmms-lab/LLaVA-OneVision-1.5-4B-Instruct')


def test_qwen3_asr():
    _test_model('Qwen/Qwen3-ASR-1.7B')


def test_gemma4():
    _test_model('google/gemma-4-E2B-it')


def test_minicpmv4_6():
    _test_model('openbmb/MiniCPM-V-4.6')


def test_muse_glimmer():
    _test_model('meta-models/Muse-Glimmer-30B')


def test_nemotron_h_omni():
    _test_model('nv-community/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16', attn_impl='eager', device_map='balanced')


if __name__ == '__main__':
    # test_qwen2_5_vl()
    # test_qwen2_vl()
    # test_qwen2_5_omni()
    # test_internvl3()
    # test_internvl3_5()
    # test_internvl3_5_moe()
    # test_internvl3_hf()
    # test_internvl3_5_hf()
    # test_internvl3_5_moe_hf()
    # test_glm4_5v()
    # test_glm4_6v_flash()
    # test_ovis2_5()
    # test_kimi_vl()
    # test_qwen3_vl()
    # test_qwen3_vl_moe()
    # test_qwen3_omni()
    # test_llama4()
    # test_qwen3_5()
    # test_llava_onevision1_5()
    # test_qwen3_asr()
    # test_gemma4()
    # test_minicpmv4_6()
    test_muse_glimmer()
