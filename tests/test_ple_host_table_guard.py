# Copyright (c) ModelScope Contributors. All rights reserved.
"""Unit tests for CPU-offloaded PLE n-gram host_table initialization guard and HF reload."""

import pytest
import torch
import torch.nn as nn
from types import SimpleNamespace

from mcore_bridge.model.modules.ple import Qwen4ExpTextNGramEmbedding
from mcore_bridge.utils.safetensors import LazyTensor


def _make_offloaded_ngram_embedding(monkeypatch):
    monkeypatch.setenv('NGRAM_EMBEDDING_CPU_OFFLOAD', '1')
    from megatron.core import parallel_state
    monkeypatch.setattr(parallel_state, 'get_tensor_model_parallel_world_size', lambda: 1)
    monkeypatch.setattr(parallel_state, 'get_tensor_model_parallel_rank', lambda: 0)
    monkeypatch.setattr(parallel_state, 'get_tensor_model_parallel_group', lambda: None)

    cfg = SimpleNamespace(
        ngram_size=2,
        heads_per_ngram=2,
        ple_embed_dim=8,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=2,
        padded_vocab_size=64,
        eos_token_id=0,
        ple_seed=1234,
        params_dtype=torch.float32,
        tensor_model_parallel_size=1,
    )
    emb = Qwen4ExpTextNGramEmbedding(cfg, ple_layer_index=0)
    return emb


def test_host_table_uninitialized_guard_and_fill(monkeypatch):
    emb = _make_offloaded_ngram_embedding(monkeypatch)
    assert emb.cpu_offload is True
    assert emb._host_table_loaded is False

    ids = torch.zeros((1, 2, 2), dtype=torch.long)
    with pytest.raises(RuntimeError, match='PLE n-gram host_table is uninitialized'):
        emb._host_lookup(ids)

    with pytest.raises(RuntimeError, match='PLE n-gram host_table is uninitialized'):
        next(emb.iter_export_table_to_hf())

    total = emb.padded_vocab_size
    parts = emb.split_ngram_parts
    shard_size = (total + parts - 1) // parts
    head_dim = emb.host_table.shape[-1]
    full_table = torch.arange(total * head_dim, dtype=torch.float32).view(total, head_dim)
    hf_sd = {}
    for i in range(parts):
        cs, ce = i * shard_size, min((i + 1) * shard_size, total)
        shard = full_table[cs:ce].clone()
        hf_sd[f'ple.ple_embedding.ngram_embedding.shard_{i}.weight'] = LazyTensor(tensor=shard)

    emb.fill_table_from_hf(hf_sd)
    assert emb._host_table_loaded is True
    assert torch.equal(emb.host_table, full_table)

    out = emb._host_lookup(ids)
    expected = full_table[0].repeat(4).view(1, 2, 2 * head_dim)
    assert torch.equal(out, expected)


def test_load_offloaded_ple_tables_reloads_from_safetensors(monkeypatch, tmp_path):
    from safetensors.torch import save_file

    from mcore_bridge.model.gpts.qwen4_exp import Qwen4ExpBridge

    emb = _make_offloaded_ngram_embedding(monkeypatch)
    total = emb.padded_vocab_size
    parts = emb.split_ngram_parts
    shard_size = (total + parts - 1) // parts
    head_dim = emb.host_table.shape[-1]
    full_table = torch.linspace(-1.0, 1.0, total * head_dim, dtype=torch.float32).view(total, head_dim)

    tensors = {}
    for i in range(parts):
        cs, ce = i * shard_size, min((i + 1) * shard_size, total)
        tensors[f'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight'] = (
            full_table[cs:ce].contiguous())
    save_file(tensors, str(tmp_path / 'model.safetensors'))

    dummy_layer = nn.Module()
    dummy_layer.layer_number = 2
    dummy_layer.ple = nn.Module()
    dummy_layer.ple.ple_embedding = emb
    dummy_model = nn.Module()
    dummy_model.layer = dummy_layer

    bridge = object.__new__(Qwen4ExpBridge)
    bridge.hf_layers_prefix = 'model.language_model.layers'
    reloaded = bridge.load_offloaded_ple_tables([dummy_model], str(tmp_path))
    assert reloaded == 1
    assert emb._host_table_loaded is True
    assert torch.allclose(emb.host_table, full_table)
    # Second call is a no-op because _host_table_loaded is already True
    assert bridge.load_offloaded_ple_tables([dummy_model], str(tmp_path)) == 0

    # A layer that owns a PLE table but whose shards are absent from the HF dir is a
    # corrupt/mismatched checkpoint: fail loudly on that layer instead of returning a
    # partial loaded count and leaving the host table uninitialized.
    missing_emb = _make_offloaded_ngram_embedding(monkeypatch)
    missing_layer = nn.Module()
    missing_layer.layer_number = 99
    missing_layer.ple = nn.Module()
    missing_layer.ple.ple_embedding = missing_emb
    missing_model = nn.Module()
    missing_model.layer = missing_layer
    with pytest.raises(RuntimeError, match='still empty'):
        bridge.load_offloaded_ple_tables([missing_model], str(tmp_path))
    assert missing_emb._host_table_loaded is False
