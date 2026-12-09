# Copyright (c) ModelScope Contributors. All rights reserved.
"""Unit tests for local QSAIndexer Q/K projection before CP all-gather."""

import torch
import torch.nn as nn
from types import SimpleNamespace
from typing import List

from mcore_bridge.model.modules.qsa_indexer import QSAIndexer


def _make_cpu_indexer(hidden_size: int = 2048,
                      n_heads: int = 4,
                      kv_heads: int = 1,
                      head_dim: int = 64,
                      compress_ratio: int = 4,
                      budget: int = 16) -> QSAIndexer:
    """Build a QSAIndexer backed by plain nn.Linear so unit tests run on CPU CI."""
    idx = QSAIndexer.__new__(QSAIndexer)
    nn.Module.__init__(idx)
    idx.config = SimpleNamespace(
        hidden_size=hidden_size,
        indexer_n_heads=n_heads,
        indexer_kv_heads=kv_heads,
        indexer_head_dim=head_dim,
        indexer_compress_ratio=compress_ratio,
        indexer_budget=budget,
        attention_scaling=1.0,
        layernorm_epsilon=1e-6,
        params_dtype=torch.float32,
        sequence_parallel=False,
    )
    idx.tp_group = None
    idx.index_n_heads = n_heads
    idx.index_kv_heads = kv_heads
    idx.index_head_dim = head_dim
    idx.compress_ratio = compress_ratio
    idx.token_budget = budget
    idx.block_topk = budget // compress_ratio
    out_dim = (n_heads + kv_heads) * head_dim

    class _LinearTuple(nn.Module):

        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(hidden_size, out_dim, bias=False)

        def forward(self, x):
            return self.proj(x), None

    from mcore_bridge.model.modules.qsa_indexer import Qwen4ExpTextRMSNorm
    idx.index_qk_proj = _LinearTuple()
    idx.q_layernorm = Qwen4ExpTextRMSNorm(head_dim, eps=1e-6, dtype=torch.float32)
    idx.k_layernorm = Qwen4ExpTextRMSNorm(head_dim, eps=1e-6, dtype=torch.float32)
    idx.requires_grad_(False)
    return idx


def _zigzag_shard_and_reconstruct(x: torch.Tensor, cp_size: int) -> List[torch.Tensor]:
    """Simulate CP zigzag sharding -> per-rank local projection -> CP all-gather reconstruct."""
    chunks = list(torch.chunk(x, 2 * cp_size, dim=0))
    shards = [torch.cat([chunks[r], chunks[2 * cp_size - 1 - r]], dim=0) for r in range(cp_size)]
    return shards


def _zigzag_unshard(shards, cp_size: int) -> torch.Tensor:
    out = [None] * (2 * cp_size)
    for r, sh in enumerate(shards):
        a, b = torch.chunk(sh, 2, dim=0)
        out[r] = a
        out[2 * cp_size - 1 - r] = b
    return torch.cat(out, dim=0)


def test_lowdim_cp_allgather_sbhd_parity():
    """Verify local project_qk_raw -> CP reconstruct -> split_qk matches full hidden_states bitwise."""
    torch.manual_seed(11)
    idx = _make_cpu_indexer(hidden_size=256, n_heads=4, kv_heads=1, head_dim=16, compress_ratio=4, budget=16)
    S, B, H = 64, 2, 256
    hidden = torch.randn(S, B, H)
    freqs = torch.randn(S, 1, 1, 16)

    ref = idx.selection_as_token_indices(hidden, freqs)
    assert ref is not None

    for cp_size in (2, 4):
        hidden_shards = _zigzag_shard_and_reconstruct(hidden, cp_size)
        qk_shards = [idx.project_qk_raw(sh) for sh in hidden_shards]
        # Verify communication payload shrinkage: (4 + 1) * 16 = 80 vs H = 256
        assert qk_shards[0].shape[-1] == (4 + 1) * 16
        assert qk_shards[0].numel() * H == hidden_shards[0].numel() * qk_shards[0].shape[-1]
        qk_full = _zigzag_unshard(qk_shards, cp_size)
        pre = idx.split_qk(qk_full)
        got = idx.selection_as_token_indices(None, freqs, preprojected_qk=pre)
        assert torch.equal(got, ref), f'sbhd CP={cp_size} mismatch'


def test_lowdim_cp_allgather_thd_parity():
    """Verify local project_qk_raw -> CP reconstruct -> split_qk matches full thd hidden_states bitwise."""
    torch.manual_seed(23)
    idx = _make_cpu_indexer(hidden_size=256, n_heads=4, kv_heads=1, head_dim=16, compress_ratio=4, budget=16)
    doc_lens = [32, 48]  # both divisible by 2 * cp_size for cp_size in (2, 4)
    T = sum(doc_lens)
    cu = torch.tensor([0, 32, 80], dtype=torch.int32)
    hidden = torch.randn(T, 256)
    freqs = torch.randn(T, 1, 1, 16)

    ref = idx.select_token_indices_thd(hidden, freqs, cu, force_materialize=True)
    assert ref is not None

    for cp_size in (2, 4):
        # Zigzag shard per document, project locally, reconstruct per document
        reconstructed_docs = []
        offset = 0
        for dl in doc_lens:
            doc_h = hidden[offset:offset + dl]
            h_shards = _zigzag_shard_and_reconstruct(doc_h, cp_size)
            qk_shards = [idx.project_qk_raw(sh) for sh in h_shards]
            reconstructed_docs.append(_zigzag_unshard(qk_shards, cp_size))
            offset += dl
        qk_full = torch.cat(reconstructed_docs, dim=0)
        pre = idx.split_qk(qk_full)
        got = idx.select_token_indices_thd(None, freqs, cu, force_materialize=True, preprojected_qk=pre)
        assert torch.equal(got, ref), f'thd CP={cp_size} mismatch'

        # Also verify 3D [T, 1, H] thd input shape preserved across CP reconstruct
        reconstructed_docs_3d = []
        offset = 0
        for dl in doc_lens:
            doc_h = hidden[offset:offset + dl].unsqueeze(1)
            h_shards = _zigzag_shard_and_reconstruct(doc_h, cp_size)
            qk_shards = [idx.project_qk_raw(sh) for sh in h_shards]
            assert qk_shards[0].ndim == 3 and qk_shards[0].shape[1] == 1
            reconstructed_docs_3d.append(_zigzag_unshard(qk_shards, cp_size))
            offset += dl
        qk_full_3d = torch.cat(reconstructed_docs_3d, dim=0)
        pre_3d = idx.split_qk(qk_full_3d.reshape(T, -1))
        got_3d = idx.select_token_indices_thd(None, freqs, cu, force_materialize=True, preprojected_qk=pre_3d)
        assert torch.equal(got_3d, ref), f'thd 3D CP={cp_size} mismatch'
