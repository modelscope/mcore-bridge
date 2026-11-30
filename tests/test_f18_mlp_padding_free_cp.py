# Copyright (c) ModelScope Contributors. All rights reserved.
"""F18 / M01-1: the padding-free MLP token mask must match the CP-local hidden states.

CODE_REVIEW_V5_FULL_20261129.md M01-1 (model/gpt_model.py:346-359, hybrid_model.py:78-80,
modules/transformer_layer.py:400-411): the data pipeline already cuts a dense 4-D attention mask
to the CP shard; ``TransformerLayer.forward``'s ``mlp_padding_free`` path folded it into a token
mask and ``split_cp_inputs`` cut it AGAIN, so the mask was half the length of the local hidden
states -> a boolean-index shape error under CUDA + CP>1 with padded rows.

Fixed at HEAD ab2eb3f (the second split removed). This drives the REAL mcore-bridge
``TransformerLayer.forward`` on 2 NCCL CP ranks with ``mlp_padding_free=True`` and a batch that
contains padding rows.

Oracle (independent of the product fold): the token mask length equals the local hidden-states
sequence length, and the forward raises no shape error. Measured via (a) the boolean index
``hidden_states[mask]`` succeeding (it requires exact length match), (b) an MLP forward pre-hook
counting the real tokens fed to the MLP == the independently folded non-padding count, and
(c) the output keeping the local [S, B, H] shape with padding positions zero.

Reverse: restore the second split (``mask = split_cp_inputs(mask, None, 0)``) -> the mask halves
-> boolean-index shape error -> RED; restore -> GREEN.
"""
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip('megatron.core')

from megatron.core import parallel_state  # noqa: E402
from megatron.core.transformer import TransformerConfig  # noqa: E402
from megatron.core.models.gpt.gpt_layer_specs import (  # noqa: E402
    get_gpt_layer_with_transformer_engine_spec,
)

from mcore_bridge.model.modules.transformer_layer import TransformerLayer  # noqa: E402

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
requires_nccl = pytest.mark.skipif(not dist.is_nccl_available(), reason='requires NCCL')

SEQ_GLOBAL = 16
BATCH = 2
HIDDEN = 16
PAD = 4  # last quarter of every row's key positions are padding


def _config(cp_size):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=2,
        context_parallel_size=cp_size,
        tensor_model_parallel_size=1,
        sequence_parallel=False,
        params_dtype=torch.bfloat16,
        perform_initialization=True,
        bf16=True,
        fp16=False,
    )
    config.mlp_padding_free = True
    return config


def _layer(cp_size, device):
    # CP>1 requires TEDotProductAttention (megatron's local DotProductAttention asserts cp==1),
    # so use the production TE spec; its MLP is the real fused TE MLP the padding-free path folds.
    submodules = get_gpt_layer_with_transformer_engine_spec().submodules
    layer = TransformerLayer(_config(cp_size), submodules, layer_number=1).to(device)
    return layer


def _dense_local_mask(local_seq, device):
    """[B, 1, S_local, S_local] dense convention (True = not attendable), CP-local already.

    Causal lower-triangular allow, plus the last PAD key positions padded for every query.
    """
    allow = torch.tril(torch.ones(local_seq, local_seq, dtype=torch.bool, device=device))
    allow[:, local_seq - PAD:] = False
    mask = ~allow  # True where NOT attendable
    return mask[None, None].expand(BATCH, 1, local_seq, local_seq).contiguous()


def _worker(rank, world_size, init_file, record):
    try:
        torch.cuda.set_device(rank)
        device = torch.device('cuda', rank)
        dist.init_process_group(backend='nccl', init_method=f'file://{init_file}',
                                rank=rank, world_size=world_size)
        parallel_state.initialize_model_parallel(context_parallel_size=world_size)
        layer = _layer(world_size, device)
        local_seq = SEQ_GLOBAL // world_size
        hidden = torch.randn(local_seq, BATCH, HIDDEN, device=device, dtype=torch.bfloat16)
        mask = _dense_local_mask(local_seq, device)

        mlp_tokens = {}

        def _hook(module, args):
            mlp_tokens['n'] = args[0].shape[0]

        layer.mlp.register_forward_pre_hook(_hook)

        # Independent fold of the token mask (the spec, not a second product path): a key position
        # is real iff some query row may attend to it.
        expected_mask = ((~mask).sum(dim=(1, 2)) > 0).t()  # [S_local, B]
        record['mask_len'] = expected_mask.shape[0]
        record['local_seq'] = local_seq
        record['real_tokens'] = int(expected_mask.sum().item())

        out, _context = layer(hidden, attention_mask=mask)
        record['out_shape'] = tuple(out.shape)
        record['mlp_tokens'] = mlp_tokens.get('n')
        # padding positions (last PAD rows of the local sequence) must be zero in the output
        record['pad_zero'] = bool((out[local_seq - PAD:] == 0).all().item())
        record['error'] = None
        dist.barrier()
    except Exception as exc:  # noqa: BLE001 -- surfaced to the parent as the measurement
        record['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        if parallel_state.model_parallel_is_initialized():
            parallel_state.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


def _run(tmp_path, world_size):
    manager = mp.Manager()
    record = manager.dict()
    init_file = str(tmp_path / f'f18-m011-cp{world_size}-init')
    mp.spawn(_worker, args=(world_size, init_file, record), nprocs=world_size, join=True)
    return dict(record)


@requires_cuda
@requires_nccl
@pytest.mark.accel(2)
def test_mlp_padding_free_cp_mask_matches_local_hidden(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip('requires 2 CUDA devices')
    rec = _run(tmp_path, 2)
    print('M011_MEASURED', rec)
    assert rec.get('error') is None, f'forward raised: {rec.get("error")}'
    # the mask length equals the local hidden-states sequence length
    assert rec['mask_len'] == rec['local_seq'] == SEQ_GLOBAL // 2
    # boolean indexing succeeded and fed exactly the non-padding tokens to the MLP
    assert rec['mlp_tokens'] == rec['real_tokens']
    assert rec['out_shape'] == (SEQ_GLOBAL // 2, BATCH, HIDDEN)
    assert rec['pad_zero'] is True