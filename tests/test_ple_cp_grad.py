# Copyright (c) ModelScope Contributors. All rights reserved.
"""GPU regression test: PLE under context parallelism must match cp=1 in forward and backward.

PLE is token-local up to a bounded left window, so each CP rank computes its own rows plus the
tail the preceding rank publishes: the gradient of a token near a shard boundary is partly
produced on another CP rank. The test drives the real ``Qwen4ExpTextPLELayer.forward`` on real
NCCL ranks and compares the local input gradient against a cp=1 run of the same layer, for both CP
layouts. A negative control zeroes the published tails (the ``reconstruct_tensor_cp`` semantics) and
must fail.
"""
import itertools
import os
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from datetime import timedelta
from megatron.core import parallel_state
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer import TransformerConfig

from mcore_bridge.model.modules import ple as ple_module
from mcore_bridge.model.modules.ple import Qwen4ExpTextPLELayer
from mcore_bridge.utils.megatron_utils import split_cp_inputs

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
requires_nccl = pytest.mark.skipif(not dist.is_nccl_available(), reason='requires NCCL')


def _config(cp_size, cp_partition_mode):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=1,
        context_parallel_size=cp_size,
        params_dtype=torch.float32,
        perform_initialization=False,  # every parameter is overwritten in _layer
    )
    # PLE fields normally filled in by the qwen4_exp config parser.
    config.hc_count = 2
    config.ple_embed_dim = 16
    config.ple_conv_kernel_size = 4
    config.ngram_size = 3  # also the conv dilation: the receptive field spans 9 previous tokens
    config.heads_per_ngram = 2
    config.eos_token_id = 0
    config.split_ngram_parts = 1
    config.ple_seed = 1234
    config.padded_vocab_size = 64
    config.ngram_vocab_size_base = 31
    config.make_ngram_vocab_size_divisible_by = 4
    # A non-packed (sbhd) batch carries no layout; the layer then reads the model config's.
    config.cp_partition_mode = cp_partition_mode
    return config


def _layer(cp_size, device, cp_partition_mode):
    layer = ple_module.Qwen4ExpTextPLELayer(_config(cp_size, cp_partition_mode), ple_layer_index=0).to(device)
    generator = torch.Generator(device='cpu').manual_seed(2026)
    with torch.no_grad():
        for name, param in layer.named_parameters():
            # conv1d is zero-initialized; a zero conv would hide the cross-shard gradient.
            if 'norm' in name:
                value = 0.5 + torch.rand(param.shape, generator=generator)
            else:
                value = 0.5 * torch.randn(param.shape, generator=generator)
            param.copy_(value.to(param.dtype))
    return layer


def _packed_params(lengths, device):
    boundaries = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32, device=device)
    return PackedSeqParams(
        qkv_format='thd',
        cu_seqlens_q=boundaries,
        cu_seqlens_kv=boundaries,
        max_seqlen_q=max(lengths),
        max_seqlen_kv=max(lengths),
    )


def _inputs(layout, cp_size, device):
    generator = torch.Generator(device='cpu').manual_seed(7)
    width = 16  # hc_count * hidden_size
    # Every CP chunk must clear the 11-row context window (2*cp*context_rows tokens per
    # document), otherwise the layer legitimately takes its full-gather fallback and the
    # "tail exchange was used" assertion below cannot hold.
    if layout == 'thd':
        unit = 2 * cp_size * 11
        packed = _packed_params([2 * unit, 3 * unit], device)
        total, batch = 5 * unit, 1
    else:
        packed, total, batch = None, 32 * cp_size, 2
    hidden = torch.randn(total, batch, width, generator=generator).to(device)
    probe = torch.randn(total, batch, width, generator=generator).to(device)
    input_ids = torch.randint(0, 64, (batch, total), generator=generator).to(device)
    return hidden, probe, input_ids, packed


def _run_cp(layer, hidden, probe, input_ids, packed, cp_partition_mode):
    cu = None if packed is None else packed.cu_seqlens_q
    local_hidden = split_cp_inputs(hidden, cu, dim=0, cp_partition_mode=cp_partition_mode)
    local_hidden = local_hidden.detach().clone().requires_grad_(True)
    local_ids = split_cp_inputs(input_ids, cu, dim=1, cp_partition_mode=cp_partition_mode)
    exchanges = []
    exchange = layer._exchange_halo

    def spy(*args, **kwargs):
        exchanges.append(1)
        return exchange(*args, **kwargs)

    layer._exchange_halo = spy
    try:
        layer.zero_grad(set_to_none=True)
        local_out = layer(local_hidden, local_ids, packed)
        (local_out * split_cp_inputs(probe, cu, dim=0, cp_partition_mode=cp_partition_mode)).sum().backward()
    finally:
        layer._exchange_halo = exchange
    assert exchanges, 'the windowed forward must use the tail exchange path'
    param_grads = {name: param.grad.detach().clone() for name, param in layer.named_parameters()}
    for grad in param_grads.values():
        dist.all_reduce(grad, group=parallel_state.get_context_parallel_group())
    return local_out.detach(), local_hidden.grad, param_grads


class _NoHalo(torch.autograd.Function):
    """Negative control: publish zeros instead of the preceding rank's tail."""

    @staticmethod
    def forward(ctx, tails, group):
        return tails.new_zeros((dist.get_world_size(group), ) + tuple(tails.shape))

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output[0], None


def _cp_grad_worker(rank, world_size, init_file):
    # TE runs fp32 GEMMs in TF32 by default (~3e-4 relative on the projection grads); pin true fp32
    # before the first cuBLAS handle so the cp=1 vs cp=N comparison can use tight tolerances.
    os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
    # The reference and the negative control both need the GPU n-gram table this test fills; the
    # product default keeps it host-resident (and uninitialized here), which degenerates the control.
    os.environ['NGRAM_EMBEDDING_CPU_OFFLOAD'] = '0'
    try:
        torch.cuda.set_device(rank)
        device = torch.device('cuda', rank)
        dist.init_process_group(
            backend='nccl',
            init_method=f'file://{init_file}',
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=120))
        parallel_state.initialize_model_parallel(context_parallel_size=world_size)
        for layout, fused, mode in itertools.product(('sbhd', 'thd'), ('1', '0'), ('zigzag', 'contiguous')):
            os.environ['PLE_FUSED_KERNEL'] = fused
            case = f'layout={layout} fused={fused} cp={world_size} cp_partition_mode={mode}'
            layer = _layer(world_size, device, mode)
            hidden, probe, input_ids, packed = _inputs(layout, world_size, device)
            cu = None if packed is None else packed.cu_seqlens_q

            # cp=1 reference: the same layer on the full sequence.
            full_hidden = hidden.detach().clone().requires_grad_(True)
            layer.zero_grad(set_to_none=True)
            full_out = layer._forward_impl(full_hidden, input_ids, packed)
            (full_out * probe).sum().backward()
            ref_grads = {name: param.grad.detach().clone() for name, param in layer.named_parameters()}
            ref_out = split_cp_inputs(full_out.detach(), cu, dim=0, cp_partition_mode=mode)
            ref_hidden_grad = split_cp_inputs(full_hidden.grad, cu, dim=0, cp_partition_mode=mode)

            out, hidden_grad, param_grads = _run_cp(layer, hidden, probe, input_ids, packed, mode)
            torch.testing.assert_close(
                out, ref_out, atol=1e-5, rtol=1e-5, msg=lambda m, case=case: f'{case} output: {m}')
            torch.testing.assert_close(
                hidden_grad, ref_hidden_grad, atol=1e-5, rtol=1e-5, msg=lambda m, case=case: f'{case} hidden grad: {m}')
            assert param_grads.keys() == ref_grads.keys()
            for name in param_grads:
                torch.testing.assert_close(
                    param_grads[name],
                    ref_grads[name],
                    atol=1e-4,
                    rtol=1e-4,
                    msg=lambda m, case=case, name=name: f'{case} {name}: {m}')

            # Negative control: without the predecessor's tail the boundary rows lose
            # their left context, so the cross-shard gradient must be lost too.
            original = ple_module._PleHaloGather
            ple_module._PleHaloGather = _NoHalo
            try:
                _, bad_hidden_grad, _ = _run_cp(layer, hidden, probe, input_ids, packed, mode)
            finally:
                ple_module._PleHaloGather = original
            error = (bad_hidden_grad - ref_hidden_grad).abs().max()
            dist.all_reduce(error, op=dist.ReduceOp.MAX)
            # The control only has to lift the result off the numerical noise floor (1e-5..1e-6);
            # the context path is damped by the grouped RMSNorm, so its absolute size is small.
            assert error > 1e-3, f'{case}: negative control did not fail (max error {error.item():.3e})'
            if rank == 0:
                print(f'{case}: ok, negative-control max hidden-grad error {error.item():.3e}')
    finally:
        if dist.is_initialized():
            try:
                dist.barrier()
            except RuntimeError:
                pass  # a peer already failed; do not mask its error
        if parallel_state.model_parallel_is_initialized():
            parallel_state.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


@requires_cuda
@requires_nccl
@pytest.mark.parametrize('world_size', [2, 4])
def test_ple_cp_backward_matches_cp1(tmp_path, world_size):
    """Real NCCL CP ranks: for either CP layout, PLE output, input gradient and summed parameter
    gradients match cp=1."""
    if torch.cuda.device_count() < world_size:
        pytest.skip(f'requires {world_size} CUDA devices')
    init_file = str(tmp_path / f'ple-cp{world_size}-init')
    mp.spawn(_cp_grad_worker, args=(world_size, init_file), nprocs=world_size, join=True)


def test_ple_halo_shortfall_agrees_across_cp_ranks():
    """``_halo_shortfall`` decides between a collective (the tail exchange) and the full gather, so
    every CP rank must reach the same verdict. Under the contiguous layout the ranks hold different
    spans: rank 1's own runs all cover the window while rank 0 holds a 6-row document, so a verdict
    taken from the local spans alone would split the ranks over different collectives."""
    from types import MethodType, SimpleNamespace

    from mcore_bridge.utils.megatron_utils import ContextParallelPartition

    partition = ContextParallelPartition.of('contiguous')
    layer = SimpleNamespace(sp_size=1, cp_size=2, tp_rank=0, context_rows=11)
    # _halo_shortfall calls self._local_runs; bind the real method onto the geometry-only fixture.
    layer._local_runs = MethodType(Qwen4ExpTextPLELayer._local_runs, layer)
    total, short, even = 40, [(0, 6), (6, 40)], [(0, 20), (20, 40)]

    def shortest_own_run(cp_rank):
        spans = partition.spans(short, total, layer.cp_size, cp_rank)
        return min(run[1] for run in Qwen4ExpTextPLELayer._local_runs(layer, total, spans))

    assert shortest_own_run(0) < layer.context_rows <= shortest_own_run(1)
    assert Qwen4ExpTextPLELayer._halo_shortfall(layer, total, short, partition) is not None
    assert Qwen4ExpTextPLELayer._halo_shortfall(layer, total, even, partition) is None
