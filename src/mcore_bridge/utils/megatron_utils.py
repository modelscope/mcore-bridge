# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import torch
from megatron.core import mpu, tensor_parallel
from megatron.core.transformer.multi_token_prediction import roll_tensor as mcore_roll_tensor
from megatron.core.transformer.transformer_block import get_num_layers_to_build
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset
from transformers import set_seed
from typing import Dict, List, Optional, Sequence, Tuple

from .logger import get_logger

# Megatron dev (0.20+) roll_tensor takes/returns lists; releases take one tensor and return
# (rolled, rolled.sum()). Detect the installed signature once.
_ROLL_TAKES_LIST = 'tensors' in inspect.signature(mcore_roll_tensor).parameters

logger = get_logger()


def cp_segments(cu_seqlens: Optional[torch.Tensor], total: int) -> List[Tuple[int, int]]:
    """``[start, end)`` of every packed sequence; one whole-range segment when ``cu_seqlens`` is
    ``None`` (THD callers hand over ``cu_seqlens_q_padded`` when it is set, as mcore does)."""
    if cu_seqlens is None:
        return [(0, total)]
    bounds = [int(bound) for bound in cu_seqlens.tolist()]
    return [(start, end) for start, end in zip(bounds, bounds[1:]) if end > start]


class ContextParallelPartition:
    """Which rows of the full sequence each context-parallel rank holds.

    One subclass per layout, picked by name. Everything built on a layout (the input split, the
    gather, the PLE window geometry) is written against :meth:`spans` alone, so a new layout only
    has to describe where its rows are; nothing downstream branches on the layout.
    """

    _registry: Dict[str, 'ContextParallelPartition'] = {}
    name: str = None

    def __init_subclass__(cls):
        ContextParallelPartition._registry[cls.name] = cls()

    @classmethod
    def of(cls, cp_partition_mode: str) -> 'ContextParallelPartition':
        try:
            return cls._registry[cp_partition_mode]
        except KeyError:
            raise ValueError(f'Unknown cp_partition_mode={cp_partition_mode!r}; expected one of '
                             f'{sorted(cls._registry)}.') from None

    def pieces(self, segments: Sequence[Tuple[int, int]], total: int, cp_size: int,
               cp_rank: int) -> List[Tuple[int, int]]:
        """``(global_start, length)`` of one rank's rows, in that rank's local order."""
        raise NotImplementedError

    def spans(self, segments: Sequence[Tuple[int, int]], total: int, cp_size: int,
              cp_rank: int) -> List[Tuple[int, int, int]]:
        """``(global_start, length, cp_local_start)`` of one rank's rows, in local order."""
        spans, cursor = [], 0
        for start, length in self.pieces(segments, total, cp_size, cp_rank):
            spans.append((start, length, cursor))
            cursor += length
        return spans

    def span_count(self, segments: Sequence[Tuple[int, int]], total: int, cp_size: int) -> int:
        """Spans of the rank holding the most: a collective carries that many on every rank."""
        return max(len(self.spans(segments, total, cp_size, cp_rank)) for cp_rank in range(cp_size))

    def split(self, tensor: torch.Tensor, dim: int, segments: Sequence[Tuple[int, int]], total: int, cp_size: int,
              cp_rank: int) -> torch.Tensor:
        """One rank's rows of ``tensor`` along ``dim``, in local order."""
        spans = self.spans(segments, total, cp_size, cp_rank)
        return torch.cat([tensor.narrow(dim, start, length) for start, length, _ in spans], dim=dim)

    def assemble(self, shards: torch.Tensor, dim: int, segments: Sequence[Tuple[int, int]], total: int,
                 cp_size: int) -> torch.Tensor:
        """Restore global order from the shards of all ranks concatenated along ``dim``.

        Written by copy, so every shard keeps its autograd graph.
        """
        shape = [total if axis == dim else size for axis, size in enumerate(shards.shape)]
        output = shards.new_empty(shape)
        shard_len = total // cp_size
        for cp_rank in range(cp_size):
            for start, length, local_start in self.spans(segments, total, cp_size, cp_rank):
                output.narrow(dim, start, length).copy_(shards.narrow(dim, cp_rank * shard_len + local_start, length))
        return output

    def locate(self, token: int, segments: Sequence[Tuple[int, int]], total: int, cp_size: int) -> Tuple[int, int, int]:
        """``(cp_rank, span index, offset in span)`` of the rank holding global row ``token``."""
        for cp_rank in range(cp_size):
            for index, (start, length, _) in enumerate(self.spans(segments, total, cp_size, cp_rank)):
                if start <= token < start + length:
                    return cp_rank, index, token - start
        raise ValueError(f'cp_partition_mode={self.name!r}: token {token} lies outside the {total} '
                         'rows of the CP layout.')

    def short_run_hint(self, cp_size: int, context_rows: int) -> str:
        """How long a packed sequence must be for every row block to cover one context window."""
        raise NotImplementedError


class ZigzagPartition(ContextParallelPartition):
    """Every sequence is cut into ``2*cp`` chunks and rank ``r`` keeps chunks ``r`` and
    ``2*cp-1-r``: each rank gets the same share of a causal attention's triangular workload."""

    name = 'zigzag'

    def pieces(self, segments, total, cp_size, cp_rank):
        if cp_size == 1:
            # Rank 0 keeps both (adjacent) chunks, i.e. the whole sequence.
            return [(start, end - start) for start, end in segments]
        pieces = []
        for start, end in segments:
            length = end - start
            if length % (2 * cp_size):
                raise ValueError(f'zigzag CP slicing requires every sequence length ({length}) to be divisible '
                                 f'by 2*cp_size={2 * cp_size}.')
            chunk = length // (2 * cp_size)
            pieces += [(start + cp_rank * chunk, chunk), (start + (2 * cp_size - 1 - cp_rank) * chunk, chunk)]
        return pieces

    def short_run_hint(self, cp_size, context_rows):
        return f'a packed sequence needs about {2 * cp_size * context_rows} tokens for cp={cp_size}'


class ContiguousPartition(ContextParallelPartition):
    """The whole sequence is cut into ``cp`` equal blocks and rank ``r`` keeps block ``r``, cut at
    sequence boundaries: what a kernel exchanging state between neighbouring ranks assumes."""

    name = 'contiguous'

    def pieces(self, segments, total, cp_size, cp_rank):
        if total % cp_size:
            raise ValueError(f'contiguous CP slicing requires the sequence length {total} to be divisible by '
                             f'cp_size={cp_size}.')
        block = total // cp_size
        start, end = cp_rank * block, (cp_rank + 1) * block
        pieces = []
        for seg_start, seg_end in segments:
            lo, hi = max(start, seg_start), min(end, seg_end)
            if hi > lo:
                pieces.append((lo, hi - lo))
        return pieces

    def short_run_hint(self, cp_size, context_rows):
        return f'a sequence crossing a CP rank boundary needs about {context_rows} tokens on each side'


def cp_partition_mode_of(config) -> str:
    """Layout the batch was split in.

    The layout is a property of the model, so every consumer (input split, gather, module that
    re-splits) reads it off the config; it never rides on the batch. The bridge's ModelConfig names it
    ``cp_partition_mode``; a core TransformerConfig only carries the mirrored ``linear_cp_layout`` (the
    one the batch cut follows), and a core without either only ever cut zigzag.
    """
    return getattr(config, 'cp_partition_mode', None) or getattr(config, 'linear_cp_layout', None) or 'zigzag'


def split_cp_inputs(inputs: torch.Tensor,
                    cu_seqlens: Optional[torch.Tensor],
                    dim: int,
                    cp_partition_mode: str = 'zigzag',
                    cp_size: Optional[int] = None,
                    cp_rank: Optional[int] = None):
    """This CP rank's rows of ``inputs`` along ``dim`` (see :class:`ContextParallelPartition`).

    ``cp_size``/``cp_rank`` default to mcore's global CP state; a caller whose own DeviceMesh differs
    from it must pass its own, or the split would follow another component's placement.
    """
    if dim < 0:
        dim = (dim + inputs.ndim) % inputs.ndim
    if cp_size is None:
        cp_size = mpu.get_context_parallel_world_size()
    if cp_rank is None:
        cp_rank = mpu.get_context_parallel_rank()
    return ContextParallelPartition.of(cp_partition_mode).split(inputs, dim, cp_segments(cu_seqlens, inputs.shape[dim]),
                                                                inputs.shape[dim], cp_size, cp_rank)


def get_num_samples(packed_seq_params) -> int:
    """Number of real (unpadded) samples packed into a THD micro-batch.

    The segment count (``cu_seqlens_q.numel() - 1``) is NOT this number: padding tokens carry
    ``position_ids == 0`` and open extra segments. ``num_samples``/``seq_lens`` are attached by
    the data pipeline (not mcore fields); fall back to the segment count only when neither is
    available (callers building ``PackedSeqParams`` directly, tiny batches).
    """
    num_samples = getattr(packed_seq_params, 'num_samples', None)
    if num_samples is not None:
        return int(num_samples)
    seq_lens = getattr(packed_seq_params, 'seq_lens', None)
    if seq_lens is not None:
        return int(seq_lens.shape[0])
    return int(packed_seq_params.cu_seqlens_q.numel()) - 1


def reconstruct_tensor_cp(tensor, packed_seq_params, dim: int, cp_partition_mode: str = 'zigzag') -> torch.Tensor:
    """In CP mode, all-gather and undo the chunking produced by
    ``split_cp_inputs``, restoring the full sequence in original token order
    along ``dim``.

    Args:
        tensor: CP-sharded local tensor whose sequence dim is at ``dim``.
        packed_seq_params: ``PackedSeqParams`` for THD inputs, or ``None`` for
            regular ``[B, S, ...]`` inputs.
        dim: Sequence dimension index of ``tensor`` (default: 1).
        cp_partition_mode: CP partition layout (see ``ContextParallelPartition``), from
            :func:`cp_partition_mode_of`; it must match the one ``split_cp_inputs`` used.

    Returns:
        torch.Tensor: Full-sequence tensor with the same shape as ``tensor``
        except the size at ``dim`` is multiplied by ``cp_size``.

    Gradient: only the local shard keeps its autograd graph. Correct for no-grad tensors or a
    full-sequence loss computed identically on every rank; consumers that mix tokens across
    shards and re-split must use a differentiable gather instead (as PLE does).
    """

    cp_size = mpu.get_context_parallel_world_size()
    if cp_size <= 1:
        return tensor

    cp_rank = mpu.get_context_parallel_rank()
    cp_group = mpu.get_context_parallel_group()

    # All-gather across CP ranks (preserve local autograd graph for `tensor`).
    output_list = [torch.empty_like(tensor) for _ in range(cp_size)]
    torch.distributed.all_gather(output_list, tensor.contiguous(), group=cp_group)
    output_list[cp_rank] = tensor
    gathered = torch.cat(output_list, dim=dim)

    cu_seqlens = None
    if packed_seq_params is not None:
        # The split followed cu_seqlens_q; mcore reads the padded one when the kernel pads between sequences.
        cu_seqlens = getattr(packed_seq_params, 'cu_seqlens_q_padded', None)
        if cu_seqlens is None:
            cu_seqlens = getattr(packed_seq_params, 'cu_seqlens_q', None)
    total = gathered.shape[dim]
    return ContextParallelPartition.of(cp_partition_mode).assemble(gathered, dim, cp_segments(cu_seqlens, total), total,
                                                                   cp_size)


# Upstream slices inside get_gpt_decoder_block_spec and exposes no helper; mirror that slice here.
def get_local_layer_specs(config, layer_specs, vp_stage=None):
    num_layers_to_build = get_num_layers_to_build(config, vp_stage=vp_stage)

    if getattr(config, 'pipeline_model_parallel_layout', None) is not None:
        from megatron.core.transformer.enums import LayerType
        local_layer_specs = [
            layer_specs[layer_id] for layer_id in config.pipeline_model_parallel_layout.get_layer_id_list(
                layer_type=LayerType.decoder, vp_stage=vp_stage)
        ]
    else:
        offset = get_transformer_layer_offset(config, vp_stage=vp_stage)
        local_layer_specs = layer_specs[offset:offset + num_layers_to_build]
    return local_layer_specs


def set_random_seed(
    seed_: int,
    data_parallel_random_init: bool = False,
    te_rng_tracker: bool = False,
    inference_rng_tracker: bool = False,
    use_cudagraphable_rng: bool = False,
):
    """Set random seed for reproducability."""
    if seed_ is not None and seed_ > 0:
        # Ensure that different pipeline MP stages get different seeds.
        seed = seed_ + (1009 * mpu.get_pipeline_model_parallel_rank())
        # Ensure different data parallel ranks get different seeds
        if data_parallel_random_init:
            seed = seed + (11 * mpu.get_data_parallel_rank())
        set_seed(seed)
        if torch.cuda.device_count() > 0:
            tensor_parallel.model_parallel_cuda_manual_seed(seed, te_rng_tracker, inference_rng_tracker,
                                                            use_cudagraphable_rng)
    else:
        raise ValueError(f'Seed ({seed_}) should be a positive integer.')


def roll_tensor(tensor, shifts=-1, dims=-1, cp_group=None, packed_seq_params=None):
    """Roll one tensor, returning ``(rolled, rolled.sum())`` as the releases do."""
    if _ROLL_TAKES_LIST:
        rolled = mcore_roll_tensor([tensor],
                                   shifts=shifts,
                                   dims=dims,
                                   cp_group=cp_group,
                                   packed_seq_params=packed_seq_params)[0]
        return rolled, rolled.sum()
    return mcore_roll_tensor(tensor, shifts=shifts, dims=dims, cp_group=cp_group, packed_seq_params=packed_seq_params)
