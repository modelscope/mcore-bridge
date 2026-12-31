# Copyright (c) ModelScope Contributors. All rights reserved.
"""Async pinned-memory CPU offload with 1-layer-ahead prefetch for ``recompute_granularity='full'``.

Under full activation checkpointing (``recompute_granularity='full'``), each checkpointed
transformer layer still retains its input ``hidden_states`` on GPU across the entire forward
pass. For long sequences and multi-stream residual architectures (e.g., hyper-connections with
``hc_count=4`` at 512K context), those saved boundary tensors alone consume 20-45 GiB per GPU,
while Megatron-Core's built-in ``cpu_offloading`` hook in ``TransformerBlock.forward`` is
only invoked on the non-``full`` branch.

Enabling ``MCORE_FULL_RECOMPUTE_OFFLOAD_LAYERS`` (``-1`` / ``all`` for every checkpointed
layer on this stage, or ``N > 0`` for the first ``N`` checkpointed layers; default ``0`` =
disabled) offloads only the checkpointed boundary ``hidden_states`` tensors asynchronously
to pooled flat pinned CPU memory on a dedicated CUDA stream and prefetches layer ``i - 1``
while layer ``i`` is running backward recomputation. Numerical output is bit-for-bit identical.
"""

import math
import os
import torch
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

_DEFAULT_MIN_OFFLOAD_BYTES = 4 * 1024 * 1024  # 4 MiB default threshold (overridable in tests)


def get_full_recompute_offload_layers() -> int:
    raw = os.environ.get('MCORE_FULL_RECOMPUTE_OFFLOAD_LAYERS', '0').strip().lower()
    if raw in ('', '0', 'false', 'none', 'off'):
        return 0
    if raw in ('-1', 'all', 'true', 'on'):
        return -1
    try:
        val = int(raw)
        return val if val >= -1 else 0
    except ValueError:
        return 0


class _DeviceOffloadRuntime:
    """Per-CUDA-device dedicated offload stream + leak-proof flat pinned host buffer pool.

    Variable packed sequence lengths vary slightly across microbatches; pooling flat 1D
    ``uint8`` pinned buffers and reusing any buffer with ``buf.numel() >= nbytes`` (replacing
    the largest undersized buffer when ``nbytes`` grows) bounds total pinned host RAM strictly
    by ``max_concurrent_offloaded_layers * max_single_layer_bytes``.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        # Pool entries are (optional_ready_event, flat_uint8_pinned_buf).
        self._pool: List[Tuple[Optional[torch.cuda.Event], torch.Tensor]] = []

    @staticmethod
    def _quantize_capacity(nbytes: int) -> int:
        # Quantize upward to 8 steps per power-of-two octave (<= 12.5% overhead, min 4 MiB).
        # Keeps pinned slab counts tightly bounded across variable packed lengths while
        # avoiding 2x host-RAM jumps at power-of-two boundaries (e.g. 512.1 MiB -> 576 MiB
        # instead of 1024 MiB).
        cap = max(int(nbytes), _DEFAULT_MIN_OFFLOAD_BYTES)
        octave_bits = (cap - 1).bit_length()
        step = max(_DEFAULT_MIN_OFFLOAD_BYTES, 1 << max(0, octave_bits - 4))
        return ((cap + step - 1) // step) * step

    def acquire_cpu_buf(self, shape: Tuple[int, ...], dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        itemsize = getattr(dtype, 'itemsize', None) or torch.empty((), dtype=dtype).element_size()
        nbytes = math.prod(shape) * itemsize
        best_idx = -1
        best_size = None
        for idx, (_, buf) in enumerate(self._pool):
            sz = buf.numel()
            if sz >= nbytes and (best_size is None or sz < best_size):
                best_idx = idx
                best_size = sz
        if best_idx >= 0:
            prev_ev, backing = self._pool.pop(best_idx)
            if prev_ev is not None:
                self.stream.wait_event(prev_ev)
        else:
            if self._pool:
                # Replace the largest undersized free buffer and flush PyTorch's
                # CachingHostAllocator so freed pinned slabs return to OS cgroup shmem.
                largest_idx = max(range(len(self._pool)), key=lambda i: self._pool[i][1].numel())
                old_ev, old_buf = self._pool.pop(largest_idx)
                if old_ev is not None:
                    old_ev.synchronize()
                del old_buf
                host_empty_cache = getattr(torch._C, '_host_emptyCache', None)
                if host_empty_cache is not None:
                    host_empty_cache()
            alloc_bytes = self._quantize_capacity(nbytes)
            backing = torch.empty((alloc_bytes, ), dtype=torch.uint8, pin_memory=True)
        view = backing[:nbytes].view(dtype).view(shape)
        return backing, view

    def release_cpu_buf(self, backing: torch.Tensor, done_event: Optional[torch.cuda.Event]) -> None:
        self._pool.append((done_event, backing))

    def clear_pool(self) -> int:
        """Synchronize pending events and release all pooled pinned host buffers."""
        count = len(self._pool)
        while self._pool:
            ev, buf = self._pool.pop()
            if ev is not None:
                ev.synchronize()
            del buf
        return count


_RUNTIMES: Dict[int, _DeviceOffloadRuntime] = {}


def _get_runtime(device: torch.device) -> _DeviceOffloadRuntime:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    rt = _RUNTIMES.get(idx)
    if rt is None:
        rt = _DeviceOffloadRuntime(torch.device('cuda', idx))
        _RUNTIMES[idx] = rt
    return rt


def clear_full_recompute_offload_cache(device: Optional[torch.device] = None) -> int:
    """Release pooled pinned CPU offload buffers and flush PyTorch's host cache.

    Useful when transitioning from training to evaluation / inference within the same
    process. Returns the number of pooled host buffers released.
    """
    released = 0
    if device is None:
        targets = list(_RUNTIMES.values())
    else:
        idx = device.index if device.index is not None else (
            torch.cuda.current_device() if torch.cuda.is_available() else 0)
        rt = _RUNTIMES.get(idx)
        targets = [rt] if rt is not None else []
    for rt in targets:
        released += rt.clear_pool()
    if released > 0:
        host_empty_cache = getattr(torch._C, '_host_emptyCache', None)
        if host_empty_cache is not None:
            host_empty_cache()
    return released


class _OffloadedBoundaryTensor:
    """Handle for a single checkpoint-boundary tensor offloaded to pinned host RAM."""

    __slots__ = (
        'runtime',
        'cpu_backing',
        'cpu_buf',
        'ev_d2h',
        'shape',
        'dtype',
        'device',
        'prev_handle',
        'gpu_buf',
        'ev_h2d',
        '_unpacked',
    )

    def __init__(
        self,
        runtime: _DeviceOffloadRuntime,
        cpu_backing: torch.Tensor,
        cpu_buf: torch.Tensor,
        ev_d2h: torch.cuda.Event,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        prev_handle: Optional['_OffloadedBoundaryTensor'] = None,
    ):
        self.runtime = runtime
        self.cpu_backing = cpu_backing
        self.cpu_buf = cpu_buf
        self.ev_d2h = ev_d2h
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self.prev_handle = prev_handle
        self.gpu_buf: Optional[torch.Tensor] = None
        self.ev_h2d: Optional[torch.cuda.Event] = None
        self._unpacked = False

    def prefetch(self, compute_stream: torch.cuda.Stream) -> None:
        """Start asynchronous H2D copy back onto GPU on the dedicated offload stream."""
        if self.gpu_buf is not None or self.cpu_buf is None:
            return
        rt = self.runtime
        ev_alloc = torch.cuda.Event()
        with torch.cuda.stream(compute_stream):
            gpu_buf = torch.empty(self.shape, dtype=self.dtype, device=self.device)
            gpu_buf.record_stream(rt.stream)
            ev_alloc.record(compute_stream)
        with torch.cuda.stream(rt.stream):
            rt.stream.wait_event(ev_alloc)
            rt.stream.wait_event(self.ev_d2h)
            gpu_buf.copy_(self.cpu_buf, non_blocking=True)
            ev_h2d = torch.cuda.Event()
            ev_h2d.record(rt.stream)
        self.gpu_buf = gpu_buf
        self.ev_h2d = ev_h2d

    def unpack(self) -> torch.Tensor:
        if self._unpacked:
            raise RuntimeError(
                'Offloaded checkpoint boundary tensor cannot be unpacked more than once (e.g. retain_graph=True).')
        compute_stream = torch.cuda.current_stream(self.device)
        if self.gpu_buf is None:
            self.prefetch(compute_stream)
        assert self.gpu_buf is not None and self.ev_h2d is not None
        compute_stream.wait_event(self.ev_h2d)
        out = self.gpu_buf
        if self.cpu_backing is not None:
            self.runtime.release_cpu_buf(self.cpu_backing, self.ev_h2d)
            self.cpu_backing = None
            self.cpu_buf = None
        self.gpu_buf = None
        self._unpacked = True
        # Kick off 1-layer-ahead prefetch for the preceding layer while this layer recomputes.
        prev = self.prev_handle
        self.prev_handle = None
        if prev is not None and not prev._unpacked:
            prev.prefetch(compute_stream)
        return out


class FullRecomputeCPUOffloadChain:
    """Tracks one forward pass (one microbatch) of offloaded checkpoint boundary tensors.

    Creating one chain per ``TransformerBlock._checkpointed_forward`` call guarantees that
    interleaved 1F1B microbatches under PP > 1 never mix prefetch links across microbatches.
    """

    def __init__(self, max_offload_layers: int, min_bytes: int = _DEFAULT_MIN_OFFLOAD_BYTES):
        self.max_offload_layers = int(max_offload_layers)
        self.min_bytes = int(min_bytes)
        self._offloaded_count = 0
        self._last_handle: Optional[_OffloadedBoundaryTensor] = None

    def should_offload_next(self) -> bool:
        if self.max_offload_layers == 0:
            return False
        if self.max_offload_layers < 0:
            return True
        return self._offloaded_count < self.max_offload_layers

    @contextmanager
    def checkpoint_scope(self, hidden_states: torch.Tensor):
        """Saved-tensor hook context scoping offload strictly to ``hidden_states``."""
        if (not self.should_offload_next() or type(hidden_states) is not torch.Tensor or not hidden_states.is_cuda
                or hidden_states.numel() * hidden_states.element_size() < self.min_bytes):
            yield
            return

        target_ptr = hidden_states.data_ptr()
        target_shape = tuple(hidden_states.shape)
        target_dtype = hidden_states.dtype
        offloaded_here = [False]

        def pack_hook(t: torch.Tensor):
            if (not offloaded_here[0] and type(t) is torch.Tensor and t.is_cuda and t.data_ptr() == target_ptr
                    and tuple(t.shape) == target_shape and t.dtype == target_dtype):
                rt = _get_runtime(t.device)
                compute_stream = torch.cuda.current_stream(t.device)
                t_contig = t.contiguous()
                ev_ready = torch.cuda.Event()
                ev_ready.record(compute_stream)
                t_contig.record_stream(rt.stream)
                cpu_backing, cpu_buf = rt.acquire_cpu_buf(t_contig.shape, t_contig.dtype)
                with torch.cuda.stream(rt.stream):
                    rt.stream.wait_event(ev_ready)
                    cpu_buf.copy_(t_contig, non_blocking=True)
                    ev_d2h = torch.cuda.Event()
                    ev_d2h.record(rt.stream)
                handle = _OffloadedBoundaryTensor(
                    runtime=rt,
                    cpu_backing=cpu_backing,
                    cpu_buf=cpu_buf,
                    ev_d2h=ev_d2h,
                    shape=t_contig.shape,
                    dtype=t_contig.dtype,
                    device=t.device,
                    prev_handle=self._last_handle,
                )
                self._last_handle = handle
                self._offloaded_count += 1
                offloaded_here[0] = True
                return handle
            return t

        def unpack_hook(packed):
            if isinstance(packed, _OffloadedBoundaryTensor):
                return packed.unpack()
            return packed

        with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
            yield
