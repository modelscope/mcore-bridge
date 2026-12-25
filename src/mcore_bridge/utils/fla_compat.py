# Copyright (c) ModelScope Contributors. All rights reserved.
"""Version-agnostic access to the flash-linear-attention (``fla``) kernels used by the hybrid models.

``fla`` reorganized its module layout between 0.5.x and 0.6.x while keeping the kernel signatures
stable:

- ``causal_conv1d`` moved from ``fla.modules.convolution`` (0.5.x) to ``fla.modules.causal_conv1d``
  (0.6.x); some intermediate builds expose it under ``fla.modules.conv.causal_conv1d``.
- ``l2norm`` was a top-level function in ``fla.modules.l2norm`` (0.5.x) and became a function inside
  the ``fla.modules.norm.l2norm`` submodule (0.6.x). Importing ``l2norm`` from ``fla.modules.norm``
  directly yields the *submodule*, not the callable, so the submodule path must be used.
- ``chunk_gated_delta_rule`` (``fla.ops.gated_delta_rule``) and ``fused_recurrent_simple_gla``
  (``fla.ops.simple_gla.fused_recurrent``) keep the same path across both lines.

Each symbol below resolves to the first callable found across its candidate paths, or ``None`` when
``fla`` is absent or too old. Callers treat ``None`` as "no fused kernel" and fall back to a torch
implementation, so importing this module never fails on a missing optional dependency.
"""
import importlib
from typing import Callable, List, Optional, Tuple


def _resolve(candidates: List[Tuple[str, str]]) -> Optional[Callable]:
    """Return the first callable attribute among ``(module_path, attr)`` candidates, else ``None``."""
    for module_path, attr in candidates:
        try:
            module = importlib.import_module(module_path)
        except ImportError:
            continue
        fn = getattr(module, attr, None)
        if callable(fn):
            return fn
    return None


causal_conv1d = _resolve([
    ('fla.modules.causal_conv1d', 'causal_conv1d'),  # fla >= 0.6
    ('fla.modules.convolution', 'causal_conv1d'),  # fla 0.5.x
    ('fla.modules.conv.causal_conv1d', 'causal_conv1d'),  # intermediate builds
])

l2norm = _resolve([
    ('fla.modules.l2norm', 'l2norm'),  # fla 0.5.x: function lives directly in the module
    ('fla.modules.norm.l2norm', 'l2norm'),  # fla >= 0.6: function inside the submodule
])

chunk_gated_delta_rule = _resolve([
    ('fla.ops.gated_delta_rule', 'chunk_gated_delta_rule'),
])

fused_recurrent_simple_gla = _resolve([
    ('fla.ops.simple_gla.fused_recurrent', 'fused_recurrent_simple_gla'),
    ('fla.ops.simple_gla', 'fused_recurrent_simple_gla'),
])
