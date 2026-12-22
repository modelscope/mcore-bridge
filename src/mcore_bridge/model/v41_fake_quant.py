# Copyright (c) ModelScope Contributors. All rights reserved.
"""DeepSeek-V4.1 fake-QAT helpers: QDQ operators, STE wrappers and loader fixups.

V4.1-specific by design; generic utilities stay in ``mcore_bridge.utils.torch_utils``.
"""
from __future__ import annotations

import functools
import os
import torch
from contextlib import contextmanager

from mcore_bridge.utils import get_logger
from mcore_bridge.utils.torch_utils import bf16_only_forward

logger = get_logger()

try:
    import triton
    import triton.language as tl
    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU/NPU installs may not ship Triton
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

_V41_MODEL_TYPES = frozenset({'deepseek_v41', 'deepseek_v41_text'})
_V41_QDQ_SEEN = set()


def v41_fake_qat_enabled(config=None) -> bool:
    """Whether a model forward emulates vLLM's DeepSeek-V4.1 low-precision QDQ operators."""
    if config is not None:
        model_types = [getattr(config, name, None) for name in ('hf_model_type', 'llm_model_type')]
        model_types = [str(model_type) for model_type in model_types if model_type is not None]
        if model_types and not any(model_type in _V41_MODEL_TYPES for model_type in model_types):
            return False
    return os.getenv('MCORE_BRIDGE_V41_FAKE_QAT', '') in ('1', 'true', 'True')


def _log_v41_qdq_once(name: str):
    if name not in _V41_QDQ_SEEN:
        _V41_QDQ_SEEN.add(name)
        logger.info('DeepSeek-V4.1 fake QDQ active: %s', name)


class _V41StraightThrough(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, fn):
        return fn(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


if _TRITON_AVAILABLE:

    @triton.jit
    def _ceil_log2_f32(v):
        """Exact ceil(log2(v)) for positive fp32 values, including subnormals."""
        bits = v.to(tl.int32, bitcast=True)
        subnormal = (bits & 0x7F800000) == 0
        # Scaling subnormals by 2^24 is exact and lands in the normal range.
        vn = tl.where(subnormal, v * 16777216.0, v)
        nbits = vn.to(tl.int32, bitcast=True)
        exponent = ((nbits >> 23) & 0xFF) - 127
        has_mantissa = (nbits & 0x7FFFFF) != 0
        result = exponent + has_mantissa.to(tl.int32)
        return tl.where(subnormal, result - 24, result).to(tl.float32)

    @triton.jit
    def _mxfp8_qdq_kernel(
        x_ptr,
        out_ptr,
        n_rows,
        AMAX_FLOOR: tl.constexpr,
        FP8_MAX: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * ROWS + tl.arange(0, ROWS)
        cols = tl.arange(0, 32)
        mask = (rows < n_rows)[:, None]
        offs = rows[:, None] * 32 + cols[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=1), AMAX_FLOOR)
        scale_biased = _ceil_log2_f32(tl.div_rn(amax, FP8_MAX)) + 127.0
        scale_biased = tl.minimum(tl.maximum(scale_biased, 0.0), 254.0)
        sb = scale_biased.to(tl.int32)
        # scale = 2^(sb - 127); sb == 0 is the subnormal 2^-127.
        subnormal_scale = tl.full((), 0x00400000, tl.int32).to(tl.float32, bitcast=True)
        scale = tl.where(sb > 0, (sb << 23).to(tl.float32, bitcast=True), subnormal_scale)
        rescale_bits = 254 - sb
        rescale = tl.where(rescale_bits > 0, (rescale_bits << 23).to(tl.float32, bitcast=True), subnormal_scale)
        scaled = tl.minimum(tl.maximum(x * rescale[:, None], -FP8_MAX), FP8_MAX)
        q = scaled.to(tl.float8e4nv).to(tl.float32)
        out = q * scale[:, None]
        tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _e2m1_value(code):
        code_i = code.to(tl.int32)
        mag = code_i & 7
        val = tl.where(mag < 4,
                       mag.to(tl.float32) * 0.5,
                       tl.where(mag == 4, 2.0, tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0))))
        return tl.where((code_i & 8) != 0, -val, val)

    @triton.jit
    def _mxfp4_dequant_kernel(packed_ptr, scale_ptr, out_ptr, k2, k32):
        row = tl.program_id(0)
        block = tl.program_id(1)
        offs = tl.arange(0, 16)
        packed = tl.load(packed_ptr + row * k2 + block * 16 + offs)
        scale = tl.load(scale_ptr + row * k32 + block).to(tl.float32)
        low_val = _e2m1_value(packed & 0x0F) * scale
        high_val = _e2m1_value(packed >> 4) * scale
        base = row * (k2 * 2) + block * 32
        out_ty = out_ptr.dtype.element_ty
        tl.store(out_ptr + base + offs * 2, low_val.to(out_ty))
        tl.store(out_ptr + base + offs * 2 + 1, high_val.to(out_ty))


def _ceil_log2_ref(v: torch.Tensor) -> torch.Tensor:
    bits = v.contiguous().view(torch.int32)
    subnormal = (bits & 0x7F800000) == 0
    vn = torch.where(subnormal, v * 16777216.0, v)
    nbits = vn.contiguous().view(torch.int32)
    exponent = ((nbits >> 23) & 0xFF) - 127 + ((nbits & 0x7FFFFF) != 0).to(torch.int32)
    exponent = torch.where(subnormal, exponent - 24, exponent)
    return exponent.float()


def _mxfp8_qdq_ref(x: torch.Tensor, amax_floor: float) -> torch.Tensor:
    orig_shape = x.shape
    xf = x.float().reshape(*orig_shape[:-1], -1, 32)
    amax = xf.abs().amax(dim=-1).clamp_min(amax_floor)
    scale_biased = (_ceil_log2_ref(amax / 448.0) + 127.0).clamp(0.0, 254.0)
    rescale = torch.exp2(127.0 - scale_biased)
    scaled = (xf * rescale.unsqueeze(-1)).clamp(-448.0, 448.0)
    q = scaled.to(torch.float8_e4m3fn).float()
    out = q * torch.exp2(scale_biased - 127.0).unsqueeze(-1)
    return out.to(x.dtype).reshape(orig_shape)


def _triton_mxfp8_available(device) -> bool:
    if not _TRITON_AVAILABLE:
        return False
    try:
        return torch.cuda.get_device_capability(device) >= (8, 9)
    except Exception:
        return False


def _mxfp8_qdq_supported(x: torch.Tensor) -> bool:
    if not x.is_floating_point():
        return False
    if x.shape[-1] % 32 == 0:
        return True
    logger.warning_once(f'DeepSeek-V4.1 fake MXFP8 QDQ skipped: last dim {x.shape[-1]} is not '
                        f'a multiple of 32 (shape={tuple(x.shape)}).')
    return False


def _mxfp8_qdq(x: torch.Tensor, amax_floor: float) -> torch.Tensor:
    if not _mxfp8_qdq_supported(x):
        return x
    if x.is_cuda and _triton_mxfp8_available(x.device) and x.numel() > 0:
        xc = x.contiguous()
        n_rows = xc.numel() // 32
        out = torch.empty_like(xc)
        rows_per_prog = 64
        grid = (triton.cdiv(n_rows, rows_per_prog), )
        _mxfp8_qdq_kernel[grid](
            xc,
            out,
            n_rows,
            AMAX_FLOOR=float(amax_floor),
            FP8_MAX=448.0,
            ROWS=rows_per_prog,
        )
        return out
    return _mxfp8_qdq_ref(x, amax_floor)


def v41_mxfp8_kv_qdq(x: torch.Tensor, config=None) -> torch.Tensor:
    """Sliding-window KV cache MXFP8 QDQ (all 512 dims after RoPE)."""
    if not v41_fake_qat_enabled(config):
        return x
    _log_v41_qdq_once('mxfp8_kv')
    return _V41StraightThrough.apply(x, lambda t: _mxfp8_qdq(t, 1e-4))


def v41_mxfp8_activation_qdq(x: torch.Tensor, config=None) -> torch.Tensor:
    """Attention-output MXFP8 cast QDQ consumed by wo_a."""
    if not v41_fake_qat_enabled(config):
        return x
    _log_v41_qdq_once('mxfp8_activation')
    return _V41StraightThrough.apply(x, lambda t: _mxfp8_qdq(t, torch.finfo(torch.float32).tiny))


class _GroupedBmmBF16FP32(torch.autograd.Function):
    """BF16 grouped matmul with FP32 accumulation (bmm(out_dtype=) has no builtin backward)."""

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return torch.bmm(x, w, out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, grad_output):
        x, w = ctx.saved_tensors
        grad = grad_output.float()
        grad_x = torch.bmm(grad, w.float().transpose(1, 2)).to(x.dtype)
        grad_w = torch.bmm(x.float().transpose(1, 2), grad).to(w.dtype)
        return grad_x, grad_w


def v41_grouped_wo_a_fp32(attn_out, weight):
    """Grouped wo_a matmul with BF16 operands accumulated into an FP32 result."""
    g, r, d = weight.shape
    leading = attn_out.shape[:-2]
    rows = 1
    for dim in leading:
        rows *= dim
    if rows == 0:
        return attn_out.new_empty((*leading, g, r), dtype=torch.float32)
    x = attn_out.reshape(rows, g, d).transpose(0, 1).contiguous()
    w = weight.transpose(1, 2).contiguous()
    out = _GroupedBmmBF16FP32.apply(x, w)
    return out.transpose(0, 1).reshape(*leading, g, r)


def fake_mxfp8_activation(x: torch.Tensor) -> torch.Tensor:
    """Round an activation to OCP MXFP8 (per-32 e8m0 scale, e4m3) and back to ``x.dtype``.

    vLLM serves DeepSeek-V4.1's FP8 dense linears with ``ModelOptLinearMethod``
    (``kMxfp8Static`` weight, ``kMxfp8Dynamic`` activation): the GEMM input is quantized
    per 32-element block with a power-of-two e8m0 scale and e4m3 rounding, while we run
    the same checkpoint weights as BF16. Applying the same activation rounding in the
    trainer keeps the two forward trajectories aligned without changing weights.
    """
    if not _mxfp8_qdq_supported(x):
        return x
    _log_v41_qdq_once('mxfp8_activation')
    return _V41StraightThrough.apply(x, lambda t: _mxfp8_qdq(t, torch.finfo(torch.float32).tiny))


def _fake_mxfp8_activation_forward_impl(module, original_forward, *args, **kwargs):
    active = getattr(module, '_dsv41_fake_mxfp8_on', None)
    if active is None:
        weight = getattr(module, 'weight', None)
        active = bool(getattr(weight, '_dsv41_fp8_act_qat', False))
        if active:
            module._dsv41_fake_mxfp8_on = True
            if not getattr(wrap_fake_mxfp8_activation_forward, '_logged', False):
                wrap_fake_mxfp8_activation_forward._logged = True
                logger.info('fp8 activation emulation active: first module=%s shape=%s',
                            type(module).__name__, tuple(getattr(weight, 'shape', ())))
    if active:
        if args and torch.is_tensor(args[0]):
            args = (fake_mxfp8_activation(args[0]), ) + args[1:]
        else:
            for key in ('inp', 'input', 'x', 'hidden_states'):
                value = kwargs.get(key)
                if torch.is_tensor(value):
                    kwargs[key] = fake_mxfp8_activation(value)
                    break
    return original_forward(*args, **kwargs)


def wrap_fake_mxfp8_activation_forward(module):
    """Quantize the first tensor input of a tagged TE linear-like ``forward`` to MXFP8.

    The FP8-weight tag is set while the checkpoint loads (after model construction, so an
    init-time dry run may precede it). Re-check until the tag is seen rather than caching
    a negative answer.
    """
    if getattr(module, '_dsv41_fake_mxfp8_wrapped', False):
        return module
    original_forward = module.forward
    module.forward = functools.partial(_fake_mxfp8_activation_forward_impl, module, original_forward)
    module._dsv41_fake_mxfp8_wrapped = True
    return module


@contextmanager
def enable_bf16_dense_under_fp4():
    """Build non-expert TE Linear / LayerNormLinear layers with BF16 params and BF16 forward.

    Under ``fp4_param`` the TE model-init context turns every TE linear into NVFP4 primary
    weights and NVFP4 activation quantization, including attention / shared-expert / dense-MLP
    linears. The vLLM rollout instead serves the checkpoint's block-FP8 dense weights with FP8
    activations, which makes trainer logps systematically lower than rollout logps (measured
    rollout_correction/kl 0.06-0.17). Routed experts stay on the grouped path
    (te.pytorch.GroupedLinear) and keep NVFP4; dense linears are created outside fp8_model_init
    and wrapped in bf16_only_forward so layer-wide NVFP4 autocast does not touch them.
    The class-level init patch is scoped to this context and restored on exit.
    """
    from transformer_engine.pytorch import fp8_model_init  # lazy: optional transformer_engine
    from transformer_engine.pytorch.module.layernorm_linear import LayerNormLinear  # lazy: optional transformer_engine
    from transformer_engine.pytorch.module.linear import Linear  # lazy: optional transformer_engine

    def _wrap(orig_init):

        def patched_init(self, *args, **kwargs):
            with fp8_model_init(enabled=False):
                orig_init(self, *args, **kwargs)
            bf16_only_forward(self)

        patched_init._dsv41_bf16_dense = True
        patched_init.__wrapped__ = orig_init
        return patched_init

    originals = []
    try:
        for cls in (Linear, LayerNormLinear):
            if getattr(cls.__init__, '_dsv41_bf16_dense', False):
                continue
            orig_init = cls.__init__
            cls.__init__ = _wrap(orig_init)
            originals.append((cls, orig_init))
        yield
    finally:
        for cls, orig_init in originals:
            cls.__init__ = orig_init


def install_v41_fake_qat(models, config):
    """Install V4.1 fake-QAT activation hooks and, under ``fp4_param``, exact expert weights."""
    if not v41_fake_qat_enabled(config):
        return
    from megatron.core.extensions.transformer_engine import TEGroupedLinear  # lazy: optional megatron

    if getattr(config, 'fp4_param', False):
        for model in models:
            for module in model.modules():
                if isinstance(module, TEGroupedLinear) and not getattr(module, '_dsv41_bf16_compute', False):

                    def _get_exact_weight_tensors(mod=module):
                        weights = []
                        for i in range(mod.num_gemms):
                            p = getattr(mod, f'weight{i}')
                            if p.requires_grad:
                                raise RuntimeError(
                                    'DeepSeek-V4.1 fake QAT with fp4_param only supports frozen routed experts; '
                                    'trainable experts would receive a requires_grad=False dequantized weight '
                                    'tensor and silently lose gradients. Freeze the experts or disable fp4_param '
                                    'fake QAT.')
                            if getattr(p, '_mxfp4_exact_stored', False):
                                shape = tuple(p.shape)
                                k = shape[-1]
                                rows = p.numel() // k
                                packed = p._rowwise_data.reshape(rows, k // 2)
                                rs = p._rowwise_scale_inv.reshape(p._rowwise_scale_inv.shape[0], -1)
                                scale = rs[:rows, :k // 32].contiguous()
                                weights.append(dequant_mxfp4_exact(packed, scale).reshape(shape))
                            else:
                                weights.append(p.dequantize() if hasattr(p, 'dequantize') else p)
                        return weights

                    module._get_weight_tensors = _get_exact_weight_tensors
                    bf16_only_forward(module)
                    module._dsv41_bf16_compute = True
    from transformer_engine.pytorch.module.grouped_linear import GroupedLinear  # lazy: optional transformer_engine
    from transformer_engine.pytorch.module.layernorm_linear import LayerNormLinear  # lazy: optional transformer_engine
    from transformer_engine.pytorch.module.linear import Linear  # lazy: optional transformer_engine

    for model in models:
        for module in model.modules():
            if not isinstance(module, (Linear, LayerNormLinear, GroupedLinear)):
                continue
            if isinstance(module, TEGroupedLinear) or getattr(module, '_dsv41_fake_mxfp8_act', False):
                continue
            wrap_fake_mxfp8_activation_forward(module)
            module._dsv41_fake_mxfp8_act = True


_FP4_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_E2M1_LUT_CACHE = {}


def _e2m1_lut(device):
    lut = _E2M1_LUT_CACHE.get(device)
    if lut is None:
        lut = torch.tensor(_FP4_E2M1_VALUES, dtype=torch.bfloat16, device=device)
        _E2M1_LUT_CACHE[device] = lut
    return lut


def store_mxfp4_in_nvfp4_param(param, packed, scale):
    """Store the checkpoint's exact MXFP4 bytes+scales inside an NVFP4 primary-weight param.

    Re-quantizing MXFP4 expert weights into NVFP4Tensor changes values (measured 8% mean abs
    diff, 0.962 norm ratio), which systematically attenuates the trainer's expert outputs and
    breaks rollout/trainer logprob alignment. Keep the checkpoint payload bit-exact in the
    NVFP4 param's rowwise buffers (same size) and read it back with ``dequant_mxfp4_exact``;
    the columnwise buffers stay allocated (unused) so the parameter keeps its shape/dtype for
    DDP/optimizer bookkeeping.
    """
    logical = tuple(param.shape)
    k = logical[-1]
    rows = 1
    for d in logical[:-1]:
        rows *= d
    rw = getattr(param, '_rowwise_data', None)
    rs = getattr(param, '_rowwise_scale_inv', None)
    if rw is None or rs is None:
        raise RuntimeError('store_mxfp4_in_nvfp4_param: param has no NVFP4 rowwise storage')
    if packed.numel() != rw.numel():
        raise RuntimeError(f'MXFP4 packed numel {packed.numel()} != NVFP4 rowwise bytes {rw.numel()}')
    if k % 32 != 0:
        raise RuntimeError(f'MXFP4 expert in_features {k} is not a multiple of 32')
    p = packed.to(device=rw.device).view(torch.uint8).contiguous().reshape(rw.shape)
    rw.copy_(p)
    sc = scale.to(device=rs.device).view(torch.uint8).contiguous()
    need = rows * (k // 32)
    if sc.numel() != need:
        raise RuntimeError(f'MXFP4 scale numel {sc.numel()} != rows*(k/32)={need} (shape={tuple(sc.shape)})')
    sc = sc.reshape(rows, k // 32)
    rs2 = rs.reshape(rs.shape[0], -1)
    if rs2.shape[0] < rows or rs2.shape[1] < k // 32:
        raise RuntimeError(f'NVFP4 scale buffer {tuple(rs.shape)} too small for MXFP4 scales {tuple(sc.shape)}')
    rs2[:rows, :k // 32].copy_(sc)
    param._mxfp4_exact_stored = True


def dequant_mxfp4_exact(packed, scale_raw):
    """Decode exact checkpoint MXFP4 payload (uint8 pairs + e8m0 byte codes) to bf16.

    packed: [rows, K//2] uint8 (low nibble = even element); scale_raw: [rows, K//32] uint8
    holding float8_e8m0fnu codes. Every e2m1 value times a power-of-two scale is exactly
    representable in bf16, so the result equals the checkpoint dequantization bit-for-bit.
    """
    rows, k2 = packed.shape
    if k2 % 16 != 0:
        raise ValueError(f'MXFP4 packed width {k2} is not a multiple of 16 (in_features must be a multiple of 32)')
    contig_packed = packed.contiguous()
    scale = scale_raw.contiguous().view(torch.float8_e8m0fnu).float()
    if packed.is_cuda and _TRITON_AVAILABLE and rows > 0:
        k32 = k2 // 16
        out = torch.empty((rows, k2 * 2), dtype=torch.bfloat16, device=packed.device)
        _mxfp4_dequant_kernel[(rows, k32)](contig_packed, scale, out, k2, k32)
        return out
    lut = _e2m1_lut(packed.device)
    low = lut[(contig_packed & 0x0F).to(torch.long)]
    high = lut[(contig_packed >> 4).to(torch.long)]
    elements = torch.empty((rows, k2 * 2), dtype=torch.bfloat16, device=packed.device)
    view = elements.view(rows, k2, 2)
    view[..., 0] = low
    view[..., 1] = high
    del low, high
    scaled = elements.float().view(rows, k2 // 16, 32) * scale.unsqueeze(-1)
    return scaled.to(torch.bfloat16).reshape(rows, k2 * 2)
