"""Chunked Vocab-Parallel LM-Head + Cross-Entropy for long-context training.

At long sequence lengths with large vocabularies (e.g. Qwen4 V=248,320 at S=512K),
materializing the full ``[S/CP, B, V/TP]`` logits tensor consumes ``242.5 / (TP*CP)`` GiB
per head (30.3 GiB at ``TP*CP=8``, and up to ~55 GiB with backward / MTP).

Chunking along the sequence dimension computes the linear projection and vocab-parallel
cross-entropy in ``chunk_size`` slices (opt-in via ``MCORE_CHUNKED_CE_SIZE``, e.g. ``8192``;
default ``0`` = disabled), recomputing each chunk's logits during backward and accumulating
``dW`` in float32. This cuts LM-head + MTP peak VRAM from 30-58 GiB to < 2 GiB while
remaining mathematically equivalent to ``ColumnParallelLinear + vocab_parallel_cross_entropy``
under TP, SP, CP, DistributedOptimizer, and MTP.
"""

import inspect
import os
import torch
import torch.nn.functional as F
from megatron.core import parallel_state
from megatron.core.tensor_parallel.mappings import (copy_to_tensor_model_parallel_region,
                                                    gather_from_sequence_parallel_region)
from typing import Callable, Optional, Tuple


def _resolve_mtp_acceptance_fn() -> Tuple[Optional[Callable], bool]:
    """Return ``(fn, needs_output_layer_args)`` for the installed Megatron-Core.

    - Megatron 0.18.x: ``_compute_mtp_acceptance_counts`` does not exist -> ``(None, False)``.
    - Megatron 0.19.x: signature requires ``(logits, labels, mask, output_layer,
      runtime_gather_output, tp_group=None)`` -> ``(fn, True)``.
    - Megatron 0.20.x / dev: signature accepts ``(logits, labels, mask, tp_group=None[, ...])``
      -> ``(fn, False)``.
    """
    from megatron.core.transformer import multi_token_prediction as _mtp_mod

    acc_fn = getattr(_mtp_mod, '_compute_mtp_acceptance_counts', None)
    if acc_fn is None:
        return None, False
    try:
        params = inspect.signature(acc_fn).parameters
    except (ValueError, TypeError):
        params = {}
    return acc_fn, ('output_layer' in params)


def get_chunked_ce_size() -> int:
    raw = os.environ.get('MCORE_CHUNKED_CE_SIZE', '0').strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _tp_world_size(tp_group) -> int:
    if tp_group is not None and torch.distributed.is_initialized():
        return torch.distributed.get_world_size(group=tp_group)
    if parallel_state.is_initialized():
        return parallel_state.get_tensor_model_parallel_world_size()
    return 1


def can_use_chunked_lm_head_ce(
    output_layer,
    labels: Optional[torch.Tensor],
    *,
    output_weight: Optional[torch.Tensor] = None,
    runtime_gather_output: Optional[bool] = None,
    has_custom_output_transform: bool = False,
    has_custom_loss: bool = False,
    hidden_states_shape: Optional[Tuple[int, ...]] = None,
    tp_group=None,
    chunk_size: Optional[int] = None,
) -> bool:
    if labels is None or has_custom_output_transform or has_custom_loss:
        return False
    cs = get_chunked_ce_size() if chunk_size is None else int(chunk_size)
    if cs <= 0:
        return False
    if labels.dim() != 2 or labels.shape[1] <= cs:
        return False
    real_layer = getattr(getattr(output_layer, '_model', None), 'output_layer', output_layer)
    # Never bypass PEFT / LoRA / modules_to_save wrappers on the LM head.
    if any(
            hasattr(real_layer, attr)
            for attr in ('lora_A', 'lora_B', 'base_layer', 'active_adapters', 'modules_to_save')):
        return False
    gather_output = (
        getattr(real_layer, 'gather_output', False) if runtime_gather_output is None else bool(runtime_gather_output))
    if gather_output:
        return False
    if hidden_states_shape is not None:
        if len(hidden_states_shape) != 3:
            return False
        s_local, b_h, _ = hidden_states_shape
        tp_size = _tp_world_size(tp_group)
        sp = bool(getattr(real_layer, 'sequence_parallel', False))
        s_full = s_local * tp_size if (tp_size > 1 and sp) else s_local
        if labels.shape[0] != b_h or labels.shape[1] != s_full:
            return False
    weight = output_weight if output_weight is not None else getattr(real_layer, 'weight', None)
    if weight is None or type(weight) not in (torch.Tensor, torch.nn.Parameter):
        return False
    raw_bias = getattr(real_layer, 'bias', None)
    if (raw_bias is not None and not getattr(real_layer, 'skip_bias_add', False)
            and type(raw_bias) not in (torch.Tensor, torch.nn.Parameter)):
        return False
    return True


class _ChunkedVocabParallelLMHeadCE(torch.autograd.Function):
    """Chunked ``F.linear(h, W, b)`` + ``compute_language_model_loss`` over sequence dim."""

    @staticmethod
    def forward(
        ctx,
        h_full: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        labels: torch.Tensor,
        compute_language_model_loss: Callable,
        scale_logits_fn: Optional[Callable],
        chunk_size: int,
        acc_mask: Optional[torch.Tensor],
        tp_group,
        acc_out: Optional[list],
        output_layer=None,
        runtime_gather_output: Optional[bool] = False,
    ):
        S, B, _ = h_full.shape
        loss_out = None
        acc_correct = None
        acc_total = None
        acc_fn = None
        acc_needs_output_layer = False
        if acc_mask is not None:
            acc_fn, acc_needs_output_layer = _resolve_mtp_acceptance_fn()

        with torch.no_grad():
            for s0 in range(0, S, chunk_size):
                s1 = min(s0 + chunk_size, S)
                logits_c = F.linear(h_full[s0:s1], weight, bias)
                if scale_logits_fn is not None:
                    logits_c = scale_logits_fn(logits_c)
                labels_c = labels[:, s0:s1]
                if acc_fn is not None:
                    if acc_needs_output_layer:
                        c_c, t_c = acc_fn(
                            logits_c,
                            labels_c,
                            acc_mask[:, s0:s1],
                            output_layer,
                            runtime_gather_output,
                            tp_group=tp_group,
                        )
                    else:
                        c_c, t_c = acc_fn(logits_c, labels_c, acc_mask[:, s0:s1], tp_group=tp_group)
                    acc_correct = c_c if acc_correct is None else (acc_correct + c_c)
                    acc_total = t_c if acc_total is None else (acc_total + t_c)
                loss_c = compute_language_model_loss(labels_c, logits_c)
                if loss_out is None:
                    loss_out = torch.empty((B, S), dtype=loss_c.dtype, device=loss_c.device)
                loss_out[:, s0:s1] = loss_c
                del logits_c, loss_c

        if acc_out is not None and acc_mask is not None:
            if acc_fn is None:
                acc_out.extend([None, None])
            else:
                if acc_correct is None:
                    acc_correct = torch.zeros((), dtype=torch.float32, device=h_full.device)
                    acc_total = torch.zeros((), dtype=torch.float32, device=h_full.device)
                acc_out.extend([acc_correct, acc_total])

        ctx.compute_language_model_loss = compute_language_model_loss
        ctx.scale_logits_fn = scale_logits_fn
        ctx.chunk_size = chunk_size
        ctx.has_bias = bias is not None
        if bias is not None:
            ctx.save_for_backward(h_full, weight, labels, bias)
        else:
            ctx.save_for_backward(h_full, weight, labels)
        return loss_out

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):
        if ctx.has_bias:
            h_full, weight, labels, bias = ctx.saved_tensors
        else:
            h_full, weight, labels = ctx.saved_tensors
            bias = None

        S = h_full.shape[0]
        chunk_size = ctx.chunk_size
        compute_language_model_loss = ctx.compute_language_model_loss
        scale_logits_fn = ctx.scale_logits_fn

        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = (bias is not None) and ctx.needs_input_grad[2]

        grad_h = torch.empty_like(h_full) if need_dh else None
        grad_w = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device) if need_dw else None
        grad_b = torch.zeros(bias.shape, dtype=torch.float32, device=bias.device) if need_db else None

        with torch.enable_grad():
            for s0 in range(0, S, chunk_size):
                s1 = min(s0 + chunk_size, S)
                h_c = h_full[s0:s1].detach().requires_grad_(need_dh)
                w_c = weight.detach().requires_grad_(need_dw)
                b_c = None if bias is None else bias.detach().requires_grad_(need_db)

                logits_c = F.linear(h_c, w_c, b_c)
                if scale_logits_fn is not None:
                    logits_c = scale_logits_fn(logits_c)
                loss_c = compute_language_model_loss(labels[:, s0:s1], logits_c)

                inputs = []
                if need_dh:
                    inputs.append(h_c)
                if need_dw:
                    inputs.append(w_c)
                if need_db:
                    inputs.append(b_c)

                if inputs:
                    grads = torch.autograd.grad(loss_c, inputs, grad_outputs=grad_loss[:, s0:s1].contiguous())
                    idx = 0
                    if need_dh:
                        grad_h[s0:s1] = grads[idx]
                        idx += 1
                    if need_dw:
                        grad_w.add_(grads[idx].float())
                        idx += 1
                    if need_db:
                        grad_b.add_(grads[idx].float())
                    del grads
                del logits_c, loss_c, h_c, w_c, b_c

        return (
            grad_h,
            grad_w.to(weight.dtype) if need_dw else None,
            grad_b.to(bias.dtype) if need_db else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def chunked_lm_head_cross_entropy(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    output_layer,
    compute_language_model_loss: Callable,
    *,
    output_weight: Optional[torch.Tensor] = None,
    tp_group=None,
    scale_logits_fn: Optional[Callable] = None,
    chunk_size: Optional[int] = None,
    acc_mask: Optional[torch.Tensor] = None,
    runtime_gather_output: Optional[bool] = False,
):
    """Drop-in chunked replacement for ``output_layer(h)`` + ``compute_language_model_loss(labels, logits)``.

    Returns ``loss`` ``[B, S]``, or ``(loss, correct, total)`` when ``acc_mask`` is provided
    (``correct`` and ``total`` are ``None`` on Megatron 0.18 where acceptance counting is absent).
    """
    cs = get_chunked_ce_size() if chunk_size is None else int(chunk_size)
    tp_size = _tp_world_size(tp_group)
    sp = bool(getattr(output_layer, 'sequence_parallel', False))

    if tp_size > 1:
        if sp:
            h_full = gather_from_sequence_parallel_region(
                hidden_states, tensor_parallel_output_grad=True, group=tp_group)
        else:
            h_full = copy_to_tensor_model_parallel_region(hidden_states, group=tp_group)
    else:
        h_full = hidden_states

    weight = output_weight if output_weight is not None else output_layer.weight
    raw_bias = getattr(output_layer, 'bias', None)
    bias = None if (raw_bias is None or getattr(output_layer, 'skip_bias_add', False)) else raw_bias

    acc_out = [] if acc_mask is not None else None
    loss = _ChunkedVocabParallelLMHeadCE.apply(
        h_full,
        weight,
        bias,
        labels,
        compute_language_model_loss,
        scale_logits_fn,
        cs,
        acc_mask,
        tp_group,
        acc_out,
        output_layer,
        runtime_gather_output,
    )
    if acc_mask is not None:
        return loss, acc_out[0], acc_out[1]
    return loss
