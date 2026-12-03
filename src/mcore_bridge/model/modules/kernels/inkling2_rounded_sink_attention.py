# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import triton
import triton.language as tl


@triton.jit
def _scores(Q, K, R, Positions, Documents, Valid, External, qr, kr, b, h, M: tl.constexpr, N: tl.constexpr,
            H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, E: tl.constexpr, Scale: tl.constexpr,
            Window: tl.constexpr, HasExternal: tl.constexpr, BD: tl.constexpr):
    channels = tl.arange(0, BD)
    q = tl.load(Q + ((b * H + h) * M + qr[:, None]) * D + channels[None, :],
                (qr[:, None] < M) & (channels[None, :] < D), 0).to(tl.bfloat16)
    k = tl.load(K + ((b * HK + h // (H // HK)) * N + kr[:, None]) * D + channels[None, :],
                (kr[:, None] < N) & (channels[None, :] < D), 0).to(tl.bfloat16)
    scores = tl.dot(q, tl.trans(k)).to(tl.bfloat16)
    scores = (scores.to(tl.float32) * Scale).to(tl.bfloat16)
    pos = tl.load(Positions + qr, qr < M, 0)
    distance = pos[:, None] - kr[None, :]
    relative = tl.load(R + ((b * H + h) * M + qr[:, None]) * E + tl.minimum(tl.maximum(distance, 0), E - 1),
                       (qr[:, None] < M) & (distance >= 0) & (distance < E), 0).to(tl.bfloat16)
    scores = (scores.to(tl.float32) + relative.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    qdoc = tl.load(Documents + pos, qr < M, -1)
    kdoc = tl.load(Documents + kr, kr < N, -2)
    qvalid = tl.load(Valid + b * N + pos, qr < M, 0)
    kvalid = tl.load(Valid + b * N + kr, kr < N, 0)
    keep = (distance >= 0) & (qdoc[:, None] == kdoc[None, :]) & kvalid[None, :]
    if Window > 0:
        keep &= distance < Window
    if HasExternal:
        excluded = tl.load(External + (b * N + pos[:, None]) * N + kr[None, :], (qr[:, None] < M) & (kr[None, :] < N),
                           1)
        keep &= ~excluded
    keep = tl.where(qvalid[:, None], keep, distance == 0)
    keep &= (qr[:, None] < M) & (kr[None, :] < N)
    return tl.where(keep, scores, -float('inf'))


@triton.jit
def _normalization(Q, K, R, Sink, Positions, Documents, Valid, External, Maximum, Denominator, M: tl.constexpr,
                   N: tl.constexpr, H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, E: tl.constexpr,
                   Scale: tl.constexpr, Window: tl.constexpr, HasExternal: tl.constexpr, BM: tl.constexpr,
                   BN: tl.constexpr, BD: tl.constexpr):
    qr = tl.program_id(0) * BM + tl.arange(0, BM)
    h, b = tl.program_id(1), tl.program_id(2)
    offset = (b * H + h) * M + qr
    maximum = tl.load(Sink + offset, qr < M, 0).to(tl.float32)
    denominator = tl.full((BM, ), 1., tl.float32)
    for start in range(tl.cdiv(N, BN)):
        kr = start * BN + tl.arange(0, BN)
        scores = _scores(Q, K, R, Positions, Documents, Valid, External, qr, kr, b, h, M, N, H, HK, D, E, Scale, Window,
                         HasExternal, BD)
        updated = tl.maximum(maximum, tl.max(scores, 1))
        denominator = denominator * tl.exp(maximum - updated) + tl.sum(tl.exp(scores - updated[:, None]), 1)
        maximum = updated
    tl.store(Maximum + offset, maximum, qr < M)
    tl.store(Denominator + offset, denominator, qr < M)


@triton.jit
def _probabilities(scores, Maximum, Denominator, qr, b, h, M: tl.constexpr, H: tl.constexpr):
    offset = (b * H + h) * M + qr
    maximum = tl.load(Maximum + offset, qr < M, 0)
    denominator = tl.load(Denominator + offset, qr < M, 1)
    return tl.exp(scores - maximum[:, None]) / denominator[:, None]


@triton.jit
def _output(Q, K, V, R, Positions, Documents, Valid, External, Maximum, Denominator, Out, M: tl.constexpr,
            N: tl.constexpr, H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, E: tl.constexpr, Scale: tl.constexpr,
            Window: tl.constexpr, HasExternal: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    qr = tl.program_id(0) * BM + tl.arange(0, BM)
    h, b = tl.program_id(1), tl.program_id(2)
    channels = tl.arange(0, BD)
    result = tl.full((BM, BD), 0., tl.float32)
    for start in range(tl.cdiv(N, BN)):
        kr = start * BN + tl.arange(0, BN)
        scores = _scores(Q, K, R, Positions, Documents, Valid, External, qr, kr, b, h, M, N, H, HK, D, E, Scale, Window,
                         HasExternal, BD)
        probabilities = _probabilities(scores, Maximum, Denominator, qr, b, h, M, H).to(tl.bfloat16)
        value = tl.load(V + ((b * HK + h // (H // HK)) * N + kr[:, None]) * D + channels[None, :],
                        (kr[:, None] < N) & (channels[None, :] < D), 0).to(tl.bfloat16)
        result = tl.dot(probabilities, value, result)
    pos = tl.load(Positions + qr, qr < M, 0)
    valid = tl.load(Valid + b * N + pos, qr < M, 0)
    result = tl.where(valid[:, None], result, 0.)
    tl.store(Out + ((b * H + h) * M + qr[:, None]) * D + channels[None, :], result,
             (qr[:, None] < M) & (channels[None, :] < D))


@triton.jit
def _probability_gradient(G, V, qr, kr, b, h, M: tl.constexpr, N: tl.constexpr, H: tl.constexpr, HK: tl.constexpr,
                          D: tl.constexpr, BD: tl.constexpr):
    channels = tl.arange(0, BD)
    gradient = tl.load(G + ((b * H + h) * M + qr[:, None]) * D + channels[None, :],
                       (qr[:, None] < M) & (channels[None, :] < D), 0).to(tl.bfloat16)
    value = tl.load(V + ((b * HK + h // (H // HK)) * N + kr[:, None]) * D + channels[None, :],
                    (kr[:, None] < N) & (channels[None, :] < D), 0).to(tl.bfloat16)
    return tl.dot(gradient, tl.trans(value)).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _softmax_reduction(Q, K, V, R, Sink, Positions, Documents, Valid, External, Maximum, Denominator, G, Delta, GS,
                       M: tl.constexpr, N: tl.constexpr, H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
                       E: tl.constexpr, Scale: tl.constexpr, Window: tl.constexpr, HasExternal: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    qr = tl.program_id(0) * BM + tl.arange(0, BM)
    h, b = tl.program_id(1), tl.program_id(2)
    reduction = tl.full((BM, ), 0., tl.float32)
    for start in range(tl.cdiv(N, BN)):
        kr = start * BN + tl.arange(0, BN)
        scores = _scores(Q, K, R, Positions, Documents, Valid, External, qr, kr, b, h, M, N, H, HK, D, E, Scale, Window,
                         HasExternal, BD)
        probabilities = _probabilities(scores, Maximum, Denominator, qr, b, h, M, H)
        dp = _probability_gradient(G, V, qr, kr, b, h, M, N, H, HK, D, BD)
        reduction += tl.sum(dp * probabilities, 1)
    pos = tl.load(Positions + qr, qr < M, 0)
    valid = tl.load(Valid + b * N + pos, qr < M, 0)
    reduction = tl.where(valid, reduction, 0.)
    offset = (b * H + h) * M + qr
    sink = tl.load(Sink + offset, qr < M, 0)
    maximum = tl.load(Maximum + offset, qr < M, 0)
    denominator = tl.load(Denominator + offset, qr < M, 1)
    tl.store(Delta + offset, reduction, qr < M)
    tl.store(GS + offset, -reduction * tl.exp(sink - maximum) / denominator, qr < M)


@triton.jit
def _query_gradient(Q, K, V, R, Positions, Documents, Valid, External, Maximum, Denominator, G, Delta, GQ, GR,
                    M: tl.constexpr, N: tl.constexpr, H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
                    E: tl.constexpr, Scale: tl.constexpr, Window: tl.constexpr, HasExternal: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    qr = tl.program_id(0) * BM + tl.arange(0, BM)
    h, b = tl.program_id(1), tl.program_id(2)
    channels = tl.arange(0, BD)
    reduction = tl.load(Delta + (b * H + h) * M + qr, qr < M, 0)
    pos = tl.load(Positions + qr, qr < M, 0)
    valid = tl.load(Valid + b * N + pos, qr < M, 0)
    result = tl.full((BM, BD), 0., tl.float32)
    for start in range(tl.cdiv(N, BN)):
        kr = start * BN + tl.arange(0, BN)
        scores = _scores(Q, K, R, Positions, Documents, Valid, External, qr, kr, b, h, M, N, H, HK, D, E, Scale, Window,
                         HasExternal, BD)
        probabilities = _probabilities(scores, Maximum, Denominator, qr, b, h, M, H)
        dp = _probability_gradient(G, V, qr, kr, b, h, M, N, H, HK, D, BD)
        ds = (probabilities * (dp - reduction[:, None])).to(tl.bfloat16)
        ds = tl.where(valid[:, None], ds, 0.).to(tl.bfloat16)
        distance = pos[:, None] - kr[None, :]
        tl.store(GR + ((b * H + h) * M + qr[:, None]) * E + distance, ds.to(tl.float32),
                 (qr[:, None] < M) & (kr[None, :] < N) & (distance >= 0) & (distance < E))
        dqk = (ds.to(tl.float32) * Scale).to(tl.bfloat16)
        key = tl.load(K + ((b * HK + h // (H // HK)) * N + kr[:, None]) * D + channels[None, :],
                      (kr[:, None] < N) & (channels[None, :] < D), 0).to(tl.bfloat16)
        result = tl.dot(dqk, key, result)
    tl.store(GQ + ((b * H + h) * M + qr[:, None]) * D + channels[None, :], result,
             (qr[:, None] < M) & (channels[None, :] < D))


@triton.jit
def _kv_gradient(Q, K, V, R, Positions, Documents, Valid, External, Maximum, Denominator, G, Delta, GK, GV,
                 M: tl.constexpr, N: tl.constexpr, H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, E: tl.constexpr,
                 Scale: tl.constexpr, Window: tl.constexpr, HasExternal: tl.constexpr, BM: tl.constexpr,
                 BN: tl.constexpr, BD: tl.constexpr):
    kr = tl.program_id(0) * BN + tl.arange(0, BN)
    kh, b = tl.program_id(1), tl.program_id(2)
    channels = tl.arange(0, BD)
    dk = tl.full((BN, BD), 0., tl.float32)
    dv = tl.full((BN, BD), 0., tl.float32)
    for group in range(H // HK):
        h = kh * (H // HK) + group
        head_dk = tl.full((BN, BD), 0., tl.float32)
        head_dv = tl.full((BN, BD), 0., tl.float32)
        for start in range(tl.cdiv(M, BM)):
            qr = start * BM + tl.arange(0, BM)
            scores = _scores(Q, K, R, Positions, Documents, Valid, External, qr, kr, b, h, M, N, H, HK, D, E, Scale,
                             Window, HasExternal, BD)
            probabilities = _probabilities(scores, Maximum, Denominator, qr, b, h, M, H)
            dp = _probability_gradient(G, V, qr, kr, b, h, M, N, H, HK, D, BD)
            reduction = tl.load(Delta + (b * H + h) * M + qr, qr < M, 0)
            pos = tl.load(Positions + qr, qr < M, 0)
            valid = tl.load(Valid + b * N + pos, qr < M, 0)
            ds = (probabilities * (dp - reduction[:, None])).to(tl.bfloat16)
            ds = tl.where(valid[:, None], ds, 0.).to(tl.bfloat16)
            dqk = (ds.to(tl.float32) * Scale).to(tl.bfloat16)
            query = tl.load(Q + ((b * H + h) * M + qr[:, None]) * D + channels[None, :],
                            (qr[:, None] < M) & (channels[None, :] < D), 0).to(tl.bfloat16)
            gradient = tl.load(G + ((b * H + h) * M + qr[:, None]) * D + channels[None, :],
                               (qr[:, None] < M) & (channels[None, :] < D), 0).to(tl.bfloat16)
            gradient = tl.where(valid[:, None], gradient, 0.).to(tl.bfloat16)
            head_dk = tl.dot(tl.trans(dqk), query, head_dk)
            head_dv = tl.dot(tl.trans(probabilities.to(tl.bfloat16)), gradient, head_dv)
        dk += head_dk.to(tl.bfloat16).to(tl.float32)
        dv += head_dv.to(tl.bfloat16).to(tl.float32)
    tl.store(GK + ((b * HK + kh) * N + kr[:, None]) * D + channels[None, :], dk,
             (kr[:, None] < N) & (channels[None, :] < D))
    tl.store(GV + ((b * HK + kh) * N + kr[:, None]) * D + channels[None, :], dv,
             (kr[:, None] < N) & (channels[None, :] < D))


class _RoundedSinkAttention(torch.autograd.Function):

    @staticmethod
    def forward(ctx, query, key, value, relative, sink, layout, scaling, window):
        batch, heads, length, channels = query.shape
        keys, kv_heads, extent = key.shape[2], key.shape[1], relative.shape[-1]
        maximum = torch.empty((batch, heads, length), device=query.device, dtype=torch.float32)
        denominator = torch.empty_like(maximum)
        output = torch.empty_like(query)
        external = layout.attention_mask
        has_external = external is not None
        external = layout.valid if external is None else external.bool().contiguous()
        options = dict(
            M=length,
            N=keys,
            H=heads,
            HK=kv_heads,
            D=channels,
            E=extent,
            Scale=scaling,
            Window=0 if window is None else window,
            HasExternal=has_external,
            BM=16,
            BN=32,
            BD=triton.next_power_of_2(channels),
            num_warps=4,
            enable_fp_fusion=False)
        grid = (triton.cdiv(length, 16), heads, batch)
        args = (query, key, relative, sink, layout.local_index, layout.documents, layout.valid, external)
        _normalization[grid](*args, maximum, denominator, **options)
        _output[grid](query, key, value, relative, layout.local_index, layout.documents, layout.valid, external,
                      maximum, denominator, output, **options)
        ctx.save_for_backward(query, key, value, relative, sink, layout.local_index, layout.documents, layout.valid,
                              external, maximum, denominator)
        ctx.options, ctx.grid = options, grid
        return output

    @staticmethod
    def backward(ctx, gradient):
        (query, key, value, relative, sink, positions, documents, valid, external, maximum,
         denominator) = ctx.saved_tensors
        gradient = gradient.contiguous()
        delta = torch.empty_like(maximum)
        gq, gk, gv, gr, gs = (torch.empty_like(query), torch.empty_like(key), torch.empty_like(value),
                              torch.zeros_like(relative), torch.empty_like(sink))
        options, grid = ctx.options, ctx.grid
        _softmax_reduction[grid](query, key, value, relative, sink, positions, documents, valid, external, maximum,
                                 denominator, gradient, delta, gs, **options)
        _query_gradient[grid](query, key, value, relative, positions, documents, valid, external, maximum, denominator,
                              gradient, delta, gq, gr, **options)
        kv_grid = (triton.cdiv(key.shape[2], 32), key.shape[1], key.shape[0])
        _kv_gradient[kv_grid](query, key, value, relative, positions, documents, valid, external, maximum, denominator,
                              gradient, delta, gk, gv, **options)
        return gq, gk, gv, gr, gs, None, None, None


def rounded_sink_attention(query, key, value, relative, sink, layout, scaling, window):
    return _RoundedSinkAttention.apply(query.contiguous(), key.contiguous(), value.contiguous(), relative.contiguous(),
                                       sink.contiguous(), layout, scaling, window)
