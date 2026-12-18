# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fused PLE gate prototype; one program per token/HC stream, fixed launch geometry."""

import triton
import triton.language as tl


@triton.jit
def _gate(
    K,
    V,
    X,
    NK,
    NQ,
    NC,
    G,
    N,
    KH,
    QH,
    STATS,
    H: tl.constexpr,
    C: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    stream = row % C
    token = row // C
    j = tl.arange(0, BLOCK)
    mask = j < H
    dtype = X.dtype.element_ty
    k = tl.load(K + row * H + j, mask, 0).to(tl.float32)
    x = tl.load(X + row * H + j, mask, 0).to(tl.float32)
    nk = tl.load(NK + stream * H + j, mask, 0).to(tl.float32)
    nq = tl.load(NQ + stream * H + j, mask, 0).to(tl.float32)
    nc = tl.load(NC + stream * H + j, mask, 0).to(tl.float32)
    rk = tl.rsqrt(tl.sum(k * k, 0) / H + EPS)
    rq = tl.rsqrt(tl.sum(x * x, 0) / H + EPS)
    k = (k * rk * (1 + nk)).to(dtype)
    x = (x * rq * (1 + nq)).to(dtype)
    product = (k.to(tl.float32) * x.to(tl.float32)).to(dtype).to(tl.float32)
    dot = tl.sum(product, 0).to(dtype).to(tl.float32)
    dot = (dot / tl.sqrt(float(H))).to(dtype).to(tl.float32)
    sign = tl.where(dot > 0, 1.0, tl.where(dot < 0, -1.0, 0.0))
    clamped = tl.maximum(tl.abs(dot), 1e-6).to(dtype).to(tl.float32)
    magnitude = tl.sqrt(clamped).to(dtype).to(tl.float32)
    gate = tl.sigmoid(sign * magnitude).to(dtype).to(tl.float32)
    value = tl.load(V + token * H + j, mask, 0).to(tl.float32)
    gated = (gate * value).to(dtype)
    wide = gated.to(tl.float32)
    rg = tl.rsqrt(tl.sum(wide * wide, 0) / H + EPS)
    normalized = wide * rg * (1 + nc)
    tl.store(G + row * H + j, gated, mask)
    tl.store(N + row * H + j, normalized, mask)
    if STATS is not None:
        tl.store(KH + row * H + j, k, mask)
        tl.store(QH + row * H + j, x, mask)
        tl.store(STATS + row * 6 + 0, rk)
        tl.store(STATS + row * 6 + 1, rq)
        tl.store(STATS + row * 6 + 2, rg)
        tl.store(STATS + row * 6 + 3, dot)
        tl.store(STATS + row * 6 + 4, magnitude)
        tl.store(STATS + row * 6 + 5, gate)


def launch(
    key, value, hidden, norm_key, norm_query, norm_conv, gated, normalized, kh, qh, stats, eps
):
    tokens, streams, width = hidden.shape
    if tokens:
        _gate[(tokens * streams,)](
            key,
            value,
            hidden,
            norm_key,
            norm_query,
            norm_conv,
            gated,
            normalized,
            kh,
            qh,
            stats,
            width,
            streams,
            eps,
            triton.next_power_of_2(width),
            num_warps=4,
            enable_fp_fusion=False,
        )


@triton.jit
def _rms_vjp(x, w, r, dy, H: tl.constexpr):
    weighted = dy * (1 + w)
    dx = r * (weighted - x * r * r * (tl.sum(weighted * x, 0) / H))
    dw = dy * (x * r)
    return dx, dw


@triton.jit
def _backward_rows(
    K,
    V,
    X,
    NK,
    NQ,
    NC,
    G,
    KH,
    QH,
    STATS,
    DG,
    DN,
    DK,
    DX,
    PV,
    PNK,
    PNQ,
    PNC,
    H: tl.constexpr,
    C: tl.constexpr,
    HAS_G: tl.constexpr,
    HAS_N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    stream = row % C
    token = row // C
    j = tl.arange(0, BLOCK)
    mask = j < H
    offset = row * H + j
    k = tl.load(K + offset, mask, 0).to(tl.float32)
    x = tl.load(X + offset, mask, 0).to(tl.float32)
    g = tl.load(G + offset, mask, 0).to(tl.float32)
    nk = tl.load(NK + stream * H + j, mask, 0).to(tl.float32)
    nq = tl.load(NQ + stream * H + j, mask, 0).to(tl.float32)
    nc = tl.load(NC + stream * H + j, mask, 0).to(tl.float32)
    rk = tl.load(STATS + row * 6)
    rq = tl.load(STATS + row * 6 + 1)
    rg = tl.load(STATS + row * 6 + 2)
    dot = tl.load(STATS + row * 6 + 3)
    root = tl.load(STATS + row * 6 + 4)
    gate = tl.load(STATS + row * 6 + 5)
    dg = tl.full((BLOCK,), 0, tl.float32)
    if HAS_G:
        dg = tl.load(DG + offset, mask, 0).to(tl.float32)
    if HAS_N:
        dn = tl.load(DN + offset, mask, 0).to(tl.float32)
        extra, dnc = _rms_vjp(g, nc, rg, dn, H)
        dg = dg + extra
        tl.store(PNC + offset, dnc, mask)
    v = tl.load(V + token * H + j, mask, 0).to(tl.float32)
    dgate = tl.sum(dg * v, 0)
    # Signed sqrt has positive derivative on both sides; clamp kills it near zero.
    ddot = tl.where(tl.abs(dot) >= 1e-6, dgate * gate * (1 - gate) * 0.5 / root, 0.0)
    dproduct = ddot / tl.sqrt(float(H))
    kh = tl.load(KH + offset, mask, 0).to(tl.float32)
    qh = tl.load(QH + offset, mask, 0).to(tl.float32)
    dk, dnk = _rms_vjp(k, nk, rk, dproduct * qh, H)
    dx, dnq = _rms_vjp(x, nq, rq, dproduct * kh, H)
    tl.store(DK + offset, dk, mask)
    tl.store(DX + offset, dx, mask)
    tl.store(PV + offset, dg * gate, mask)
    tl.store(PNK + offset, dnk, mask)
    tl.store(PNQ + offset, dnq, mask)


@triton.jit(do_not_specialize=["T"])
def _fold_norm(P, D, T, C: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
    j = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    # Fixed left fold in logical token order, no atomics or batch-dependent tree.
    for t in tl.range(0, T):
        acc = acc + tl.load(P + j + t.to(tl.int64) * C * H, j < C * H, 0)
    tl.store(D + j, acc, j < C * H)


@triton.jit(do_not_specialize=["T"])
def _fold_value(P, D, T, C: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
    j = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    token, feature = j // H, j % H
    acc = tl.full((BLOCK,), 0, tl.float32)
    for c in range(C):
        acc = acc + tl.load(P + (token * C + c) * H + feature, j < T.to(tl.int64) * H, 0)
    tl.store(D + j, acc, j < T.to(tl.int64) * H)


def backward(inputs, saved, d_gated, d_normalized):
    import torch

    key, value, hidden, nk, nq, nc = inputs
    gated, kh, qh, stats = saved
    tokens, streams, width = hidden.shape
    dk, dx = torch.empty_like(key), torch.empty_like(hidden)
    dv = torch.empty_like(value)
    dnk, dnq = torch.empty_like(nk), torch.empty_like(nq)
    dnc = torch.empty_like(nc) if d_normalized is not None else None
    pv, pnk, pnq, pnc = (torch.empty_like(hidden, dtype=torch.float32) for _ in range(4))
    if tokens:
        _backward_rows[(tokens * streams,)](
            key,
            value,
            hidden,
            nk,
            nq,
            nc,
            gated,
            kh,
            qh,
            stats,
            d_gated.contiguous() if d_gated is not None else gated,
            d_normalized.contiguous() if d_normalized is not None else gated,
            dk,
            dx,
            pv,
            pnk,
            pnq,
            pnc,
            width,
            streams,
            d_gated is not None,
            d_normalized is not None,
            triton.next_power_of_2(width),
            num_warps=4,
            enable_fp_fusion=False,
        )
        _fold_value[(triton.cdiv(tokens * width, 256),)](
            pv, dv, tokens, streams, width, 256, enable_fp_fusion=False
        )
    for partial, output in ((pnk, dnk), (pnq, dnq), (pnc, dnc)):
        if output is not None:
            _fold_norm[(triton.cdiv(streams * width, 256),)](
                partial, output, tokens, streams, width, 256, enable_fp_fusion=False
            )
    return dk, dv, dx, dnk, dnq, dnc
