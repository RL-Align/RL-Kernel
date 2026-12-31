# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Packed causal depthwise convolution: fixed tap order, atomics-free VJP."""

import torch
import triton
import triton.language as tl


@triton.jit
def _read_history(X, S, start, request, position, j, valid, F: tl.constexpr, R: tl.constexpr):
    old = tl.load(
        S + (request.to(tl.int64) * R + position) * F + j,
        valid & (position >= 0) & (position < R),
        0,
    )
    new = tl.load(X + (start + position - R) * F + j, valid & (position >= R), 0)
    return tl.where(position < R, old, new)


@triton.jit
def _forward(
    X,
    W,
    S,
    OFF,
    Y,
    Z,
    NEW,
    F: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    j = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    t = tl.program_id(1)
    req = tl.program_id(2).to(tl.int64)
    start = tl.load(OFF + req).to(tl.int64)
    count = tl.load(OFF + req + 1) - start
    valid = (j < F) & (t < count)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for tap in tl.static_range(K):
        v = _read_history(X, S, start, req, t + tap * D, j, valid, F, R)
        w = tl.load(W + j * K + tap, j < F, 0).to(tl.float32)
        acc = acc + v.to(tl.float32) * w
    z = acc.to(X.dtype.element_ty).to(tl.float32)
    if Z is not None:
        tl.store(Z + (start + t) * F + j, z, valid)
    tl.store(Y + (start + t) * F + j, z * tl.sigmoid(z), valid)
    if t < R:
        v = _read_history(X, S, start, req, count + t, j, j < F, F, R)
        tl.store(NEW + (req * R + t) * F + j, v, j < F)


@triton.jit(do_not_specialize=["SIZE"])
def _silu_backward(Z, DY, DA, SIZE, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    z = tl.load(Z + i, i < SIZE, 0).to(tl.float32)
    dy = tl.load(DY + i, i < SIZE, 0).to(tl.float32)
    sig = tl.sigmoid(z)
    # FP32 VJP; no activation-dtype gradient rounding until final input gradients.
    tl.store(DA + i, dy * (sig * (1 + z * (1 - sig))), i < SIZE)


@triton.jit
def _input_backward(
    W,
    OFF,
    DA,
    DNEW,
    DX,
    DS,
    F: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    HAS_NEW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    j = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    p = tl.program_id(1)
    req = tl.program_id(2).to(tl.int64)
    start = tl.load(OFF + req).to(tl.int64)
    count = tl.load(OFF + req + 1) - start
    acc = tl.full((BLOCK,), 0, tl.float32)
    if DA is not None:
        for tap in tl.static_range(K):
            t = p - tap * D
            da = tl.load(DA + (start + t) * F + j, (j < F) & (t >= 0) & (t < count), 0)
            w = tl.load(W + j * K + tap, j < F, 0).to(tl.float32)
            acc = acc + da * w
    if HAS_NEW:
        grad = tl.load(
            DNEW + (req * R + p - count) * F + j, (j < F) & (p >= count) & (p < count + R), 0
        ).to(tl.float32)
        acc = acc + grad
    tl.store(DS + (req * R + p) * F + j, acc, (j < F) & (p < R))
    tl.store(DX + (start + p - R) * F + j, acc, (j < F) & (p >= R) & (p < R + count))


@triton.jit(do_not_specialize=["REQUESTS"])
def _weight_backward(
    X,
    S,
    OFF,
    DA,
    DW,
    F: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    REQUESTS,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    j, tap = i // K, i % K
    acc = tl.full((BLOCK,), 0, tl.float32)
    # One owner per weight, logical request/token left fold. No atomic additions.
    for req in tl.range(0, REQUESTS):
        start = tl.load(OFF + req).to(tl.int64)
        count = tl.load(OFF + req + 1) - start
        for t in range(count):
            v = _read_history(X, S, start, req, t + tap * D, j, j < F, F, R)
            da = tl.load(DA + (start + t) * F + j, j < F, 0)
            acc = acc + v.to(tl.float32) * da
    tl.store(DW + i, acc, i < F * K)


def launch(x, weight, state, offsets, lengths, dilation, *, save=True):
    tokens, streams, width = x.shape
    features = streams * width
    taps, reach = weight.shape[-1], state.shape[1]
    output = torch.empty_like(x)
    preactivation = torch.empty_like(x) if save else None
    new_state = torch.empty_like(state)
    extent = max(max(lengths), reach)
    if extent:
        _forward[(triton.cdiv(features, 128), extent, len(lengths))](
            x,
            weight,
            state,
            offsets,
            output,
            preactivation,
            new_state,
            features,
            taps,
            dilation,
            reach,
            128,
            enable_fp_fusion=False,
        )
    return output, new_state, preactivation


def backward(x, weight, state, offsets, lengths, dilation, z, dy, dstate):
    tokens, streams, width = x.shape
    features, taps, reach = streams * width, weight.shape[-1], state.shape[1]
    da = torch.empty_like(x, dtype=torch.float32) if dy is not None else None
    if tokens and dy is not None:
        _silu_backward[(triton.cdiv(x.numel(), 256),)](
            z, dy.contiguous(), da, x.numel(), 256, enable_fp_fusion=False
        )
    dx, ds = torch.empty_like(x), torch.empty_like(state)
    extent = max(lengths) + reach
    if extent:
        _input_backward[(triton.cdiv(features, 128), extent, len(lengths))](
            weight,
            offsets,
            da,
            dstate.contiguous() if dstate is not None else state,
            dx,
            ds,
            features,
            taps,
            dilation,
            reach,
            dstate is not None,
            128,
            enable_fp_fusion=False,
        )
    if dy is None:
        return dx, None, ds
    dw = torch.empty_like(weight)
    _weight_backward[(triton.cdiv(features * taps, 128),)](
        x,
        state,
        offsets,
        da,
        dw,
        features,
        taps,
        dilation,
        reach,
        len(lengths),
        128,
        enable_fp_fusion=False,
    )
    return dx, dw, ds
