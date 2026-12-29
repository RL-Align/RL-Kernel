# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Triton kernels for Qwen4 block-sparse attention."""

import torch
import triton
import triton.language as tl

# Treat a packed token as a one-token page for the shared address calculation.
_PACKED_STRIDES = (512, 0, 256, 1) * 2


@triton.jit
def _load_kv(X, token, group, d, valid, SIZE: tl.constexpr, sp, st, sh, sd):
    base = (token // SIZE) * sp + (token % SIZE) * st
    offset = base[:, None] + group * sh + d[None, :].to(tl.int64) * sd
    return tl.load(X + offset, valid[:, None], 0.0)


@triton.jit
def _weighted_sum(weights, values):
    # Carry two residual terms through the BF16 backward products.
    hi = weights.to(tl.bfloat16)
    residual = weights - hi.to(tl.float32)
    mid = residual.to(tl.bfloat16)
    lo = (residual - mid.to(tl.float32)).to(tl.bfloat16)
    return tl.dot(hi, values) + (tl.dot(mid, values) + tl.dot(lo, values))


@triton.jit
def _short_forward(
    Q,
    K,
    V,
    Starts,
    Raw,
    LSE,
    row,
    head,
    count,
    SIZE: tl.constexpr,
    kp,
    kt,
    kh,
    kd,
    vp,
    vt,
    vh,
    vd,
):
    h = row * 16 + head
    d = tl.arange(0, 256)
    q = tl.load(Q + h * 256 + d).to(tl.float32)
    col = tl.arange(0, 64)
    start = tl.load(Starts + row * 513 + col // 4, col < count, -1)
    valid = start >= 0
    token = start.to(tl.int64) + col % 4
    k = _load_kv(K, token, head // 8, d, valid, SIZE, kp, kt, kh, kd).to(tl.float32)
    # Accumulate the short dot product once before rounding the score to FP32.
    dot = tl.sum((k * q[None, :]).to(tl.float64), 1).to(tl.float32)
    score = tl.where(valid, dot * 0.0625, -float("inf"))
    maximum = tl.max(score, 0)
    shift = tl.where(maximum == -float("inf"), 0.0, maximum)
    weights = tl.exp(score - shift)
    denom = tl.sum(weights, 0)
    normalizer = tl.where(denom > 0, denom, 1.0)
    p = tl.div_rn(weights, normalizer)
    v = _load_kv(V, token, head // 8, d, valid, SIZE, vp, vt, vh, vd).to(tl.float32)
    tl.store(Raw + h * 256 + d, tl.sum(p[:, None] * v, 0))
    tl.store(LSE + h, maximum + tl.log(normalizer))


@triton.jit
def _dot_half(q, k):
    qa, qb = tl.split(tl.reshape(q, (16, 64, 2)))
    ka, kb = tl.split(tl.reshape(k, (k.shape[0], 64, 2)))
    return tl.dot(qa, tl.trans(ka)) + tl.dot(qb, tl.trans(kb))


# Specializing unit strides can change the FP32 reduction order across cache layouts.
@triton.jit(do_not_specialize=["kd", "vd"])
def _query(
    Q,
    K,
    V,
    Starts,
    Counts,
    Raw,
    LSE,
    DY,
    Delta,
    DQ,
    Partial,
    Stats,
    BACKWARD: tl.constexpr,
    SIZE: tl.constexpr,
    kp,
    kt,
    kh,
    kd,
    vp,
    vt,
    vh,
    vd,
    TILE: tl.constexpr,
    SPLITS: tl.constexpr,
    UNIT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    count = tl.load(Counts + row)
    if not BACKWARD:
        if count <= 64:
            _short_forward(
                Q, K, V, Starts, Raw, LSE, row, group, count, SIZE, kp, kt, kh, kd, vp, vt, vh, vd
            )
            return
        if group >= 2 * SPLITS:
            return
        part = group // 2
        group = group % 2
    # One MMA tile covers the eight query heads sharing this KV head.
    lane = tl.arange(0, 16)
    h = row * 16 + group * 8 + lane
    d = tl.arange(0, 256)
    idx = h[:, None] * 256 + d[None, :]
    q = tl.load(Q + idx, lane[:, None] < 8, 0.0)
    # Reduce four interleaved 64-channel products in a balanced tree.
    qa, qb = tl.split(tl.reshape(q, (16, 128, 2)))
    acc = tl.full((16, 256), 0.0, tl.float32)
    if BACKWARD:
        dy = tl.load(DY + idx, lane[:, None] < 8, 0.0).to(tl.bfloat16)
        delta = tl.load(Delta + h, lane < 8, 0.0)
        lse = tl.load(LSE + h, lane < 8, 0.0)
        begin = 0
        end = count
    else:
        maximum = tl.full((16,), -float("inf"), tl.float32)
        denom = tl.full((16,), 0.0, tl.float32)

        tiles = tl.cdiv(count, TILE)
        begin = (tiles * part // SPLITS) * TILE
        end = (tiles * (part + 1) // SPLITS) * TILE
    for base in range(begin, end, TILE):
        col = base + tl.arange(0, TILE)
        start = tl.load(Starts + row * 513 + col // 4, col < count, -1)
        valid = start >= 0
        token = start.to(tl.int64) + col % 4
        k = _load_kv(K, token, group, d, valid, SIZE, kp, kt, kh, 1 if UNIT else kd)
        v = _load_kv(V, token, group, d, valid, SIZE, vp, vt, vh, 1 if UNIT else vd)
        ka, kb = tl.split(tl.reshape(k, (TILE, 128, 2)))
        score = (_dot_half(qa, ka) + _dot_half(qb, kb)) * 0.0625
        if BACKWARD:
            p = tl.where(valid[None, :], tl.exp(score - lse[:, None]), 0.0)
            dp = tl.dot(dy, tl.trans(v))
            ds = p * (dp - delta[:, None]) * 0.0625
            acc += _weighted_sum(ds, k)
        else:
            score = tl.where(valid[None, :], score, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(score, 1))
            shift = tl.where(new_max == -float("inf"), 0.0, new_max)
            alpha = tl.exp(maximum - shift)
            weights = tl.exp(score - shift[:, None])
            denom = denom * alpha + tl.sum(weights, 1)
            acc = acc * alpha[:, None] + tl.dot(weights, v.to(tl.float32), input_precision="ieee")
            maximum = new_max

    if BACKWARD:
        tl.store(DQ + idx, acc, lane[:, None] < 8)
    else:
        slot = h * SPLITS + part
        tl.store(Partial + slot[:, None] * 256 + d[None, :], acc, lane[:, None] < 8)
        tl.store(Stats + 2 * slot, maximum, lane < 8)
        tl.store(Stats + 2 * slot + 1, denom, lane < 8)


@triton.jit
def _merge(Partial, Stats, Counts, Raw, LSE, SPLITS: tl.constexpr):
    h = tl.program_id(0).to(tl.int64)
    if tl.load(Counts + h // 16) <= 64:
        return
    slot = h * SPLITS + tl.arange(0, SPLITS)
    d = tl.arange(0, 256)
    maxima = tl.load(Stats + 2 * slot)
    sums = tl.load(Stats + 2 * slot + 1)
    maximum = tl.max(maxima, 0)
    shift = tl.where(maximum == -float("inf"), 0.0, maximum)
    scales = tl.exp(maxima - shift)
    denom = tl.sum(scales * sums, 0)
    normalizer = tl.where(denom > 0, denom, 1.0)
    parts = tl.load(Partial + slot[:, None] * 256 + d[None, :])
    raw = tl.sum(parts * scales[:, None], 0)
    tl.store(Raw + h * 256 + d, tl.div_rn(raw, normalizer))
    tl.store(LSE + h, maximum + tl.log(normalizer))


@triton.jit
def _kv(Q, K, V, Rows, Bounds, Ends, DY, Delta, LSE, DK, DV, HEADS: tl.constexpr):
    start = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    begin = tl.load(Bounds + start + 3)
    end = tl.load(Bounds + start + 4)
    if begin == end:
        return

    # The last logical query defines the visible suffix of this four-token block.
    last = tl.load(Ends + tl.load(Rows + end - 1))
    lane = tl.arange(0, 16)
    token = start + lane
    valid = (lane < 4) & (token <= last)
    d = tl.arange(0, 256)
    offset = (token[:, None] * 2 + group) * 256 + d[None, :]
    k = tl.load(K + offset, valid[:, None], 0.0)
    v = tl.load(V + offset, valid[:, None], 0.0)
    dk = tl.full((16, 256), 0.0, tl.float32)
    dv = tl.full((16, 256), 0.0, tl.float32)
    for base in range(begin, end, HEADS // 8):
        col = tl.arange(0, HEADS)
        edge = base + col // 8
        row = tl.load(Rows + edge, edge < end, 0)
        stop = tl.load(Ends + row, edge < end, -1)
        h = row * 16 + group * 8 + col % 8
        idx = h[:, None] * 256 + d[None, :]
        q = tl.load(Q + idx, edge[:, None] < end, 0.0)
        dy = tl.load(DY + idx, edge[:, None] < end, 0.0).to(tl.bfloat16)
        score = tl.dot(k, tl.trans(q)) * 0.0625
        dp = tl.dot(v, tl.trans(dy))
        lse = tl.load(LSE + h, edge < end, 0.0)
        delta = tl.load(Delta + h, edge < end, 0.0)
        p = tl.where(token[:, None] <= stop[None, :], tl.exp(score - lse[None, :]), 0.0)
        ds = p * (dp - delta[None, :]) * 0.0625
        dk += _weighted_sum(ds, q)
        dv += _weighted_sum(p, dy)
    tl.store(DK + offset, dk, valid[:, None])
    tl.store(DV + offset, dv, valid[:, None])


def forward(q, k, v, starts, counts):
    size = k.size(1) if k.ndim == 4 else 1
    strides = (*k.stride(), *v.stride()) if k.ndim == 4 else _PACKED_STRIDES
    raw = torch.empty_like(q, dtype=torch.float32)
    lse = raw.new_empty(q.shape[:2])
    if q.size(0):
        # Packed and paged calls must partition the same row identically.
        splits = 2
        partial = raw.new_empty((q.size(0), 16, splits, 256))
        stats = raw.new_empty((q.size(0), 16, splits, 2))
        with torch.cuda.device(q.device):
            _query[(q.size(0), 16)](
                q,
                k,
                v,
                starts,
                counts,
                raw,
                lse,
                None,
                None,
                None,
                partial,
                stats,
                False,
                size,
                *strides,
                SPLITS=splits,
                UNIT=k.stride(-1) == v.stride(-1) == 1,
                TILE=16,
                num_warps=4,
                num_stages=2,
            )
            _merge[(q.size(0) * 16,)](partial, stats, counts, raw, lse, splits, num_warps=4)
    return raw, lse


def backward(q, k, v, starts, counts, ends, lse, raw, dy, rows, bounds):
    # Use the unrounded softmax result for the Jacobian contraction.
    delta = (dy * raw).sum(-1)
    dq, dk, dv = torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v)
    with torch.cuda.device(q.device):
        if q.size(0):
            _query[(q.size(0), 2)](
                q,
                k,
                v,
                starts,
                counts,
                raw,
                lse,
                dy,
                delta,
                dq,
                None,
                None,
                True,
                1,
                *_PACKED_STRIDES,
                SPLITS=1,
                UNIT=True,
                TILE=16,
                num_warps=4,
                num_stages=2,
            )
        if k.size(0):
            _kv[(k.size(0), 2)](
                q,
                k,
                v,
                rows,
                bounds,
                ends,
                dy,
                delta,
                lse,
                dk,
                dv,
                HEADS=32,
                num_warps=4,
                num_stages=2,
            )
    return dq, dk, dv
