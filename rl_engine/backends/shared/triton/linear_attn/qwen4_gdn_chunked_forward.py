# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Four time rows with bitwise certification on SM90.

BF16 shares the second projection between the exact update and a
speculative third step. FP32 uses a compact WY solve. Both check the
stored bits before committing speculative results.
"""

import torch
import triton
import triton.language as tl

from rl_engine.backends.shared.triton.linear_attn.gdn_gates import (
    L2NORM_EPS,
    SOFTPLUS_THRESHOLD,
    gdn_gate_values,
    gdn_l2_normalize,
    sum_groups32,
)
from rl_engine.backends.shared.triton.linear_attn.qwen4_gdn_backward import _prepare


@triton.jit
def _decode_inputs(
    X,
    A,
    B,
    AL,
    Bias,
    Q,
    K,
    Stats,
    BF16: tl.constexpr,
    SCALE: tl.constexpr,
    EPS: tl.constexpr,
    THRESHOLD: tl.constexpr,
):
    t, hv = tl.program_id(0), tl.program_id(1)
    kk = tl.arange(0, 128)
    row = t * 8192 + hv // 2 * 128 + kk
    q = tl.load(X + row).to(tl.float32)
    k = tl.load(X + row + 2048).to(tl.float32)
    q = gdn_l2_normalize(q, EPS)
    k = gdn_l2_normalize(k, EPS)
    i = t * 32 + hv
    gate, beta = gdn_gate_values(
        tl.load(A + i).to(tl.float32),
        tl.load(B + i).to(tl.float32),
        tl.load(AL + hv),
        tl.load(Bias + hv),
        THRESHOLD,
    )
    if BF16:
        # Split even and odd K coordinates once for all state rows.
        kk = kk // 2 + kk % 2 * 64
    # The two value heads share the normalized query and key.
    if hv % 2 == 0:
        tl.store(Q + (i // 2) * 128 + kk, q * SCALE)
        tl.store(K + (i // 2) * 128 + kk, k)
    tl.store(Stats + i * 4, tl.exp(gate))
    tl.store(Stats + i * 4 + 1, beta)


@triton.jit
def _load_qk(ptr, row, TRAIN: tl.constexpr, BF16: tl.constexpr):
    ptr = ptr + (row if TRAIN else row // 2) * 128
    if BF16:
        # Each half-warp loads the same vector. Interleave two four-wide
        # loads per lane to restore the bank's eight consecutive K values.
        p = ptr + tl.arange(0, 128) % 64
        return tl.reshape(tl.join(tl.load(p), tl.load(p + 64)), (2, 128))
    else:
        return tl.load(ptr + tl.arange(0, 128))[None, :]


@triton.jit
def _rows(x, TRAIN: tl.constexpr):
    if TRAIN:
        # A two-dimensional reduction after a conditional can inherit the
        # branch's sliced layout. Keep the canonical 32-wide groups on
        # a single contiguous K vector for both original and repaired dots.
        return sum_groups32(tl.reshape(x, (128,)))
    else:
        return tl.sum(x, 1)


@triton.jit
def _stored(x, BF16: tl.constexpr):
    if BF16:
        return x.to(tl.bfloat16).to(tl.float32)
    else:
        return x


@triton.jit
def _delta(hd, key, value, beta, TRAIN: tl.constexpr):
    return (value - _rows(hd * key, TRAIN)) * beta


@triton.jit
def _update(hd, delta, key, TRAIN: tl.constexpr):
    if TRAIN:
        return hd + delta[:, None] * key
    else:
        # The decay product is already rounded. Explicitly contract only
        # the outer product, even if the predictor also consumes hd.
        return tl.fma(delta[:, None], key, hd)


@triton.jit
def _step(h, key, value, decay, beta, TRAIN: tl.constexpr):
    hd = h * decay
    delta = _delta(hd, key, value, beta, TRAIN)
    return _update(hd, delta, key, TRAIN)


@triton.jit
def _different(x, y):
    # Compare the actual input of the next projection, including signed zero.
    bits = x.to(tl.int32, bitcast=True) ^ y.to(tl.int32, bitcast=True)
    return tl.max((bits != 0).to(tl.int32)) != 0


@triton.jit
def _wy4(h, k, v, d, b, count, TRAIN: tl.constexpr, BF16: tl.constexpr):
    x = h * d[0]
    u0 = _delta(x, k[0], v[0], b[0], TRAIN)
    y0 = _update(x, u0, k[0], TRAIN)
    h1 = _stored(y0, BF16)
    if BF16:
        # Share the exact projection. Distribute beta only in the
        # predictor to form a candidate independently of delta.
        hd = h1 * d[1]
        dot = _rows(hd * k[1], TRAIN)
        delta = (v[1] - dot) * b[1]
        guess = v[1] * b[1] - dot * b[1]
        early = _stored(_update(hd, guess, k[1], TRAIN), BF16)
        y1 = _update(hd, delta, k[1], TRAIN)
        target = _stored(y1, BF16)
        # Each lane starts one third-step contribution independently
        # of y1. Reuse the other seven and certify while projecting.
        first = tl.arange(0, 128)[None, :] % 8 == 0
        ahead = tl.where(first, early, target)
        y2 = _step(ahead, k[2], v[2], d[2], b[2], TRAIN)
        redo2 = (count > 2) & _different(ahead, target)
        if redo2:
            y2 = _step(target, k[2], v[2], d[2], b[2], TRAIN)
        y3 = _step(_stored(y2, BF16), k[3], v[3], d[3], b[3], TRAIN)
        redo3 = tl.full((), 0, tl.int1)
    else:
        # Compact WY. Eliminate earlier states using the pairwise key
        # products. Only u0 has the provider's exact rounding.
        p1 = _rows(x * k[1], TRAIN)
        g10 = tl.sum(k[1] * k[0], 1)
        u1 = (v[1] - d[1] * (p1 + g10 * u0)) * b[1]
        p2 = _rows(x * k[2], TRAIN)
        g20 = tl.sum(k[2] * k[0], 1)
        g21 = tl.sum(k[2] * k[1], 1)
        u2 = (v[2] - d[2] * (d[1] * (p2 + g20 * u0) + g21 * u1)) * b[2]
        h2 = h1 * d[1] + u1[:, None] * k[1]
        y1 = _step(h1, k[1], v[1], d[1], b[1], TRAIN)
        redo2 = (count > 2) & _different(h2, y1)

        h3 = _stored(h2 * d[2] + u2[:, None] * k[2], BF16)
        y2 = _step(h2, k[2], v[2], d[2], b[2], TRAIN)
        u3 = _delta(h3 * d[3], k[3], v[3], b[3], TRAIN)
        if redo2:
            y2 = _step(y1, k[2], v[2], d[2], b[2], TRAIN)
        exact3 = _stored(y2, BF16)
        redo3 = (count > 3) & _different(h3, exact3)
        if redo3:
            u3 = _delta(exact3 * d[3], k[3], v[3], b[3], TRAIN)
        # Only the projection is speculative. Apply the final outer product
        # once, after its input is certified or the delta has been repaired.
        y3 = _update(exact3 * d[3], u3, k[3], TRAIN)
    return (y0, y1, y2, y3), redo2, redo3


@triton.jit
def _blocks(
    X,
    Q,
    K,
    Stats,
    Bank,
    Slots,
    Bounds,
    Y,
    Repairs,
    CHUNK,
    TRAIN: tl.constexpr,
    BF16: tl.constexpr,
    BV: tl.constexpr,
    TRACE: tl.constexpr,
    FULL: tl.constexpr,
):
    BT: tl.constexpr = 4
    seq = tl.program_id(2)
    hv = tl.program_id(1)
    v0 = tl.program_id(0) * BV
    kk = tl.arange(0, 128)
    start = tl.load(Bounds + seq)
    end = tl.load(Bounds + seq + 1)
    if start == end:
        return
    slot = tl.load(Slots + seq).to(tl.int64)
    addr = Bank + ((slot * 32 + hv) * 128 + v0 + tl.arange(0, BV)[:, None]) * 128 + kk[None, :]
    h = tl.load(addr).to(tl.float32)

    vv = v0 + tl.arange(0, BV)
    t = start
    stop = tl.minimum(end, start + CHUNK)
    while t < end:
        count = tl.full((), BT, tl.int32) if FULL else tl.minimum(BT, stop - t)
        keys = ()
        values = ()
        decays = ()
        betas = ()
        for i in tl.static_range(BT):
            time = t + tl.minimum(i, count - 1)
            row = time * 32 + hv
            keys += (_load_qk(K, row, TRAIN, BF16),)
            values += (tl.load(X + time * 8192 + 4096 + hv * 128 + vv).to(tl.float32),)
            decays += (tl.load(Stats + row * 4),)
            betas += (tl.load(Stats + row * 4 + 1),)
        updated, redo2, redo3 = _wy4(h, keys, values, decays, betas, count, TRAIN, BF16)
        if TRACE:
            # Mark only the group start. High bits record the number of
            # real rows. Low bits indicate the projections repaired.
            code = count * 4 + redo2.to(tl.int32) + 2 * redo3.to(tl.int32)
            tl.store(Repairs + (t * 32 + hv) * 128 + vv, code)
        # Read before rounding the state, even for a BF16 bank.
        for i in tl.static_range(BT):
            row = (t + tl.minimum(i, count - 1)) * 32 + hv
            q = _load_qk(Q, row, TRAIN, BF16)
            y = _rows(updated[i] * q, TRAIN)
            tl.store(Y + row * 128 + vv, y, i < count)
        # The last valid row owns the carry. Tail loads only repeat this row.
        last = tl.where(count == 1, updated[0], updated[1])
        last = tl.where(count == 3, updated[2], last)
        h = _stored(tl.where(count == 4, updated[3], last), BF16)
        t += count
        stop = tl.where(t == stop, tl.minimum(stop + CHUNK, end), stop)
    tl.store(addr, h)


def run(args, contract, size, *, trace=None):
    """Launch on validated, compact Qwen4 inputs. The contract selects arithmetic."""
    from rl_engine.ops.linear_attn import _dense_aligned

    x, a, b, al, bias, state, slots, bounds = args
    train = contract.profile == "train_fp32_v1"
    bf16 = state.dtype == torch.bfloat16
    n = len(x)
    bank = state.clone(memory_format=torch.contiguous_format)
    y = x.new_empty((n, 32, 128))
    if not n:
        return y, bank
    # QW4-18 _prepare expands Q/K per value head. Prefill can share pairs.
    q = bank.new_empty((n, 32 if train else 16, 128), dtype=torch.float32)
    k = torch.empty_like(q)
    stats = q.new_empty((n, 32, 4))
    inputs = (_dense_aligned(x), *(t.contiguous() for t in (a, b, al, bias)))
    opts = dict(num_warps=1, num_stages=3, enable_fp_fusion=not train)
    if train:
        _prepare[(n, 32)](
            *inputs,
            q,
            k,
            stats,
            H=16,
            HV=32,
            K=128,
            V=128,
            BK=128,
            SCALE=contract.scale,
            NORM=contract.use_qk_l2norm,
            **opts,
        )
    else:
        _decode_inputs[(n, 32)](
            *inputs, q, k, stats, bf16, contract.scale, L2NORM_EPS, SOFTPLUS_THRESHOLD, **opts
        )

    repairs = None if trace is None else torch.zeros_like(y, dtype=torch.uint8)
    # Two BF16 rows retain the provider's eight consecutive K values
    # per lane. FP32 uses four values per lane.
    bv = 2 if bf16 else 1
    # Elide tail handling only when every group is known to be full.
    # Packed sequences may have internal tails even when n is aligned.
    size = min(size, n)
    full = bf16 and len(slots) == 1 and n % 4 == 0 and size % 4 == 0
    if bf16:
        # Limit register pressure from the concurrent projections.
        opts["maxnreg"] = 72
    _blocks[(128 // bv, 32, len(slots))](
        inputs[0],
        q,
        k,
        stats,
        bank,
        slots.contiguous(),
        bounds.to(device=x.device, dtype=torch.int32).contiguous(),
        y,
        repairs,
        size,
        train,
        bf16,
        bv,
        trace is not None,
        full,
        **opts,
    )
    if trace is not None:
        trace["groups"] = repairs
    return y, bank
