# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Sequence-anchored 128-token SSD scan. One program owns each output tile."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def locate(s, T, K, H: tl.constexpr):
    b = s // (K * H)
    start = ((s // H) % K) * 128
    return b * T + start, tl.minimum(T - start, 128), s % H


@triton.jit
def _add_prefix(hi, lo, rh, rl):
    # TwoSum recovers the roundoff of the high parts. Renormalize the
    # residual after combining both low parts. All operations stay in FP32.
    total = hi + rh
    carry = total - hi
    error = (hi - (total - carry)) + (rh - carry)
    low = error + (lo + rl)
    value = total + low
    return value, (total - value) + low


@triton.jit
def log_interval(A, s, end, start):
    # Subtract the high and low components separately. A large early decay
    # can otherwise erase a small later step in a_last - a_j or a_i - a_j.
    base = A + s * 256
    high = tl.load(base + end) - tl.load(base + start)
    low = tl.load(base + 128 + end) - tl.load(base + 128 + start)
    return high + low


@triton.jit
def prefix(DT, Bias, ALog, Delta, A, T, K, H: tl.constexpr, Slots=None):
    s = tl.program_id(0).to(tl.int64)
    start, n, h = locate(s, T, K, H)
    if Slots is not None:
        slot = tl.load(Slots + s // H)
        start = slot * 128
        s = slot * H + h
    i = tl.arange(0, 128)
    dt = tl.load(DT + (start + i) * H + h, mask=i < n, other=0.0).to(tl.float32)
    u = dt + tl.load(Bias + h).to(tl.float32)
    softplus = tl.where(u > 20.0, u, libdevice.log1p(libdevice.exp(tl.minimum(u, 20.0))))
    d = tl.where(i < n, softplus, 0.0)
    decay = -libdevice.exp(tl.load(ALog + h).to(tl.float32))
    a, residual = tl.associative_scan((d * decay, tl.full((128,), 0.0, tl.float32)), 0, _add_prefix)
    tl.store(Delta + s * 128 + i, d)
    tl.store(A + s * 256 + i, a)
    tl.store(A + s * 256 + 128 + i, residual)


@triton.jit
def gram(V, Gram, T, K, H: tl.constexpr, Slots=None):
    # G = C B^T is shared by all eight heads in a group.
    g = tl.program_id(0).to(tl.int64)
    start, n, h = locate(g * 8, T, K, H)
    if Slots is not None:
        start = tl.load(Slots + g // (H // 8)) * 128
        i = (n - 1) // 16 * 16 + tl.arange(0, 16)
    else:
        i = tl.program_id(1) * 32 + tl.arange(0, 32)
    j = tl.arange(0, 128)
    C: tl.constexpr = H * 96
    base = V + start * C + H * 64 + (h // 8) * 128
    c = tl.load(base + H * 16 + i[:, None] * C + j[None, :], mask=i[:, None] < n, other=0.0)
    b = tl.load(base + j[:, None] * C + j[None, :], mask=j[:, None] < n, other=0.0)
    value = tl.dot(c, tl.trans(b), out_dtype=tl.float32)
    if Slots is not None:
        tl.store(Gram + g * 16 * 128 + (i[:, None] % 16) * 128 + j[None, :], value)
    else:
        tl.store(Gram + g * 128 * 128 + i[:, None] * 128 + j[None, :], value)


@triton.jit
def summary(
    V, Delta, A, G, Part, T, K, H: tl.constexpr, REVERSE: tl.constexpr, Slots=None, Boundary=None
):
    # Suffix-weighted U^T B in forward, g^T (exp(a) C) in reverse.
    s = tl.program_id(0).to(tl.int64)
    start, n, h = locate(s, T, K, H)
    if Slots is not None:
        # The open prefix occupies one cache row with a fixed 128-token pitch.
        tl.static_assert(not REVERSE)
        slot = tl.load(Slots + s // H)
        start = slot * 128
        s = slot * H + h
    # Stream 16 contraction lanes per step to bound register use.
    p = tl.arange(0, 64)
    r = tl.program_id(1) * 64 + tl.arange(0, 64)
    C: tl.constexpr = H * 96
    contribution = tl.full((64, 64), 0.0, tl.float32)
    for off in range(8):
        t = off * 16 + tl.arange(0, 16)
        bc = V + (start + t[:, None]) * C + H * 64 + (h // 8) * 128 + r[None, :]
        if REVERSE:
            u = tl.load(
                G + (start + t[:, None]) * H * 64 + h * 64 + p[None, :],
                mask=t[:, None] < n,
                other=0.0,
            )
            v = tl.load(bc + H * 16, mask=t[:, None] < n, other=0.0).to(tl.float32)
            weight = tl.exp(tl.load(A + s * 256 + t))
        else:
            x = tl.load(
                V + (start + t[:, None]) * C + h * 64 + p[None, :], mask=t[:, None] < n, other=0.0
            )
            u = x.to(tl.float32) * tl.load(Delta + s * 128 + t)[:, None]
            v = tl.load(bc, mask=t[:, None] < n, other=0.0).to(tl.float32)
            weight = tl.exp(log_interval(A, s, n - 1, t))
        contribution = tl.dot(
            tl.trans(u), v * weight[:, None], contribution, input_precision="ieee"
        )
    dest = s * 64 * 128 + p[:, None] * 128 + r[None, :]
    if Slots is not None:
        # This tile owns its incoming and outgoing elements. Apply the same
        # multiply then add as carry, without copying a whole cache batch.
        weight = tl.exp(tl.load(A + s * 256 + n - 1))
        contribution = tl.load(Boundary + dest) * weight + contribution
    tl.store(Part + dest, contribution)


@triton.jit
def carry(Part, A, Initial, Final, T, K, H: tl.constexpr, REVERSE: tl.constexpr):
    # Overwrite each consumed partial with its incoming state. No inter-block
    # association changes when the batch, shard or total sequence length changes.
    row = tl.program_id(0).to(tl.int64)
    b = row // H
    h = row % H
    i = tl.program_id(1) * 256 + tl.arange(0, 256)
    state = tl.load(Initial + row * 8192 + i)
    for j in range(K):
        k = K - 1 - j if REVERSE else j
        s = (b * K + k) * H + h
        last = tl.minimum(T - k * 128, 128) - 1
        weight = tl.exp(tl.load(A + s * 256 + last))
        addr = Part + s * 8192 + i
        update = tl.load(addr)
        tl.store(addr, state)
        state = state * weight + update
    tl.store(Final + row * 8192 + i, state)


@triton.jit
def output(V, Delta, A, Gram, States, D, Y, T, K, H: tl.constexpr, Slots=None):
    s = tl.program_id(0).to(tl.int64)
    start, n, h = locate(s, T, K, H)
    # Decode computes only the final query tile. Both inner products keep
    # their full 128-element contraction axis and the same FP32 dot schedule.
    if Slots is not None:
        slot = tl.load(Slots + s // H)
        start = slot * 128
        src = slot * H + h
        i = (n - 1) // 16 * 16 + tl.arange(0, 16)
    else:
        src = s
        i = tl.program_id(1) * 32 + tl.arange(0, 32)
    j = tl.arange(0, 128)
    p = tl.arange(0, 64)
    C: tl.constexpr = H * 96
    ai = tl.load(A + src * 256 + i)
    span = log_interval(A, src, i[:, None], j[None, :])
    decay = tl.exp(tl.where(i[:, None] >= j[None, :], span, -float("inf")))
    if Slots is not None:
        cb = tl.load(Gram + (s // 8) * 16 * 128 + (i[:, None] % 16) * 128 + j[None, :])
    else:
        cb = tl.load(Gram + (s // 8) * 16384 + i[:, None] * 128 + j[None, :])
    x = tl.load(
        V + (start + j[:, None]) * C + h * 64 + p[None, :], mask=j[:, None] < n, other=0.0
    ).to(tl.float32)
    u = x * tl.load(Delta + src * 128 + j)[:, None]
    diag = tl.dot(cb * decay, u, input_precision="ieee")
    c = tl.load(
        V + (start + i[:, None]) * C + H * 80 + (h // 8) * 128 + j[None, :],
        mask=i[:, None] < n,
        other=0.0,
    ).to(tl.float32)
    state = tl.load(States + src * 8192 + p[:, None] * 128 + j[None, :])
    off = tl.dot(c, tl.trans(state), input_precision="ieee") * tl.exp(ai)[:, None]
    xi = tl.load(V + (start + i[:, None]) * C + h * 64 + p[None, :], mask=i[:, None] < n, other=0.0)
    result = (diag + off) + xi.to(tl.float32) * tl.load(D + h).to(tl.float32)
    if Slots is not None:
        tl.store(Y + s * 64 + p[None, :] + i[:, None] * 0, result, mask=i[:, None] == n - 1)
    else:
        tl.store(
            Y + (start + i[:, None]) * H * 64 + h * 64 + p[None, :], result, mask=i[:, None] < n
        )
