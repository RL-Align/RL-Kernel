# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Experimental QW4-18 checkpoint replay and FP32 VJP kernels.

No runtime registration. Requires GPU qualification before training use.
Default launches use one warp, three stages and enable_fp_fusion=False.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _r32_vector(x):
    # Masked lanes are zero; BK is a power of two and at least 32.
    groups = tl.reshape(x, (x.shape[0] // 32, 32))
    return tl.sum(tl.sum(groups, 1), 0)


@triton.jit
def _r32_rows(x):
    groups = tl.reshape(x, (x.shape[0], x.shape[1] // 32, 32))
    return tl.sum(tl.sum(groups, 2), 1)


@triton.jit
def _prepare(
    X,
    A,
    B,
    AL,
    Bias,
    Q,
    Khat,
    Stats,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    SCALE: tl.constexpr,
    NORM: tl.constexpr,
):
    t, hv = tl.program_id(0).to(tl.int64), tl.program_id(1)
    h = hv // (HV // H)
    kk = tl.arange(0, BK)
    width = 2 * H * K + HV * V
    q = tl.load(X + t * width + h * K + kk, kk < K, 0).to(tl.float32)
    k = tl.load(X + t * width + H * K + h * K + kk, kk < K, 0).to(tl.float32)
    if NORM:
        q = q / tl.sqrt(_r32_vector(q * q) + 1e-6)
        k = k / tl.sqrt(_r32_vector(k * k) + 1e-6)
    tl.store(Q + (t * HV + hv) * K + kk, q * SCALE, kk < K)
    tl.store(Khat + (t * HV + hv) * K + kk, k, kk < K)
    a = tl.load(A + t * HV + hv).to(tl.float32)
    b = tl.load(B + t * HV + hv).to(tl.float32)
    al = tl.exp(tl.load(AL + hv).to(tl.float32))
    x = a + tl.load(Bias + hv).to(tl.float32)
    ex = tl.exp(tl.where(x <= 20.0, x, 0.0))
    sp = tl.where(x <= 20.0, libdevice.log1p(ex), x)
    derivative = tl.where(x <= 20.0, ex / (1.0 + ex), 1.0)
    base = Stats + (t * HV + hv) * 4
    tl.store(base, tl.exp(-al * sp))
    tl.store(base + 1, tl.sigmoid(b))
    tl.store(base + 2, sp)
    tl.store(base + 3, derivative)


@triton.jit
def _step(
    X,
    Q,
    Kh,
    Stats,
    previous,
    t,
    hv,
    vv,
    kk,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
):
    q = tl.load(Q + (t * HV + hv) * K + kk, kk < K, 0)
    k = tl.load(Kh + (t * HV + hv) * K + kk, kk < K, 0)
    v = tl.load(X + t * (2 * H * K + HV * V) + 2 * H * K + hv * V + vv, vv < V, 0).to(tl.float32)
    decay = tl.load(Stats + (t * HV + hv) * 4)
    beta = tl.load(Stats + (t * HV + hv) * 4 + 1)
    decayed = previous * decay
    residual = v - _r32_rows(decayed * k[None, :])
    delta = residual * beta
    updated = decayed + delta[:, None] * k[None, :]
    return q, k, decay, beta, decayed, residual, delta, updated


@triton.jit
def _forward(
    X,
    Q,
    Kh,
    Stats,
    State,
    Final,
    Out,
    Bounds,
    Slots,
    CPStart,
    Checkpoints,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    C: tl.constexpr,
):
    tile, pair = tl.program_id(0), tl.program_id(1)
    seq, hv = pair // HV, pair % HV
    kk = tl.arange(0, BK)
    vv = tile * BV + tl.arange(0, BV)
    mask = (vv[:, None] < V) & (kk[None, :] < K)
    start = tl.load(Bounds + seq).to(tl.int64)
    end = tl.load(Bounds + seq + 1).to(tl.int64)
    slot = tl.load(Slots + seq).to(tl.int64)
    cp = tl.load(CPStart + seq).to(tl.int64)
    offset = (slot * HV + hv) * V * K + vv[:, None] * K + kk[None, :]
    h = tl.load(State + offset, mask, 0).to(tl.float32)
    for t in range(start, end):
        if (t - start) % C == 0:
            loc = ((cp + (t - start) // C) * HV + hv) * V * K
            tl.store(Checkpoints + loc + vv[:, None] * K + kk[None, :], h, mask)
        q, k, d, b, hd, r, delta, updated = _step(X, Q, Kh, Stats, h, t, hv, vv, kk, H, HV, K, V)
        tl.store(Out + (t * HV + hv) * V + vv, _r32_rows(updated * q[None, :]), vv < V)
        h = updated
    tl.store(Final + offset, h, mask)


@triton.jit
def _ordered_rows(x):
    # Split the highest remaining row bit first. Each leaf is one K vector.
    # Keep the serial V fold seen in the aligned one-warp Qwen4 kernel.
    rows = (x,)
    for level in tl.static_range(5):
        parts = ()
        for i in tl.static_range(1 << level):
            pair = tl.reshape(rows[i], (2, 16 >> level, x.shape[1]))
            lo, hi = tl.split(tl.permute(pair, (1, 2, 0)))
            parts += (lo, hi)
        rows = parts
    acc = rows[0]
    for row in tl.static_range(1, 32):
        acc = acc + rows[row]
    return tl.reshape(acc, (x.shape[1],))


@triton.jit
def _beta_tree(x):
    # Mirror the one-warp XOR shuffle distances 16, 8, 4, 2, 1.
    for level in tl.static_range(5):
        halves = tl.reshape(x, (2, 16 >> level))
        left, right = tl.split(tl.trans(halves))
        x = left + right
    return tl.sum(x, 0)


@triton.jit
def _reverse(
    X,
    Q,
    Kh,
    Stats,
    Checkpoints,
    Bounds,
    Slots,
    CPStart,
    DY,
    DS,
    DX,
    DState,
    PQ,
    PK,
    PD,
    PB,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NT: tl.constexpr,
    C: tl.constexpr,
    ORDERED: tl.constexpr,
    MIDPOINT: tl.constexpr,
):
    tile, pair = tl.program_id(0), tl.program_id(1)
    seq, hv = pair // HV, pair % HV
    kk, vv = tl.arange(0, BK), tile * BV + tl.arange(0, BV)
    mask = (vv[:, None] < V) & (kk[None, :] < K)
    start = tl.load(Bounds + seq).to(tl.int64)
    end = tl.load(Bounds + seq + 1).to(tl.int64)
    slot = tl.load(Slots + seq).to(tl.int64)
    cp = tl.load(CPStart + seq).to(tl.int64)
    soff = (slot * HV + hv) * V * K + vv[:, None] * K + kk[None, :]
    carry = tl.load(DS + soff, mask, 0).to(tl.float32)
    for reverse_t in range(end - start):
        t = end - 1 - reverse_t
        chunk = (t - start) // C
        loc = ((cp + chunk) * HV + hv) * V * K
        begin = start + chunk * C
        origin = Checkpoints + loc + vv[:, None] * K + kk[None, :]
        if MIDPOINT:
            # The last token of each chunk traverses the prefix first. Its
            # midpoint is private to this slot/head/tile until the final store.
            mid = begin + C // 2
            last = tl.minimum(begin + C, end) - 1
            reuse = (t >= mid) & (t < last)
            origin = tl.where(reuse, DState + soff, origin)
            begin = tl.where(reuse, mid, begin)
        h = tl.load(origin, mask, 0).to(tl.float32)
        for replay in range(begin, t):
            q0, k0, d0, b0, hd0, r0, u0, h0 = _step(
                X, Q, Kh, Stats, h, replay, hv, vv, kk, H, HV, K, V
            )
            h = h0
            if MIDPOINT:
                if (t == last) & (replay + 1 == mid):
                    tl.store(DState + soff, h, mask)
                    tl.debug_barrier()
        q, k, decay, beta, decayed, residual, delta, updated = _step(
            X, Q, Kh, Stats, h, t, hv, vv, kk, H, HV, K, V
        )
        dy = tl.load(DY + (t * HV + hv) * V + vv, vv < V, 0).to(tl.float32)
        if ORDERED:
            dq = _ordered_rows(updated * dy[:, None])
        else:
            dq = tl.sum(updated * dy[:, None], 0)
        dh = carry + dy[:, None] * q[None, :]
        du = _r32_rows(dh * k[None, :])
        dr = du * beta
        if ORDERED:
            dk = _ordered_rows(dh * delta[:, None]) - _ordered_rows(decayed * dr[:, None])
        else:
            dk = tl.sum(dh * delta[:, None], 0) - tl.sum(decayed * dr[:, None], 0)
        dd = dh - dr[:, None] * k[None, :]
        if ORDERED:
            ddecay = tl.sum(_ordered_rows(tl.reshape(_r32_rows(dd * h), (32, 1))), 0)
        else:
            ddecay = tl.sum(_r32_rows(dd * h), 0)
        if ORDERED:
            dbeta = _beta_tree(du * residual)
        else:
            dbeta = tl.sum(du * residual, 0)
        carry = dd * decay  # Keep the recurrent cotangent in FP32.
        tl.store(DX + t * (2 * H * K + HV * V) + 2 * H * K + hv * V + vv, dr, vv < V)
        poff = ((t * HV + hv) * NT + tile) * K + kk
        tl.store(PQ + poff, dq, kk < K)
        tl.store(PK + poff, dk, kk < K)
        tl.store(PD + (t * HV + hv) * NT + tile, ddecay)
        tl.store(PB + (t * HV + hv) * NT + tile, dbeta)
    tl.store(DState + soff, carry, mask)


@triton.jit
def _qk_vjp(
    X,
    PQ,
    PK,
    DX,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    NT: tl.constexpr,
    SCALE: tl.constexpr,
    NORM: tl.constexpr,
):
    t, h = tl.program_id(0).to(tl.int64), tl.program_id(1)
    kk = tl.arange(0, BK)
    dq, dk = tl.full((BK,), 0, tl.float32), tl.full((BK,), 0, tl.float32)
    for group in range(HV // H):
        hv = h * (HV // H) + group
        for tile in range(NT):
            off = ((t * HV + hv) * NT + tile) * K + kk
            dq += tl.load(PQ + off, kk < K, 0)
            dk += tl.load(PK + off, kk < K, 0)
    dq *= SCALE
    qo = t * (2 * H * K + HV * V) + h * K + kk
    ko = qo + H * K
    if NORM:
        q = tl.load(X + qo, kk < K, 0).to(tl.float32)
        k = tl.load(X + ko, kk < K, 0).to(tl.float32)
        qr = tl.sqrt(_r32_vector(q * q) + 1e-6)
        kr = tl.sqrt(_r32_vector(k * k) + 1e-6)
        dq = dq / qr - q * _r32_vector(dq * q) / (qr * qr * qr)
        dk = dk / kr - k * _r32_vector(dk * k) / (kr * kr * kr)
    tl.store(DX + qo, dq, kk < K)
    tl.store(DX + ko, dk, kk < K)


@triton.jit
def _gate_vjp(Stats, AL, PD, PB, DA, DB, PAL, PBIAS, HV: tl.constexpr, NT: tl.constexpr):
    t, hv = tl.program_id(0).to(tl.int64), tl.program_id(1)
    dd, db = tl.full((), 0, tl.float32), tl.full((), 0, tl.float32)
    for tile in range(NT):
        dd += tl.load(PD + (t * HV + hv) * NT + tile)
        db += tl.load(PB + (t * HV + hv) * NT + tile)
    loc = (t * HV + hv) * 4
    decay, beta = tl.load(Stats + loc), tl.load(Stats + loc + 1)
    sp, derivative = tl.load(Stats + loc + 2), tl.load(Stats + loc + 3)
    exp_a = tl.exp(tl.load(AL + hv).to(tl.float32))
    dz = dd * decay
    da = -dz * exp_a * derivative
    tl.store(DA + t * HV + hv, da)
    tl.store(DB + t * HV + hv, db * beta * (1 - beta))
    tl.store(PAL + t * HV + hv, -dz * exp_a * sp)
    tl.store(PBIAS + t * HV + hv, da)


@triton.jit
def _parameters(PAL, PB, DAL, DBias, Bounds, Order, N, HV: tl.constexpr):
    hv = tl.program_id(0)
    da, db = tl.full((), 0, tl.float32), tl.full((), 0, tl.float32)
    # Stable slot order, then logical token order within each request.
    for i in range(N):
        seq = tl.load(Order + i)
        start = tl.load(Bounds + seq)
        end = tl.load(Bounds + seq + 1)
        for t in range(start, end):
            da += tl.load(PAL + t * HV + hv)
            db += tl.load(PB + t * HV + hv)
    tl.store(DAL + hv, da)
    tl.store(DBias + hv, db)


OPTIONS = dict(num_warps=1, num_stages=3, enable_fp_fusion=False)


def forward(tensors, indices, bounds, offsets, checkpoint_count, contract, interval):
    x, a, b, al, bias, state = tensors
    if state.dtype != torch.float32:
        raise ValueError("QW4-18 requires FP32 recurrent state")
    t, hv, k, v = x.shape[0], contract.num_v_heads, contract.key_dim, contract.value_dim
    h = contract.num_k_heads
    q = torch.empty((t, hv, k), device=x.device, dtype=torch.float32)
    kh = torch.empty_like(q)
    stats = torch.empty((t, hv, 4), device=x.device, dtype=torch.float32)
    checkpoints = torch.empty((checkpoint_count, hv, v, k), device=x.device, dtype=state.dtype)
    out = torch.empty((t, hv, v), device=x.device, dtype=x.dtype)
    final = state.clone()
    dims = dict(H=h, HV=hv, K=k, V=v, BK=max(32, triton.next_power_of_2(k)))
    if t:
        _prepare[(t, hv)](
            x,
            a,
            b,
            al,
            bias,
            q,
            kh,
            stats,
            **dims,
            SCALE=contract.scale,
            NORM=contract.use_qk_l2norm,
            **OPTIONS,
        )
    if indices.numel():
        bv = min(32, triton.next_power_of_2(v))
        _forward[(triton.cdiv(v, bv), indices.numel() * hv)](
            x,
            q,
            kh,
            stats,
            state,
            final,
            out,
            bounds,
            indices,
            offsets,
            checkpoints,
            **dims,
            BV=bv,
            C=interval,
            **OPTIONS,
        )
    return out, final, (q, kh, stats, checkpoints)


def backward(
    tensors, metadata, saved, dy, ds, contract, interval, *, ordered=False, midpoint=False
):
    x, a, b, al, bias, state = tensors
    indices, bounds, offsets = metadata
    q, kh, stats, checkpoints = saved
    if state.dtype != torch.float32 or checkpoints.dtype != torch.float32:
        raise ValueError("QW4-18 requires FP32 recurrent state and checkpoints")
    t, hv, k, v = x.shape[0], contract.num_v_heads, contract.key_dim, contract.value_dim
    bv = min(32, triton.next_power_of_2(v))
    nt = triton.cdiv(v, bv)
    if ordered and (k, v) != (128, 128):
        raise ValueError("ordered multi-warp trial requires K=V=128")
    dx, da, db = torch.empty_like(x), torch.empty_like(a), torch.empty_like(b)
    dal, dbias = torch.zeros_like(al), torch.zeros_like(bias)
    # Unassigned/empty slots pass cotangents through. Cast only at this API boundary.
    dstate = ds.to(state.dtype).clone()
    pq = torch.empty((t, hv, nt, k), device=x.device, dtype=torch.float32)
    pk = torch.empty_like(pq)
    pd = torch.empty((t, hv, nt), device=x.device, dtype=torch.float32)
    pb = torch.empty_like(pd)
    pal = torch.empty((t, hv), device=x.device, dtype=torch.float32)
    pbi = torch.empty_like(pal)
    dims = dict(H=contract.num_k_heads, HV=hv, K=k, V=v, BK=max(32, triton.next_power_of_2(k)))
    if indices.numel():
        _reverse[(nt, indices.numel() * hv)](
            x,
            q,
            kh,
            stats,
            checkpoints,
            bounds,
            indices,
            offsets,
            dy,
            ds,
            dx,
            dstate,
            pq,
            pk,
            pd,
            pb,
            **dims,
            BV=bv,
            NT=nt,
            C=interval,
            ORDERED=ordered,
            MIDPOINT=midpoint and interval >= 4,
            **dict(OPTIONS, num_warps=4 if ordered else 1),
        )
    if t:
        _qk_vjp[(t, contract.num_k_heads)](
            x,
            pq,
            pk,
            dx,
            **dims,
            NT=nt,
            SCALE=contract.scale,
            NORM=contract.use_qk_l2norm,
            **OPTIONS,
        )
        _gate_vjp[(t, hv)](stats, al, pd, pb, da, db, pal, pbi, HV=hv, NT=nt, **OPTIONS)
        order = torch.argsort(indices)
        _parameters[(hv,)](pal, pbi, dal, dbias, bounds, order, indices.numel(), HV=hv, **OPTIONS)
    return dx, da, db, dal, dbias, dstate
