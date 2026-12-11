# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Experimental QW4-18 checkpoint replay and FP32 VJP kernels.

No runtime registration. Requires GPU qualification before training use.
All launches pin BV=32, one warp, three stages, enable_fp_fusion=False.
"""

import torch
import triton
import triton.language as tl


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
        q = q / tl.sqrt(tl.sum(q * q, 0) + 1e-6)
        k = k / tl.sqrt(tl.sum(k * k, 0) + 1e-6)
    tl.store(Q + (t * HV + hv) * K + kk, q * SCALE, kk < K)
    tl.store(Khat + (t * HV + hv) * K + kk, k, kk < K)
    a = tl.load(A + t * HV + hv).to(tl.float32)
    b = tl.load(B + t * HV + hv).to(tl.float32)
    al = tl.exp(tl.load(AL + hv).to(tl.float32))
    x = a + tl.load(Bias + hv).to(tl.float32)
    ex = tl.exp(tl.where(x <= 20.0, x, 0.0))
    sp = tl.where(x <= 20.0, tl.log(1.0 + ex), x)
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
    residual = v - tl.sum(decayed * k[None, :], 1)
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
        tl.store(Out + (t * HV + hv) * V + vv, tl.sum(updated * q[None, :], 1), vv < V)
        # Round after EACH token, not just at the end of a chunk.
        h = updated.to(State.dtype.element_ty).to(tl.float32)
    tl.store(Final + offset, h, mask)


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
        h = tl.load(Checkpoints + loc + vv[:, None] * K + kk[None, :], mask, 0).to(tl.float32)
        # Prefix replay is intentionally simple: O(T*C), bounded register state.
        for replay in range(start + chunk * C, t):
            q0, k0, d0, b0, hd0, r0, u0, h0 = _step(
                X, Q, Kh, Stats, h, replay, hv, vv, kk, H, HV, K, V
            )
            h = h0.to(Checkpoints.dtype.element_ty).to(tl.float32)
        q, k, decay, beta, decayed, residual, delta, updated = _step(
            X, Q, Kh, Stats, h, t, hv, vv, kk, H, HV, K, V
        )
        dy = tl.load(DY + (t * HV + hv) * V + vv, vv < V, 0).to(tl.float32)
        dq = tl.sum(updated * dy[:, None], 0)
        dh = carry + dy[:, None] * q[None, :]
        du = tl.sum(dh * k[None, :], 1)
        dr = du * beta
        dk = tl.sum(dh * delta[:, None], 0) - tl.sum(decayed * dr[:, None], 0)
        dd = dh - dr[:, None] * k[None, :]
        ddecay = tl.sum(tl.sum(dd * h, 1), 0)
        dbeta = tl.sum(du * residual, 0)
        carry = dd * decay  # STE through stored-state casts; FP32 cotangent.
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
        qr = tl.sqrt(tl.sum(q * q, 0) + 1e-6)
        kr = tl.sqrt(tl.sum(k * k, 0) + 1e-6)
        dq = dq / qr - q * tl.sum(dq * q, 0) / (qr * qr * qr)
        dk = dk / kr - k * tl.sum(dk * k, 0) / (kr * kr * kr)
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
def _parameters(PAL, PB, DAL, DBias, T: tl.constexpr, HV: tl.constexpr):
    hv = tl.program_id(0)
    da, db = tl.full((), 0, tl.float32), tl.full((), 0, tl.float32)
    for t in range(T):
        da += tl.load(PAL + t * HV + hv)
        db += tl.load(PB + t * HV + hv)
    tl.store(DAL + hv, da)
    tl.store(DBias + hv, db)


OPTIONS = dict(num_warps=1, num_stages=3, enable_fp_fusion=False)


def forward(tensors, indices, bounds, offsets, checkpoint_count, contract, interval):
    x, a, b, al, bias, state = tensors
    t, hv, k, v = x.shape[0], contract.num_v_heads, contract.key_dim, contract.value_dim
    h = contract.num_k_heads
    q = torch.empty((t, hv, k), device=x.device, dtype=torch.float32)
    kh = torch.empty_like(q)
    stats = torch.empty((t, hv, 4), device=x.device, dtype=torch.float32)
    checkpoints = torch.empty((checkpoint_count, hv, v, k), device=x.device, dtype=state.dtype)
    out = torch.empty((t, hv, v), device=x.device, dtype=x.dtype)
    final = state.clone()
    dims = dict(H=h, HV=hv, K=k, V=v, BK=triton.next_power_of_2(k))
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


def backward(tensors, metadata, saved, dy, ds, contract, interval):
    x, a, b, al, bias, state = tensors
    indices, bounds, offsets = metadata
    q, kh, stats, checkpoints = saved
    t, hv, k, v = x.shape[0], contract.num_v_heads, contract.key_dim, contract.value_dim
    bv = min(32, triton.next_power_of_2(v))
    nt = triton.cdiv(v, bv)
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
    dims = dict(H=contract.num_k_heads, HV=hv, K=k, V=v, BK=triton.next_power_of_2(k))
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
            **OPTIONS,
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
        _parameters[(hv,)](pal, pbi, dal, dbias, T=t, HV=hv, **OPTIONS)
    return dx, da, db, dal, dbias, dstate
