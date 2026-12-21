# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Adjoints for the masked diagonal, the two chunk projections and prefix decay."""

import triton
import triton.language as tl

from .ssd_scan import locate


@triton.jit
def gram_grad(G, V, Delta, A, DCB, T, K, H: tl.constexpr):
    # d(CB^T) = tril(exp(a_i - a_j)) * (g U^T), U = delta * x.
    s = tl.program_id(0).to(tl.int64)
    start, n, h = locate(s, T, K, H)
    i = tl.program_id(1) * 64 + tl.arange(0, 64)
    j = tl.arange(0, 128)
    accum = tl.full((64, 128), 0.0, tl.float32)
    for k in range(2):
        p = k * 32 + tl.arange(0, 32)
        g = tl.load(
            G + (start + i[:, None]) * H * 64 + h * 64 + p[None, :], mask=i[:, None] < n, other=0.0
        )
        x = tl.load(
            V + (start + j[:, None]) * H * 96 + h * 64 + p[None, :], mask=j[:, None] < n, other=0.0
        )
        u = x.to(tl.float32) * tl.load(Delta + s * 128 + j)[:, None]
        accum = tl.dot(g, tl.trans(u), accum, input_precision="ieee")
    ai = tl.load(A + s * 128 + i)
    aj = tl.load(A + s * 128 + j)
    decay = tl.exp(tl.where(i[:, None] >= j[None, :], ai[:, None] - aj[None, :], -float("inf")))
    dg = accum * decay
    tl.store(DCB + s * 16384 + i[:, None] * 128 + j[None, :], dg)


@triton.jit
def input_grad(G, V, Delta, A, Gram, DS, D, DX, DD, DSkip, T, K, H: tl.constexpr):
    # dU = (L * CB^T)^T g + exp(a_last - a_j) B dS_end^T
    s = tl.program_id(0).to(tl.int64)
    start, n, h = locate(s, T, K, H)
    i = tl.arange(0, 128)
    j = tl.program_id(1) * 32 + tl.arange(0, 32)
    p = tl.arange(0, 64)
    ai = tl.load(A + s * 128 + i)
    aj = tl.load(A + s * 128 + j)
    decay = tl.exp(tl.where(j[:, None] <= i[None, :], ai[None, :] - aj[:, None], -float("inf")))
    cb = tl.load(Gram + (s // 8) * 16384 + i[None, :] * 128 + j[:, None])
    g = tl.load(
        G + (start + i[:, None]) * H * 64 + h * 64 + p[None, :], mask=i[:, None] < n, other=0.0
    )
    du = tl.dot(cb * decay, g, input_precision="ieee")
    b = tl.load(
        V + (start + j[:, None]) * H * 96 + H * 64 + (h // 8) * 128 + i[None, :],
        mask=j[:, None] < n,
        other=0.0,
    ).to(tl.float32)
    ds = tl.load(DS + s * 8192 + p[:, None] * 128 + i[None, :])
    f = tl.exp(tl.load(A + s * 128 + n - 1) - aj)
    du = du + tl.dot(b, tl.trans(ds), input_precision="ieee") * f[:, None]
    token = (start + j[:, None]) * H * 64 + h * 64 + p[None, :]
    x = tl.load(
        V + (start + j[:, None]) * H * 96 + h * 64 + p[None, :], mask=j[:, None] < n, other=0.0
    ).to(tl.float32)
    gj = tl.load(G + token, mask=j[:, None] < n, other=0.0)
    dx = du * tl.load(Delta + s * 128 + j)[:, None] + gj * tl.load(D + h).to(tl.float32)
    tl.store(DX + token, dx, mask=j[:, None] < n)
    tl.store(DD + s * 128 + j, tl.sum(x * du, 1))
    tl.store(DSkip + s * 128 + j, tl.sum(x * gj, 1))


@triton.jit
def bc_grad(G, V, Delta, A, DCB, S, DS, DB, DC, DA, T, K, H: tl.constexpr):
    # Per-head partials. conv_adjoint is the sole owner of their group sum.
    s = tl.program_id(0).to(tl.int64)
    start, n, h = locate(s, T, K, H)
    i = tl.program_id(1) * 16 + tl.arange(0, 16)
    r = tl.arange(0, 128)
    C: tl.constexpr = H * 96
    base = V + start * C + H * 64 + (h // 8) * 128
    db = tl.full((16, 128), 0.0, tl.float32)
    dc = tl.full((16, 128), 0.0, tl.float32)
    for block in range(8):
        j = block * 16 + tl.arange(0, 16)
        dg = tl.load(DCB + s * 16384 + i[:, None] * 128 + j[None, :])
        dgt = tl.load(DCB + s * 16384 + i[:, None] + j[None, :] * 128)
        b = tl.load(base + j[:, None] * C + r[None, :], mask=j[:, None] < n, other=0.0).to(
            tl.float32
        )
        c = tl.load(base + H * 16 + j[:, None] * C + r[None, :], mask=j[:, None] < n, other=0.0).to(
            tl.float32
        )
        dc = tl.dot(dg, b, dc, input_precision="ieee")
        db = tl.dot(dgt, c, db, input_precision="ieee")
    a = tl.load(A + s * 128 + i)
    f = tl.exp(tl.load(A + s * 128 + n - 1) - a)
    doff = tl.full((16, 128), 0.0, tl.float32)
    dend = tl.full((16, 128), 0.0, tl.float32)
    for block in range(4):
        p = block * 16 + tl.arange(0, 16)
        g = tl.load(
            G + (start + i[:, None]) * H * 64 + h * 64 + p[None, :], mask=i[:, None] < n, other=0.0
        )
        x = tl.load(
            V + (start + i[:, None]) * C + h * 64 + p[None, :], mask=i[:, None] < n, other=0.0
        )
        u = x.to(tl.float32) * tl.load(Delta + s * 128 + i)[:, None]
        state = tl.load(S + s * 8192 + p[:, None] * 128 + r[None, :])
        ds = tl.load(DS + s * 8192 + p[:, None] * 128 + r[None, :])
        doff = tl.dot(g, state, doff, input_precision="ieee")
        dend = tl.dot(u, ds, dend, input_precision="ieee")
    dc = dc + doff * tl.exp(a)[:, None]
    db = db + dend * f[:, None]
    dest = ((start + i[:, None]) * H + h) * 128 + r[None, :]
    tl.store(DC + dest, dc, mask=i[:, None] < n)
    tl.store(DB + dest, db, mask=i[:, None] < n)
    # Every C factor carries +a_i, every B factor carries -a_i. The
    # endpoint contribution of the outgoing state is added once below.
    bi = tl.load(base + i[:, None] * C + r[None, :], mask=i[:, None] < n, other=0.0).to(tl.float32)
    ci = tl.load(base + H * 16 + i[:, None] * C + r[None, :], mask=i[:, None] < n, other=0.0).to(
        tl.float32
    )
    tl.store(DA + s * 128 + i, tl.sum(dc * ci - db * bi, 1))


@triton.jit
def decay_grad(
    DT,
    Bias,
    ALog,
    Delta,
    DD,
    DA,
    DSkip,
    States,
    Final,
    DS,
    DDT,
    Rows,
    T,
    K,
    H: tl.constexpr,
    WIDTH: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    start, n, h = locate(s, T, K, H)
    idx = tl.arange(0, 8192)
    if (s // H) % K + 1 < K:
        end = tl.load(States + (s + H) * 8192 + idx)
    else:
        end = tl.load(Final + ((s // (K * H)) * H + h) * 8192 + idx)
    dend = tl.load(DS + s * 8192 + idx)
    endpoint = tl.sum(end * dend, 0)
    i = tl.arange(0, 128)
    pos = s * 128 + i
    da = tl.load(DA + pos) + tl.where(i == n - 1, endpoint, 0.0)
    dlog = tl.cumsum(da, 0, reverse=True)
    decay = -tl.exp(tl.load(ALog + h).to(tl.float32))
    ddelta = tl.load(DD + pos) + dlog * decay
    dt = tl.load(DT + (start + i) * H + h, mask=i < n, other=0.0).to(tl.float32)
    u = dt + tl.load(Bias + h).to(tl.float32)
    ddt = tl.where(i < n, ddelta * tl.where(u > 20.0, 1.0, tl.sigmoid(u)), 0.0)
    tl.store(DDT + (start + i) * H + h, ddt, mask=i < n)
    grad = Rows + (s // H) * WIDTH + H * 96 * 5 + h
    tl.store(grad, tl.sum(ddt, 0))
    tl.store(grad + H, tl.sum(dlog * decay * tl.load(Delta + pos), 0))
    tl.store(grad + 2 * H, tl.sum(tl.load(DSkip + pos), 0))
