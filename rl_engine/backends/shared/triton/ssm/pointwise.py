# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fixed-order convolution, skip gating, and parameter partials."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _conv(U, W, Bias, base, c, C: tl.constexpr, FP64: tl.constexpr):
    dtype: tl.constexpr = tl.float64 if FP64 else tl.float32
    value = tl.load(Bias + c).to(dtype)
    for k in tl.static_range(4):
        u = tl.load(U + base + k * C + c).to(dtype)
        w = tl.load(W + c * 4 + k).to(dtype)
        value = value + u * w
    return value


@triton.jit
def conv_silu(U, W, Bias, V, T, C: tl.constexpr, TILE: tl.constexpr, FP64: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * TILE + tl.arange(0, TILE)
    u = _conv(U, W, Bias, (token + 3 * (token // T)) * C, c, C, FP64)
    # Match the selected PyTorch SiLU before the BF16 handoff. A separately
    # rounded reciprocal can pick the opposite side of a BF16 midpoint.
    if FP64:
        value = libdevice.div_rn(u, 1.0 + libdevice.exp(-u)).to(tl.float32)
    else:
        value = tl.div_rn(u, 1.0 + libdevice.exp(-u))
    tl.store(V + token * C + c, value)


@triton.jit
def gated_norm(Y, Z, Gamma, Out, G, DY, DZ, DG, D: tl.constexpr, BACKWARD: tl.constexpr):
    group = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, 512)
    idx = group * 512 + i
    y = tl.load(Y + idx)
    z = tl.load(Z + idx).to(tl.float32)
    gamma = tl.load(Gamma + idx % D).to(tl.float32)
    sig = tl.sigmoid(z)
    gate = z * sig
    u = y * gate
    r = tl.rsqrt(tl.sum(u * u, 0) * (1.0 / 512) + 1.0e-5)
    normalized = u * r
    if BACKWARD:
        upstream = tl.load(G + idx).to(tl.float32)
        dn = upstream * gamma
        du = r * (dn - normalized * (tl.sum(dn * normalized, 0) * (1.0 / 512)))
        tl.store(DY + idx, du * gate)
        tl.store(DZ + idx, du * y * (sig * (1.0 + z * (1.0 - sig))))
        tl.store(DG + idx, upstream * normalized)
    else:
        tl.store(Out + idx, normalized * gamma)


@triton.jit
def conv_adjoint(U, W, Bias, DV, DB, DC, DP, T, H: tl.constexpr, FP64: tl.constexpr):
    # Each group owns eight heads. Shared B/C gradients enter in ascending order.
    D: tl.constexpr = H * 64
    C: tl.constexpr = H * 96
    token = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    i = tl.arange(0, 128)
    c = tile * 128 + i
    if tile < D // 128:
        grad = tl.load(DV + token * D + c)
    else:
        group = tile % (H // 8)
        grad = tl.full((128,), 0.0, tl.float32)
        for h in tl.static_range(8):
            idx = (token * H + group * 8 + h) * 128 + i
            if tile < (D + H * 16) // 128:
                grad = grad + tl.load(DB + idx)
            else:
                grad = grad + tl.load(DC + idx)
    pre = _conv(U, W, Bias, (token + 3 * (token // T)) * C, c, C, FP64)
    if FP64:
        sig = libdevice.div_rn(tl.full((128,), 1.0, tl.float64), 1.0 + libdevice.exp(-pre))
    else:
        sig = tl.div_rn(tl.full((128,), 1.0, tl.float32), 1.0 + libdevice.exp(-pre))
    tl.store(DP + token * C + c, grad * (sig * (1.0 + pre * (1.0 - sig))))


@triton.jit
def input_adjoint(DP, W, Next, DX, Prev, T, C: tl.constexpr):
    # U has three history entries followed by the actual sequence.
    index = tl.program_id(0).to(tl.int64)
    b = index // (T + 3)
    t = index % (T + 3)
    c = tl.program_id(1) * 128 + tl.arange(0, 128)
    # Contributions from later windows precede all local products. Keep this
    # accumulator in FP32 until it reaches its token owner, including for T<3.
    du = tl.load(Next + (b * C + c) * 3 + t - T, mask=t >= T, other=0.0)
    for k in tl.static_range(4):
        dp = tl.load(DP + ((b * T + t - k) * C + c), mask=(t >= k) & (t < T + k), other=0.0)
        w = tl.load(W + c * 4 + k).to(tl.float32)
        du = du + dp * w
    if t < 3:
        tl.store(Prev + (b * C + c) * 3 + t, du)
    else:
        tl.store(DX + (b * T + t - 3) * C + c, du)


@triton.jit
def conv_weight_rows(U, DP, DG, Rows, T, K, H: tl.constexpr, WIDTH: tl.constexpr):
    # A global chunk contributes one immutable FP32 row per parameter.
    chunk = tl.program_id(0).to(tl.int64)
    b = chunk // K
    t = (chunk % K) * 128 + tl.arange(0, 128)
    col = tl.program_id(1) * 32 + tl.arange(0, 32)
    C: tl.constexpr = H * 96
    D: tl.constexpr = H * 64
    dst = Rows + chunk * WIDTH
    dp = tl.load(DP + (b * T + t[:, None]) * C + col[None, :], mask=t[:, None] < T, other=0.0)
    for tap in tl.static_range(4):
        u = tl.load(
            U + (b * (T + 3) + t[:, None] + tap) * C + col[None, :], mask=t[:, None] < T, other=0.0
        ).to(tl.float32)
        tl.store(dst + col * 4 + tap, tl.sum(dp * u, 0))
    tl.store(dst + 4 * C + col, tl.sum(dp, 0))
    if tl.program_id(1) * 32 < D:
        dg = tl.load(DG + (b * T + t[:, None]) * D + col[None, :], mask=t[:, None] < T, other=0.0)
        tl.store(dst + 5 * C + 3 * H + col, tl.sum(dg, 0))


@triton.jit
def sum_rows(Rows, Total, N, WIDTH: tl.constexpr):
    col = tl.program_id(0) * 128 + tl.arange(0, 128)
    acc = tl.full((128,), 0.0, tl.float32)
    for i in range(N):
        acc = acc + tl.load(Rows + tl.cast(i, tl.int64) * WIDTH + col, mask=col < WIDTH, other=0.0)
    tl.store(Total + col, acc, mask=col < WIDTH)
