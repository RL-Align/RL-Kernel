# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict Triton SiTU-GLU, numeric profile ``situ-glu-triton-v1`` (Kimi-K3.1, RFC #924 item 23).

``out[r, c] = beta * tanh(g / beta) * sigmoid(g) * up(u) * w[r]`` with ``g = x[r, :I]``,
``u = x[r, I:]``, ``up(u) = lb * tanh(u / lb)`` (or ``u`` without a linear beta) and an
optional FP32 per-row weight ``w``.

Frozen arithmetic: FP32, strictly left to right, ``tl.div_rn`` for every division, libdevice
``tanh`` / ``exp`` (accurate, no fast math), launched with ``enable_fp_fusion=False`` so no
multiply-add is contracted::

    a = beta * tanh(g / beta);  s = 1 / (1 + exp(-g));  p = a * s
    U = lb * tanh(u / lb)  (or u);  out = p * U;  out = out * w
    omt = 1 - tg * tg;  dpdg = omt * s + p * (1 - s)
    dg = ((dout * w) * U) * dpdg;  du = ((dout * w) * p) * (1 - tu * tu)
    dw[r] = sum_c ((dout * p) * U)

The dw reduction is one program per row: a ``[BLOCK]`` FP32 accumulator ``acc += term`` over
column tiles ``c0 = 0, BLOCK, 2 * BLOCK, ...`` (masked lanes contribute 0), then a single
``tl.sum(acc)``. BLOCK is fixed, so the order is independent of the batch; no atomics. The
tree inside ``tl.sum`` differs from the CUDA profile, which is why the profiles are distinct.

Implementation: the library ``tanh`` / ``div_rn`` are branchy, which makes the forward
instruction-bound. The forward uses ``_situ_terms``, which returns the same bits with branch-free
arithmetic (the MUFU / FMA sequences of the library routines, shared with the CUDA profile and
checked against them on all 2^32 inputs; a power-of-two beta is a multiply by its exact
reciprocal). Any element outside the ranges where the shortcuts are exact (denormals, huge
values, zeros, NaN / inf) is recomputed with the library formulation by the same program. The
backward keeps the library formulation (its latency-bound one-program-per-row loop did not gain,
and regressed for few rows).
"""

from __future__ import annotations

import math
import struct

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

__all__ = ["situ_glu_fwd_triton", "situ_glu_bwd_triton", "BLOCK"]

#: Column tile of the backward / dw reduction. Part of the frozen reduction order.
BLOCK = 1024
_FWD_BLOCK = 512
_FWD_WARPS = 2

_C3 = tl.constexpr(struct.unpack("<f", struct.pack("<I", 0x3C80F082))[0])
_RECIP_MAX = tl.constexpr(2.0**100)


@triton.jit
def _ex2(x):
    return tl.inline_asm_elementwise(
        "ex2.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _rcp(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _tanh_exact(x):
    """Bitwise ``libdevice.tanh`` for every float (tanhf = big branch for |x| >= 0.6)."""
    t = tl.abs(x)
    e = _ex2(t * 2.8853900432586669922)
    rc = _rcp(e + 1.0)
    ra = tl.fma(rc, -2.0, 1.0)
    big = (ra.to(tl.uint32, bitcast=True) | (x.to(tl.uint32, bitcast=True) & 0x80000000)).to(
        tl.float32, bitcast=True
    )
    x2 = x * x
    p = tl.fma(x2, _C3, -0.052303962409496307373)
    p = tl.fma(x2, p, 0.1331529766321182251)
    p = tl.fma(x2, p, -0.33332768082618713379)
    p = tl.fma(x2, p, 0.0)
    small = tl.fma(p, x, x)
    return tl.where(t >= 0.60000002384185791016, big, small)


@triton.jit
def _recip_fast(y):
    """``1 / y`` (div_rn) for 1 <= y < 2^100."""
    r1 = _rcp(y)
    e = tl.fma(-y, r1, 1.0)
    r = tl.fma(r1, e, r1)
    res = tl.fma(-y, r, 1.0)
    return tl.fma(r, res, r)


@triton.jit
def _div_fast(x, d, r1):
    """``x / d`` (div_rn) for 2^-40 <= |x| <= 2^40 and 2^-20 <= d <= 2^20 (r1 = rcp(d))."""
    e = tl.fma(r1, -d, 1.0)
    r = tl.fma(r1, e, r1)
    q0 = x * r
    res = tl.fma(q0, -d, x)
    return tl.fma(r, res, q0)


@triton.jit
def _in_range(x, lo, hi):
    a = tl.abs(x)
    return (a >= lo) & (a <= hi)


@triton.jit
def _situ_terms_ref(g, u, beta, lb, HAS_LB: tl.constexpr):
    one = tl.full(g.shape, 1.0, tl.float32)
    tg = libdevice.tanh(tl.div_rn(g, beta))
    a = beta * tg
    s = tl.div_rn(one, 1.0 + libdevice.exp(-g))
    p = a * s
    if HAS_LB:
        tu = libdevice.tanh(tl.div_rn(u, lb))
        uu = lb * tu
    else:
        tu = tl.zeros_like(u)
        uu = u
    return tg, s, p, uu, tu


@triton.jit
def _situ_terms(
    g, u, beta, beta_inv, lb, bd_lo, bd_hi, ld_lo, ld_hi, P2: tl.constexpr, HAS_LB: tl.constexpr
):
    ok = tl.full(g.shape, 1, tl.int1)
    if P2:
        xg = g * beta_inv
        # div_rn flushes subnormal operands and results: the multiply matches it only when both
        # g and g / beta are normal (bd_lo = 2^-126 * max(1, beta)) or g is zero
        ok = ok & ((tl.abs(g) >= bd_lo) | (g == 0.0))
    else:
        r1 = _rcp(tl.full((1,), 1.0, tl.float32) * beta)
        xg = _div_fast(g, beta, r1)
        ok = ok & _in_range(g, bd_lo, bd_hi)
    tg = _tanh_exact(xg)
    a = beta * tg
    y = 1.0 + libdevice.exp(-g)
    ok = ok & (y < _RECIP_MAX)
    s = _recip_fast(y)
    p = a * s
    if HAS_LB:
        r1l = _rcp(tl.full((1,), 1.0, tl.float32) * lb)
        tu = _tanh_exact(_div_fast(u, lb, r1l))
        ok = ok & _in_range(u, ld_lo, ld_hi)
        uu = lb * tu
    else:
        tu = tl.zeros_like(u)
        uu = u
    if tl.max(ok.to(tl.int32) ^ 1, axis=0) != 0:
        rtg, rs, rp, ruu, rtu = _situ_terms_ref(g, u, beta, lb, HAS_LB)
        tg = tl.where(ok, tg, rtg)
        s = tl.where(ok, s, rs)
        p = tl.where(ok, p, rp)
        uu = tl.where(ok, uu, ruu)
        tu = tl.where(ok, tu, rtu)
    return tg, s, p, uu, tu


@triton.jit
def _situ_fwd_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    INTER,
    beta,
    beta_inv,
    lb,
    bd_lo,
    bd_hi,
    ld_lo,
    ld_hi,
    HAS_W: tl.constexpr,
    HAS_LB: tl.constexpr,
    P2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < INTER
    xr = x_ptr + row * 2 * INTER
    g = tl.load(xr + cols, mask=mask, other=1.0).to(tl.float32)
    u = tl.load(xr + INTER + cols, mask=mask, other=1.0).to(tl.float32)
    _tg, _s, p, uu, _tu = _situ_terms(
        g, u, beta, beta_inv, lb, bd_lo, bd_hi, ld_lo, ld_hi, P2, HAS_LB
    )
    o = p * uu
    if HAS_W:
        o = o * tl.load(w_ptr + row)
    tl.store(out_ptr + row * INTER + cols, o.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _situ_bwd_kernel(
    x_ptr,
    w_ptr,
    dout_ptr,
    dx_ptr,
    dw_ptr,
    INTER,
    beta,
    lb,
    HAS_W: tl.constexpr,
    HAS_LB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    xr = x_ptr + row * 2 * INTER
    dxr = dx_ptr + row * 2 * INTER
    dor = dout_ptr + row * INTER
    if HAS_W:
        wr = tl.load(w_ptr + row)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for c0 in range(0, INTER, BLOCK):
        cols = c0 + tl.arange(0, BLOCK)
        mask = cols < INTER
        g = tl.load(xr + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(xr + INTER + cols, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(dor + cols, mask=mask, other=0.0).to(tl.float32)
        tg, s, p, uu, tu = _situ_terms_ref(g, u, beta, lb, HAS_LB)
        omt = 1.0 - tg * tg
        dpdg = omt * s + p * (1.0 - s)
        if HAS_W:
            dwt = d * wr
        else:
            dwt = d
        dg = dwt * uu * dpdg
        du = dwt * p
        if HAS_LB:
            du = du * (1.0 - tu * tu)
        tl.store(dxr + cols, dg.to(dx_ptr.dtype.element_ty), mask=mask)
        tl.store(dxr + INTER + cols, du.to(dx_ptr.dtype.element_ty), mask=mask)
        if HAS_W:
            acc += tl.where(mask, d * p * uu, 0.0)
    if HAS_W:
        tl.store(dw_ptr + row, tl.sum(acc, axis=0))


def _cfg(
    beta: float, linear_beta: float | None
) -> tuple[float, bool, float, bool, float, float, float, float]:
    """Host constants: (lb, has_lb, beta_inv, beta_p2, ranges of the fast divisions)."""
    lb, has_lb = (1.0, False) if linear_beta is None else (float(linear_beta), True)
    b32 = float(np.float32(beta))
    m, e = math.frexp(b32)
    p2 = m == 0.5 and -99 <= e - 1 <= 99
    beta_inv = math.ldexp(1.0, 1 - e) if p2 else 1.0

    def rng(d: float) -> tuple[float, float]:
        d32 = float(np.float32(d))
        if 2.0**-20 <= d32 <= 2.0**20:
            return 2.0**-40, 2.0**40
        return math.inf, 0.0

    bd_lo, bd_hi = rng(b32)
    if p2:
        bd_lo, bd_hi = math.ldexp(1.0, -126 + max(0, e - 1)), math.inf
    ld_lo, ld_hi = rng(lb)
    return lb, has_lb, beta_inv, p2, bd_lo, bd_hi, ld_lo, ld_hi


def situ_glu_fwd_triton(
    x: torch.Tensor,
    w: torch.Tensor | None,
    beta: float,
    linear_beta: float | None,
    out: torch.Tensor,
) -> None:
    """Forward into the preallocated ``out`` ([..., I], x's dtype)."""
    two_i = x.shape[-1]
    inter = two_i // 2
    rows = x.numel() // two_i
    if rows == 0:
        return
    lb, has_lb, beta_inv, p2, bd_lo, bd_hi, ld_lo, ld_hi = _cfg(beta, linear_beta)
    grid = (rows, triton.cdiv(inter, _FWD_BLOCK))
    with torch.cuda.device(x.device):
        _situ_fwd_kernel[grid](
            x,
            w if w is not None else x,
            out,
            inter,
            float(beta),
            beta_inv,
            lb,
            bd_lo,
            bd_hi,
            ld_lo,
            ld_hi,
            HAS_W=w is not None,
            HAS_LB=has_lb,
            P2=p2,
            BLOCK=_FWD_BLOCK,
            num_warps=_FWD_WARPS,
            enable_fp_fusion=False,
        )


def situ_glu_bwd_triton(
    x: torch.Tensor,
    w: torch.Tensor | None,
    dout: torch.Tensor,
    beta: float,
    linear_beta: float | None,
    dx: torch.Tensor,
    dw: torch.Tensor | None,
) -> None:
    """Backward into the preallocated ``dx`` (x's dtype) and ``dw`` (FP32 [rows], with ``w``)."""
    two_i = x.shape[-1]
    inter = two_i // 2
    rows = x.numel() // two_i
    if rows == 0:
        return
    lb, has_lb = (1.0, False) if linear_beta is None else (float(linear_beta), True)
    with torch.cuda.device(x.device):
        _situ_bwd_kernel[(rows,)](
            x,
            w if w is not None else x,
            dout,
            dx,
            dw if dw is not None else x,
            inter,
            float(beta),
            lb,
            HAS_W=w is not None,
            HAS_LB=has_lb,
            BLOCK=BLOCK,
            num_warps=4,
            enable_fp_fusion=False,
        )
