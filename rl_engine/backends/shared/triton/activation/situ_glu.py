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
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

__all__ = ["situ_glu_fwd_triton", "situ_glu_bwd_triton", "BLOCK"]

#: Column tile of the backward / dw reduction. Part of the frozen reduction order.
BLOCK = 1024
_FWD_BLOCK = 1024


@triton.jit
def _situ_terms(g, u, beta, lb, HAS_LB: tl.constexpr):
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
def _situ_fwd_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    I,
    beta,
    lb,
    HAS_W: tl.constexpr,
    HAS_LB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < I
    xr = x_ptr + row * 2 * I
    g = tl.load(xr + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(xr + I + cols, mask=mask, other=0.0).to(tl.float32)
    _tg, _s, p, uu, _tu = _situ_terms(g, u, beta, lb, HAS_LB)
    o = p * uu
    if HAS_W:
        o = o * tl.load(w_ptr + row)
    tl.store(out_ptr + row * I + cols, o.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _situ_bwd_kernel(
    x_ptr,
    w_ptr,
    dout_ptr,
    dx_ptr,
    dw_ptr,
    I,
    beta,
    lb,
    HAS_W: tl.constexpr,
    HAS_LB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    xr = x_ptr + row * 2 * I
    dxr = dx_ptr + row * 2 * I
    dor = dout_ptr + row * I
    if HAS_W:
        wr = tl.load(w_ptr + row)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for c0 in range(0, I, BLOCK):
        cols = c0 + tl.arange(0, BLOCK)
        mask = cols < I
        g = tl.load(xr + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(xr + I + cols, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(dor + cols, mask=mask, other=0.0).to(tl.float32)
        tg, s, p, uu, tu = _situ_terms(g, u, beta, lb, HAS_LB)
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
        tl.store(dxr + I + cols, du.to(dx_ptr.dtype.element_ty), mask=mask)
        if HAS_W:
            acc += tl.where(mask, d * p * uu, 0.0)
    if HAS_W:
        tl.store(dw_ptr + row, tl.sum(acc, axis=0))


def _cfg(linear_beta: float | None) -> tuple[float, bool]:
    return (1.0, False) if linear_beta is None else (float(linear_beta), True)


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
    lb, has_lb = _cfg(linear_beta)
    grid = (rows, triton.cdiv(inter, _FWD_BLOCK))
    _situ_fwd_kernel[grid](
        x,
        w if w is not None else x,
        out,
        inter,
        float(beta),
        lb,
        HAS_W=w is not None,
        HAS_LB=has_lb,
        BLOCK=_FWD_BLOCK,
        num_warps=4,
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
    lb, has_lb = _cfg(linear_beta)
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
