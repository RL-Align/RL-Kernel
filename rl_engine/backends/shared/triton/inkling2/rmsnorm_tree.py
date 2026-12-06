# SPDX-License-Identifier: Apache-2.0
"""Fixed-tree RMSNorm, the norm contract used by the fused INK-56 kernels.

    y = cast((x * rsqrt(tree(x * x) * fp32(1 / H) + eps)) [* weight])

``tree`` is the adjacent-pair tree of ``fixed_sum_last`` (main + tail lanes,
see ``attn_res``). This is bit-identical to ``inkling_rmsnorm_tree_reference``
(the CPU formula of ``inkling_rmsnorm``) on every device. It is NOT
bit-identical to ``rmsnorm_triton``, whose ``tl.sum`` order depends on the
register layout. Rows are independent; the weight gradient reduces fixed
token chunks in order (no atomics).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ._common import LAUNCH_OPTS, add_rn, det_colsum, mul_rn, require_cuda
from .attn_res import inv_hidden, lane_split, row_tree


@triton.jit
def load_row_tile(ptr, rows, rmask, H, M: tl.constexpr, TL: tl.constexpr):
    cm = tl.arange(0, M)
    xm = tl.load(ptr + rows[:, None] * H + cm[None, :], mask=rmask[:, None], other=0.0)
    xm = xm.to(tl.float32)
    if TL > 0:
        ct = M + tl.arange(0, TL)
        m2 = rmask[:, None] & (ct < H)[None, :]
        xt = tl.load(ptr + rows[:, None] * H + ct[None, :], mask=m2, other=0.0).to(tl.float32)
    else:
        xt = xm
    return xm, xt


@triton.jit
def store_row_tile(ptr, xm, xt, rows, rmask, H, M: tl.constexpr, TL: tl.constexpr):
    cm = tl.arange(0, M)
    tl.store(
        ptr + rows[:, None] * H + cm[None, :], xm.to(ptr.dtype.element_ty), mask=rmask[:, None]
    )
    if TL > 0:
        ct = M + tl.arange(0, TL)
        tl.store(
            ptr + rows[:, None] * H + ct[None, :],
            xt.to(ptr.dtype.element_ty),
            mask=rmask[:, None] & (ct < H)[None, :],
        )


@triton.jit
def _rms_fwd_kernel(
    X, W, Y, R, ROWS, H, INV_H, EPS,
    HAS_W: tl.constexpr, BR: tl.constexpr, M: tl.constexpr, TL: tl.constexpr,
):  # fmt: skip
    rows = (tl.program_id(0) * BR + tl.arange(0, BR)).to(tl.int64)
    rmask = rows < ROWS
    xm, xt = load_row_tile(X, rows, rmask, H, M, TL)
    r = libdevice.rsqrt(
        add_rn(mul_rn(row_tree(mul_rn(xm, xm), mul_rn(xt, xt), BR, M, TL), INV_H), EPS)
    )
    ym = mul_rn(xm, r[:, None])
    yt = mul_rn(xt, r[:, None])
    if HAS_W:
        one = tl.zeros([BR], dtype=tl.int64)
        wm, wt = load_row_tile(W, one, rmask, H, M, TL)
        ym = mul_rn(ym, wm)
        yt = mul_rn(yt, wt)
    store_row_tile(Y, ym, yt, rows, rmask, H, M, TL)
    tl.store(R + rows, r, mask=rmask)


@triton.jit
def _rms_bwd_kernel(
    X, W, R, DY, DX, DWROWS, ROWS, H, INV_H,
    HAS_W: tl.constexpr, BR: tl.constexpr, M: tl.constexpr, TL: tl.constexpr,
):  # fmt: skip
    rows = (tl.program_id(0) * BR + tl.arange(0, BR)).to(tl.int64)
    rmask = rows < ROWS
    xm, xt = load_row_tile(X, rows, rmask, H, M, TL)
    dym, dyt = load_row_tile(DY, rows, rmask, H, M, TL)
    r = tl.load(R + rows, mask=rmask, other=0.0)
    gm = dym
    gt = dyt
    if HAS_W:
        one = tl.zeros([BR], dtype=tl.int64)
        wm, wt = load_row_tile(W, one, rmask, H, M, TL)
        gm = dym * wm
        gt = dyt * wt
        store_row_tile(DWROWS, dym * xm * r[:, None], dyt * xt * r[:, None], rows, rmask, H, M, TL)
    s = tl.sum(mul_rn(gm, xm), axis=1)
    if TL > 0:
        s = s + tl.sum(mul_rn(gt, xt), axis=1)
    coef = r * r * r * s * INV_H
    store_row_tile(
        DX,
        add_rn(mul_rn(r[:, None], gm), -mul_rn(xm, coef[:, None])),
        add_rn(mul_rn(r[:, None], gt), -mul_rn(xt, coef[:, None])),
        rows,
        rmask,
        H,
        M,
        TL,
    )


def row_config(hidden: int) -> dict:
    main, tail = lane_split(hidden)
    lanes = main + tail
    br = max(1, min(16, 2048 // lanes))
    return {"BR": br, "M": main, "TL": tail, "num_warps": 8 if br * lanes > 1024 else 4}


class _RmsFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, out_dtype):  # type: ignore[override]
        hidden = x.shape[-1]
        rows2 = x.reshape(-1, hidden)
        n = rows2.shape[0]
        y = torch.empty((n, hidden), device=x.device, dtype=out_dtype)
        r = torch.empty((n,), device=x.device, dtype=torch.float32)
        if n:
            cfg = row_config(hidden)
            _rms_fwd_kernel[(triton.cdiv(n, cfg["BR"]),)](
                rows2, weight if weight is not None else rows2, y, r, n, hidden,
                inv_hidden(hidden), float(eps), HAS_W=weight is not None, **cfg, **LAUNCH_OPTS,
            )  # fmt: skip
        ctx.save_for_backward(rows2, weight, r)
        ctx.shape = x.shape
        return y.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]
        rows2, weight, r = ctx.saved_tensors
        hidden = rows2.shape[-1]
        n = rows2.shape[0]
        dy = grad_out.reshape(n, hidden).contiguous()
        dx = torch.empty_like(rows2)
        dw_rows = (
            torch.empty((n, hidden), device=rows2.device, dtype=torch.float32)
            if weight is not None
            else dx
        )
        if n:
            cfg = row_config(hidden)
            _rms_bwd_kernel[(triton.cdiv(n, cfg["BR"]),)](
                rows2, weight if weight is not None else rows2, r, dy, dx, dw_rows, n, hidden,
                inv_hidden(hidden), HAS_W=weight is not None, **cfg, **LAUNCH_OPTS,
            )  # fmt: skip
        dw = None
        if weight is not None and ctx.needs_input_grad[1]:
            dw = (det_colsum(dw_rows) if n else dw_rows.new_zeros((hidden,))).to(weight.dtype)
        return dx.view(ctx.shape), dw, None, None


def rmsnorm_tree_triton(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    *,
    eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Differentiable fixed-tree RMSNorm over the last axis; BF16/FP32 in, ``out_dtype`` out."""
    require_cuda(x)
    w = weight.contiguous() if weight is not None else None
    return _RmsFunction.apply(x.contiguous(), w, eps, out_dtype)
