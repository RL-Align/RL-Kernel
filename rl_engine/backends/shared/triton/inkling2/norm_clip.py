# SPDX-License-Identifier: Apache-2.0
"""INK-07 QK / relative L2 clip with the INK-12 log scaling fused in.

Per (token, head) row, matching ``inkling_l2_clip`` bit for bit:

    value   = x.float() [* scale[h].float()]
    ss      = tree(value * value)                    (fixed adjacent-pair tree)
    norm    = sqrt_rn(ss)  (ss if ss == 0)
    clipped = bf16(value * min(threshold / (norm + 1e-6), 1))
              (``scalar / tensor`` in PyTorch is ``reciprocal(tensor) * scalar``)
    out     = bf16(clipped.float() * tau[t])         (only with output scale)

``tau`` is either a given FP32 ``[T]`` tensor or computed in the kernel from
per-document positions exactly as ``full_attention_tau``:
``1 + 0.1 * log(max((pos + 1) / 8192, 1))``. Full-attention layers pass
positions for Q and rel; local layers and K pass nothing.

``log_scale_triton`` is the standalone INK-12 multiply for callers that clip
elsewhere.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ._common import LAUNCH_OPTS, add_rn, det_colsum, mul_rn, require_cuda, tree_sum_rows

LOG_SCALING_FLOOR = 8192.0
LOG_SCALING_ALPHA = 0.1
_EPS = tl.constexpr(1e-6)
_BR = 16

# OSCALE modes
_NONE, _TENSOR, _POSITIONS = 0, 1, 2


@triton.jit
def _tau(OS, t, rmask, OSCALE: tl.constexpr):
    if OSCALE == 1:
        tau = tl.load(OS + t, mask=rmask, other=1.0).to(tl.float32)
    else:
        pos = tl.load(OS + t, mask=rmask, other=0).to(tl.int64)
        ratio = tl.math.div_rn((pos + 1).to(tl.float32), 8192.0)
        tau = add_rn(1.0, mul_rn(0.1, libdevice.log(tl.maximum(ratio, 1.0))))
    return tau


@triton.jit
def _clip_fwd_kernel(
    X,
    SCALE,
    OS,
    OUT,
    ROWS,
    NH,
    THRESHOLD,
    HAS_SCALE: tl.constexpr,
    OSCALE: tl.constexpr,
    D: tl.constexpr,
    BR: tl.constexpr,
):
    rows = (tl.program_id(0) * BR + tl.arange(0, BR)).to(tl.int64)
    rmask = rows < ROWS
    dd = tl.arange(0, D)
    offs = rows[:, None] * D + dd[None, :]
    x = tl.load(X + offs, mask=rmask[:, None], other=0.0)
    value = x.to(tl.float32)
    if HAS_SCALE:
        head = rows % NH
        value = mul_rn(
            value,
            tl.load(SCALE + head[:, None] * D + dd[None, :], mask=rmask[:, None], other=0.0),
        )
    ss = tree_sum_rows(mul_rn(value, value), BR, D)
    norm = tl.where(ss > 0, tl.sqrt_rn(ss), ss)
    factor = tl.minimum(tl.math.div_rn(1.0, norm + _EPS) * THRESHOLD, 1.0)
    out = mul_rn(value, factor[:, None]).to(X.dtype.element_ty)
    if OSCALE != 0:
        tau = _tau(OS, rows // NH, rmask, OSCALE)
        out = mul_rn(out, tau[:, None]).to(X.dtype.element_ty)
    tl.store(OUT + offs, out, mask=rmask[:, None])


@triton.jit
def _clip_bwd_kernel(
    X,
    SCALE,
    OS,
    DY,
    DX,
    DSCALE_ROWS,
    ROWS,
    NH,
    THRESHOLD,
    HAS_SCALE: tl.constexpr,
    OSCALE: tl.constexpr,
    D: tl.constexpr,
    BR: tl.constexpr,
):
    rows = (tl.program_id(0) * BR + tl.arange(0, BR)).to(tl.int64)
    rmask = rows < ROWS
    dd = tl.arange(0, D)
    offs = rows[:, None] * D + dd[None, :]
    xf = tl.load(X + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
    value = xf
    if HAS_SCALE:
        head = rows % NH
        s = tl.load(SCALE + head[:, None] * D + dd[None, :], mask=rmask[:, None], other=0.0).to(
            tl.float32
        )
        value = value * s
    ss = tree_sum_rows(mul_rn(value, value), BR, D)
    nonzero = ss > 0
    norm = tl.where(nonzero, tl.sqrt_rn(ss), ss)
    raw = tl.math.div_rn(1.0, norm + _EPS) * THRESHOLD
    factor = tl.minimum(raw, 1.0)
    dc = tl.load(DY + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
    if OSCALE != 0:
        tau = _tau(OS, rows // NH, rmask, OSCALE)
        dc = (dc * tau[:, None]).to(X.dtype.element_ty).to(tl.float32)
    dvalue = dc * factor[:, None]
    active = (raw <= 1.0) & nonzero
    dfactor = tl.sum(mul_rn(dc, value), axis=1)
    safe_norm = tl.where(nonzero, norm, 1.0)
    coef = tl.where(active, -dfactor * raw / (norm + _EPS) / safe_norm, 0.0)
    dvalue = add_rn(dvalue, mul_rn(coef[:, None], value))
    if HAS_SCALE:
        tl.store(DSCALE_ROWS + offs, dvalue * xf, mask=rmask[:, None])
        dvalue = dvalue * s
    tl.store(DX + offs, dvalue.to(DX.dtype.element_ty), mask=rmask[:, None])


@triton.jit
def _log_scale_kernel(X, POS, OUT, NUMEL, INNER, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < NUMEL
    t = offs // INNER
    tau = _tau(POS, t, mask, 2)
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT + offs, mul_rn(x, tau).to(OUT.dtype.element_ty), mask=mask)


def _oscale_mode(output_scale, positions) -> tuple[int, torch.Tensor | None]:
    if output_scale is not None and positions is not None:
        raise ValueError("pass output_scale or positions, not both")
    if output_scale is not None:
        return _TENSOR, output_scale.contiguous()
    if positions is not None:
        return _POSITIONS, positions.contiguous()
    return _NONE, None


class _ClipFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, os_tensor, mode, threshold):  # type: ignore[override]
        tokens, heads, dim = x.shape
        rows = tokens * heads
        out = torch.empty_like(x)
        dummy = x
        if rows:
            _clip_fwd_kernel[(triton.cdiv(rows, _BR),)](
                x,
                scale if scale is not None else dummy,
                os_tensor if os_tensor is not None else dummy,
                out,
                rows,
                heads,
                float(threshold),
                HAS_SCALE=scale is not None,
                OSCALE=mode,
                D=dim,
                BR=_BR,
                num_warps=4,
                **LAUNCH_OPTS,
            )
        ctx.save_for_backward(x, scale, os_tensor)
        ctx.mode = mode
        ctx.threshold = threshold
        return out

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]
        x, scale, os_tensor = ctx.saved_tensors
        tokens, heads, dim = x.shape
        rows = tokens * heads
        dx = torch.empty_like(x)
        has_scale = scale is not None
        dscale_rows = (
            torch.empty((rows, dim), device=x.device, dtype=torch.float32) if has_scale else x
        )
        if rows:
            _clip_bwd_kernel[(triton.cdiv(rows, _BR),)](
                x,
                scale if has_scale else x,
                os_tensor if os_tensor is not None else x,
                grad_out.contiguous(),
                dx,
                dscale_rows,
                rows,
                heads,
                float(ctx.threshold),
                HAS_SCALE=has_scale,
                OSCALE=ctx.mode,
                D=dim,
                BR=_BR,
                num_warps=4,
                **LAUNCH_OPTS,
            )
        dscale = None
        if has_scale and ctx.needs_input_grad[1]:
            if rows:
                dscale = det_colsum(dscale_rows.view(tokens, heads * dim))
            else:
                dscale = torch.zeros((heads * dim,), device=x.device, dtype=torch.float32)
            dscale = dscale.view(heads, dim).to(scale.dtype)
        return dx, dscale, None, None, None


def l2_clip_triton(
    x: torch.Tensor,
    *,
    threshold: float,
    scale: torch.Tensor | None = None,
    output_scale: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable fused L2 clip (+ optional tau) on ``[T, H, D]``.

    ``D`` must be a power of two (128 for Q/K, 16 for rel). ``output_scale``
    (FP32 ``[T]``) and ``positions`` (int ``[T]``) are mutually exclusive and
    receive no gradient.
    """
    require_cuda(x)
    dim = x.shape[-1]
    if dim & (dim - 1):
        raise ValueError("L2 clip Triton path requires a power-of-two head dim")
    mode, os_tensor = _oscale_mode(output_scale, positions)
    return _ClipFunction.apply(
        x.contiguous(),
        scale.contiguous() if scale is not None else None,
        os_tensor,
        mode,
        threshold,
    )


class _LogScaleFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, positions):  # type: ignore[override]
        out = torch.empty_like(x)
        numel = x.numel()
        if numel:
            block = 1024
            _log_scale_kernel[(triton.cdiv(numel, block),)](
                x,
                positions,
                out,
                numel,
                numel // x.shape[0],
                BLOCK=block,
                num_warps=4,
                **LAUNCH_OPTS,
            )
        ctx.save_for_backward(positions)
        return out

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]
        (positions,) = ctx.saved_tensors
        grad = grad_out.contiguous()
        out = torch.empty_like(grad)
        numel = grad.numel()
        if numel:
            block = 1024
            _log_scale_kernel[(triton.cdiv(numel, block),)](
                grad,
                positions,
                out,
                numel,
                numel // grad.shape[0],
                BLOCK=block,
                num_warps=4,
                **LAUNCH_OPTS,
            )
        return out, None


def log_scale_triton(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """``bf16(x.float() * tau(positions)[t])`` for ``[T, ...]`` x; differentiable."""
    require_cuda(x, positions)
    return _LogScaleFunction.apply(x.contiguous(), positions.contiguous())
