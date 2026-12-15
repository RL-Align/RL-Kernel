# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Vidu S3 sandwich RMSNorm and its AdaLN forms (RFC #1015 rows 15-16).

On a ``[T, H]`` bf16 stream, with fp32 statistics and ``eps = 1e-6``:

* ``rms_norm(x)``                          ``n = bf16(x32 * rstd)``         (row 16)
* ``modulate(x, table, idx, c)``           ``n(x) * table[idx, c]``         (row 15)
* ``gated_residual(r, y, table, idx, c)``  ``r + n(y) * table[idx, c]``

``order="pro"`` is the MoE backbones' ``x32 * rsqrt(x32.square().mean(-1) + eps)``,
``order="mini"`` the dense backbones' ``F.rms_norm(x32)``. ``table`` is a ``[R, 4, H]``
AdaLN table (bf16, or fp32 holding bf16 values so that its gradient stays fp32) and
``idx`` names the table row of every token, so differently modulated streams
(video steps, audio, caption) can be packed into one call.

Reuse (RFC #420 rule: reuse what is batch-invariant)
----------------------------------------------------
The forward is the released PyTorch expressions themselves (the norm, the bf16
products and the residual add), so it is bitwise the release by construction; its
eager kernels are batch-, position- and packing-invariant at Vidu geometry (measured
by the row 16 gate, which keeps checking it).

Backward, by order:

* ``"mini"``: eager autograd of ``F.rms_norm`` is batch-invariant (measured), so
  ``dx`` / ``dy`` are eager autograd's.
* ``"pro"``: eager autograd of ``x32 * rsqrt(x32.square().mean(-1) + eps)`` is *not*
  batch-invariant (its ``dx`` changes with the number of rows), so the norm's
  backward is a row-local Triton kernel (:class:`_ProNormFn`). The products and the
  residual add keep eager's backward.

The table gradient is never reused. Eager autograd of a gathered
table row sums bf16-rounded per-token products into a bf16 gradient (about 10x the
error of an fp32 sum, see the gate). Here the per-token products ``g * n`` are
formed exactly in fp32 and summed per table row by
:func:`~._segment_fold.segment_sum`: a left fold in ascending token order, so the
gradient is deterministic and a segment's sum does not depend on what else is packed
into the launch.
"""

from __future__ import annotations

from typing import Literal

import torch
import triton
import triton.language as tl
from torch import Tensor

from rl_engine.backends.cuda.vidu_s3._segment_fold import KERNEL_ID as FOLD_KERNEL_ID
from rl_engine.backends.cuda.vidu_s3._segment_fold import segment_sum
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.vidu_s3 import ops as golden

NormOrder = Literal["pro", "mini"]
EPS = 1e-6
BF = torch.bfloat16
STATS_CONTRACT = {
    "pro": "torch.eager: x32.square().mean(-1) (generic reduce)",
    "mini": "torch.eager: F.rms_norm(x32) (fused layer-norm kernel)",
}
BACKWARD_IMPL = {
    "pro": "rowlocal_triton_dx_fp32_products_segment_leftfold_dtable",
    "mini": "eager_dx_fp32_products_segment_leftfold_dtable",
}
PRO_DX_KERNEL_ID = "rl_engine.backends.cuda.vidu_s3.sandwich_norm._pro_dx_kernel"


def order_for(rmsnorm_weight_in_fp32: bool) -> NormOrder:
    """Mini backbones use ``F.rms_norm`` (fused order), Pro the manual ``square().mean()``."""
    return "mini" if rmsnorm_weight_in_fp32 else "pro"


@triton.jit
def _pro_dx_kernel(G, X, RSTD, DX, H, BLOCK: tl.constexpr):
    """``dx = rstd * g - x * (rstd^3 * sum(g * x) / H)`` for one row, fp32, one rounding."""
    r = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < H
    g = tl.load(G + r * H + offs, mask=m, other=0.0).to(tl.float32)
    x = tl.load(X + r * H + offs, mask=m, other=0.0).to(tl.float32)
    rstd = tl.load(RSTD + r)
    dot = tl.sum(g * x, axis=0)
    coef = ((rstd * rstd) * rstd) * dot / H
    tl.store(DX + r * H + offs, (rstd * g - x * coef).to(DX.dtype.element_ty), mask=m)


class _ProNormFn(torch.autograd.Function):
    """Pro norm: the released eager forward, a row-local backward.

    Eager autograd of ``x32 * rsqrt(x32.square().mean(-1) + eps)`` is not
    batch-invariant: its ``dx`` changes with the number of rows (the row 16 gate
    measures it). The backward here is one program per row with a compile-time
    reduction shape (fixed ``BLOCK`` and warp count), so a row's ``dx`` depends on that
    row only.
    """

    @staticmethod
    def forward(ctx, x):
        x32 = x.float()
        rstd = torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + EPS)  # released order
        ctx.save_for_backward(x, rstd)
        return (x32 * rstd).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        x, rstd = ctx.saved_tensors
        hidden = x.shape[-1]
        x2 = x.contiguous().view(-1, hidden)
        g2 = grad.contiguous().view(-1, hidden)
        dx = torch.empty_like(x2)
        if x2.shape[0]:
            _pro_dx_kernel[(x2.shape[0],)](
                g2,
                x2,
                rstd.contiguous(),
                dx,
                hidden,
                triton.next_power_of_2(hidden),
                num_warps=8,
                enable_fp_fusion=False,
            )
        record_backward(
            "vidu_s3_sandwich_norm",
            kernel_id=PRO_DX_KERNEL_ID,
            impl=BACKWARD_IMPL["pro"],
            family="triton",
        )
        return dx.view(x.shape)


def _norm(x: Tensor, order: NormOrder) -> Tensor:
    if order == "mini":
        return golden.rms_norm(x, None, eps=EPS, weight_in_fp32=True)
    if order == "pro":
        return _ProNormFn.apply(x)
    raise ValueError(f"order must be 'pro' or 'mini', got {order!r}")


class _TableScaleFn(torch.autograd.Function):
    """``n * bf16(table[idx, comp])`` with eager ``d_n`` and a fixed-order table gradient."""

    @staticmethod
    def forward(ctx, n, table, index, comp):
        rows = table[:, comp]
        scale = rows[index].to(BF)
        ctx.save_for_backward(n, table, index if isinstance(index, Tensor) else None)
        ctx.index_int = None if isinstance(index, Tensor) else index
        ctx.comp = comp
        return n * scale

    @staticmethod
    def backward(ctx, grad):
        n, table, index_t = ctx.saved_tensors
        index = index_t if index_t is not None else ctx.index_int
        rows = table[:, ctx.comp]
        d_n = d_table = None
        if ctx.needs_input_grad[0]:
            scale = rows[index].to(BF)
            d_n = grad * scale  # eager's mul backward (bf16)
        if ctx.needs_input_grad[1]:
            hidden = n.shape[-1]
            prod = grad.reshape(-1, hidden).float() * n.reshape(-1, hidden).float()  # exact
            d_table = torch.zeros(table.shape, device=table.device, dtype=torch.float32)
            segment_sum(prod, index, table.shape[0], out=d_table[:, ctx.comp])
            if table.dtype != torch.float32:
                d_table = d_table.to(table.dtype)
            record_backward(
                "vidu_s3_sandwich_norm",
                kernel_id=FOLD_KERNEL_ID,
                impl="fp32_products_segment_leftfold_dtable",
                family="triton",
            )
        return d_n, d_table, None, None


def _check_stream(x: Tensor, name: str) -> None:
    if x.dtype != BF:
        raise TypeError(f"{name} must be bf16 (the released activation dtype), got {x.dtype}")
    if x.dim() < 1 or x.shape[-1] == 0:
        raise ValueError(f"{name} must have a non-empty hidden dimension")


def _check_table(table: Tensor, x: Tensor, comp: int) -> None:
    hidden = x.shape[-1]
    if table.dim() != 3 or table.shape[1] != 4 or table.shape[2] != hidden:
        raise ValueError(f"AdaLN table must be [R, 4, {hidden}], got {tuple(table.shape)}")
    if table.dtype not in (BF, torch.float32):
        raise TypeError("AdaLN table must be bf16 or fp32 (holding bf16 values)")
    if table.device != x.device:
        raise ValueError("AdaLN table must be on the stream's device")
    if comp not in range(4):
        raise ValueError(f"comp must be 0..3 (scale, gate, mlp_scale, mlp_gate), got {comp}")


def _index(index: int | Tensor, x: Tensor, table_rows: int, check_range: bool) -> int | Tensor:
    tokens = x.numel() // x.shape[-1]
    if isinstance(index, int):
        if not 0 <= index < table_rows:
            raise IndexError(f"table row {index} out of range [0, {table_rows})")
        return index
    if index.dtype not in (torch.int32, torch.int64) or index.dim() != 1:
        raise TypeError("index must be an int or a 1-D int32/int64 tensor")
    if x.dim() != 2:
        raise ValueError("a per-token index needs a [T, H] stream")
    if index.shape[0] != tokens:
        raise ValueError(f"index has {index.shape[0]} entries for {tokens} tokens")
    if index.device != x.device:
        raise ValueError("index must be on the stream's device")
    if check_range and tokens:
        lo, hi = int(index.min()), int(index.max())
        if lo < 0 or hi >= table_rows:
            raise IndexError(f"index values [{lo}, {hi}] out of range [0, {table_rows})")
    return index.to(torch.int64)


def rms_norm(x: Tensor, *, order: NormOrder) -> Tensor:
    """Non-affine sandwich RMSNorm ``bf16(x32 * rsqrt(mean(x32^2) + 1e-6))`` (row 16)."""
    _check_stream(x, "x")
    return _norm(x, order)


def modulate(
    x: Tensor,
    table: Tensor,
    index: int | Tensor,
    comp: int,
    *,
    order: NormOrder,
    check_range: bool = True,
) -> Tensor:
    """``norm(x) * table[index, comp]`` (``comp`` 0: attention scale, 2: MLP scale)."""
    _check_stream(x, "x")
    _check_table(table, x, comp)
    idx = _index(index, x, table.shape[0], check_range)
    return _TableScaleFn.apply(_norm(x, order), table, idx, comp)


def gated_residual(
    residual: Tensor,
    y: Tensor,
    table: Tensor,
    index: int | Tensor,
    comp: int,
    *,
    order: NormOrder,
    check_range: bool = True,
) -> Tensor:
    """Sandwich residual ``residual + norm(y) * table[index, comp]`` (``comp`` 1 or 3)."""
    _check_stream(y, "y")
    _check_stream(residual, "residual")
    if residual.shape != y.shape:
        raise ValueError(f"residual {tuple(residual.shape)} and y {tuple(y.shape)} differ")
    _check_table(table, y, comp)
    idx = _index(index, y, table.shape[0], check_range)
    return residual + _TableScaleFn.apply(_norm(y, order), table, idx, comp)


def contract(order: NormOrder) -> dict[str, str]:
    """Provenance of the strict sandwich norm for evidence JSON."""
    return {
        "forward": "torch.eager (released expressions)",
        "statistics": STATS_CONTRACT[order],
        "backward": BACKWARD_IMPL[order],
    }
