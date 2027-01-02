# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Triton port of the Gated DeltaNet gated RMSNorm (RFC #954 row 22).

Implements the contract of ``rl_engine.backends.cuda.norm.gated_rmsnorm``:
``y = ((x * rstd) * w) * silu(gate)`` in FP32 with one cast at the store, per
row, with row-local ``dx`` / ``dgate`` and FP32 per-row ``dweight`` contributions
folded in ascending row order. The row reductions are explicit folds in the declared
order of ``rmsnorm.cu`` (lane-strided left fold, then the halving tree). ``tl.exp`` and
the divisions still differ from the CUDA kernel in the last bits, so the outputs are not
equal to the CUDA path; the port is held to the FP32 golden and to its own row-invariance
tests.
"""

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False

from rl_engine.backends.shared.triton.norm.rmsnorm import reduction_lanes
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32

GATED_RMSNORM_BACKEND_ID = "rlkernel.gdn_gated_rmsnorm.triton.v1"


def _num_warps(hidden: int) -> int:
    """Speed only: one warp keeps the halving steps in registers, but wide rows spill there."""
    return 1 if hidden <= 1024 else 4


if _TRITON_AVAILABLE:
    from rl_engine.backends.shared.triton.norm.rmsnorm import halving_sum

    @triton.jit
    def _gated_rmsnorm_fwd_kernel(
        X,
        W,
        G,
        Y,
        RSTD,
        H: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_H: tl.constexpr,
        LANES: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        x = tl.load(X + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        # lane j left-folds columns j, j + LANES, ... (fused, as nvcc compiles the CUDA loop)
        acc = tl.zeros([LANES], dtype=tl.float32)
        for tile in tl.static_range(tl.cdiv(H, LANES)):
            cols = tile * LANES + tl.arange(0, LANES)
            part = tl.load(X + row * H + cols, mask=cols < H, other=0.0).to(tl.float32)
            acc = tl.math.fma(part, part, acc)
        rstd = tl.rsqrt(tl.math.div_rn(halving_sum(acc, LANES), H) + EPS)
        act = g / (1.0 + tl.exp(-g))
        y = x * rstd * w * act
        tl.store(Y + row * H + offs, y.to(Y.dtype.element_ty), mask=mask)
        tl.store(RSTD + row, rstd)

    @triton.jit
    def _gated_rmsnorm_bwd_kernel(
        DY,
        X,
        W,
        G,
        RSTD,
        DX,
        DG,
        DW_ROWS,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        LANES: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        dy = tl.load(DY + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(RSTD + row).to(tl.float32)

        s = 1.0 / (1.0 + tl.exp(-g))
        act = g / (1.0 + tl.exp(-g))
        dyg = dy * act
        # same reduction as the forward, over ((dy * silu(g)) * w) * x
        acc = tl.zeros([LANES], dtype=tl.float32)
        for tile in tl.static_range(tl.cdiv(H, LANES)):
            cols = tile * LANES + tl.arange(0, LANES)
            m = cols < H
            gp = tl.load(G + row * H + cols, mask=m, other=0.0).to(tl.float32)
            dp = tl.load(DY + row * H + cols, mask=m, other=0.0).to(tl.float32)
            wp = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
            xp = tl.load(X + row * H + cols, mask=m, other=0.0).to(tl.float32)
            acc = tl.math.fma(dp * (gp / (1.0 + tl.exp(-gp))) * wp, xp, acc)
        dot = halving_sum(acc, LANES)
        coeff = dot * r * r * r / H
        dx = r * dyg * w - x * coeff
        dgate = dy * (x * r) * w * (s * (1.0 + g * (1.0 - s)))

        tl.store(DX + row * H + offs, dx.to(DX.dtype.element_ty), mask=mask)
        tl.store(DG + row * H + offs, dgate.to(DG.dtype.element_ty), mask=mask)
        tl.store(DW_ROWS + row * H + offs, dyg * x * r, mask=mask)


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available for the gated RMSNorm")


class GatedRMSNormTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, gate, eps=1e-6):
        _require_triton()
        if x.device.type not in ("cuda", "hip", "xpu", "musa"):
            raise ValueError(f"x, weight and gate must be on an accelerator, got {x.device}")
        if x.device != weight.device or x.device != gate.device:
            raise ValueError("x, weight and gate must be on the same device")
        if x.dim() != 2 or weight.dim() != 1 or gate.shape != x.shape:
            raise ValueError("expected x [T, H], weight [H] and gate [T, H]")
        if x.shape[1] != weight.shape[0]:
            raise ValueError("hidden size mismatch")
        if gate.dtype != x.dtype:
            raise ValueError("gate must have the dtype of x")
        if not (x.is_contiguous() and weight.is_contiguous() and gate.is_contiguous()):
            raise ValueError("x, weight and gate must be contiguous")
        rows, hidden = x.shape
        y = torch.empty_like(x)
        rstd = torch.empty((rows,), device=x.device, dtype=torch.float32)
        with torch.get_device_module(x.device).device(x.device):  # not the caller's GPU
            if rows:
                _gated_rmsnorm_fwd_kernel[(rows,)](
                    x,
                    weight,
                    gate,
                    y,
                    rstd,
                    hidden,
                    float(eps),
                    BLOCK_H=triton.next_power_of_2(hidden),
                    LANES=reduction_lanes(hidden),
                    num_warps=_num_warps(hidden),
                )
        ctx.save_for_backward(x, weight, gate, rstd)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, gate, rstd = ctx.saved_tensors
        dy = grad_out.contiguous()
        rows, hidden = x.shape
        dx = torch.empty_like(x)
        dgate = torch.empty_like(x)
        dw_rows = torch.empty((rows, hidden), device=x.device, dtype=torch.float32)
        with torch.get_device_module(x.device).device(x.device):  # not the caller's GPU
            if rows:
                _gated_rmsnorm_bwd_kernel[(rows,)](
                    dy,
                    x,
                    weight,
                    gate,
                    rstd,
                    dx,
                    dgate,
                    dw_rows,
                    hidden,
                    BLOCK_H=triton.next_power_of_2(hidden),
                    LANES=reduction_lanes(hidden),
                    num_warps=_num_warps(hidden),
                )
        dw = reduce_rows_fp32(dw_rows).to(weight.dtype)
        record_backward(
            "rms_norm_gated",
            kernel_id=(
                "rl_engine.backends.shared.triton.norm.gated_rmsnorm._gated_rmsnorm_bwd_kernel"
                "+rl_engine.ops.autograd.vjp_fp32.reduce_rows_fp32"
            ),
            impl="triton_rmsnorm_gated_declared_fp32_rowfold_dw",
            family="triton",
        )
        return dx, dw, dgate, None


def gated_rmsnorm_triton(x, weight, gate, eps=1e-6):
    """``y = ((x * rstd) * weight) * silu(gate)`` over the last axis of 2-D ``x``."""
    return GatedRMSNormTriton.apply(x, weight, gate, eps)


class GatedRMSNormTritonOp:
    """Triton gated RMSNorm over the last axis of any-rank ``x`` and ``gate``."""

    backward_impl = "triton_rmsnorm_gated_declared_fp32_rowfold_dw"

    def __init__(self):
        _require_triton()

    def __call__(self, x, weight, gate, *, eps=1e-6):
        return self.forward(x, weight, gate, eps=eps)

    def forward(self, x, weight, gate, *, eps=1e-6):
        if gate.shape != x.shape:
            raise ValueError(f"gate must match x, got {tuple(gate.shape)} vs {tuple(x.shape)}")
        hidden = x.shape[-1]
        y = gated_rmsnorm_triton(
            x.contiguous().view(-1, hidden),
            weight.contiguous(),
            gate.contiguous().view(-1, hidden),
            eps=eps,
        )
        return y.view_as(x)
