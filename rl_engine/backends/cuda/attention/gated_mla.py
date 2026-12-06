# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""SM90 execution and first-order VJPs for Kimi-K3.1 gated MLA."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from rl_engine.backends.cuda.gemm.det_gemm import _require_sm90_backend
from rl_engine.backends.extension import _C
from rl_engine.backends.shared.triton.attention.gated_mla import head_matmul
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.autograd.canonical_backward import CanonicalBackwardSession, WeightReducer
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32, rmsnorm_dweight_rows_fp32

HEAD_KERNEL_ID = "rl_engine.backends.shared.triton.attention.gated_mla._head_matmul"


def require_backend() -> None:
    _require_sm90_backend()
    required = (
        "det_gemm_fwd_rhs_transposed",
        "det_gemm_da",
        "det_gemm_db_transposed",
        "rmsnorm_forward",
        "rmsnorm_backward_dx",
        "reduce_rows_fp32_left_fold",
    )
    if any(not hasattr(_C, name) for name in required):
        raise RuntimeError("gated MLA requires a rebuilt RL-Kernel SM90 CUDA extension")


@dataclass(frozen=True)
class ParameterReduction:
    session: CanonicalBackwardSession | None
    parameter_id: str
    slot: int | None

    def start_backward(self) -> None:
        if self.session is not None:
            self.session.backward_started = True

    def linear(self, rows: Tensor, grads: Tensor, reducer: WeightReducer) -> Tensor | None:
        if self.session is None:
            return reducer(rows, grads)
        assert self.slot is not None
        return self.session.submit_linear(
            self.parameter_id, self.slot, rows, grads, reducer, allow_empty=True
        )

    def rmsnorm(self, rows: Tensor, dtype: torch.dtype) -> Tensor | None:
        def reducer(ordered: Tensor) -> Tensor:
            return reduce_rows_fp32(ordered).to(dtype)

        if self.session is None:
            return reducer(rows)
        assert self.slot is not None
        return self.session.submit_rows(self.parameter_id, self.slot, rows, reducer)


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, reduction):
        ctx.save_for_backward(x, weight)
        ctx.reduction = reduction
        # Always use the pinned SM90 implementation, independent of the
        # process-wide det_gemm backend selection. The extension handles strides.
        with torch.cuda.device(x.device):
            return _C.det_gemm_fwd_rhs_transposed(x, weight)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        reduction = ctx.reduction
        reduction.start_backward()
        with torch.cuda.device(x.device):
            dx = _C.det_gemm_da(dy, weight.t().contiguous()) if ctx.needs_input_grad[0] else None
            dw = (
                reduction.linear(x, dy, _C.det_gemm_db_transposed)
                if ctx.needs_input_grad[1]
                else None
            )
        return dx, dw, None


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, reduction):
        x = x.contiguous()
        weight = weight.contiguous()
        if x.shape[0]:
            with torch.cuda.device(x.device):
                y, rstd = _C.rmsnorm_forward(x, weight, eps)
        else:
            y, rstd = torch.empty_like(x), x.new_empty((0,), dtype=torch.float32)
        ctx.save_for_backward(x, weight, rstd)
        ctx.reduction = reduction
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, weight, rstd = ctx.saved_tensors
        reduction = ctx.reduction
        reduction.start_backward()
        dx = dw = None
        with torch.cuda.device(x.device):
            if ctx.needs_input_grad[0]:
                dx = (
                    _C.rmsnorm_backward_dx(dy.contiguous(), x, weight, rstd)
                    if x.shape[0]
                    else torch.empty_like(x)
                )
            if ctx.needs_input_grad[1]:
                rows = rmsnorm_dweight_rows_fp32(x, dy, rstd=rstd)
                dw = reduction.rmsnorm(rows, weight.dtype)
        return dx, dw, None, None


def project_heads(x: Tensor, weight: Tensor) -> Tensor:
    """Apply [heads, out, in] weights to [tokens, heads, in] activations."""
    return head_matmul(x.transpose(0, 1), weight.transpose(1, 2)).transpose(0, 1)


class _HeadLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, reduction):
        ctx.save_for_backward(x, weight)
        ctx.reduction = reduction
        return project_heads(x, weight)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        reduction = ctx.reduction
        reduction.start_backward()
        dx = project_heads(dy, weight.transpose(1, 2)) if ctx.needs_input_grad[0] else None
        dw = None
        if ctx.needs_input_grad[1]:
            heads = weight.shape[0]

            def reducer(rows: Tensor, grads: Tensor) -> Tensor:
                a = grads.unflatten(1, (heads, -1)).permute(1, 2, 0)
                b = rows.unflatten(1, (heads, -1)).transpose(0, 1)
                return head_matmul(a, b, token_major=False)

            dw = reduction.linear(x.flatten(1), dy.flatten(1), reducer)
        record_backward(
            "gated_mla_head_projection",
            kernel_id=HEAD_KERNEL_ID,
            impl="triton_sm90_head_matmul",
            family="cuda",
        )
        return dx, dw, None


class _OutputGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, logits):
        sigmoid = logits.float().sigmoid().to(torch.bfloat16)
        ctx.save_for_backward(values, sigmoid)
        return (values.float() * sigmoid.float()).to(torch.bfloat16)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        values, sigmoid = ctx.saved_tensors
        dv = (dout.float() * sigmoid.float()).to(torch.bfloat16)
        ds = (dout.float() * values.float()).to(torch.bfloat16)
        one_minus_s = (1.0 - sigmoid.float()).to(torch.bfloat16)
        # ATen's BF16 sigmoid VJP rounds the subtraction and each product.
        first_product = (ds.float() * one_minus_s.float()).to(torch.bfloat16)
        dg = (first_product.float() * sigmoid.float()).to(torch.bfloat16)
        return dv, dg


def linear(x: Tensor, weight: Tensor, reduction: ParameterReduction) -> Tensor:
    return _Linear.apply(x, weight, reduction)


def rmsnorm(x: Tensor, weight: Tensor, eps: float, reduction: ParameterReduction) -> Tensor:
    return _RMSNorm.apply(x, weight, eps, reduction)


def head_linear(x: Tensor, weight: Tensor, reduction: ParameterReduction) -> Tensor:
    return _HeadLinear.apply(x, weight, reduction)


def output_gate(values: Tensor, logits: Tensor) -> Tensor:
    return _OutputGate.apply(values, logits)
