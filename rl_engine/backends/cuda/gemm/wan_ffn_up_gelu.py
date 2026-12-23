# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict Wan 2.1/2.2 FFN up + tanh GELU CUDA/Triton entry points (RFC #1352 row 08).

Contract ``wan-ffn-up-gelu-v1``:
- ``wan_ffn_up_gelu`` fuses BF16 ``x @ weight^T`` (FP32 accumulate, fixed K-tile
  order), FP32 bias add, and tanh-approximate GELU into one Triton kernel pass,
  emitting FP32 pre-activation only when autograd requires gradients, and casts
  once to ``out_dtype`` (BF16 default, or FP32 for pre-rounding checks).
- ``wan_gelu_tanh`` provides the standalone strict tanh-approximate GELU used
  between the two Wan text-projection layers.
- Backward uses exact FP32 GELU' on the saved FP32 pre-activation, deterministic
  2-stage FP32 bias reduction, and fixed-order Triton matmuls (BF16 tensor cores
  for BF16 outputs; true IEEE FP32 when ``out_dtype == torch.float32``).

Prior art: ``#541`` (``@luoyueyuguang``, ``4e51cd05``) and ``#1364``
(``@daii-0818``, ``ab2bd52f``).
"""

from __future__ import annotations

import torch

from rl_engine.backends.shared.triton.gemm import wan_ffn_up_gelu as triton_ops
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.gemm.wan_ffn_up_gelu import (
    validate_wan_ffn_up_gelu,
    validate_wan_gelu_tanh,
)

CONTRACT = "wan-ffn-up-gelu-v1"
KERNEL_ID = triton_ops.KERNEL_ID
BACKWARD_IMPL = "exact_wan_ffn_up_gelu_fp32_pre_bwd"


class _WanFFNUpGeluFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        x_shape = tuple(x.shape)
        x_2d = x.detach().reshape(-1, x_shape[-1]).contiguous()
        w_c = weight.detach().contiguous()
        b_c = None if bias is None else bias.detach().contiguous()
        need_grad = (
            x.requires_grad
            or weight.requires_grad
            or (bias is not None and bias.requires_grad)
        )
        y_2d, pre_2d = triton_ops.ffn_up_gelu_forward(
            x_2d, w_c, b_c, out_dtype=out_dtype, emit_pre=need_grad
        )
        if need_grad:
            assert pre_2d is not None
            ctx.save_for_backward(x_2d, w_c, pre_2d)
        else:
            ctx.save_for_backward(x_2d, w_c)
        ctx.x_shape = x_shape
        ctx.out_dtype = out_dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.has_bias = bias is not None
        return y_2d.reshape(*x_shape[:-1], w_c.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        use_ieee = ctx.out_dtype == torch.float32
        grad_2d = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        x_2d, w_c, pre_2d = ctx.saved_tensors

        # Always compute dpre in FP32 so bias reduction stays pure FP32.
        dpre_f32 = triton_ops.gelu_tanh_backward(grad_2d, pre_2d, out_dtype=torch.float32)

        dx = None
        dw = None
        db = None
        matmul_dpre = dpre_f32 if use_ieee else dpre_f32.to(torch.bfloat16)

        if ctx.needs_input_grad[0]:
            dx_2d = triton_ops.det_matmul(
                matmul_dpre, w_c, out_dtype=torch.bfloat16, use_ieee=use_ieee
            )
            dx = dx_2d.reshape(ctx.x_shape)
        if ctx.needs_input_grad[1]:
            dw = triton_ops.det_matmul(
                matmul_dpre.t().contiguous(),
                x_2d,
                out_dtype=torch.bfloat16,
                use_ieee=use_ieee,
            )
        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = triton_ops.bias_grad_fp32(dpre_f32, out_dtype=ctx.bias_dtype)
        record_backward(
            "wan_ffn_up_gelu",
            kernel_id=KERNEL_ID,
            impl=BACKWARD_IMPL,
            family="triton",
        )
        return dx, dw, db, None


class _WanGeluTanhFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        xc = x.detach().contiguous()
        ctx.save_for_backward(xc)
        ctx.x_dtype = x.dtype
        return triton_ops.gelu_tanh_forward(xc, out_dtype=out_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (xc,) = ctx.saved_tensors
        dx = triton_ops.gelu_tanh_backward(grad_out, xc, out_dtype=ctx.x_dtype)
        record_backward(
            "wan_gelu_tanh",
            kernel_id=KERNEL_ID,
            impl="exact_wan_gelu_tanh_fp32_bwd",
            family="triton",
        )
        return dx, None


def wan_ffn_up_gelu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Strict Wan fused FFN up projection + FP32 bias + tanh-approximate GELU."""
    resolved_out = validate_wan_ffn_up_gelu(x, weight, bias, out_dtype=out_dtype)
    if not x.is_cuda:
        raise ValueError(f"wan_ffn_up_gelu requires CUDA tensors, got {x.device}")
    return _WanFFNUpGeluFn.apply(x, weight, bias, resolved_out)


def wan_gelu_tanh(
    x: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Strict Wan standalone tanh-approximate GELU (text projection)."""
    resolved_out = validate_wan_gelu_tanh(x, out_dtype=out_dtype)
    if not x.is_cuda:
        raise ValueError(f"wan_gelu_tanh requires CUDA tensors, got {x.device}")
    return _WanGeluTanhFn.apply(x, resolved_out)


def wan_ffn_up_gelu_backward_fp32(
    dy: torch.Tensor,
    pre_f32: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    with_bias: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute unrounded IEEE FP32 gradients for pre-rounding verification."""
    dy_2d = dy.reshape(-1, dy.shape[-1]).contiguous()
    pre_2d = pre_f32.reshape(-1, pre_f32.shape[-1]).contiguous()
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    w_c = weight.contiguous()
    dpre_f32 = triton_ops.gelu_tanh_backward(dy_2d, pre_2d, out_dtype=torch.float32)
    dx_f32 = triton_ops.det_matmul(dpre_f32, w_c, out_dtype=torch.float32, use_ieee=True).reshape(
        x.shape
    )
    dw_f32 = triton_ops.det_matmul(
        dpre_f32.t().contiguous(), x_2d, out_dtype=torch.float32, use_ieee=True
    )
    db_f32 = triton_ops.bias_grad_fp32(dpre_f32, out_dtype=torch.float32) if with_bias else None
    return dx_f32, dw_f32, db_f32
