# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hopper single-expert baseline with fixed-order FP32 projections and VJPs."""

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from rl_engine.backends.extension import _C
from rl_engine.backends.shared.triton.gemm import det_gemm
from rl_engine.contracts.operators.per_expert_mlp import BACKEND_ID, validate_per_expert_mlp
from rl_engine.ops.autograd.backward_runtime import record_backward


def _project(a: Tensor, b: Tensor, dtype: torch.dtype = torch.float32) -> Tensor:
    """Launch the fixed-order GEMM directly on row-major or transposed views.

    Keep the same FP32 promotion and 32-wide K steps as forward_fp32.
    Only independent output tiles change size. The kernel converts once at
    store, so boundary values need no full-size FP32 result or cast launch.
    """
    m, k = a.shape
    n = b.size(1)
    # Narrow tiles expose more independent work on lightly loaded experts.
    # The packed weight VJP reads a transposed FP32 left operand.
    if m <= 256 and n <= 65535 * 32:
        bm, bn, warps = 16, 32, 1
    elif a.dtype == torch.float32 and a.stride(0) == 1 and n <= 65535 * 32:
        bm, bn, warps = 32, 32, 2
    else:
        bm, bn, warps = 64, 64, 4
    out = torch.empty((m, n), dtype=dtype, device=a.device)
    grid = ((m + bm - 1) // bm, (n + bn - 1) // bn)
    det_gemm._det_gemm_fp32_kernel[grid](
        a,
        b,
        out,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        n,
        1,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=32,
        PROMOTE_INPUTS=True,
        num_warps=warps,
    )
    return out


class _Expert(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, down):
        if x.size(0) == 0:
            ctx.save_for_backward(x, weight, down)
            return torch.empty_like(x)

        # Coalesce reads along N for the two forward projections. Do not cache
        # the transposes across optimizer updates.
        gu = _project(x.contiguous(), weight.T.contiguous())
        activation = _C.swiglu_packed_forward(gu)
        need_x, need_weight, need_down = ctx.needs_input_grad
        need_gate_up = need_x or need_weight
        ctx.save_for_backward(
            x if need_weight else None,
            weight if need_x else None,
            down if need_gate_up else None,
            gu if need_gate_up else None,
            activation if need_down else None,
        )
        return _project(activation, down.T.contiguous(), torch.bfloat16)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        need_x, need_weight, need_down = ctx.needs_input_grad
        if dy.size(0) == 0:
            x, weight, down = ctx.saved_tensors
            return (
                torch.empty_like(x) if need_x else None,
                torch.zeros_like(weight) if need_weight else None,
                torch.zeros_like(down) if need_down else None,
            )

        x, weight, down, gu, activation = ctx.saved_tensors
        dx = dw = dd = None
        kernels = "_det_gemm_fp32_kernel"
        with torch.cuda.device(dy.device):
            dy = dy.resolve_neg().contiguous()
            if need_down:
                dd = _project(dy.T, activation, torch.bfloat16)
            if need_x or need_weight:
                dg, du = _C.swiglu_packed_backward(_project(dy, down.contiguous()), gu)
                kernels += "+_C.swiglu_packed_backward"
                if need_weight:
                    dw = _project(torch.cat((dg, du), dim=1).T, x.contiguous(), torch.bfloat16)
                if need_x:
                    gate, up = weight.contiguous().chunk(2)
                    dx = torch.empty_like(dy)
                    torch.add(_project(dg, gate), _project(du, up), out=dx)
        record_backward("per_expert_mlp", kernel_id=kernels, impl=BACKEND_ID, family="cuda")
        return dx, dw, dd


class PerExpertMLPOp:
    """One local expert. All projections use the same explicit arithmetic profile."""

    op_class = "reduction"

    def __call__(self, x_e: Tensor, gate_up_weight: Tensor, down_weight: Tensor) -> Tensor:
        validate_per_expert_mlp(x_e, gate_up_weight, down_weight)
        if x_e.dtype != torch.bfloat16:
            raise TypeError("per_expert_mlp requires BF16 inputs")
        if not x_e.is_cuda or torch.version.hip is not None:
            raise RuntimeError("per_expert_mlp requires NVIDIA CUDA")
        if torch.cuda.get_device_capability(x_e.device) != (9, 0):
            raise RuntimeError("per_expert_mlp requires Hopper (SM90)")
        # The fixed Triton GEMM uses signed 32-bit offsets and up to a 64-wide
        # second grid dimension. Check the packed activation as well as inputs.
        rows, hidden = x_e.shape
        packed = gate_up_weight.size(0)
        if (
            max(hidden, packed) > 65535 * 64
            or max(x_e.numel(), gate_up_weight.numel(), rows * packed) >= 2**31
        ):
            raise ValueError("per_expert_mlp exceeds the GEMM indexing limits")
        if getattr(det_gemm, "_det_gemm_fp32_kernel", None) is None:
            raise RuntimeError("per_expert_mlp requires the Triton FP32 GEMM kernel")
        for symbol in ("swiglu_packed_forward", "swiglu_packed_backward"):
            if not callable(getattr(_C, symbol, None)):
                raise RuntimeError(f"per_expert_mlp requires rl_engine._C.{symbol}")
        with torch.cuda.device(x_e.device):
            return _Expert.apply(
                x_e.resolve_neg(),
                gate_up_weight.resolve_neg(),
                down_weight.resolve_neg(),
            )
