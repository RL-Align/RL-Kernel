# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hopper single-expert baseline with fixed-order FP32 projections and VJPs."""

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from rl_engine.backends.extension import _C
from rl_engine.backends.shared.triton.gemm import TritonDetGemmOp
from rl_engine.contracts.operators.per_expert_mlp import BACKEND_ID, validate_per_expert_mlp
from rl_engine.ops.autograd.backward_runtime import record_backward


class _Expert(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, down, gemm):
        if x.size(0) == 0:
            ctx.save_for_backward(x, weight, down)
            return torch.empty_like(x)

        # forward_fp32 promotes both operands in the fixed-K Triton kernel.
        # Its default autograd backward rounds to BF16. Use the same FP32
        # primitive explicitly for every projection in our own backward.
        ctx.gemm = gemm
        gu = gemm.forward_fp32(x, weight.T)
        activation = _C.swiglu_packed_forward(gu)
        need_x, need_weight, need_down, _ = ctx.needs_input_grad
        need_gate_up = need_x or need_weight
        ctx.save_for_backward(
            x if need_weight else None,
            weight if need_x else None,
            down if need_gate_up else None,
            gu if need_gate_up else None,
            activation if need_down else None,
        )
        return gemm.forward_fp32(activation, down.T).bfloat16()

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        need_x, need_weight, need_down, _ = ctx.needs_input_grad
        if dy.size(0) == 0:
            x, weight, down = ctx.saved_tensors
            return (
                torch.empty_like(x) if need_x else None,
                torch.zeros_like(weight) if need_weight else None,
                torch.zeros_like(down) if need_down else None,
                None,
            )

        x, weight, down, gu, activation = ctx.saved_tensors
        mm = ctx.gemm.forward_fp32
        dx = dw = dd = None
        kernels = "TritonDetGemmOp.forward_fp32"
        with torch.cuda.device(dy.device):
            dy = dy.resolve_neg()
            if need_down:
                dd = mm(dy.T, activation).bfloat16()
            if need_x or need_weight:
                dg, du = _C.swiglu_packed_backward(mm(dy, down), gu)
                kernels += "+_C.swiglu_packed_backward"
                if need_weight:
                    dw = mm(torch.cat((dg, du), dim=1).T, x).bfloat16()
                if need_x:
                    gate, up = weight.chunk(2)
                    dx = (mm(dg, gate) + mm(du, up)).bfloat16()
        record_backward("per_expert_mlp", kernel_id=kernels, impl=BACKEND_ID, family="cuda")
        return dx, dw, dd, None


class PerExpertMLPOp:
    """One local expert. All projections use the same explicit arithmetic profile."""

    op_class = "reduction"

    def __init__(self):
        self.gemm = TritonDetGemmOp()

    def __call__(self, x_e: Tensor, gate_up_weight: Tensor, down_weight: Tensor) -> Tensor:
        validate_per_expert_mlp(x_e, gate_up_weight, down_weight)
        if x_e.dtype != torch.bfloat16:
            raise TypeError("per_expert_mlp requires BF16 inputs")
        if not x_e.is_cuda or torch.version.hip is not None:
            raise RuntimeError("per_expert_mlp requires NVIDIA CUDA")
        if torch.cuda.get_device_capability(x_e.device) != (9, 0):
            raise RuntimeError("per_expert_mlp requires Hopper (SM90)")
        # The fixed Triton GEMM uses signed 32-bit offsets and a 64-wide
        # second grid dimension. Check the packed activation as well as inputs.
        rows, hidden = x_e.shape
        packed = gate_up_weight.size(0)
        if (
            max(hidden, packed) > 65535 * 64
            or max(x_e.numel(), gate_up_weight.numel(), rows * packed) >= 2**31
        ):
            raise ValueError("per_expert_mlp exceeds the GEMM indexing limits")
        for symbol in ("swiglu_packed_forward", "swiglu_packed_backward"):
            if not callable(getattr(_C, symbol, None)):
                raise RuntimeError(f"per_expert_mlp requires rl_engine._C.{symbol}")
        with torch.cuda.device(x_e.device):
            return _Expert.apply(
                x_e.resolve_neg(),
                gate_up_weight.resolve_neg(),
                down_weight.resolve_neg(),
                self.gemm,
            )
