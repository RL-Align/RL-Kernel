# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hopper shared SwiGLU with a scalar sigmoid on each original MoE input row."""

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from rl_engine.backends.cuda.moe.shared_expert_gate import gate_backward, gate_forward
from rl_engine.backends.extension import _C
from rl_engine.backends.shared.triton.gemm import TritonDetGemmOp, det_gemm
from rl_engine.contracts.operators.shared_expert import (
    BACKEND_ID,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    validate_shared_expert,
)
from rl_engine.ops.autograd.backward_runtime import record_backward


class _SharedExpert(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, up, down, scalar, project):
        if x.size(0) == 0:
            ctx.save_for_backward(x, gate, up, down, scalar)
            return torch.empty_like(x)

        # Repack from current weights on every call, including graph replay.
        gu = project(x, torch.cat((gate.T, up.T), dim=1))
        activation = _C.swiglu_packed_forward(gu)
        branch = project(activation, down.T)
        output, probability = gate_forward(x, scalar, branch)

        nx, ng, nu, nd, nq, _ = ctx.needs_input_grad
        need_gu = nx or ng or nu
        ctx.project = project
        ctx.save_for_backward(
            x if ng or nu or nq else None,
            gate if nx else None,
            up if nx else None,
            down if need_gu else None,
            scalar if nx else None,
            gu if need_gu else None,
            activation if nd else None,
            branch if nx or nq else None,
            probability,
        )
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        nx, ng, nu, nd, nq, _ = ctx.needs_input_grad
        if dy.size(0) == 0:
            x, *weights = ctx.saved_tensors
            return (
                torch.empty_like(x) if nx else None,
                *(
                    torch.zeros_like(w) if need else None
                    for w, need in zip(weights, (ng, nu, nd, nq), strict=True)
                ),
                None,
            )

        x, gate, up, down, scalar, gu, activation, branch, probability = ctx.saved_tensors
        project = ctx.project
        dx = dwg = dwu = dwd = dwq = None
        need_gu = nx or ng or nu
        kernels = "_shared_gate_bwd+_det_gemm_fp32_kernel"
        # Use explicit FP32 projections here. The generic GEMM's autograd
        # path would round the incoming gradients before these products.
        with torch.cuda.device(dy.device):
            db, dz = gate_backward(
                dy.resolve_neg().contiguous(),
                branch,
                probability,
                need_branch=need_gu or nd,
                need_logit=nx or nq,
            )
            if nq:
                dwq = project(dz.T, x).bfloat16()
            if nd:
                dwd = project(db.T, activation).bfloat16()
            if need_gu:
                dg, du = _C.swiglu_packed_backward(project(db, down), gu)
                kernels += "+_C.swiglu_packed_backward"
                if ng and nu:
                    packed = project(torch.cat((dg, du), dim=1).T, x)
                    dwg, dwu = packed.bfloat16().chunk(2)
                elif ng:
                    dwg = project(dg.T, x).bfloat16()
                elif nu:
                    dwu = project(du.T, x).bfloat16()
                if nx:
                    dx_mlp = project(dg, gate) + project(du, up)
                    dx = (dx_mlp + dz * scalar).bfloat16()
        record_backward("shared_expert", kernel_id=kernels, impl=BACKEND_ID, family="cuda")
        return dx, dwg, dwu, dwd, dwq, None


class SharedExpertOp:
    """Single-device Qwen3.6 arithmetic with FP32 intermediates and BF16 boundaries."""

    op_class = "reduction"

    def __init__(self):
        self._project = TritonDetGemmOp().forward_fp32

    def __call__(
        self,
        x: Tensor,
        gate_weight: Tensor,
        up_weight: Tensor,
        down_weight: Tensor,
        shared_gate_weight: Tensor,
    ) -> Tensor:
        weights = (gate_weight, up_weight, down_weight, shared_gate_weight)
        validate_shared_expert(x, *weights)
        if x.dtype != torch.bfloat16:
            raise TypeError("shared_expert requires BF16 inputs")
        if x.size(1) != HIDDEN_SIZE or gate_weight.size(0) != INTERMEDIATE_SIZE:
            raise ValueError("shared_expert requires hidden width 2048 and intermediate width 512")
        if x.numel() >= 2**31:
            raise ValueError("shared_expert exceeds the GEMM indexing limit")
        if not x.is_cuda or torch.version.hip is not None:
            raise RuntimeError("shared_expert requires NVIDIA CUDA")
        if torch.cuda.get_device_capability(x.device) != (9, 0):
            raise RuntimeError("shared_expert requires Hopper (SM90)")
        if getattr(det_gemm, "_det_gemm_fp32_kernel", None) is None:
            raise RuntimeError("shared_expert requires the Triton FP32 GEMM kernel")
        for symbol in ("swiglu_packed_forward", "swiglu_packed_backward"):
            if not callable(getattr(_C, symbol, None)):
                raise RuntimeError(f"shared_expert requires rl_engine._C.{symbol}")
        with torch.cuda.device(x.device):
            return _SharedExpert.apply(
                x.resolve_neg().contiguous(),
                *(w.resolve_neg().contiguous() for w in weights),
                self._project,
            )
