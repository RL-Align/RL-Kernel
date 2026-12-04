# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict two-expert SwiGLU MLP for CUDA Hopper."""

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from rl_engine.backends.cuda.gemm.det_gemm import (
    DetGemmOp,
    det_gemm_backend,
    det_gemm_backend_id,
    det_gemm_linear,
    det_gemm_linear_input_gradient,
    det_gemm_linear_weight_gradient,
)
from rl_engine.backends.extension import _C
from rl_engine.contracts.operators.mot_swiglu_mlp import validate_mot_swiglu_mlp_inputs
from rl_engine.ops.autograd.backward_runtime import record_backward


def _prepare_gemm(backend: str) -> None:
    # Complete the base library's lazy initialization before overriding Split-K.
    DetGemmOp()
    if backend == "cublaslt_nosplitk":
        error = "strict cublaslt_nosplitk requires BF16 Split-K disabled"
        try:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (False, False)
            if (
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k
                is not False
            ):
                raise RuntimeError(error)
        except (AttributeError, TypeError) as exc:
            raise RuntimeError(error) from exc


class _MotSwiGLUMLPFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        und_gate_up_weight: Tensor,
        und_down_weight: Tensor,
        gen_gate_up_weight: Tensor,
        gen_down_weight: Tensor,
        und_indices: Tensor,
        gen_indices: Tensor,
    ) -> Tensor:
        y = x.new_empty(x.shape)
        saved = []
        with torch.cuda.device(x.device), torch.autocast("cuda", enabled=False):
            ctx.gemm_backend = det_gemm_backend()
            _prepare_gemm(ctx.gemm_backend)
            for indices, gate_up_weight, down_weight in (
                (und_indices, und_gate_up_weight, und_down_weight),
                (gen_indices, gen_gate_up_weight, gen_down_weight),
            ):
                x_save = gate_up_save = act_save = None
                if indices.numel():
                    x_expert = x.index_select(0, indices).contiguous()
                    gate_up = det_gemm_linear(x_expert, gate_up_weight)
                    act = _C.swiglu_packed_forward(gate_up)
                    y.index_copy_(0, indices, det_gemm_linear(act, down_weight))
                    if gate_up_weight.requires_grad:
                        x_save = x_expert
                    if x.requires_grad or gate_up_weight.requires_grad:
                        gate_up_save = gate_up
                    if down_weight.requires_grad:
                        act_save = act
                saved.extend(
                    (indices, gate_up_weight, down_weight, x_save, gate_up_save, act_save)
                )
        ctx.save_for_backward(*saved)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y: Tensor):
        need_x, need_und_gate_up, need_und_down, need_gen_gate_up, need_gen_down, _, _ = (
            ctx.needs_input_grad
        )
        saved = ctx.saved_tensors
        grad_y = grad_y.to(torch.bfloat16).contiguous()
        dx = grad_y.new_empty(grad_y.shape) if need_x else None
        weight_grads = []
        with torch.cuda.device(grad_y.device), torch.autocast("cuda", enabled=False):
            backend = det_gemm_backend()
            if backend != ctx.gemm_backend:
                raise RuntimeError(
                    "mot_swiglu_mlp requires the same GEMM backend in forward and backward"
                )
            _prepare_gemm(backend)
            for expert, need_gate_up, need_down in (
                (saved[:6], need_und_gate_up, need_und_down),
                (saved[6:], need_gen_gate_up, need_gen_down),
            ):
                indices, gate_up_weight, down_weight, x_expert, gate_up, act = expert
                d_gate_up_weight = d_down_weight = None
                if indices.numel():
                    grad_expert = grad_y.index_select(0, indices).contiguous()
                    if need_down:
                        d_down_weight = det_gemm_linear_weight_gradient(act, grad_expert)
                    if need_x or need_gate_up:
                        d_act = det_gemm_linear_input_gradient(grad_expert, down_weight)
                        d_gate, d_up = _C.swiglu_packed_backward(d_act, gate_up)
                        d_gate_up = torch.cat((d_gate, d_up), dim=-1).contiguous()
                        if need_x:
                            dx.index_copy_(
                                0,
                                indices,
                                det_gemm_linear_input_gradient(d_gate_up, gate_up_weight),
                            )
                        if need_gate_up:
                            d_gate_up_weight = det_gemm_linear_weight_gradient(x_expert, d_gate_up)
                else:
                    if need_gate_up:
                        d_gate_up_weight = torch.zeros_like(gate_up_weight)
                    if need_down:
                        d_down_weight = torch.zeros_like(down_weight)
                weight_grads.extend((d_gate_up_weight, d_down_weight))
            if grad_y.shape[0]:
                record_backward(
                    "mot_swiglu_mlp",
                    kernel_id=f"{det_gemm_backend_id()}+rl_engine._C.swiglu_packed_backward",
                    impl="cuda_mot_swiglu_mlp",
                    family="cuda",
                )
        return dx, *weight_grads, None, None


def mot_swiglu_mlp(
    x: Tensor,
    und_gate_up_weight: Tensor,
    und_down_weight: Tensor,
    gen_gate_up_weight: Tensor,
    gen_down_weight: Tensor,
    und_indices: Tensor,
    gen_indices: Tensor,
) -> Tensor:
    """Apply two BF16 expert MLPs and restore the original token order."""
    if not x.is_cuda or torch.version.hip is not None:
        raise ValueError("mot_swiglu_mlp requires an NVIDIA CUDA tensor")
    if torch.cuda.get_device_capability(x.device)[0] != 9:
        raise ValueError("mot_swiglu_mlp requires a Hopper (SM90) device")
    und_indices, gen_indices = validate_mot_swiglu_mlp_inputs(
        x,
        und_gate_up_weight,
        und_down_weight,
        gen_gate_up_weight,
        gen_down_weight,
        und_indices,
        gen_indices,
    )
    for symbol in ("swiglu_packed_forward", "swiglu_packed_backward"):
        if not callable(getattr(_C, symbol, None)):
            raise RuntimeError(f"mot_swiglu_mlp requires rl_engine._C.{symbol}")
    return _MotSwiGLUMLPFunction.apply(
        x,
        und_gate_up_weight,
        und_down_weight,
        gen_gate_up_weight,
        gen_down_weight,
        und_indices,
        gen_indices,
    )


class MotSwiGLUMLPCudaOp:
    """Dispatchable strict routed SwiGLU MLP operator."""

    op_class = "reduction"
    __call__ = staticmethod(mot_swiglu_mlp)
