# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict CUDA/Hopper implementation of BAGEL's routed projection."""

import torch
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
from rl_engine.contracts.operators.mot_routed_gemm import validate_mot_routed_gemm
from rl_engine.ops.autograd.backward_runtime import record_backward


def _assert_split_k_disabled() -> None:
    if torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k is not False:
        raise RuntimeError("strict cublaslt_nosplitk requires BF16 Split-K disabled")


def _configure_strict_backend(backend: str) -> None:
    # Base lazy configuration writes scalar reduction flags. Complete it first.
    DetGemmOp()
    if not callable(getattr(_C, "reduce_rows_fp32_left_fold", None)):
        raise RuntimeError("mot_routed_gemm requires _C.reduce_rows_fp32_left_fold")
    if backend == "cublaslt_nosplitk":
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (False, False)
        _assert_split_k_disabled()


def _linear(rows, weight):
    if rows.numel() and weight.numel():
        return det_gemm_linear(rows, weight)
    return rows.new_zeros((rows.shape[0], weight.shape[0]))


def _input_gradient(grad, weight):
    if grad.numel() and weight.numel():
        return det_gemm_linear_input_gradient(grad, weight)
    return grad.new_zeros((grad.shape[0], weight.shape[1]))


def _weight_gradient(rows, grad):
    if rows.numel() and grad.numel():
        return det_gemm_linear_weight_gradient(rows, grad)
    return rows.new_zeros((grad.shape[1], rows.shape[1]))


def _project(rows, weight, bias):
    mm = _linear(rows, weight)
    if bias is not None:
        return (mm.float() + bias.float()).to(rows.dtype)
    return mm


def _bias_gradient(grad, bias):
    if grad.shape[0]:
        return _C.reduce_rows_fp32_left_fold(grad.float()).to(bias.dtype)
    return torch.zeros_like(bias)


class _MotRoutedGemmFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, uw, gw, und, gen, ub, gb, a, b, scale, backend):
        x_und = x.index_select(0, und).contiguous()
        x_gen = x.index_select(0, gen).contiguous()
        y_und = _project(x_und, uw, ub)
        y_gen = _project(x_gen, gw, gb)
        hidden = None
        if a is not None and gen.numel():
            hidden = _linear(x_gen, a)
            delta = _linear(hidden, b)
            y_gen = (y_gen.float() + float(scale) * delta.float()).to(x.dtype)

        y = x.new_empty((x.shape[0], uw.shape[0]))
        y.index_copy_(0, und, y_und)
        y.index_copy_(0, gen, y_gen)
        ctx.save_for_backward(x_und, x_gen, uw, gw, und, gen, ub, gb, a, b, hidden)
        ctx.scale = float(scale)
        ctx.backend = backend
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y):
        x_und, x_gen, uw, gw, und, gen, ub, gb, a, b, hidden = ctx.saved_tensors
        need_x, need_uw, need_gw, _, _, need_ub, need_gb, need_a, need_b, _, _ = (
            ctx.needs_input_grad
        )
        with torch.cuda.device(x_gen.device), torch.autocast("cuda", enabled=False):
            if det_gemm_backend() != ctx.backend:
                raise RuntimeError("mot_routed_gemm requires the same GEMM backend in backward")
            _configure_strict_backend(ctx.backend)
            grad_y = grad_y.to(x_gen.dtype).contiguous()
            g_und = grad_y.index_select(0, und).contiguous()
            g_gen = grad_y.index_select(0, gen).contiguous()
            duw = _weight_gradient(x_und, g_und) if need_uw else None
            dgw = _weight_gradient(x_gen, g_gen) if need_gw else None
            dub = _bias_gradient(g_und, ub) if need_ub else None
            dgb = _bias_gradient(g_gen, gb) if need_gb else None
            dx_und = _input_gradient(g_und, uw) if need_x else None
            dx_gen = _input_gradient(g_gen, gw) if need_x else None

            da = db = None
            if hidden is not None and (need_x or need_a or need_b):
                g_delta = (g_gen.float() * float(ctx.scale)).to(x_gen.dtype)
                if need_b:
                    db = _weight_gradient(hidden, g_delta)
                if need_x or need_a:
                    g_hidden = _input_gradient(g_delta, b)
                    if need_a:
                        da = _weight_gradient(x_gen, g_hidden)
                    if need_x:
                        dx_lora = _input_gradient(g_hidden, a)
                        dx_gen = (dx_gen.float() + dx_lora.float()).to(x_gen.dtype)
            elif hidden is None:
                da = torch.zeros_like(a) if need_a else None
                db = torch.zeros_like(b) if need_b else None

            dx = None
            if need_x:
                dx = x_gen.new_empty((grad_y.shape[0], x_gen.shape[1]))
                dx.index_copy_(0, und, dx_und)
                dx.index_copy_(0, gen, dx_gen)
            if ctx.backend == "cublaslt_nosplitk":
                _assert_split_k_disabled()

            kernel_id = det_gemm_backend_id()

        if (need_ub and und.numel()) or (need_gb and gen.numel()):
            kernel_id += "+rl_engine._C.reduce_rows_fp32_left_fold"
        record_backward(
            "mot_routed_gemm", kernel_id=kernel_id, impl="cuda_mot_routed_gemm", family="cuda"
        )
        return dx, duw, dgw, None, None, dub, dgb, da, db, None, None


def mot_routed_gemm(
    x: torch.Tensor,
    und_weight: torch.Tensor,
    gen_weight: torch.Tensor,
    und_indices: torch.Tensor,
    gen_indices: torch.Tensor,
    und_bias: torch.Tensor | None = None,
    gen_bias: torch.Tensor | None = None,
    gen_lora_a: torch.Tensor | None = None,
    gen_lora_b: torch.Tensor | None = None,
    gen_lora_scale: float = 1.0,
) -> torch.Tensor:
    """Apply the BF16 understanding and generation projections on CUDA/Hopper."""
    if x.device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("mot_routed_gemm requires a CUDA/Hopper tensor")
    if torch.cuda.get_device_capability(x.device)[0] != 9:
        raise ValueError("mot_routed_gemm requires SM90")

    und, gen = validate_mot_routed_gemm(
        x,
        und_weight,
        gen_weight,
        und_indices,
        gen_indices,
        und_bias,
        gen_bias,
        gen_lora_a,
        gen_lora_b,
        gen_lora_scale,
    )
    with torch.cuda.device(x.device), torch.autocast("cuda", enabled=False):
        backend = det_gemm_backend()
        _configure_strict_backend(backend)
        y = _MotRoutedGemmFn.apply(
            x,
            und_weight,
            gen_weight,
            und,
            gen,
            und_bias,
            gen_bias,
            gen_lora_a,
            gen_lora_b,
            gen_lora_scale,
            backend,
        )
        if backend == "cublaslt_nosplitk":
            _assert_split_k_disabled()
    return y


class MotRoutedGemmCudaOp:
    """Registry entry point for strict CUDA/Hopper routed GEMM."""

    __call__ = staticmethod(mot_routed_gemm)
