# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict CUDA (SM80+ / Hopper) implementation of BAGEL's routed projection."""

import torch
from torch.autograd.function import once_differentiable

from rl_engine.backends.cuda.gemm import bagel_strict_gemm as gemm
from rl_engine.contracts.operators.mot_routed_gemm import validate_mot_routed_gemm
from rl_engine.ops.autograd.backward_runtime import record_backward

mot_routed_gemm_backend = gemm.bagel_gemm_backend
mot_routed_gemm_backend_id = gemm.bagel_gemm_backend_id


def _project(rows, weight, bias, backend: str):
    mm = gemm.linear(rows, weight, backend)
    if bias is not None:
        return (mm.float() + bias.float()).to(rows.dtype)
    return mm


class _MotRoutedGemmFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, uw, gw, und, gen, ub, gb, a, b, scale, backend):
        x_und = x.index_select(0, und).contiguous()
        x_gen = x.index_select(0, gen).contiguous()
        y_und = _project(x_und, uw, ub, backend)
        y_gen = _project(x_gen, gw, gb, backend)
        hidden = None
        if a is not None and gen.numel():
            hidden = gemm.linear(x_gen, a, backend)
            delta = gemm.linear(hidden, b, backend)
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
            if mot_routed_gemm_backend(x_gen.device) != ctx.backend:
                raise RuntimeError("mot_routed_gemm requires the same GEMM backend in backward")
            gemm.configure_strict_backend(
                ctx.backend, required_symbols=("reduce_rows_fp32_left_fold",)
            )
            grad_y = grad_y.to(x_gen.dtype).contiguous()
            g_und = grad_y.index_select(0, und).contiguous()
            g_gen = grad_y.index_select(0, gen).contiguous()
            gemm_ran = False
            bias_ran = False
            if need_uw:
                if x_und.numel() and g_und.numel():
                    gemm_ran = True
                duw = gemm.weight_gradient(x_und, g_und, ctx.backend)
            else:
                duw = None
            if need_gw:
                if x_gen.numel() and g_gen.numel():
                    gemm_ran = True
                dgw = gemm.weight_gradient(x_gen, g_gen, ctx.backend)
            else:
                dgw = None
            if need_ub:
                if g_und.numel():
                    bias_ran = True
                dub = gemm.bias_gradient(g_und, ctx.backend)
            else:
                dub = None
            if need_gb:
                if g_gen.numel():
                    bias_ran = True
                dgb = gemm.bias_gradient(g_gen, ctx.backend)
            else:
                dgb = None
            if need_x:
                if (g_und.numel() and uw.numel()) or (g_gen.numel() and gw.numel()):
                    gemm_ran = True
                dx_und = gemm.input_gradient(g_und, uw, ctx.backend)
                dx_gen = gemm.input_gradient(g_gen, gw, ctx.backend)
            else:
                dx_und = dx_gen = None

            da = db = None
            if hidden is not None and (need_x or need_a or need_b):
                g_delta = (g_gen.float() * float(ctx.scale)).to(x_gen.dtype)
                if need_b:
                    if hidden.numel() and g_delta.numel():
                        gemm_ran = True
                    db = gemm.weight_gradient(hidden, g_delta, ctx.backend)
                if need_x or need_a:
                    if g_delta.numel() and b.numel():
                        gemm_ran = True
                    g_hidden = gemm.input_gradient(g_delta, b, ctx.backend)
                    if need_a:
                        if x_gen.numel() and g_hidden.numel():
                            gemm_ran = True
                        da = gemm.weight_gradient(x_gen, g_hidden, ctx.backend)
                    if need_x:
                        if g_hidden.numel() and a.numel():
                            gemm_ran = True
                        dx_lora = gemm.input_gradient(g_hidden, a, ctx.backend)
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
                gemm.assert_split_k_disabled()

            parts: list[str] = []
            if gemm_ran:
                parts.append(mot_routed_gemm_backend_id(x_gen.device))
            if bias_ran:
                if ctx.backend == "triton":
                    parts.append("triton.reduce_rows_fp32_left_fold")
                else:
                    parts.append("rl_engine._C.reduce_rows_fp32_left_fold")

        if parts:
            is_triton = ctx.backend == "triton"
            record_backward(
                "mot_routed_gemm",
                kernel_id="+".join(parts),
                impl="triton_mot_routed_gemm" if is_triton else "cuda_mot_routed_gemm",
                family="triton" if is_triton else "cuda",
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
    """Apply the BF16 understanding and generation projections on CUDA (SM80+)."""
    if x.device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("mot_routed_gemm requires an NVIDIA CUDA tensor")
    if torch.cuda.get_device_capability(x.device)[0] < 8:
        raise ValueError("mot_routed_gemm requires CUDA SM80+")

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
        backend = mot_routed_gemm_backend(x.device)
        gemm.configure_strict_backend(backend, required_symbols=("reduce_rows_fp32_left_fold",))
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
            gemm.assert_split_k_disabled()
    return y


class MotRoutedGemmCudaOp:
    """Registry entry point for strict CUDA (SM80+ / Hopper) routed GEMM."""

    __call__ = staticmethod(mot_routed_gemm)
