# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict two-expert SwiGLU MLP for CUDA (SM80+ / Hopper)."""

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False

from rl_engine.backends.cuda.gemm import bagel_strict_gemm as gemm
from rl_engine.backends.extension import _C
from rl_engine.contracts.operators.mot_routes import MotRoutes
from rl_engine.contracts.operators.mot_swiglu_mlp import validate_mot_swiglu_mlp_inputs
from rl_engine.ops.autograd.backward_runtime import record_backward

mot_swiglu_mlp_backend = gemm.bagel_gemm_backend
mot_swiglu_mlp_backend_id = gemm.bagel_gemm_backend_id

_TRITON_ACT_BLOCK = 1024

if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["n_elements", "width"])
    def _swiglu_packed_fwd_triton_kernel(
        gate_up_ptr,
        out_ptr,
        n_elements,
        width,
        BLOCK: tl.constexpr,
    ):
        # Match csrc/cuda/activation/activation.cu (libdevice expf + single BF16 cast).
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        width_i64 = width.to(tl.int64)
        mask = offs < n_elements
        row = offs // width_i64
        col = offs - row * width_i64
        gate_idx = row * (2 * width_i64) + col
        g = tl.load(gate_up_ptr + gate_idx, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gate_up_ptr + gate_idx + width_i64, mask=mask, other=0.0).to(tl.float32)
        s = tl.div_rn(1.0, 1.0 + libdevice.exp(-g))
        y = (g * s) * u
        tl.store(out_ptr + offs, y.to(tl.bfloat16), mask=mask)

    @triton.jit(do_not_specialize=["n_elements", "width"])
    def _swiglu_packed_bwd_triton_kernel(
        dy_ptr,
        gate_up_ptr,
        d_gate_up_ptr,
        n_elements,
        width,
        BLOCK: tl.constexpr,
    ):
        # Match csrc/cuda/activation/activation.cu::swiglu_packed_backward_kernel.
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        width_i64 = width.to(tl.int64)
        mask = offs < n_elements
        row = offs // width_i64
        col = offs - row * width_i64
        gate_idx = row * (2 * width_i64) + col
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_up_ptr + gate_idx, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gate_up_ptr + gate_idx + width_i64, mask=mask, other=0.0).to(tl.float32)
        s = tl.div_rn(1.0, 1.0 + libdevice.exp(-g))
        silu_g = g * s
        silu_grad = s * tl.fma(g, 1.0 - s, 1.0)
        d_up = dy * silu_g
        d_gate = (dy * u) * silu_grad
        tl.store(d_gate_up_ptr + gate_idx, d_gate.to(tl.bfloat16), mask=mask)
        tl.store(d_gate_up_ptr + gate_idx + width_i64, d_up.to(tl.bfloat16), mask=mask)


def _prepare_gemm(backend: str, device: torch.device) -> None:
    if backend == "triton" and not _TRITON_AVAILABLE:
        raise RuntimeError("mot_swiglu_mlp triton backend requires triton with CUDA libdevice")
    gemm.configure_strict_backend(
        backend,
        device=device,
        required_symbols=("swiglu_packed_forward", "swiglu_packed_backward_concat"),
    )


def _swiglu_packed_forward(gate_up: Tensor, backend: str) -> Tensor:
    if backend == "triton":
        gate_up_c = gate_up.contiguous()
        rows, two_width = gate_up_c.shape
        width = two_width // 2
        out = gate_up_c.new_empty((rows, width))
        n = out.numel()
        if n == 0:
            return out
        grid = (triton.cdiv(n, _TRITON_ACT_BLOCK),)
        _swiglu_packed_fwd_triton_kernel[grid](gate_up_c, out, n, width, BLOCK=_TRITON_ACT_BLOCK)
        return out
    return _C.swiglu_packed_forward(gate_up)


def _swiglu_packed_backward(d_act: Tensor, gate_up: Tensor, backend: str) -> Tensor:
    if backend == "triton":
        d_act_c = d_act.contiguous()
        gate_up_c = gate_up.contiguous()
        d_gate_up = torch.empty_like(gate_up_c)
        n = d_act_c.numel()
        if n == 0:
            return d_gate_up
        grid = (triton.cdiv(n, _TRITON_ACT_BLOCK),)
        _swiglu_packed_bwd_triton_kernel[grid](
            d_act_c, gate_up_c, d_gate_up, n, d_act_c.shape[1], BLOCK=_TRITON_ACT_BLOCK
        )
        return d_gate_up
    return _C.swiglu_packed_backward_concat(d_act, gate_up)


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
            ctx.gemm_backend = mot_swiglu_mlp_backend(x.device)
            _prepare_gemm(ctx.gemm_backend, x.device)
            for indices, gate_up_weight, down_weight in (
                (und_indices, und_gate_up_weight, und_down_weight),
                (gen_indices, gen_gate_up_weight, gen_down_weight),
            ):
                x_save = gate_up_save = act_save = None
                if indices.numel():
                    x_expert = x.index_select(0, indices).contiguous()
                    gate_up = gemm.linear(x_expert, gate_up_weight, ctx.gemm_backend)
                    act = _swiglu_packed_forward(gate_up, ctx.gemm_backend)
                    y.index_copy_(0, indices, gemm.linear(act, down_weight, ctx.gemm_backend))
                    if gate_up_weight.requires_grad:
                        x_save = x_expert
                    if x.requires_grad or gate_up_weight.requires_grad:
                        gate_up_save = gate_up
                    if down_weight.requires_grad:
                        act_save = act
                saved.extend(
                    (
                        indices,
                        gate_up_weight,
                        down_weight,
                        x_save,
                        gate_up_save,
                        act_save,
                    )
                )
        ctx.save_for_backward(*saved)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y: Tensor):
        (
            need_x,
            need_und_gate_up,
            need_und_down,
            need_gen_gate_up,
            need_gen_down,
            _,
            _,
        ) = ctx.needs_input_grad
        saved = ctx.saved_tensors
        grad_y = grad_y.to(torch.bfloat16).contiguous()
        dx = grad_y.new_empty(grad_y.shape) if need_x else None
        weight_grads = []
        with torch.cuda.device(grad_y.device), torch.autocast("cuda", enabled=False):
            backend = mot_swiglu_mlp_backend(grad_y.device)
            if backend != ctx.gemm_backend:
                raise RuntimeError(
                    "mot_swiglu_mlp requires the same GEMM backend in forward and backward"
                )
            _prepare_gemm(backend, grad_y.device)
            gemm_ran = False
            swiglu_ran = False
            for expert, need_gate_up, need_down in (
                (saved[:6], need_und_gate_up, need_und_down),
                (saved[6:], need_gen_gate_up, need_gen_down),
            ):
                indices, gate_up_weight, down_weight, x_expert, gate_up, act = expert
                d_gate_up_weight = d_down_weight = None
                if indices.numel():
                    grad_expert = grad_y.index_select(0, indices).contiguous()
                    if need_down:
                        gemm_ran = True
                        d_down_weight = gemm.weight_gradient(act, grad_expert, backend)
                    if need_x or need_gate_up:
                        gemm_ran = True
                        swiglu_ran = True
                        d_act = gemm.input_gradient(grad_expert, down_weight, backend)
                        d_gate_up = _swiglu_packed_backward(d_act, gate_up, backend)
                        if need_x:
                            dx.index_copy_(
                                0,
                                indices,
                                gemm.input_gradient(d_gate_up, gate_up_weight, backend),
                            )
                        if need_gate_up:
                            d_gate_up_weight = gemm.weight_gradient(x_expert, d_gate_up, backend)
                else:
                    if need_gate_up:
                        d_gate_up_weight = torch.zeros_like(gate_up_weight)
                    if need_down:
                        d_down_weight = torch.zeros_like(down_weight)
                weight_grads.extend((d_gate_up_weight, d_down_weight))
            parts: list[str] = []
            if gemm_ran:
                parts.append(mot_swiglu_mlp_backend_id(grad_y.device))
            if swiglu_ran:
                parts.append(
                    "triton.swiglu_packed_backward"
                    if backend == "triton"
                    else "rl_engine._C.swiglu_packed_backward_concat"
                )
            if parts:
                family = "triton" if backend == "triton" else "cuda"
                record_backward(
                    "mot_swiglu_mlp",
                    kernel_id="+".join(parts),
                    impl=f"{family}_mot_swiglu_mlp",
                    family=family,
                )
        return dx, *weight_grads, None, None


def mot_swiglu_mlp(
    x: Tensor,
    und_gate_up_weight: Tensor,
    und_down_weight: Tensor,
    gen_gate_up_weight: Tensor,
    gen_down_weight: Tensor,
    und_indices: Tensor | None = None,
    gen_indices: Tensor | None = None,
    *,
    routes: MotRoutes | None = None,
) -> Tensor:
    """Apply two BF16 experts using raw indices or a prevalidated pack of routes."""
    if not x.is_cuda or torch.version.hip is not None:
        raise ValueError("mot_swiglu_mlp requires an NVIDIA CUDA tensor")
    if torch.cuda.get_device_capability(x.device)[0] < 8:
        raise ValueError("mot_swiglu_mlp requires an NVIDIA CUDA SM80+ device")
    und_indices, gen_indices = validate_mot_swiglu_mlp_inputs(
        x,
        und_gate_up_weight,
        und_down_weight,
        gen_gate_up_weight,
        gen_down_weight,
        und_indices,
        gen_indices,
        routes=routes,
    )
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


class MotSwiGLUMLPSm90Op:
    """Hopper (SM90)-only validation entry point that rejects non-SM90/Triton execution."""

    op_class = "reduction"

    def __call__(self, x: Tensor, *args, **kwargs) -> Tensor:
        if not x.is_cuda or torch.version.hip is not None:
            raise ValueError("cuda-sm90 candidate requires an NVIDIA CUDA tensor")
        if torch.cuda.get_device_capability(x.device)[0] != 9:
            raise RuntimeError("cuda-sm90 candidate requires an NVIDIA Hopper (SM90) GPU")
        if mot_swiglu_mlp_backend(x.device) == "triton":
            raise RuntimeError(
                "cuda-sm90 candidate refuses the Triton backend; "
                "use --candidate cuda or select an SM90 GEMM backend"
            )
        return mot_swiglu_mlp(x, *args, **kwargs)
