# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict two-expert SwiGLU MLP for CUDA (SM80+ / Hopper)."""

import os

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

_BAGEL_BACKEND_ENV = "RL_KERNEL_BAGEL_GEMM_BACKEND"
_SHARED_BACKEND_ENV = "RL_KERNEL_DET_GEMM_BACKEND"
_TRITON_BACKEND = "triton"
_TRITON_BACKEND_ID = "rlkernel.det_gemm.triton_nosplitk_cuda.v1"
_TRITON_BLOCK_M = 64
_TRITON_BLOCK_N = 64
_TRITON_BLOCK_K = 32
_TRITON_ACT_BLOCK = 1024

if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["M", "N", "K"])
    def _det_gemm_bf16_triton_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        # Pinned fixed-tile no-split-K GEMM with FP32 accumulation (SM80+).
        # 1D tile grid with 64-bit decoding avoids CUDA's 65,535 grid.y ceiling.
        m_i64 = M.to(tl.int64)
        n_i64 = N.to(tl.int64)
        k_i64 = K.to(tl.int64)
        tiles_n = tl.cdiv(n_i64, BLOCK_N)
        pid = tl.program_id(0).to(tl.int64)
        pid_m = pid // tiles_n
        pid_n = pid - pid_m * tiles_n
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        a_k_step = tl.full((), BLOCK_K, tl.int64) * stride_ak
        b_k_step = tl.full((), BLOCK_K, tl.int64) * stride_bk
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(k_i64, BLOCK_K)):
            k_rem = k_i64 - k.to(tl.int64) * BLOCK_K
            a = tl.load(
                a_ptrs, mask=(offs_m[:, None] < m_i64) & (offs_k[None, :] < k_rem), other=0.0
            )
            b = tl.load(
                b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < n_i64), other=0.0
            )
            acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
            a_ptrs += a_k_step
            b_ptrs += b_k_step
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        mask = (offs_m[:, None] < m_i64) & (offs_n[None, :] < n_i64)
        tl.store(c_ptrs, acc.to(tl.bfloat16), mask=mask)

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
        d_gate_ptr,
        d_up_ptr,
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
        tl.store(d_gate_ptr + offs, d_gate.to(tl.bfloat16), mask=mask)
        tl.store(d_up_ptr + offs, d_up.to(tl.bfloat16), mask=mask)


def _triton_bf16_mm(a: Tensor, b: Tensor) -> Tensor:
    m_size, k_size = a.shape
    n_size = b.shape[1]
    out = a.new_empty((m_size, n_size))
    if m_size == 0 or n_size == 0:
        return out
    if k_size == 0:
        out.zero_()
        return out
    grid = (triton.cdiv(m_size, _TRITON_BLOCK_M) * triton.cdiv(n_size, _TRITON_BLOCK_N),)
    _det_gemm_bf16_triton_kernel[grid](
        a,
        b,
        out,
        m_size,
        n_size,
        k_size,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=_TRITON_BLOCK_M,
        BLOCK_N=_TRITON_BLOCK_N,
        BLOCK_K=_TRITON_BLOCK_K,
        num_warps=4,
        num_stages=3,
    )
    return out


def mot_swiglu_mlp_backend(device: torch.device | None = None) -> str:
    """Resolve the active strict GEMM backend for CUDA SM80+ without silent fallback."""
    aliases = {"cuda": "sm90", "cublaslt": "cublaslt_nosplitk"}
    bagel_raw = os.getenv(_BAGEL_BACKEND_ENV, "").strip().lower()
    if bagel_raw:
        requested = aliases.get(bagel_raw, bagel_raw)
        if requested not in {"auto", "sm90", "cublaslt_nosplitk", _TRITON_BACKEND}:
            raise RuntimeError(
                f"{_BAGEL_BACKEND_ENV} must be 'auto', 'sm90', "
                f"'cublaslt_nosplitk', or '{_TRITON_BACKEND}', got {requested!r}"
            )
    else:
        shared_raw = os.getenv(_SHARED_BACKEND_ENV, "auto").strip().lower()
        requested = aliases.get(shared_raw, shared_raw)
        if requested not in {"auto", "sm90", "cublaslt_nosplitk"}:
            raise RuntimeError(
                f"{_SHARED_BACKEND_ENV} must be 'auto', 'sm90', or 'cublaslt_nosplitk', "
                f"got {requested!r}; set {_BAGEL_BACKEND_ENV}=triton to select the "
                "BAGEL SM80+ Triton backend without conflicting with shared det_gemm"
            )
    if requested == _TRITON_BACKEND:
        return _TRITON_BACKEND
    cc_major = torch.cuda.get_device_capability(device)[0]
    if requested == "auto":
        return det_gemm_backend() if cc_major == 9 else _TRITON_BACKEND
    if cc_major != 9:
        raise RuntimeError(f"mot_swiglu_mlp backend {requested!r} requires SM90")
    shared_backend = det_gemm_backend()
    if bagel_raw and shared_backend != requested:
        raise RuntimeError(
            f"{_BAGEL_BACKEND_ENV}={requested!r} conflicts with shared det_gemm backend "
            f"{shared_backend!r}; set {_SHARED_BACKEND_ENV}={requested!r} to pin a Hopper profile"
        )
    return shared_backend


def mot_swiglu_mlp_backend_id(device: torch.device | None = None) -> str:
    """Return the versioned identifier of the active strict MLP GEMM backend."""
    backend = mot_swiglu_mlp_backend(device)
    if backend == _TRITON_BACKEND:
        return _TRITON_BACKEND_ID
    return det_gemm_backend_id()


def _prepare_gemm(backend: str) -> None:
    if backend == _TRITON_BACKEND:
        if not _TRITON_AVAILABLE:
            raise RuntimeError("mot_swiglu_mlp triton backend requires triton")
        return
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
    for symbol in ("swiglu_packed_forward", "swiglu_packed_backward"):
        if not callable(getattr(_C, symbol, None)):
            raise RuntimeError(f"mot_swiglu_mlp requires rl_engine._C.{symbol}")


def _linear(a: Tensor, weight: Tensor, backend: str) -> Tensor:
    if backend == _TRITON_BACKEND:
        return _triton_bf16_mm(a, weight.t())
    return det_gemm_linear(a, weight)


def _input_gradient(grad: Tensor, weight: Tensor, backend: str) -> Tensor:
    if backend == _TRITON_BACKEND:
        return _triton_bf16_mm(grad, weight)
    return det_gemm_linear_input_gradient(grad, weight)


def _weight_gradient(a: Tensor, grad: Tensor, backend: str) -> Tensor:
    if backend == _TRITON_BACKEND:
        return _triton_bf16_mm(grad.t(), a)
    return det_gemm_linear_weight_gradient(a, grad)


def _swiglu_packed_forward(gate_up: Tensor, backend: str) -> Tensor:
    if backend == _TRITON_BACKEND:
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


def _swiglu_packed_backward(d_act: Tensor, gate_up: Tensor, backend: str) -> tuple[Tensor, Tensor]:
    if backend == _TRITON_BACKEND:
        d_act_c = d_act.contiguous()
        gate_up_c = gate_up.contiguous()
        rows, two_width = gate_up_c.shape
        width = two_width // 2
        d_gate = d_act_c.new_empty((rows, width))
        d_up = d_act_c.new_empty((rows, width))
        n = d_gate.numel()
        if n == 0:
            return d_gate, d_up
        grid = (triton.cdiv(n, _TRITON_ACT_BLOCK),)
        _swiglu_packed_bwd_triton_kernel[grid](
            d_act_c, gate_up_c, d_gate, d_up, n, width, BLOCK=_TRITON_ACT_BLOCK
        )
        return d_gate, d_up
    return _C.swiglu_packed_backward(d_act, gate_up)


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
            _prepare_gemm(ctx.gemm_backend)
            for indices, gate_up_weight, down_weight in (
                (und_indices, und_gate_up_weight, und_down_weight),
                (gen_indices, gen_gate_up_weight, gen_down_weight),
            ):
                x_save = gate_up_save = act_save = None
                if indices.numel():
                    x_expert = x.index_select(0, indices).contiguous()
                    gate_up = _linear(x_expert, gate_up_weight, ctx.gemm_backend)
                    act = _swiglu_packed_forward(gate_up, ctx.gemm_backend)
                    y.index_copy_(0, indices, _linear(act, down_weight, ctx.gemm_backend))
                    if gate_up_weight.requires_grad:
                        x_save = x_expert
                    if x.requires_grad or gate_up_weight.requires_grad:
                        gate_up_save = gate_up
                    if down_weight.requires_grad:
                        act_save = act
                saved.extend((indices, gate_up_weight, down_weight, x_save, gate_up_save, act_save))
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
            backend = mot_swiglu_mlp_backend(grad_y.device)
            if backend != ctx.gemm_backend:
                raise RuntimeError(
                    "mot_swiglu_mlp requires the same GEMM backend in forward and backward"
                )
            _prepare_gemm(backend)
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
                        d_down_weight = _weight_gradient(act, grad_expert, backend)
                    if need_x or need_gate_up:
                        gemm_ran = True
                        swiglu_ran = True
                        d_act = _input_gradient(grad_expert, down_weight, backend)
                        d_gate, d_up = _swiglu_packed_backward(d_act, gate_up, backend)
                        d_gate_up = torch.cat((d_gate, d_up), dim=-1).contiguous()
                        if need_x:
                            dx.index_copy_(
                                0,
                                indices,
                                _input_gradient(d_gate_up, gate_up_weight, backend),
                            )
                        if need_gate_up:
                            d_gate_up_weight = _weight_gradient(x_expert, d_gate_up, backend)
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
                    if backend == _TRITON_BACKEND
                    else "rl_engine._C.swiglu_packed_backward"
                )
            if parts:
                record_backward(
                    "mot_swiglu_mlp",
                    kernel_id="+".join(parts),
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
        if mot_swiglu_mlp_backend(x.device) == _TRITON_BACKEND:
            raise RuntimeError(
                "cuda-sm90 candidate refuses the Triton backend; "
                "use --candidate cuda or select an SM90 GEMM backend"
            )
        return mot_swiglu_mlp(x, *args, **kwargs)
