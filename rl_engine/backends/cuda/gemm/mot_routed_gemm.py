# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict CUDA (SM80+ / Hopper) implementation of BAGEL's routed projection."""

import os

import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl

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
from rl_engine.contracts.operators.mot_routed_gemm import validate_mot_routed_gemm
from rl_engine.ops.autograd.backward_runtime import record_backward

_BAGEL_BACKEND_ENV = "RL_KERNEL_BAGEL_GEMM_BACKEND"
_SHARED_BACKEND_ENV = "RL_KERNEL_DET_GEMM_BACKEND"
_TRITON_BACKEND = "triton"
_TRITON_BACKEND_ID = "rlkernel.det_gemm.triton_nosplitk_cuda.v1"
_TRITON_BLOCK_M = 64
_TRITON_BLOCK_N = 64
_TRITON_BLOCK_K = 32
_TRITON_REDUCE_BLOCK = 256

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

    @triton.jit(do_not_specialize=["rows", "cols"])
    def _reduce_rows_fp32_left_fold_triton_kernel(
        x_ptr,
        out_ptr,
        rows,
        cols,
        stride_row,
        stride_col,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_c = pid * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask = offs_c < cols
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for r in range(0, rows):
            row_offset = r.to(tl.int64) * stride_row
            val = tl.load(x_ptr + row_offset + offs_c * stride_col, mask=mask, other=0.0).to(
                tl.float32
            )
            acc = acc + val
        tl.store(out_ptr + offs_c, acc, mask=mask)


def _triton_bf16_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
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


def _triton_reduce_rows_fp32_left_fold(x: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    out = torch.empty((cols,), device=x.device, dtype=torch.float32)
    if cols == 0:
        return out
    if rows == 0:
        out.zero_()
        return out
    grid = (triton.cdiv(cols, _TRITON_REDUCE_BLOCK),)
    _reduce_rows_fp32_left_fold_triton_kernel[grid](
        x,
        out,
        rows,
        cols,
        x.stride(0),
        x.stride(1),
        BLOCK_C=_TRITON_REDUCE_BLOCK,
    )
    return out


def mot_routed_gemm_backend(device: torch.device | None = None) -> str:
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
        raise RuntimeError(f"mot_routed_gemm backend {requested!r} requires SM90")
    shared_backend = det_gemm_backend()
    if bagel_raw and shared_backend != requested:
        raise RuntimeError(
            f"{_BAGEL_BACKEND_ENV}={requested!r} conflicts with shared det_gemm backend "
            f"{shared_backend!r}; set {_SHARED_BACKEND_ENV}={requested!r} to pin a Hopper profile"
        )
    return shared_backend


def mot_routed_gemm_backend_id(device: torch.device | None = None) -> str:
    """Return the versioned identifier of the active strict routed GEMM backend."""
    backend = mot_routed_gemm_backend(device)
    if backend == _TRITON_BACKEND:
        return _TRITON_BACKEND_ID
    return det_gemm_backend_id()


def _assert_split_k_disabled() -> None:
    if torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k is not False:
        raise RuntimeError("strict cublaslt_nosplitk requires BF16 Split-K disabled")


def _configure_strict_backend(backend: str) -> None:
    if backend == _TRITON_BACKEND:
        if not _TRITON_AVAILABLE:
            raise RuntimeError("mot_routed_gemm triton backend requires triton")
        return
    # Base lazy configuration writes scalar reduction flags. Complete it first.
    DetGemmOp()
    if not callable(getattr(_C, "reduce_rows_fp32_left_fold", None)):
        raise RuntimeError("mot_routed_gemm requires _C.reduce_rows_fp32_left_fold")
    if backend == "cublaslt_nosplitk":
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (False, False)
        _assert_split_k_disabled()


def _linear(rows, weight, backend: str = "sm90"):
    if rows.numel() and weight.numel():
        if backend == _TRITON_BACKEND:
            return _triton_bf16_mm(rows, weight.t())
        return det_gemm_linear(rows, weight)
    return rows.new_zeros((rows.shape[0], weight.shape[0]))


def _input_gradient(grad, weight, backend: str = "sm90"):
    if grad.numel() and weight.numel():
        if backend == _TRITON_BACKEND:
            return _triton_bf16_mm(grad, weight)
        return det_gemm_linear_input_gradient(grad, weight)
    return grad.new_zeros((grad.shape[0], weight.shape[1]))


def _weight_gradient(rows, grad, backend: str = "sm90"):
    if rows.numel() and grad.numel():
        if backend == _TRITON_BACKEND:
            return _triton_bf16_mm(grad.t(), rows)
        return det_gemm_linear_weight_gradient(rows, grad)
    return rows.new_zeros((grad.shape[1], rows.shape[1]))


def _project(rows, weight, bias, backend: str):
    mm = _linear(rows, weight, backend)
    if bias is not None:
        return (mm.float() + bias.float()).to(rows.dtype)
    return mm


def _bias_gradient(grad, bias, backend: str):
    if grad.numel():
        if backend == _TRITON_BACKEND:
            return _triton_reduce_rows_fp32_left_fold(grad).to(bias.dtype)
        return _C.reduce_rows_fp32_left_fold(grad.float()).to(bias.dtype)
    return torch.zeros_like(bias)


class _MotRoutedGemmFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, uw, gw, und, gen, ub, gb, a, b, scale, backend):
        x_und = x.index_select(0, und).contiguous()
        x_gen = x.index_select(0, gen).contiguous()
        y_und = _project(x_und, uw, ub, backend)
        y_gen = _project(x_gen, gw, gb, backend)
        hidden = None
        if a is not None and gen.numel():
            hidden = _linear(x_gen, a, backend)
            delta = _linear(hidden, b, backend)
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
            _configure_strict_backend(ctx.backend)
            grad_y = grad_y.to(x_gen.dtype).contiguous()
            g_und = grad_y.index_select(0, und).contiguous()
            g_gen = grad_y.index_select(0, gen).contiguous()
            gemm_ran = False
            bias_ran = False
            if need_uw:
                if x_und.numel() and g_und.numel():
                    gemm_ran = True
                duw = _weight_gradient(x_und, g_und, ctx.backend)
            else:
                duw = None
            if need_gw:
                if x_gen.numel() and g_gen.numel():
                    gemm_ran = True
                dgw = _weight_gradient(x_gen, g_gen, ctx.backend)
            else:
                dgw = None
            if need_ub:
                if g_und.numel():
                    bias_ran = True
                dub = _bias_gradient(g_und, ub, ctx.backend)
            else:
                dub = None
            if need_gb:
                if g_gen.numel():
                    bias_ran = True
                dgb = _bias_gradient(g_gen, gb, ctx.backend)
            else:
                dgb = None
            if need_x:
                if (g_und.numel() and uw.numel()) or (g_gen.numel() and gw.numel()):
                    gemm_ran = True
                dx_und = _input_gradient(g_und, uw, ctx.backend)
                dx_gen = _input_gradient(g_gen, gw, ctx.backend)
            else:
                dx_und = dx_gen = None

            da = db = None
            if hidden is not None and (need_x or need_a or need_b):
                g_delta = (g_gen.float() * float(ctx.scale)).to(x_gen.dtype)
                if need_b:
                    if hidden.numel() and g_delta.numel():
                        gemm_ran = True
                    db = _weight_gradient(hidden, g_delta, ctx.backend)
                if need_x or need_a:
                    if g_delta.numel() and b.numel():
                        gemm_ran = True
                    g_hidden = _input_gradient(g_delta, b, ctx.backend)
                    if need_a:
                        if x_gen.numel() and g_hidden.numel():
                            gemm_ran = True
                        da = _weight_gradient(x_gen, g_hidden, ctx.backend)
                    if need_x:
                        if g_hidden.numel() and a.numel():
                            gemm_ran = True
                        dx_lora = _input_gradient(g_hidden, a, ctx.backend)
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

            parts: list[str] = []
            if gemm_ran:
                parts.append(mot_routed_gemm_backend_id(x_gen.device))
            if bias_ran:
                if ctx.backend == _TRITON_BACKEND:
                    parts.append("triton.reduce_rows_fp32_left_fold")
                else:
                    parts.append("rl_engine._C.reduce_rows_fp32_left_fold")

        if parts:
            is_triton = ctx.backend == _TRITON_BACKEND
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
    """Registry entry point for strict CUDA (SM80+ / Hopper) routed GEMM."""

    __call__ = staticmethod(mot_routed_gemm)
