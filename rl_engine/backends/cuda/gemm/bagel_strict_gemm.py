# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared deterministic GEMM profiles for BAGEL projections on CUDA SM80+."""

import os
from contextlib import nullcontext
from functools import lru_cache
from threading import Lock

import torch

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

_SETUP_LOCK = Lock()
_INITIALIZED: set[tuple[int, int, str]] = set()
_CUBLASLT_UNSUPPORTED = (
    "BAGEL cublaslt_nosplitk requires PyTorch with tuple reduction controls "
    "and a readable BF16 Split-K flag"
)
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
                a_ptrs,
                mask=(offs_m[:, None] < m_i64) & (offs_k[None, :] < k_rem),
                other=0.0,
            )
            b = tl.load(
                b_ptrs,
                mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < n_i64),
                other=0.0,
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
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise TypeError("BAGEL Triton GEMM requires two BF16 operands")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0] or a.device != b.device:
        raise ValueError("BAGEL Triton GEMM requires [M, K] and [K, N] on the same device")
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


@lru_cache(maxsize=32)
def _backend_pins(shared_raw: str, bagel_raw: str) -> tuple[str, str]:
    """Parse and validate a pair of environment values, independent of the device."""
    aliases = {"cuda": "sm90", "cublaslt": "cublaslt_nosplitk"}
    shared_raw = shared_raw.strip().lower()
    bagel_raw = bagel_raw.strip().lower() or "auto"
    shared = aliases.get(shared_raw, shared_raw)
    bagel = aliases.get(bagel_raw, bagel_raw)
    if shared not in {"auto", "sm90", "cublaslt_nosplitk"}:
        raise RuntimeError(
            f"{_SHARED_BACKEND_ENV} must be 'auto', 'sm90', or 'cublaslt_nosplitk', "
            f"got {shared!r}; unset it and set {_BAGEL_BACKEND_ENV}=triton for Triton"
        )
    if bagel not in {"auto", "sm90", "cublaslt_nosplitk", _TRITON_BACKEND}:
        raise RuntimeError(
            f"{_BAGEL_BACKEND_ENV} must be 'auto', 'sm90', "
            f"'cublaslt_nosplitk', or '{_TRITON_BACKEND}', got {bagel!r}"
        )
    if shared != "auto" and bagel not in {"auto", shared}:
        raise RuntimeError(
            f"{_BAGEL_BACKEND_ENV}={bagel!r} conflicts with {_SHARED_BACKEND_ENV}={shared!r}"
        )
    return shared, shared if bagel == "auto" else bagel


@lru_cache(maxsize=32)
def _hopper_auto_backend(pid: int, index: int, workspace: str, workspace_size: str) -> str:
    # The shared resolver reads the current device and both workspace settings.
    # Include them in the key so changes between forward and backward are visible.
    with torch.cuda.device(index):
        return det_gemm_backend()


def bagel_gemm_backend(device: torch.device | None = None) -> str:
    """Resolve the active strict GEMM backend for CUDA SM80+ without silent fallback."""
    shared, requested = _backend_pins(
        os.getenv(_SHARED_BACKEND_ENV, "auto"), os.getenv(_BAGEL_BACKEND_ENV, "")
    )
    cc_major = torch.cuda.get_device_capability(device)[0]
    if cc_major < 8:
        raise RuntimeError("BAGEL GEMM requires SM80+")
    if requested == _TRITON_BACKEND:
        return _TRITON_BACKEND
    if cc_major != 9:
        if requested == "auto":
            return _TRITON_BACKEND
        raise RuntimeError(f"BAGEL GEMM backend {requested!r} requires SM90")
    if shared != "auto":
        return shared
    index = torch.device(device).index if device is not None else None
    shared_backend = _hopper_auto_backend(
        os.getpid(),
        torch.cuda.current_device() if index is None else index,
        os.getenv("CUBLAS_WORKSPACE_CONFIG", ""),
        os.getenv("CUBLASLT_WORKSPACE_SIZE", ""),
    )
    if requested != "auto" and shared_backend != requested:
        raise RuntimeError(
            f"{_BAGEL_BACKEND_ENV}={requested!r} conflicts with shared det_gemm backend "
            f"{shared_backend!r}; set {_SHARED_BACKEND_ENV}={requested!r} to pin a Hopper profile"
        )
    return shared_backend


def bagel_gemm_backend_id(device: torch.device | None = None) -> str:
    """Return the versioned identifier of the active strict GEMM backend."""
    backend = bagel_gemm_backend(device)
    if backend == _TRITON_BACKEND:
        return _TRITON_BACKEND_ID
    with torch.cuda.device(device):
        return det_gemm_backend_id()


def assert_split_k_disabled() -> None:
    if torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k is not False:
        raise RuntimeError("strict cublaslt_nosplitk requires BF16 Split-K disabled")


def _configure_reductions(matmul, *, first_use: bool) -> None:
    # These flags belong to the process. Other operators may change them even
    # when the selected device and profile are unchanged.
    if not first_use and (
        matmul.allow_bf16_reduced_precision_reduction_split_k is False
        and getattr(matmul, "allow_bf16_reduced_precision_reduction", None) is False
        and getattr(matmul, "allow_fp16_reduced_precision_reduction", None) is False
        and getattr(matmul, "allow_fp16_reduced_precision_reduction_split_k", False) is False
    ):
        return
    try:
        # A scalar False disables reduced precision but permits Split-K.
        matmul.allow_bf16_reduced_precision_reduction = (False, False)
        matmul.allow_fp16_reduced_precision_reduction = (False, False)
    except (AttributeError, TypeError, RuntimeError) as exc:
        raise RuntimeError(_CUBLASLT_UNSUPPORTED) from exc
    assert_split_k_disabled()


def configure_strict_backend(
    backend: str,
    *,
    device: torch.device | None = None,
    required_symbols: tuple[str, ...] = (),
) -> None:
    """Initialize once per process, target CUDA device and strict profile."""
    if backend == _TRITON_BACKEND:
        if not _TRITON_AVAILABLE:
            raise RuntimeError("BAGEL triton backend requires triton")
        return
    if backend not in {"sm90", "cublaslt_nosplitk"}:
        raise RuntimeError(f"Unknown BAGEL GEMM backend {backend!r}")

    if backend == "cublaslt_nosplitk":
        matmul = torch.backends.cuda.matmul
        # Check before DetGemmOp changes the process-wide BLAS configuration.
        if not hasattr(matmul, "allow_bf16_reduced_precision_reduction_split_k"):
            raise RuntimeError(_CUBLASLT_UNSUPPORTED)

    target = torch.cuda.device(device) if device is not None else nullcontext()
    with target, _SETUP_LOCK:
        key = (os.getpid(), torch.cuda.current_device(), backend)
        first_use = key not in _INITIALIZED
        if first_use:
            # Complete det_gemm's lazy scalar setup before applying strict flags.
            DetGemmOp()
        if backend == "cublaslt_nosplitk":
            _configure_reductions(matmul, first_use=first_use)

        # A different operator can require additional symbols on the same device.
        # Keep DetGemmOp's extension contract live on cache hits as well.
        for symbol in (
            "det_gemm_fwd",
            "det_gemm_fwd_rhs_transposed",
            "det_gemm_db_transposed",
            *required_symbols,
        ):
            if not callable(getattr(_C, symbol, None)):
                raise RuntimeError(f"BAGEL GEMM requires rl_engine._C.{symbol}")
        if first_use:
            _INITIALIZED.add(key)


def linear(rows: torch.Tensor, weight: torch.Tensor, backend: str) -> torch.Tensor:
    if rows.numel() and weight.numel():
        if backend == _TRITON_BACKEND:
            return _triton_bf16_mm(rows, weight.t())
        return det_gemm_linear(rows, weight)
    return rows.new_zeros((rows.shape[0], weight.shape[0]))


def input_gradient(grad: torch.Tensor, weight: torch.Tensor, backend: str) -> torch.Tensor:
    if grad.numel() and weight.numel():
        if backend == _TRITON_BACKEND:
            return _triton_bf16_mm(grad, weight)
        return det_gemm_linear_input_gradient(grad, weight)
    return grad.new_zeros((grad.shape[0], weight.shape[1]))


def weight_gradient(rows: torch.Tensor, grad: torch.Tensor, backend: str) -> torch.Tensor:
    if rows.numel() and grad.numel():
        if backend == _TRITON_BACKEND:
            return _triton_bf16_mm(grad.t(), rows)
        return det_gemm_linear_weight_gradient(rows, grad)
    return rows.new_zeros((grad.shape[1], rows.shape[1]))


def bias_gradient(grad: torch.Tensor, backend: str) -> torch.Tensor:
    """Reduce rows in supplied order, accumulating in FP32 and rounding once."""
    if not grad.numel():
        return grad.new_zeros((grad.shape[1],))
    if backend == _TRITON_BACKEND:
        return _triton_reduce_rows_fp32_left_fold(grad).to(grad.dtype)
    return _C.reduce_rows_fp32_left_fold(grad.float()).to(grad.dtype)
