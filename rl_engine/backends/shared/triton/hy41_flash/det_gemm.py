# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic fixed-schedule SM90 Triton GEMMs for Hy4.1-flash (RFC #1408 row 08).

Both kernels use fixed tile shapes, grouped CTA ordering for L2 locality,
int64 strides (supporting zero-copy transpose views), zero split-K, and zero
runtime autotuning:

- BF16 path (``_hy41_bf16_det_gemm_kernel``): SM90 BF16 Tensor Core MMA with
  mandatory FP32 accumulation (``out_dtype=tl.float32``), walking ``K`` in
  fixed ascending ``BK=64`` order and rounding once to BF16 on store.
- FP32 path (``_hy41_fp32_det_gemm_kernel``): IEEE FP32 ``tl.dot`` with
  ``input_precision="ieee"`` (zero TF32), walking ``K`` in fixed ascending
  ``BK=16`` order.

Because every output tile computes the entire ``K`` reduction in fixed order
with no split-K and no autotune, results are bitwise invariant under row
permutations and arbitrary batch sizes (``T=1`` matches any row in a larger
batch).
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU-only import fallback
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

BF16_KERNEL_ID = "rl_engine.backends.shared.triton.hy41_flash.det_gemm._hy41_bf16_det_gemm_kernel"
FP32_KERNEL_ID = "rl_engine.backends.shared.triton.hy41_flash.det_gemm._hy41_fp32_det_gemm_kernel"

# Pinned SM90 (NVIDIA H20) schedules. NEVER autotuned.
_BF16_BM, _BF16_BN, _BF16_BK, _BF16_GROUP_M = 64, 128, 64, 8
_BF16_NUM_WARPS, _BF16_NUM_STAGES = 4, 4

_FP32_BM, _FP32_BN, _FP32_BK, _FP32_GROUP_M = 64, 128, 16, 8
_FP32_NUM_WARPS, _FP32_NUM_STAGES = 4, 4

if _TRITON_AVAILABLE:

    @triton.jit
    def _hy41_bf16_det_gemm_kernel(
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
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        offs_k = tl.arange(0, BK).to(tl.int64)

        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BK)):
            k_rem = K - k * BK
            a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0)
            b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0)
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)
            a_ptrs += BK * stride_ak
            b_ptrs += BK * stride_bk

        c = acc.to(c_ptr.dtype.element_ty)
        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            c,
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )

    @triton.jit
    def _hy41_fp32_det_gemm_kernel(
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
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        offs_k = tl.arange(0, BK).to(tl.int64)

        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BK)):
            k_rem = K - k * BK
            a = tl.load(
                a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0
            ).to(tl.float32)
            b = tl.load(
                b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0
            ).to(tl.float32)
            acc = tl.dot(a, b, acc, input_precision="ieee")
            a_ptrs += BK * stride_ak
            b_ptrs += BK * stride_bk

        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            acc,
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )


def hy41_det_gemm_triton(a: Tensor, b: Tensor) -> Tensor:
    """Fixed-schedule deterministic GEMM supporting zero-copy transposed views."""
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is unavailable for Hy4.1-flash deterministic GEMM.")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("hy41_det_gemm_triton expects two 2-D tensors.")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"K mismatch: {a.shape[1]} vs {b.shape[0]}.")
    if not a.is_cuda or not b.is_cuda or a.device != b.device:
        raise RuntimeError("Inputs must share one CUDA device.")
    if a.dtype != b.dtype or a.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"Expected matching BF16 or FP32 dtypes, got a={a.dtype}, b={b.dtype}.")
    # Require non-negative strides for pointer stepping; otherwise make contiguous.
    if a.stride(0) < 0 or a.stride(1) < 0:
        a = a.contiguous()
    if b.stride(0) < 0 or b.stride(1) < 0:
        b = b.contiguous()

    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    if M == 0 or N == 0:
        return c

    if a.dtype == torch.bfloat16:
        grid = (triton.cdiv(M, _BF16_BM) * triton.cdiv(N, _BF16_BN),)
        _hy41_bf16_det_gemm_kernel[grid](
            a,
            b,
            c,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            BM=_BF16_BM,
            BN=_BF16_BN,
            BK=_BF16_BK,
            GROUP_M=_BF16_GROUP_M,
            num_warps=_BF16_NUM_WARPS,
            num_stages=_BF16_NUM_STAGES,
        )
    else:
        grid = (triton.cdiv(M, _FP32_BM) * triton.cdiv(N, _FP32_BN),)
        _hy41_fp32_det_gemm_kernel[grid](
            a,
            b,
            c,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            BM=_FP32_BM,
            BN=_FP32_BN,
            BK=_FP32_BK,
            GROUP_M=_FP32_GROUP_M,
            num_warps=_FP32_NUM_WARPS,
            num_stages=_FP32_NUM_STAGES,
        )
    return c


__all__ = [
    "BF16_KERNEL_ID",
    "FP32_KERNEL_ID",
    "_TRITON_AVAILABLE",
    "hy41_det_gemm_triton",
]
