# SPDX-License-Identifier: Apache-2.0
"""INK-17 O projection with the residual add fused into the GEMM epilogue.

The main loop is the pinned ``det_gemm`` FP32 tile (64x64x32, BF16 operands
promoted to FP32, no TF32, no split-K, whole K walked in fixed order), so the
projection equals ``_triton_gemm(a, w.t(), output_dtype=torch.float32)`` bit
for bit; the epilogue adds the optional bias and the residual in FP32 and
casts once. Rows are independent of the row count.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._common import require_cuda

KERNEL_ID = "rl_engine.triton.inkling2_ws1.o_residual[det_gemm_fp32 64x64x32,residual-epilogue]"


@triton.jit(do_not_specialize=["M"])
def _o_residual_kernel(
    a_ptr,
    b_ptr,
    res_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_rm,
    stride_cm,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_m[:, None].to(tl.int64) * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a.to(tl.float32), b.to(tl.float32), allow_tf32=False)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    if HAS_BIAS:
        acc = acc + tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)[None, :]
    residual = tl.load(
        res_ptr + offs_m[:, None].to(tl.int64) * stride_rm + offs_n[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    out = acc + residual
    tl.store(
        c_ptr + offs_m[:, None].to(tl.int64) * stride_cm + offs_n[None, :],
        out.to(c_ptr.dtype.element_ty),
        mask=mask,
    )


def o_residual_forward(
    attention: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """``(attention @ weight.T [+ bias] + residual)`` in FP32, one cast to ``out_dtype``."""
    from rl_engine.backends.shared.triton.gemm.det_gemm import _BLOCK_K, _BLOCK_M, _BLOCK_N

    require_cuda(attention, residual, weight)
    attention = attention.contiguous()
    residual = residual.contiguous()
    # B = weight.T as a contiguous [K, N] copy, as _triton_gemm_fp32 does. Reading weight.T
    # through strides gives the same bits (one sequential FMA chain over K per output) but is
    # about 3x slower under Triton 3.8.0, which lowers this dot to FFMA.
    b = weight.t().contiguous()
    m, k = attention.shape
    n = b.shape[1]
    out = torch.empty((m, n), device=attention.device, dtype=out_dtype)
    if m and n:
        grid = (triton.cdiv(m, _BLOCK_M), triton.cdiv(n, _BLOCK_N))
        _o_residual_kernel[grid](
            attention,
            b,
            residual,
            bias if bias is not None else residual,
            out,
            m,
            n,
            k,
            attention.stride(0),
            attention.stride(1),
            b.stride(0),
            b.stride(1),
            residual.stride(0),
            out.stride(0),
            HAS_BIAS=bias is not None,
            BLOCK_M=_BLOCK_M,
            BLOCK_N=_BLOCK_N,
            BLOCK_K=_BLOCK_K,
        )
    return out


__all__ = ["KERNEL_ID", "o_residual_forward"]
