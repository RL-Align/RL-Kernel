# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic fused Triton GEMM + FP32 bias + tanh GELU (RFC #1352 row 08).

Prior art:
- ``#541`` (``@luoyueyuguang``, commit ``4e51cd05``): fused ``mlp_up_gemm_gelu``.
- ``#1364`` (``@daii-0818``, commit ``ab2bd52f``): Wan token linear & 2-stage
  deterministic FP32 bias-gradient reduction.

Every kernel uses pinned tile shapes (no autotuning, no split-K, no atomics):
- Forward (``_wan_ffn_up_gelu_fwd_kernel``): BF16 tensor-core ``tl.dot`` with
  FP32 accumulation in ascending K-tile order, FP32 bias add, precise libdevice
  tanh-approximate GELU in FP32, optional FP32 pre-activation emission from the
  same pass, and a single cast to ``out_dtype`` (BF16 or FP32).
- Backward:
  1. Elementwise ``_wan_gelu_tanh_bwd_kernel`` computes FP32 ``dpre``.
  2. ``db`` reduces FP32 ``dpre`` with a deterministic 2-stage Triton tree.
  3. ``dx`` and ``dW`` run ``_wan_det_matmul_kernel`` with pinned tiles and
     ascending K order (BF16 tensor cores for BF16 mode; ``input_precision="ieee"``
     TRUE FP32 when ``out_dtype == float32`` for pre-rounding verification).
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

KERNEL_ID = "rl_engine.backends.shared.triton.gemm.wan_ffn_up_gelu"
CONTRACT = "wan-ffn-up-gelu-triton-v1"

# Pinned tile schedule (no autotuning, no split-K).
_BLOCK_M = 128
_BLOCK_N = 128
_BLOCK_K = 32
_NUM_WARPS = 8
_NUM_STAGES = 3
_IEEE_BLOCK_M = 64
_IEEE_BLOCK_N = 64
_IEEE_BLOCK_K = 16
_IEEE_NUM_WARPS = 4
_IEEE_NUM_STAGES = 2

# Fixed 2-stage bias gradient reduction config.
_BIAS_ROWS_PER_CTA = 256
_BIAS_BLOCK_N = 64

_SQRT_2_OVER_PI = tl.constexpr(math.sqrt(2.0 / math.pi))
_GELU_COEFF = tl.constexpr(0.044715)
_ELEM_BLOCK = 1024


@triton.jit
def _gelu_tanh_f32(x):
    """FP32 tanh-approximate GELU using precise libdevice tanh."""
    x_f32 = x.to(tl.float32)
    x3 = x_f32 * x_f32 * x_f32
    inner = _SQRT_2_OVER_PI * (x_f32 + _GELU_COEFF * x3)
    return 0.5 * x_f32 * (1.0 + libdevice.tanh(inner))


@triton.jit
def _gelu_tanh_grad_f32(dy, pre):
    """FP32 VJP of tanh-approximate GELU using precise libdevice tanh."""
    z = pre.to(tl.float32)
    z2 = z * z
    inner = _SQRT_2_OVER_PI * (z + _GELU_COEFF * z * z2)
    t = libdevice.tanh(inner)
    sech2 = 1.0 - t * t
    d_inner = _SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_COEFF * z2)
    grad = 0.5 * (1.0 + t) + 0.5 * z * sech2 * d_inner
    return dy.to(tl.float32) * grad


@triton.jit
def _wan_ffn_up_gelu_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    pre_ptr,
    m_size,
    n_size,
    k_size,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_ym,
    stride_yn,
    stride_pm,
    stride_pn,
    HAS_BIAS: tl.constexpr,
    EMIT_PRE: tl.constexpr,
    OUT_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < m_size
    mask_n = offs_n < n_size

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, k_size, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < k_size
        a = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        )
        acc = tl.dot(a, tl.trans(b), acc=acc, out_dtype=tl.float32)

    if HAS_BIAS:
        bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]

    if EMIT_PRE:
        tl.store(
            pre_ptr + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn,
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    y = _gelu_tanh_f32(acc)
    out = y if OUT_FP32 else y.to(tl.bfloat16)
    tl.store(
        y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
        out,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _wan_det_matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    m_size,
    n_size,
    k_size,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    USE_IEEE: tl.constexpr,
    OUT_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fixed-order matmul ``C[M, N] = A[M, K] @ B[K, N]`` (no split-K, no atomics)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < m_size
    mask_n = offs_n < n_size

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, k_size, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < k_size
        a = tl.load(
            a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        if USE_IEEE:
            acc = tl.dot(
                a.to(tl.float32),
                b.to(tl.float32),
                acc=acc,
                input_precision="ieee",
                out_dtype=tl.float32,
            )
        else:
            acc = tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), acc=acc, out_dtype=tl.float32)

    out = acc if OUT_FP32 else acc.to(tl.bfloat16)
    tl.store(
        c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        out,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _wan_gelu_tanh_fwd_kernel(
    x_ptr,
    y_ptr,
    numel,
    OUT_FP32: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = _gelu_tanh_f32(x)
    out = y if OUT_FP32 else y.to(tl.bfloat16)
    tl.store(y_ptr + offs, out, mask=mask)


@triton.jit
def _wan_gelu_tanh_bwd_kernel(
    dy_ptr,
    pre_ptr,
    dpre_ptr,
    numel,
    OUT_FP32: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0)
    pre = tl.load(pre_ptr + offs, mask=mask, other=0.0)
    dpre = _gelu_tanh_grad_f32(dy, pre)
    out = dpre if OUT_FP32 else dpre.to(tl.bfloat16)
    tl.store(dpre_ptr + offs, out, mask=mask)


@triton.jit
def _wan_bias_grad_stage1_kernel(
    dpre_ptr,
    partial_ptr,
    m_size,
    n_size,
    stride_m,
    stride_n,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_size
    row_start = pid_r * ROWS_PER_CTA
    row_end = tl.minimum(row_start + ROWS_PER_CTA, m_size)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for row in range(row_start, row_end):
        vals = tl.load(dpre_ptr + row * stride_m + offs_n * stride_n, mask=mask_n, other=0.0)
        acc = acc + vals.to(tl.float32)
    tl.store(partial_ptr + pid_r * n_size + offs_n, acc, mask=mask_n)


@triton.jit
def _wan_bias_grad_stage2_kernel(
    partial_ptr,
    db_ptr,
    num_chunks,
    n_size,
    OUT_FP32: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_size
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for chunk in range(0, num_chunks):
        acc = acc + tl.load(partial_ptr + chunk * n_size + offs_n, mask=mask_n, other=0.0)
    out = acc if OUT_FP32 else acc.to(tl.bfloat16)
    tl.store(db_ptr + offs_n, out, mask=mask_n)


def ffn_up_gelu_forward(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    out_dtype: torch.dtype,
    emit_pre: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Launch fused deterministic FFN up + FP32 bias + tanh GELU forward."""
    m_size, k_size = x_2d.shape
    n_size = weight.shape[0]
    y = torch.empty((m_size, n_size), device=x_2d.device, dtype=out_dtype)
    pre = (
        torch.empty((m_size, n_size), device=x_2d.device, dtype=torch.float32)
        if emit_pre
        else None
    )
    grid = (triton.cdiv(m_size, _BLOCK_M), triton.cdiv(n_size, _BLOCK_N))
    _wan_ffn_up_gelu_fwd_kernel[grid](
        x_2d,
        weight,
        bias if bias is not None else weight,
        y,
        pre if pre is not None else y,
        m_size,
        n_size,
        k_size,
        x_2d.stride(0),
        x_2d.stride(1),
        weight.stride(0),
        weight.stride(1),
        y.stride(0),
        y.stride(1),
        pre.stride(0) if pre is not None else 0,
        pre.stride(1) if pre is not None else 0,
        HAS_BIAS=bias is not None,
        EMIT_PRE=emit_pre,
        OUT_FP32=(out_dtype == torch.float32),
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )
    return y, pre


def gelu_tanh_forward(x: torch.Tensor, *, out_dtype: torch.dtype) -> torch.Tensor:
    """Launch standalone deterministic tanh-approximate GELU forward."""
    xc = x.contiguous()
    y = torch.empty_like(xc, dtype=out_dtype)
    numel = xc.numel()
    if numel == 0:
        return y
    _wan_gelu_tanh_fwd_kernel[(triton.cdiv(numel, _ELEM_BLOCK),)](
        xc,
        y,
        numel,
        OUT_FP32=(out_dtype == torch.float32),
        BLOCK=_ELEM_BLOCK,
        num_warps=4,
    )
    return y


def gelu_tanh_backward(
    dy: torch.Tensor,
    pre: torch.Tensor,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Launch deterministic tanh-approximate GELU backward."""
    dy_c = dy.contiguous()
    pre_c = pre.contiguous()
    out = torch.empty_like(pre_c, dtype=out_dtype)
    numel = pre_c.numel()
    if numel == 0:
        return out
    _wan_gelu_tanh_bwd_kernel[(triton.cdiv(numel, _ELEM_BLOCK),)](
        dy_c,
        pre_c,
        out,
        numel,
        OUT_FP32=(out_dtype == torch.float32),
        BLOCK=_ELEM_BLOCK,
        num_warps=4,
    )
    return out


def det_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    use_ieee: bool,
) -> torch.Tensor:
    """Deterministic fixed-order matmul ``a @ b`` (no split-K, no autotune)."""
    m_size, k_size = a.shape
    n_size = b.shape[1]
    out = torch.empty((m_size, n_size), device=a.device, dtype=out_dtype)
    bm = _IEEE_BLOCK_M if use_ieee else _BLOCK_M
    bn = _IEEE_BLOCK_N if use_ieee else _BLOCK_N
    bk = _IEEE_BLOCK_K if use_ieee else _BLOCK_K
    nw = _IEEE_NUM_WARPS if use_ieee else _NUM_WARPS
    ns = _IEEE_NUM_STAGES if use_ieee else _NUM_STAGES
    grid = (triton.cdiv(m_size, bm), triton.cdiv(n_size, bn))
    _wan_det_matmul_kernel[grid](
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
        USE_IEEE=use_ieee,
        OUT_FP32=(out_dtype == torch.float32),
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        num_warps=nw,
        num_stages=ns,
    )
    return out


def bias_grad_fp32(dpre_f32: torch.Tensor, *, out_dtype: torch.dtype) -> torch.Tensor:
    """Deterministic 2-stage FP32 ascending-row bias gradient reduction."""
    m_size, n_size = dpre_f32.shape
    num_chunks = triton.cdiv(m_size, _BIAS_ROWS_PER_CTA)
    partial = torch.empty((num_chunks, n_size), device=dpre_f32.device, dtype=torch.float32)
    _wan_bias_grad_stage1_kernel[(num_chunks, triton.cdiv(n_size, _BIAS_BLOCK_N))](
        dpre_f32,
        partial,
        m_size,
        n_size,
        dpre_f32.stride(0),
        dpre_f32.stride(1),
        ROWS_PER_CTA=_BIAS_ROWS_PER_CTA,
        BLOCK_N=_BIAS_BLOCK_N,
        num_warps=4,
    )
    db = torch.empty((n_size,), device=dpre_f32.device, dtype=out_dtype)
    _wan_bias_grad_stage2_kernel[(triton.cdiv(n_size, _BIAS_BLOCK_N),)](
        partial,
        db,
        num_chunks,
        n_size,
        OUT_FP32=(out_dtype == torch.float32),
        BLOCK_N=_BIAS_BLOCK_N,
        num_warps=4,
    )
    return db
