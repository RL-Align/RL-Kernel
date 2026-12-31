# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic fused Triton GEMM + FP32 bias + tanh GELU (RFC #1352 row 08).

Prior art:
- ``#541`` (``@luoyueyuguang``, commit ``4e51cd05``): fused ``mlp_up_gemm_gelu``.
- ``#1364`` (``@daii-0818``, commit ``599e6d4b``): Wan token linear & 2-stage
  deterministic FP32 bias-gradient reduction.

Every kernel uses pinned tile shapes (no autotuning, no split-K, no atomics):
- Forward (``_wan_ffn_up_gelu_fwd_kernel``): aligned verbatim with ``#1364``
  ``CONFIG_BF16`` (``128 x 128 x 64``, ``num_warps=8``, ``num_stages=3``,
  ``enable_fp_fusion=False``, ``int64`` offsets, ``weight.t()`` operand) so the
  FP32 pre-activation is bitwise identical to
  ``wan_token_linear(..., out_dtype=torch.float32)``. Adds bias in FP32, applies
  precise libdevice tanh-approximate GELU in FP32, optionally emits FP32
  pre-activation from the same pass, and casts once to ``out_dtype``.
- Standalone ``gelu_tanh_forward`` and ``gelu_tanh_backward`` elementwise Triton
  kernels serve both the text-projection GELU and the fused backward VJP.
- Backward ``dX``, ``dW``, and ``db`` reuse Row 07 (``#1364``) directly in
  ``rl_engine.backends.cuda.gemm.wan_ffn_up_gelu`` (no duplicate GEMM or
  bias-reduction kernels here).
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

KERNEL_ID = "rl_engine.backends.shared.triton.gemm.wan_ffn_up_gelu"
CONTRACT = "wan-ffn-up-gelu-triton-v1"

# Pinned tile schedule matching Row 07 (#1364) CONFIG_BF16 (changing any changes bytes).
CONFIG_BF16 = dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, num_warps=8, num_stages=3)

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
    a_ptr,
    b_ptr,
    bias_ptr,
    y_ptr,
    pre_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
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
    om = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    on = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    ok = tl.arange(0, BLOCK_K).to(tl.int64)
    m_mask = om < M
    n_mask = on < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + ok
        k_mask = offs_k < K
        a = tl.load(
            a_ptr + om[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        b = tl.load(
            b_ptr + offs_k[:, None] * stride_bk + on[None, :] * stride_bn,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(a, b, acc)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + on, mask=n_mask, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]
    if EMIT_PRE:
        tl.store(
            pre_ptr + om[:, None] * stride_pm + on[None, :] * stride_pn,
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
        )
    y = _gelu_tanh_f32(acc)
    out = y if OUT_FP32 else y.to(tl.bfloat16)
    tl.store(
        y_ptr + om[:, None] * stride_ym + on[None, :] * stride_yn,
        out,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _wan_gelu_tanh_fwd_kernel(
    x_ptr,
    y_ptr,
    numel,
    OUT_FP32: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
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
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0)
    pre = tl.load(pre_ptr + offs, mask=mask, other=0.0)
    dpre = _gelu_tanh_grad_f32(dy, pre)
    out = dpre if OUT_FP32 else dpre.to(tl.bfloat16)
    tl.store(dpre_ptr + offs, out, mask=mask)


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
        torch.empty((m_size, n_size), device=x_2d.device, dtype=torch.float32) if emit_pre else None
    )
    if m_size == 0 or n_size == 0:
        return y, pre
    if k_size == 0:
        base = (
            torch.zeros((m_size, n_size), device=x_2d.device, dtype=torch.float32)
            if bias is None
            else bias.to(torch.float32).unsqueeze(0).expand(m_size, n_size).contiguous()
        )
        if emit_pre:
            pre = base
        y = gelu_tanh_forward(base, out_dtype=out_dtype)
        return y, pre
    w_t = weight.t()
    grid = (
        triton.cdiv(m_size, CONFIG_BF16["BLOCK_M"]),
        triton.cdiv(n_size, CONFIG_BF16["BLOCK_N"]),
    )
    with torch.cuda.device(x_2d.device):
        _wan_ffn_up_gelu_fwd_kernel[grid](
            x_2d,
            w_t,
            bias if bias is not None else y,
            y,
            pre if pre is not None else y,
            m_size,
            n_size,
            k_size,
            x_2d.stride(0),
            x_2d.stride(1),
            w_t.stride(0),
            w_t.stride(1),
            y.stride(0),
            y.stride(1),
            pre.stride(0) if pre is not None else 0,
            pre.stride(1) if pre is not None else 0,
            HAS_BIAS=bias is not None,
            EMIT_PRE=emit_pre,
            OUT_FP32=(out_dtype == torch.float32),
            BLOCK_M=CONFIG_BF16["BLOCK_M"],
            BLOCK_N=CONFIG_BF16["BLOCK_N"],
            BLOCK_K=CONFIG_BF16["BLOCK_K"],
            num_warps=CONFIG_BF16["num_warps"],
            num_stages=CONFIG_BF16["num_stages"],
            enable_fp_fusion=False,
        )
    return y, pre


def gelu_tanh_forward(x: torch.Tensor, *, out_dtype: torch.dtype) -> torch.Tensor:
    """Launch standalone deterministic tanh-approximate GELU forward."""
    xc = x.contiguous()
    y = torch.empty_like(xc, dtype=out_dtype)
    numel = xc.numel()
    if numel == 0:
        return y
    with torch.cuda.device(xc.device):
        _wan_gelu_tanh_fwd_kernel[(triton.cdiv(numel, _ELEM_BLOCK),)](
            xc,
            y,
            numel,
            OUT_FP32=(out_dtype == torch.float32),
            BLOCK=_ELEM_BLOCK,
            num_warps=4,
            enable_fp_fusion=False,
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
    with torch.cuda.device(pre_c.device):
        _wan_gelu_tanh_bwd_kernel[(triton.cdiv(numel, _ELEM_BLOCK),)](
            dy_c,
            pre_c,
            out,
            numel,
            OUT_FP32=(out_dtype == torch.float32),
            BLOCK=_ELEM_BLOCK,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


__all__ = [
    "CONFIG_BF16",
    "CONTRACT",
    "KERNEL_ID",
    "ffn_up_gelu_forward",
    "gelu_tanh_backward",
    "gelu_tanh_forward",
]
