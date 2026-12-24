# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fused LoRA epilogue & tanh-GELU backward Triton kernels (RFC #1352 row 13).

Eliminates the ``(M, N)`` FP32 ``delta = z @ B^T`` HBM round-trip and replaces
6 eager PyTorch elementwise launches in tanh-GELU backward with one coalesced
Triton kernel pass.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    libdevice = None  # type: ignore[assignment]
    HAS_TRITON = False

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_GELU_COEFF = 0.044715
_ELEM_BLOCK = 1024

if HAS_TRITON:

    @triton.jit
    def _fused_base_plus_lora_kernel(
        BASE,
        Z,
        B_T,
        OUT,
        PRE,
        M,
        N,
        R: tl.constexpr,
        SCALE,
        stride_bm,
        stride_bn,
        stride_zm,
        stride_zr,
        stride_br,
        stride_bn_t,
        stride_om,
        stride_on,
        stride_pm,
        stride_pn,
        APPLY_GELU: tl.constexpr,
        EMIT_PRE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = on < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for r in range(0, R):
            z_val = tl.load(Z + row * stride_zm + r * stride_zr).to(tl.float32)
            b_val = tl.load(B_T + r * stride_br + on * stride_bn_t, mask=n_mask, other=0.0).to(
                tl.float32
            )
            acc = acc + z_val * b_val
        base_val = tl.load(BASE + row * stride_bm + on * stride_bn, mask=n_mask, other=0.0).to(
            tl.float32
        )
        pre = base_val + SCALE * acc
        if EMIT_PRE:
            tl.store(PRE + row * stride_pm + on * stride_pn, pre, mask=n_mask)
        if APPLY_GELU:
            inner = 0.7978845608028654 * (pre + 0.044715 * pre * pre * pre)
            out = 0.5 * pre * (1.0 + libdevice.tanh(inner))
        else:
            out = pre
        tl.store(OUT + row * stride_om + on * stride_on, out.to(OUT.dtype.element_ty), mask=n_mask)

    @triton.jit
    def _fused_gelu_tanh_bwd_kernel(
        PRE,
        DY,
        DPRE,
        NUMEL,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < NUMEL
        p = tl.load(PRE + idx, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + idx, mask=mask, other=0.0).to(tl.float32)
        inner = 0.7978845608028654 * (p + 0.044715 * p * p * p)
        th = libdevice.tanh(inner)
        sech2 = 1.0 - th * th
        d_inner = 0.7978845608028654 * (1.0 + 0.134145 * p * p)
        dpre = dy * (0.5 * (1.0 + th) + 0.5 * p * sech2 * d_inner)
        tl.store(DPRE + idx, dpre.to(DPRE.dtype.element_ty), mask=mask)


def fused_base_plus_lora(
    base_fp32: torch.Tensor,
    z_fp32: torch.Tensor,
    b_t_fp32: torch.Tensor,
    scale: float,
    *,
    out_dtype: torch.dtype,
    apply_gelu: bool = False,
    emit_pre: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute ``round(gelu?(base_fp32 + scale * (z @ b_t)))`` in a single pass."""
    m, n = base_fp32.shape
    r = z_fp32.shape[1]
    out = torch.empty((m, n), device=base_fp32.device, dtype=out_dtype)
    pre = torch.empty((m, n), device=base_fp32.device, dtype=torch.float32) if emit_pre else None
    if m == 0 or n == 0:
        return out, pre
    block_n = 256
    with torch.cuda.device(base_fp32.device):
        _fused_base_plus_lora_kernel[(m, triton.cdiv(n, block_n))](
            base_fp32,
            z_fp32,
            b_t_fp32,
            out,
            pre if pre is not None else out,
            m,
            n,
            R=r,
            SCALE=float(scale),
            stride_bm=base_fp32.stride(0),
            stride_bn=base_fp32.stride(1),
            stride_zm=z_fp32.stride(0),
            stride_zr=z_fp32.stride(1),
            stride_br=b_t_fp32.stride(0),
            stride_bn_t=b_t_fp32.stride(1),
            stride_om=out.stride(0),
            stride_on=out.stride(1),
            stride_pm=pre.stride(0) if pre is not None else 0,
            stride_pn=pre.stride(1) if pre is not None else 0,
            APPLY_GELU=apply_gelu,
            EMIT_PRE=emit_pre,
            BLOCK_N=block_n,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out, pre


def fused_gelu_tanh_bwd(
    pre_fp32: torch.Tensor, dy: torch.Tensor, *, out_dtype: torch.dtype
) -> torch.Tensor:
    dpre = torch.empty(pre_fp32.shape, device=pre_fp32.device, dtype=out_dtype)
    numel = pre_fp32.numel()
    if numel == 0:
        return dpre
    with torch.cuda.device(pre_fp32.device):
        _fused_gelu_tanh_bwd_kernel[(triton.cdiv(numel, _ELEM_BLOCK),)](
            pre_fp32,
            dy,
            dpre,
            numel,
            BLOCK=_ELEM_BLOCK,
            num_warps=8,
            enable_fp_fusion=False,
        )
    return dpre
