# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic FP32 Triton kernels for Hy4.1-flash 4-stream iHC (RFC #1408 row 09).

All reductions run in strict IEEE FP32 with fixed loop order, zero atomics,
and no cuBLAS / TF32 calls so autocast-on and autocast-off executions produce
bitwise identical outputs and gradients.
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

KERNEL_DOT_RMS_FWD_ID = "rl_engine.backends.shared.triton.hy41_flash.ihc._ihc_rms_dot_fwd_kernel"
KERNEL_DOT_RMS_BWD_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.ihc._ihc_rms_dot_bwd_dflat_kernel"
)
KERNEL_DFN_BWD_ID = "rl_engine.backends.shared.triton.hy41_flash.ihc._ihc_dfn_bwd_kernel"
KERNEL_WRITEBACK_FWD_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.ihc._ihc_writeback_fwd_kernel"
)
KERNEL_WRITEBACK_BWD_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.ihc._ihc_writeback_bwd_dpost_kernel"
)

_BLOCK_D = 1024
_BLOCK_H = 1024
_NUM_WARPS = 4

if _TRITON_AVAILABLE:

    @triton.jit
    def _ihc_rms_dot_fwd_kernel(
        flat_ptr,  # [T, D] any float (loaded as fp32)
        fn_ptr,  # [M, D] fp32
        dot_ptr,  # [T, M] fp32
        inv_rms_ptr,  # [T] fp32
        D,
        M: tl.constexpr,
        rms_eps,
        BLOCK_D: tl.constexpr,
    ):
        """Compute per-token inv_rms and dot(flat[t], fn[m]) in fixed-order FP32."""
        row = tl.program_id(0).to(tl.int64)
        row_base = row * D

        # Pass 1: mean square in ascending BLOCK_D order.
        sum_sq = tl.zeros((), dtype=tl.float32)
        for start in range(0, D, BLOCK_D):
            cols = start + tl.arange(0, BLOCK_D)
            mask = cols < D
            x = tl.load(flat_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
            sum_sq = sum_sq + tl.sum(x * x, axis=0)
        inv_rms = tl.rsqrt(sum_sq / D + rms_eps)
        tl.store(inv_rms_ptr + row, inv_rms)

        # Pass 2: dot products for each output row m in [0, M) in ascending BLOCK_D order.
        for m in range(M):
            fn_base = m * D
            acc = tl.zeros((), dtype=tl.float32)
            for start in range(0, D, BLOCK_D):
                cols = start + tl.arange(0, BLOCK_D)
                mask = cols < D
                x = tl.load(flat_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
                w = tl.load(fn_ptr + fn_base + cols, mask=mask, other=0.0).to(tl.float32)
                acc = acc + tl.sum(x * w, axis=0)
            tl.store(dot_ptr + row * M + m, acc)

    @triton.jit
    def _ihc_rms_dot_bwd_dflat_kernel(
        flat_ptr,  # [T, D] fp32
        fn_ptr,  # [M, D] fp32
        g_dot_ptr,  # [T, M] fp32
        inv_rms_ptr,  # [T] fp32
        g_inv_rms_ptr,  # [T] fp32
        dflat_ptr,  # [T, D] fp32
        D,
        M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Per-token backward for dflat in fixed-order FP32."""
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        cols = blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = cols < D
        row_base = row * D

        inv_rms = tl.load(inv_rms_ptr + row)
        g_inv_rms = tl.load(g_inv_rms_ptr + row)
        rms_coeff = -(g_inv_rms * inv_rms * inv_rms * inv_rms) / D

        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for m in range(M):
            gd = tl.load(g_dot_ptr + row * M + m)
            w = tl.load(fn_ptr + m * D + cols, mask=mask, other=0.0).to(tl.float32)
            acc = acc + gd * w
        x = tl.load(flat_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        acc = acc + rms_coeff * x
        tl.store(dflat_ptr + row_base + cols, acc, mask=mask)

    @triton.jit
    def _ihc_dfn_bwd_kernel(
        flat_ptr,  # [T, D] fp32
        g_dot_ptr,  # [T, M] fp32
        dfn_ptr,  # [M, D] fp32
        T,
        D,
        M,
        BLOCK_D: tl.constexpr,
    ):
        """Deterministic ascending-token FP32 accumulation for dfn[m, d]."""
        m = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        cols = blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = cols < D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for t in range(T):
            gd = tl.load(g_dot_ptr + t * M + m)
            x = tl.load(flat_ptr + t * D + cols, mask=mask, other=0.0).to(tl.float32)
            acc = acc + gd * x
        tl.store(dfn_ptr + m * D + cols, acc, mask=mask)

    @triton.jit
    def _ihc_writeback_fwd_kernel(
        post_ptr,  # [T, S] fp32
        branch_ptr,  # [T, H] any float
        res_ptr,  # [T, S, H] any float
        out_ptr,  # [T, S, H] same dtype as res
        H,
        S: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Compute out[t, s, h] = (post[t, s] * branch[t, h] + res[t, s, h]).to(dtype)."""
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        cols = blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H
        b_val = tl.load(branch_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
        for s in range(S):
            p = tl.load(post_ptr + row * S + s).to(tl.float32)
            off = (row * S + s) * H + cols
            r_val = tl.load(res_ptr + off, mask=mask, other=0.0).to(tl.float32)
            out_val = p * b_val + r_val
            tl.store(out_ptr + off, out_val.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _ihc_writeback_bwd_dpost_kernel(
        grad_out_ptr,  # [T, S, H] fp32
        branch_ptr,  # [T, H] fp32
        dpost_ptr,  # [T, S] fp32
        H,
        S: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Fixed-order FP32 reduction for dpost[t, s] = sum_h grad_out[t, s, h] * branch[t, h]."""
        row = tl.program_id(0).to(tl.int64)
        for s in range(S):
            acc = tl.zeros((), dtype=tl.float32)
            for start in range(0, H, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                mask = cols < H
                g = tl.load(grad_out_ptr + (row * S + s) * H + cols, mask=mask, other=0.0).to(
                    tl.float32
                )
                b = tl.load(branch_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
                acc = acc + tl.sum(g * b, axis=0)
            tl.store(dpost_ptr + row * S + s, acc)


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is unavailable for Hy4.1-flash iHC kernels")


def ihc_rms_dot_fwd_triton(flat: Tensor, fn: Tensor, rms_eps: float) -> tuple[Tensor, Tensor]:
    """Compute ``dot = flat @ fn.T`` and ``inv_rms`` strictly in IEEE FP32."""
    _require_triton()
    flat_c = flat.contiguous().float()
    fn_c = fn.contiguous().float()
    T, D = flat_c.shape
    M = fn_c.shape[0]
    dot = torch.empty((T, M), device=flat_c.device, dtype=torch.float32)
    inv_rms = torch.empty((T,), device=flat_c.device, dtype=torch.float32)
    if T == 0:
        return dot, inv_rms
    _ihc_rms_dot_fwd_kernel[(T,)](
        flat_c,
        fn_c,
        dot,
        inv_rms,
        D,
        M=M,
        rms_eps=float(rms_eps),
        BLOCK_D=_BLOCK_D,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return dot, inv_rms


def ihc_rms_dot_bwd_triton(
    flat: Tensor,
    fn: Tensor,
    g_dot: Tensor,
    inv_rms: Tensor,
    g_inv_rms: Tensor,
) -> tuple[Tensor, Tensor]:
    """Deterministic FP32 backward for ``(flat, fn)`` with zero atomics."""
    _require_triton()
    flat_c = flat.contiguous().float()
    fn_c = fn.contiguous().float()
    g_dot_c = g_dot.contiguous().float()
    inv_rms_c = inv_rms.contiguous().float()
    g_inv_rms_c = g_inv_rms.contiguous().float()
    T, D = flat_c.shape
    M = fn_c.shape[0]
    dflat = torch.empty((T, D), device=flat_c.device, dtype=torch.float32)
    dfn = torch.zeros((M, D), device=fn_c.device, dtype=torch.float32)
    if T == 0:
        return dflat, dfn
    num_d_blocks = triton.cdiv(D, _BLOCK_D)
    _ihc_rms_dot_bwd_dflat_kernel[(T, num_d_blocks)](
        flat_c,
        fn_c,
        g_dot_c,
        inv_rms_c,
        g_inv_rms_c,
        dflat,
        D,
        M=M,
        BLOCK_D=_BLOCK_D,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    _ihc_dfn_bwd_kernel[(M, num_d_blocks)](
        flat_c,
        g_dot_c,
        dfn,
        T,
        D,
        M,
        BLOCK_D=_BLOCK_D,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return dflat, dfn


def ihc_writeback_fwd_triton(post: Tensor, branch_out: Tensor, residual: Tensor) -> Tensor:
    """Compute residual writeback in strict FP32 and round once to ``residual.dtype``."""
    _require_triton()
    post_c = post.contiguous().float()
    branch_c = branch_out.contiguous()
    res_c = residual.contiguous()
    T, S, H = res_c.shape
    out = torch.empty_like(res_c)
    if T == 0:
        return out
    grid = (T, triton.cdiv(H, _BLOCK_H))
    _ihc_writeback_fwd_kernel[grid](
        post_c,
        branch_c,
        res_c,
        out,
        H,
        S=S,
        BLOCK_H=_BLOCK_H,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return out


def ihc_writeback_bwd_dpost_triton(grad_out: Tensor, branch_out: Tensor) -> Tensor:
    """Fixed-order FP32 backward reduction for ``dpost``."""
    _require_triton()
    g_c = grad_out.contiguous().float()
    b_c = branch_out.contiguous().float()
    T, S, H = g_c.shape
    dpost = torch.empty((T, S), device=g_c.device, dtype=torch.float32)
    if T == 0:
        return dpost
    _ihc_writeback_bwd_dpost_kernel[(T,)](
        g_c,
        b_c,
        dpost,
        H,
        S=S,
        BLOCK_H=_BLOCK_H,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return dpost


__all__ = [
    "KERNEL_DFN_BWD_ID",
    "KERNEL_DOT_RMS_BWD_ID",
    "KERNEL_DOT_RMS_FWD_ID",
    "KERNEL_WRITEBACK_BWD_ID",
    "KERNEL_WRITEBACK_FWD_ID",
    "_TRITON_AVAILABLE",
    "ihc_rms_dot_bwd_triton",
    "ihc_rms_dot_fwd_triton",
    "ihc_writeback_bwd_dpost_triton",
    "ihc_writeback_fwd_triton",
]
