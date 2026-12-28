# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic FP32 Triton kernels for Hy4.1-flash 4-stream iHC (RFC #1408 row 09).

All reductions run in strict IEEE FP32 with fixed ascending loop order,
``enable_fp_fusion=False``, zero atomics, and no cuBLAS / TF32 calls so
autocast-on and autocast-off executions produce bitwise identical outputs and
gradients.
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
KERNEL_BRANCH_MIX_FWD_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.ihc._ihc_branch_mix_fwd_kernel"
)
KERNEL_DHIDDEN_BWD_ID = "rl_engine.backends.shared.triton.hy41_flash.ihc._ihc_bwd_dhidden_kernel"
KERNEL_DFN_BWD_ID = "rl_engine.backends.shared.triton.hy41_flash.ihc._ihc_dfn_bwd_kernel"
KERNEL_G_PRE_BWD_ID = "rl_engine.backends.shared.triton.hy41_flash.ihc._ihc_g_pre_bwd_kernel"
KERNEL_TOKEN_SUM_BWD_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.ihc._canonical_token_sum_kernel"
)
KERNEL_WRITEBACK_FWD_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.ihc._ihc_writeback_fwd_kernel"
)
KERNEL_WRITEBACK_BWD_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.ihc._ihc_writeback_bwd_dpost_kernel"
)
KERNEL_WRITEBACK_DBRANCH_BWD_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.ihc._ihc_writeback_bwd_dbranch_kernel"
)

_BLOCK_D_FWD = 1024
_BLOCK_D_DFN = 128
_BLOCK_H_MIX = 512
_BLOCK_H_WB = 512
_BLOCK_H_GPRE = 1024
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
        """Single-pass vectorized inv_rms and dot(flat[t], fn[m]) in fixed-order FP32."""
        row = tl.program_id(0).to(tl.int64)
        row_base = row * D
        offs_m = tl.arange(0, M)

        sum_sq = tl.zeros((), dtype=tl.float32)
        dot_vec = tl.zeros((M,), dtype=tl.float32)
        for start in range(0, D, BLOCK_D):
            cols = start + tl.arange(0, BLOCK_D)
            mask = cols < D
            x = tl.load(flat_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
            sum_sq = sum_sq + tl.sum(x * x, axis=0)
            w = tl.load(
                fn_ptr + offs_m[:, None].to(tl.int64) * D + cols[None, :],
                mask=mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dot_vec = dot_vec + tl.sum(w * x[None, :], axis=1)

        inv_rms = tl.rsqrt(sum_sq / D + rms_eps)
        tl.store(inv_rms_ptr + row, inv_rms)
        tl.store(dot_ptr + row * M + offs_m, dot_vec)

    @triton.jit
    def _ihc_branch_mix_fwd_kernel(
        pre_ptr,  # [T, S] fp32
        x_ptr,  # [T, S, H] any float
        out_ptr,  # [T, H] same dtype as x
        H,
        S: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Fused ascending-stream FP32 mix: out[t, h] = sum_s pre[t, s] * x[t, s, h]."""
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        cols = blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H

        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for s in range(S):
            p = tl.load(pre_ptr + row * S + s).to(tl.float32)
            x = tl.load(x_ptr + (row * S + s) * H + cols, mask=mask, other=0.0).to(tl.float32)
            acc = acc + p * x
        tl.store(out_ptr + row * H + cols, acc.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _ihc_g_pre_bwd_kernel(
        g_bi_ptr,  # [T, H] fp32
        x_ptr,  # [T, S, H] any float
        g_pre_ptr,  # [T, S] fp32
        H,
        S: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Single-pass g_pre[t, s] = sum_h g_bi[t, h] * x[t, s, h] in fixed-order FP32."""
        row = tl.program_id(0).to(tl.int64)
        offs_s = tl.arange(0, S)
        acc = tl.zeros((S,), dtype=tl.float32)
        for start in range(0, H, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < H
            g = tl.load(g_bi_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(
                x_ptr + (row * S + offs_s[:, None].to(tl.int64)) * H + cols[None, :],
                mask=mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = acc + tl.sum(g[None, :] * x, axis=1)
        tl.store(g_pre_ptr + row * S + offs_s, acc)

    @triton.jit
    def _canonical_token_sum_kernel(
        src_ptr,  # [T, C] fp32
        out_ptr,  # [C] fp32
        T,
        C,
    ):
        """Single-launch deterministic ascending-token FP32 sum along dim 0."""
        c = tl.program_id(0).to(tl.int64)
        acc = tl.zeros((), dtype=tl.float32)
        for t in range(T):
            acc = acc + tl.load(src_ptr + t * C + c).to(tl.float32)
        tl.store(out_ptr + c, acc)

    @triton.jit
    def _ihc_bwd_dhidden_kernel(
        x_ptr,  # [T, S, H] any float
        fn_ptr,  # [M, S*H] fp32
        g_dot_ptr,  # [T, M] fp32
        inv_rms_ptr,  # [T] fp32
        g_inv_rms_ptr,  # [T] fp32
        pre_ptr,  # [T, S] fp32
        g_bi_ptr,  # [T, H] fp32
        g_hidden_ptr,  # [T, S, H] orig dtype
        H,
        S: tl.constexpr,
        M: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Fused dflat + pre * g_bi backward storing directly in orig dtype."""
        row = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        blk = tl.program_id(2).to(tl.int64)
        cols = blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H

        D = S * H
        d_cols = s * H + cols
        inv_rms = tl.load(inv_rms_ptr + row)
        g_inv_rms = tl.load(g_inv_rms_ptr + row)
        rms_coeff = -(g_inv_rms * inv_rms * inv_rms * inv_rms) / D

        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for m in range(M):
            gd = tl.load(g_dot_ptr + row * M + m)
            w = tl.load(fn_ptr + m * D + d_cols, mask=mask, other=0.0).to(tl.float32)
            acc = acc + gd * w

        off = (row * S + s) * H + cols
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        pre_s = tl.load(pre_ptr + row * S + s).to(tl.float32)
        g_bi = tl.load(g_bi_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
        out = acc + rms_coeff * x + pre_s * g_bi
        tl.store(g_hidden_ptr + off, out.to(g_hidden_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _ihc_dfn_bwd_kernel(
        flat_ptr,  # [T, D] fp32
        g_dot_ptr,  # [T, M] fp32
        dfn_ptr,  # [M, D] fp32
        T,
        D,
        M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Single-pass vectorized ascending-token FP32 accumulation for dfn[M, D]."""
        blk = tl.program_id(0).to(tl.int64)
        cols = blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = cols < D
        offs_m = tl.arange(0, M)

        acc = tl.zeros((M, BLOCK_D), dtype=tl.float32)
        for t in range(T):
            gd = tl.load(g_dot_ptr + t * M + offs_m).to(tl.float32)
            x = tl.load(flat_ptr + t * D + cols, mask=mask, other=0.0).to(tl.float32)
            acc = acc + gd[:, None] * x[None, :]
        tl.store(
            dfn_ptr + offs_m[:, None].to(tl.int64) * D + cols[None, :],
            acc,
            mask=mask[None, :],
        )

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
        """3D-grid coalesced writeback: out[t, s, h] = post[t, s] * branch[t, h] + res[t, s, h]."""
        row = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        blk = tl.program_id(2).to(tl.int64)
        cols = blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H

        p = tl.load(post_ptr + row * S + s).to(tl.float32)
        b_val = tl.load(branch_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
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
        """Single-pass fixed-order FP32 reduction for dpost[t, s]."""
        row = tl.program_id(0).to(tl.int64)
        offs_s = tl.arange(0, S)
        acc = tl.zeros((S,), dtype=tl.float32)
        for start in range(0, H, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < H
            b = tl.load(branch_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(
                grad_out_ptr + (row * S + offs_s[:, None].to(tl.int64)) * H + cols[None, :],
                mask=mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = acc + tl.sum(g * b[None, :], axis=1)
        tl.store(dpost_ptr + row * S + offs_s, acc)

    @triton.jit
    def _ihc_writeback_bwd_dbranch_kernel(
        grad_out_ptr,  # [T, S, H] fp32
        post_ptr,  # [T, S] fp32
        dbranch_ptr,  # [T, H] orig branch dtype
        H,
        S: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Fused ascending-stream FP32 reduction for dbranch[t, h]."""
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        cols = blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for s in range(S):
            p = tl.load(post_ptr + row * S + s).to(tl.float32)
            g = tl.load(grad_out_ptr + (row * S + s) * H + cols, mask=mask, other=0.0).to(
                tl.float32
            )
            acc = acc + p * g
        tl.store(dbranch_ptr + row * H + cols, acc.to(dbranch_ptr.dtype.element_ty), mask=mask)


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is unavailable for Hy4.1-flash iHC kernels")


def ihc_rms_dot_fwd_triton(flat: Tensor, fn: Tensor, rms_eps: float) -> tuple[Tensor, Tensor]:
    """Compute ``dot = flat @ fn.T`` and ``inv_rms`` in a single vectorized FP32 pass."""
    _require_triton()
    flat_c = flat.contiguous()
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
        BLOCK_D=_BLOCK_D_FWD,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return dot, inv_rms


def ihc_branch_mix_fwd_triton(pre: Tensor, x_3d: Tensor, out_dtype: torch.dtype) -> Tensor:
    """Compute ``out[t, h] = sum_s pre[t, s] * x_3d[t, s, h]`` in ascending FP32 order."""
    _require_triton()
    pre_c = pre.contiguous().float()
    x_c = x_3d.contiguous()
    T, S, H = x_c.shape
    out = torch.empty((T, H), device=x_c.device, dtype=out_dtype)
    if T == 0:
        return out
    grid = (T, triton.cdiv(H, _BLOCK_H_MIX))
    _ihc_branch_mix_fwd_kernel[grid](
        pre_c,
        x_c,
        out,
        H,
        S=S,
        BLOCK_H=_BLOCK_H_MIX,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return out


def ihc_g_pre_bwd_triton(g_bi: Tensor, x_3d: Tensor) -> Tensor:
    """Compute ``g_pre[t, s] = sum_h g_bi[t, h] * x_3d[t, s, h]`` in one FP32 pass."""
    _require_triton()
    g_c = g_bi.contiguous().float()
    x_c = x_3d.contiguous()
    T, S, H = x_c.shape
    g_pre = torch.empty((T, S), device=x_c.device, dtype=torch.float32)
    if T == 0:
        return g_pre
    _ihc_g_pre_bwd_kernel[(T,)](
        g_c,
        x_c,
        g_pre,
        H,
        S=S,
        BLOCK_H=_BLOCK_H_GPRE,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return g_pre


def canonical_token_sum_triton(values: Tensor) -> Tensor:
    """Deterministic ascending-token FP32 reduction along dim 0 in a single launch."""
    _require_triton()
    v_c = values.contiguous().float()
    if v_c.ndim == 1:
        v_2d = v_c.unsqueeze(1)
        squeeze = True
    else:
        v_2d = v_c.reshape(v_c.shape[0], -1)
        squeeze = False
    T, C = v_2d.shape
    out = torch.zeros((C,), device=v_c.device, dtype=torch.float32)
    if T > 0 and C > 0:
        _canonical_token_sum_kernel[(C,)](
            v_2d,
            out,
            T,
            C,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return out.squeeze(0) if squeeze else out.reshape(values.shape[1:])


def ihc_bwd_dhidden_dfn_triton(
    x_3d: Tensor,
    fn: Tensor,
    g_dot: Tensor,
    inv_rms: Tensor,
    g_inv_rms: Tensor,
    pre: Tensor,
    g_bi: Tensor,
    out_dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    """Fused FP32 backward for ``g_hidden`` (orig dtype) and ``g_fn`` (FP32, zero atomics)."""
    _require_triton()
    x_c = x_3d.contiguous()
    fn_c = fn.contiguous().float()
    g_dot_c = g_dot.contiguous().float()
    inv_rms_c = inv_rms.contiguous().float()
    g_inv_rms_c = g_inv_rms.contiguous().float()
    pre_c = pre.contiguous().float()
    g_bi_c = g_bi.contiguous().float()
    T, S, H = x_c.shape
    D = S * H
    M = fn_c.shape[0]
    g_hidden = torch.empty((T, S, H), device=x_c.device, dtype=out_dtype)
    dfn = torch.zeros((M, D), device=fn_c.device, dtype=torch.float32)
    if T == 0:
        return g_hidden, dfn
    _ihc_bwd_dhidden_kernel[(T, S, triton.cdiv(H, _BLOCK_H_MIX))](
        x_c,
        fn_c,
        g_dot_c,
        inv_rms_c,
        g_inv_rms_c,
        pre_c,
        g_bi_c,
        g_hidden,
        H,
        S=S,
        M=M,
        BLOCK_H=_BLOCK_H_MIX,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    flat_c = x_c.reshape(T, D)
    _ihc_dfn_bwd_kernel[(triton.cdiv(D, _BLOCK_D_DFN),)](
        flat_c,
        g_dot_c,
        dfn,
        T,
        D,
        M=M,
        BLOCK_D=_BLOCK_D_DFN,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return g_hidden, dfn


def ihc_writeback_fwd_triton(post: Tensor, branch_out: Tensor, residual: Tensor) -> Tensor:
    """3D-grid coalesced residual writeback in strict FP32."""
    _require_triton()
    post_c = post.contiguous().float()
    branch_c = branch_out.contiguous()
    res_c = residual.contiguous()
    T, S, H = res_c.shape
    out = torch.empty_like(res_c)
    if T == 0:
        return out
    grid = (T, S, triton.cdiv(H, _BLOCK_H_WB))
    _ihc_writeback_fwd_kernel[grid](
        post_c,
        branch_c,
        res_c,
        out,
        H,
        S=S,
        BLOCK_H=_BLOCK_H_WB,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return out


def ihc_writeback_bwd_dpost_triton(grad_out: Tensor, branch_out: Tensor) -> Tensor:
    """Single-pass fixed-order FP32 backward reduction for ``dpost``."""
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
        BLOCK_H=_BLOCK_H_GPRE,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return dpost


def ihc_writeback_bwd_dbranch_triton(
    grad_out: Tensor, post: Tensor, out_dtype: torch.dtype
) -> Tensor:
    """Fused ascending-stream FP32 backward reduction for ``dbranch``."""
    _require_triton()
    g_c = grad_out.contiguous().float()
    p_c = post.contiguous().float()
    T, S, H = g_c.shape
    dbranch = torch.empty((T, H), device=g_c.device, dtype=out_dtype)
    if T == 0:
        return dbranch
    grid = (T, triton.cdiv(H, _BLOCK_H_WB))
    _ihc_writeback_bwd_dbranch_kernel[grid](
        g_c,
        p_c,
        dbranch,
        H,
        S=S,
        BLOCK_H=_BLOCK_H_WB,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return dbranch


__all__ = [
    "KERNEL_BRANCH_MIX_FWD_ID",
    "KERNEL_DFN_BWD_ID",
    "KERNEL_DHIDDEN_BWD_ID",
    "KERNEL_DOT_RMS_FWD_ID",
    "KERNEL_G_PRE_BWD_ID",
    "KERNEL_TOKEN_SUM_BWD_ID",
    "KERNEL_WRITEBACK_BWD_ID",
    "KERNEL_WRITEBACK_DBRANCH_BWD_ID",
    "KERNEL_WRITEBACK_FWD_ID",
    "_TRITON_AVAILABLE",
    "canonical_token_sum_triton",
    "ihc_branch_mix_fwd_triton",
    "ihc_bwd_dhidden_dfn_triton",
    "ihc_g_pre_bwd_triton",
    "ihc_rms_dot_fwd_triton",
    "ihc_writeback_bwd_dbranch_triton",
    "ihc_writeback_bwd_dpost_triton",
    "ihc_writeback_fwd_triton",
]
