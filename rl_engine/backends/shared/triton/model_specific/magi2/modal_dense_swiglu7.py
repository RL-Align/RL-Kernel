# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic Triton kernels for MAGI-2 modal dense SwiGLU7 (RFC #1114 row 10)."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

_BF16_GEMM_CFG = dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, num_warps=8, num_stages=3)
_RMS_BLOCK_D = 1024
_RMS_CHUNK_T = 64
_SWIGLU_BLOCK = 1024

if HAS_TRITON:

    @triton.jit
    def _swiglu7_fwd_kernel(
        X,
        Y,
        N_PAIRS,
        ALPHA: tl.constexpr,
        LIMIT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid = tl.program_id(1).to(tl.int64)
        in_base = row * (2 * N_PAIRS)
        cols2 = pid * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
        mask2 = cols2 < (2 * N_PAIRS)
        vals = tl.load(X + in_base + cols2, mask=mask2, other=0.0).to(tl.float32)
        g, lin = tl.split(tl.reshape(vals, (BLOCK, 2)))
        g_c = tl.minimum(g, LIMIT)
        l_c = tl.minimum(tl.maximum(lin, -LIMIT), LIMIT)
        out = (g_c * tl.sigmoid(ALPHA * g_c)) * (l_c + 1.0)
        j = pid * BLOCK + tl.arange(0, BLOCK)
        tl.store(Y + row * N_PAIRS + j, out.to(Y.dtype.element_ty), mask=j < N_PAIRS)

    @triton.jit
    def _swiglu7_bwd_kernel(
        X,
        DY,
        DX,
        N_PAIRS,
        ALPHA: tl.constexpr,
        LIMIT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid = tl.program_id(1).to(tl.int64)
        j = pid * BLOCK + tl.arange(0, BLOCK)
        mask = j < N_PAIRS
        in_base = row * (2 * N_PAIRS)
        cols2 = pid * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
        mask2 = cols2 < (2 * N_PAIRS)
        vals = tl.load(X + in_base + cols2, mask=mask2, other=0.0).to(tl.float32)
        g, lin = tl.split(tl.reshape(vals, (BLOCK, 2)))
        dy = tl.load(DY + row * N_PAIRS + j, mask=mask, other=0.0).to(tl.float32)

        g_c = tl.minimum(g, LIMIT)
        l_c = tl.minimum(tl.maximum(lin, -LIMIT), LIMIT)
        sig = tl.sigmoid(ALPHA * g_c)
        out_g = g_c * sig
        d_out_g = dy * (l_c + 1.0)
        dg_c = d_out_g * (sig + out_g * ALPHA * (1.0 - sig))
        dl_c = dy * out_g
        dg = tl.where(g <= LIMIT, dg_c, 0.0)
        dl = tl.where((lin >= -LIMIT) & (lin <= LIMIT), dl_c, 0.0)
        out2 = tl.reshape(tl.join(dg, dl), (2 * BLOCK,))
        tl.store(DX + in_base + cols2, out2.to(DX.dtype.element_ty), mask=mask2)

    @triton.jit
    def _bf16_det_gemm_kernel(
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
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        om = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        on = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        m_mask = om < M
        n_mask = on < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            ok = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
            k_mask = ok < K
            a = tl.load(
                a_ptr + om[:, None] * stride_am + ok[None, :] * stride_ak,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                b_ptr + ok[:, None] * stride_bk + on[None, :] * stride_bn,
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
        tl.store(
            c_ptr + om[:, None] * stride_cm + on[None, :] * stride_cn,
            acc.to(c_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _rmsnorm_bias1_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        D,
        eps,
        ADD_ONE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base = row * D
        ssq = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            od = d0 + tl.arange(0, BLOCK_D)
            mask = od < D
            xv = tl.load(x_ptr + base + od, mask=mask, other=0.0).to(tl.float32)
            ssq = ssq + xv * xv
        rstd = tl.rsqrt(tl.sum(ssq, axis=0) / D.to(tl.float32) + eps)
        tl.store(rstd_ptr + row, rstd)
        for d0 in range(0, D, BLOCK_D):
            od = d0 + tl.arange(0, BLOCK_D)
            mask = od < D
            xv = tl.load(x_ptr + base + od, mask=mask, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + od, mask=mask, other=0.0).to(tl.float32)
            if ADD_ONE:
                wv += 1.0
            tl.store(y_ptr + base + od, (xv * rstd * wv).to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_bias1_bwd_rows_kernel(
        x_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        dw_part_ptr,
        D,
        NEED_DW: tl.constexpr,
        ADD_ONE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base = row * D
        rstd = tl.load(rstd_ptr + row)
        dot_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            od = d0 + tl.arange(0, BLOCK_D)
            mask = od < D
            xv = tl.load(x_ptr + base + od, mask=mask, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + od, mask=mask, other=0.0).to(tl.float32)
            if ADD_ONE:
                wv += 1.0
            dyv = tl.load(dy_ptr + base + od, mask=mask, other=0.0).to(tl.float32)
            dot_acc = dot_acc + (dyv * wv) * xv
        coeff = tl.sum(dot_acc, axis=0) * (rstd * rstd) / D.to(tl.float32)
        for d0 in range(0, D, BLOCK_D):
            od = d0 + tl.arange(0, BLOCK_D)
            mask = od < D
            xv = tl.load(x_ptr + base + od, mask=mask, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + od, mask=mask, other=0.0).to(tl.float32)
            if ADD_ONE:
                wv += 1.0
            dyv = tl.load(dy_ptr + base + od, mask=mask, other=0.0).to(tl.float32)
            dxv = (dyv * wv - xv * coeff) * rstd
            tl.store(dx_ptr + base + od, dxv.to(dx_ptr.dtype.element_ty), mask=mask)
            if NEED_DW:
                tl.store(dw_part_ptr + base + od, dyv * xv * rstd, mask=mask)

    @triton.jit
    def _reduce_rows_stage1(x_ptr, part_ptr, T, D, CHUNK_T: tl.constexpr, BLOCK_D: tl.constexpr):
        pid_c = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        od = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = od < D
        t_start = pid_c * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, T)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for t in range(t_start, t_end):
            acc = acc + tl.load(x_ptr + t * D + od, mask=d_mask, other=0.0)
        tl.store(part_ptr + pid_c * D + od, acc, mask=d_mask)

    @triton.jit
    def _reduce_rows_stage2(part_ptr, out_ptr, num_chunks, D, BLOCK_D: tl.constexpr):
        pid_d = tl.program_id(0).to(tl.int64)
        od = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = od < D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for c in range(0, num_chunks):
            acc = acc + tl.load(part_ptr + c * D + od, mask=d_mask, other=0.0)
        tl.store(out_ptr + od, acc, mask=d_mask)


def swiglu7_fwd(
    x: torch.Tensor, *, alpha: float, limit: float, out_dtype: torch.dtype
) -> torch.Tensor:
    rows = x.numel() // x.shape[-1]
    n_pairs = x.shape[-1] // 2
    y = torch.empty((*x.shape[:-1], n_pairs), device=x.device, dtype=out_dtype)
    if rows == 0 or n_pairs == 0:
        return y
    with torch.cuda.device(x.device):
        _swiglu7_fwd_kernel[(rows, triton.cdiv(n_pairs, _SWIGLU_BLOCK))](
            x,
            y,
            n_pairs,
            ALPHA=float(alpha),
            LIMIT=float(limit),
            BLOCK=_SWIGLU_BLOCK,
            num_warps=8,
            enable_fp_fusion=False,
        )
    return y


def swiglu7_bwd(
    x: torch.Tensor, dy: torch.Tensor, *, alpha: float, limit: float, dx_dtype: torch.dtype
) -> torch.Tensor:
    rows = x.numel() // x.shape[-1]
    n_pairs = x.shape[-1] // 2
    dx = torch.empty(x.shape, device=x.device, dtype=dx_dtype)
    if rows == 0 or n_pairs == 0:
        return dx
    with torch.cuda.device(x.device):
        _swiglu7_bwd_kernel[(rows, triton.cdiv(n_pairs, _SWIGLU_BLOCK))](
            x,
            dy,
            dx,
            n_pairs,
            ALPHA=float(alpha),
            LIMIT=float(limit),
            BLOCK=_SWIGLU_BLOCK,
            num_warps=8,
            enable_fp_fusion=False,
        )
    return dx


def bf16_det_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    a_t: bool = False,
    b_t: bool = False,
) -> torch.Tensor:
    a2 = a.t() if a_t else a
    b2 = b.t() if b_t else b
    m, k = a2.shape
    kb, n = b2.shape
    if k != kb:
        raise ValueError(f"reduction axes differ: {k} vs {kb}")
    out = torch.empty((m, n), device=a2.device, dtype=out_dtype)
    if m == 0 or n == 0 or k == 0:
        return out.zero_()
    grid = (triton.cdiv(m, _BF16_GEMM_CFG["BLOCK_M"]), triton.cdiv(n, _BF16_GEMM_CFG["BLOCK_N"]))
    with torch.cuda.device(a2.device):
        _bf16_det_gemm_kernel[grid](
            a2,
            b2,
            out,
            m,
            n,
            k,
            a2.stride(0),
            a2.stride(1),
            b2.stride(0),
            b2.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_M=_BF16_GEMM_CFG["BLOCK_M"],
            BLOCK_N=_BF16_GEMM_CFG["BLOCK_N"],
            BLOCK_K=_BF16_GEMM_CFG["BLOCK_K"],
            num_warps=_BF16_GEMM_CFG["num_warps"],
            num_stages=_BF16_GEMM_CFG["num_stages"],
            enable_fp_fusion=False,
        )
    return out


def rmsnorm_bias1_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
    *,
    add_one: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    t, d = x.shape
    y = torch.empty((t, d), device=x.device, dtype=out_dtype)
    rstd = torch.empty((t,), device=x.device, dtype=torch.float32)
    if t == 0:
        return y, rstd
    with torch.cuda.device(x.device):
        _rmsnorm_bias1_fwd_kernel[(t,)](
            x,
            weight,
            y,
            rstd,
            d,
            eps,
            ADD_ONE=add_one,
            BLOCK_D=_RMS_BLOCK_D,
            num_warps=8,
            enable_fp_fusion=False,
        )
    return y, rstd


def rmsnorm_bias1_bwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    dy: torch.Tensor,
    rstd: torch.Tensor,
    *,
    need_dw: bool,
    add_one: bool = True,
    dx_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    t, d = x.shape
    dx = torch.empty((t, d), device=x.device, dtype=dx_dtype)
    dw_part = torch.empty((t, d), device=x.device, dtype=torch.float32) if need_dw else dx
    if t == 0:
        return dx, (torch.zeros_like(weight) if need_dw else None)
    with torch.cuda.device(x.device):
        _rmsnorm_bias1_bwd_rows_kernel[(t,)](
            x,
            weight,
            dy,
            rstd,
            dx,
            dw_part,
            d,
            NEED_DW=need_dw,
            ADD_ONE=add_one,
            BLOCK_D=_RMS_BLOCK_D,
            num_warps=8,
            enable_fp_fusion=False,
        )
    dw = None
    if need_dw:
        num_chunks = triton.cdiv(t, _RMS_CHUNK_T)
        part = torch.empty((num_chunks, d), device=x.device, dtype=torch.float32)
        dw = torch.empty((d,), device=x.device, dtype=torch.float32)
        with torch.cuda.device(x.device):
            _reduce_rows_stage1[(num_chunks, triton.cdiv(d, 64))](
                dw_part, part, t, d, CHUNK_T=_RMS_CHUNK_T, BLOCK_D=64, num_warps=4
            )
            _reduce_rows_stage2[(triton.cdiv(d, 64),)](
                part, dw, num_chunks, d, BLOCK_D=64, num_warps=4
            )
    return dx, dw
