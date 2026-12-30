# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic IEEE FP32 Triton kernels for MAGI-2 I/O adapters (RFC #1114 row 48).

H20 (SM90)-tuned deterministic tile dispatch (no autotuning, no atomics):
- Large matrices (``N >= 256`` and ``K >= 256``, e.g. ``text_embedder 5120 -> 12288``):
  ``64x64x16``, ``num_warps=4``, ``num_stages=3``.
- Tall-K narrow matrices (``K >= 2048`` and ``N <= 128``, e.g. ``post_adapter
  12288 -> 48/64``): deterministic fixed-order ``SPLIT_K = 32`` followed by an
  ascending-order reduction kernel so all H20 SMs stay utilized while keeping
  exact determinism and batch invariance.
- Default/narrow-K matrices: ``64x64x16``, ``num_warps=4``, ``num_stages=2``.
- RMSNorm (``weight_bias = 1.0``): tiled ``BLOCK_D = 2048`` supporting ``D = 12288``.
"""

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

_GEMM_LARGE_CFG = dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=16, num_warps=4, num_stages=3)
_GEMM_SMALL_CFG = dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=16, num_warps=4, num_stages=2)
_SPLIT_K = 32
_SPLIT_K_BLOCK_M = 32
_SPLIT_K_BLOCK_N = 32
_SPLIT_K_BLOCK_K = 32
_SPLIT_K_CHUNK_M = 2048
_BIAS_CHUNK_M = 128
_BIAS_BLOCK_N = 64
_RMS_BLOCK_D = 2048
_RMS_CHUNK_T = 64

if HAS_TRITON:

    @triton.jit
    def _fp32_ieee_gemm_kernel(
        a_ptr,
        b_ptr,
        bias_ptr,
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
        HAS_BIAS: tl.constexpr,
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
            acc = tl.dot(a, b, acc=acc, input_precision="ieee", out_dtype=tl.float32)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + on, mask=n_mask, other=0.0)
            acc = acc + bias[None, :]
        tl.store(
            c_ptr + om[:, None] * stride_cm + on[None, :] * stride_cn,
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _fp32_ieee_gemm_splitk_kernel(
        a_ptr,
        b_ptr,
        part_ptr,
        M,
        N,
        K,
        K_PER_SPLIT,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_s = tl.program_id(2).to(tl.int64)
        om = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        on = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        m_mask = om < M
        n_mask = on < N
        k_start = pid_s * K_PER_SPLIT
        k_end = tl.minimum(k_start + K_PER_SPLIT, K.to(tl.int64))
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(k_start, k_end, BLOCK_K):
            ok = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = ok < k_end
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
            acc = tl.dot(a, b, acc=acc, input_precision="ieee", out_dtype=tl.float32)
        base = pid_s * M * N
        tl.store(
            part_ptr + base + om[:, None] * N + on[None, :],
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _reduce_splitk_kernel(
        part_ptr,
        bias_ptr,
        out_ptr,
        M,
        N,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = on < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        stride_s = M * N
        for s in range(0, SPLIT_K):
            acc = acc + tl.load(part_ptr + s * stride_s + row * N + on, mask=n_mask, other=0.0)
        if HAS_BIAS:
            acc = acc + tl.load(bias_ptr + on, mask=n_mask, other=0.0)
        tl.store(out_ptr + row * N + on, acc, mask=n_mask)

    @triton.jit
    def _reduce_rows_stage1(
        x_ptr,
        part_ptr,
        T,
        D,
        stride_t,
        stride_d,
        CHUNK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_d = tl.program_id(1)
        od = (pid_d * BLOCK_D + tl.arange(0, BLOCK_D)).to(tl.int64)
        d_mask = od < D
        t_start = pid_c * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, T)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for t in range(t_start, t_end):
            row = tl.load(x_ptr + t.to(tl.int64) * stride_t + od * stride_d, mask=d_mask, other=0.0)
            acc = acc + row
        tl.store(part_ptr + pid_c.to(tl.int64) * D + od, acc, mask=d_mask)

    @triton.jit
    def _reduce_rows_stage2(
        part_ptr,
        out_ptr,
        num_chunks,
        D,
        BLOCK_D: tl.constexpr,
    ):
        pid_d = tl.program_id(0)
        od = (pid_d * BLOCK_D + tl.arange(0, BLOCK_D)).to(tl.int64)
        d_mask = od < D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for c in range(0, num_chunks):
            acc = acc + tl.load(part_ptr + c.to(tl.int64) * D + od, mask=d_mask, other=0.0)
        tl.store(out_ptr + od, acc, mask=d_mask)

    @triton.jit
    def _rmsnorm_bias1_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        D,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base = row * D
        ssq = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            od = d0 + tl.arange(0, BLOCK_D)
            mask = od < D
            xv = tl.load(x_ptr + base + od, mask=mask, other=0.0)
            ssq = ssq + xv * xv
        mean_sq = tl.sum(ssq, axis=0) / D.to(tl.float32)
        rstd = tl.rsqrt(mean_sq + eps)
        tl.store(rstd_ptr + row, rstd)
        for d0 in range(0, D, BLOCK_D):
            od = d0 + tl.arange(0, BLOCK_D)
            mask = od < D
            xv = tl.load(x_ptr + base + od, mask=mask, other=0.0)
            wv = 1.0 if w_ptr is None else tl.load(w_ptr + od, mask=mask, other=0.0) + 1.0
            tl.store(y_ptr + base + od, xv * rstd * wv, mask=mask)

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
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base = row * D
        rstd = tl.load(rstd_ptr + row)
        dot_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            od = d0 + tl.arange(0, BLOCK_D)
            mask = od < D
            xv = tl.load(x_ptr + base + od, mask=mask, other=0.0)
            wv = 1.0 if w_ptr is None else tl.load(w_ptr + od, mask=mask, other=0.0) + 1.0
            dyv = tl.load(dy_ptr + base + od, mask=mask, other=0.0)
            dot_acc = dot_acc + (dyv * wv) * xv
        coeff = tl.sum(dot_acc, axis=0) * (rstd * rstd) / D.to(tl.float32)
        for d0 in range(0, D, BLOCK_D):
            od = d0 + tl.arange(0, BLOCK_D)
            mask = od < D
            xv = tl.load(x_ptr + base + od, mask=mask, other=0.0)
            wv = 1.0 if w_ptr is None else tl.load(w_ptr + od, mask=mask, other=0.0) + 1.0
            dyv = tl.load(dy_ptr + base + od, mask=mask, other=0.0)
            dxv = (dyv * wv - xv * coeff) * rstd
            tl.store(dx_ptr + base + od, dxv, mask=mask)
            if NEED_DW:
                tl.store(dw_part_ptr + base + od, dyv * xv * rstd, mask=mask)


def fp32_ieee_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    a_t: bool = False,
    b_t: bool = False,
) -> torch.Tensor:
    if not HAS_TRITON:
        raise RuntimeError("triton is required for MAGI-2 fp32_io_adapters")
    a2 = a.t() if a_t else a
    b2 = b.t() if b_t else b
    m, k = a2.shape
    kb, n = b2.shape
    if k != kb:
        raise ValueError(f"reduction axes differ: {k} vs {kb}")
    if m == 0 or n == 0:
        return torch.empty((m, n), device=a2.device, dtype=torch.float32)
    if k == 0:
        if bias is None:
            return torch.zeros((m, n), device=a2.device, dtype=torch.float32)
        return bias.unsqueeze(0).expand(m, n).contiguous()
    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()
    out = torch.empty((m, n), device=a2.device, dtype=torch.float32)
    if k >= 2048 and n <= 128:
        # Deterministic fixed-order split-K for tall-K narrow projections, processed in
        # M-blocks of _SPLIT_K_CHUNK_M so workspace stays bounded while every row keeps
        # identical summation order and bits regardless of batch size M.
        k_per_split = triton.cdiv(k, _SPLIT_K)
        chunk_m = min(m, _SPLIT_K_CHUNK_M)
        part = torch.empty((_SPLIT_K, chunk_m, n), device=a2.device, dtype=torch.float32)
        with torch.cuda.device(a2.device):
            for m0 in range(0, m, _SPLIT_K_CHUNK_M):
                m1 = min(m0 + _SPLIT_K_CHUNK_M, m)
                cur_m = m1 - m0
                a_blk = a2[m0:m1]
                out_blk = out[m0:m1]
                part_blk = (
                    part[:, :cur_m, :] if cur_m == chunk_m else part[:, :cur_m, :].contiguous()
                )
                grid = (
                    triton.cdiv(cur_m, _SPLIT_K_BLOCK_M),
                    triton.cdiv(n, _SPLIT_K_BLOCK_N),
                    _SPLIT_K,
                )
                _fp32_ieee_gemm_splitk_kernel[grid](
                    a_blk,
                    b2,
                    part_blk,
                    cur_m,
                    n,
                    k,
                    k_per_split,
                    a_blk.stride(0),
                    a_blk.stride(1),
                    b2.stride(0),
                    b2.stride(1),
                    BLOCK_M=_SPLIT_K_BLOCK_M,
                    BLOCK_N=_SPLIT_K_BLOCK_N,
                    BLOCK_K=_SPLIT_K_BLOCK_K,
                    num_warps=4,
                    num_stages=2,
                    enable_fp_fusion=False,
                )
                _reduce_splitk_kernel[(cur_m, triton.cdiv(n, 64))](
                    part_blk,
                    bias if bias is not None else out_blk,
                    out_blk,
                    cur_m,
                    n,
                    SPLIT_K=_SPLIT_K,
                    HAS_BIAS=bias is not None,
                    BLOCK_N=64,
                    num_warps=2,
                    enable_fp_fusion=False,
                )
        return out
    cfg = _GEMM_LARGE_CFG if (n >= 256 and k >= 256) else _GEMM_SMALL_CFG
    grid = (triton.cdiv(m, cfg["BLOCK_M"]), triton.cdiv(n, cfg["BLOCK_N"]))
    with torch.cuda.device(a2.device):
        _fp32_ieee_gemm_kernel[grid](
            a2,
            b2,
            bias if bias is not None else out,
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
            HAS_BIAS=bias is not None,
            BLOCK_M=cfg["BLOCK_M"],
            BLOCK_N=cfg["BLOCK_N"],
            BLOCK_K=cfg["BLOCK_K"],
            num_warps=cfg["num_warps"],
            num_stages=cfg["num_stages"],
            enable_fp_fusion=False,
        )
    return out


def reduce_rows_fp32(x: torch.Tensor, chunk_t: int = _BIAS_CHUNK_M) -> torch.Tensor:
    t, d = x.shape
    if t == 0:
        return torch.zeros((d,), device=x.device, dtype=torch.float32)
    num_chunks = triton.cdiv(t, chunk_t)
    part = torch.empty((num_chunks, d), device=x.device, dtype=torch.float32)
    out = torch.empty((d,), device=x.device, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _reduce_rows_stage1[(num_chunks, triton.cdiv(d, _BIAS_BLOCK_N))](
            x,
            part,
            t,
            d,
            x.stride(0),
            x.stride(1),
            CHUNK_T=chunk_t,
            BLOCK_D=_BIAS_BLOCK_N,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _reduce_rows_stage2[(triton.cdiv(d, _BIAS_BLOCK_N),)](
            part,
            out,
            num_chunks,
            d,
            BLOCK_D=_BIAS_BLOCK_N,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def rmsnorm_bias1_fwd(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    t, d = x.shape
    y = torch.empty_like(x)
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
            BLOCK_D=_RMS_BLOCK_D,
            num_warps=8,
            enable_fp_fusion=False,
        )
    return y, rstd


def rmsnorm_bias1_bwd(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    dy: torch.Tensor,
    rstd: torch.Tensor,
    *,
    need_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    t, d = x.shape
    dx = torch.empty_like(x)
    dw_part = torch.empty_like(x) if need_dw else dx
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
            BLOCK_D=_RMS_BLOCK_D,
            num_warps=8,
            enable_fp_fusion=False,
        )
    dw = reduce_rows_fp32(dw_part, chunk_t=_RMS_CHUNK_T) if need_dw else None
    return dx, dw
