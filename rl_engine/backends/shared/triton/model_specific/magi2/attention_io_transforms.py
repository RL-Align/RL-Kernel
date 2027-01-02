# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic Triton kernels for MAGI-2 attention IO transforms (RFC #1114 row 12)."""

from __future__ import annotations

from contextlib import nullcontext

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - import guard
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

_RMS_BLOCK_MAX = 1024
_RMS_BLOCK_DW = 64
_RMS_CHUNK_ROWS = 64
_BF16_GEMM_CFG = dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, num_warps=8, num_stages=3)
_BF16_GEMM_GROUP_M = 16
_BF16_GEMM_SMALL_TILE_STAGES = 6
_SM_COUNT_CACHE: dict[int, int] = {}


def _sm_count(device: torch.device) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    count = _SM_COUNT_CACHE.get(index)
    if count is None:
        count = int(torch.cuda.get_device_properties(index).multi_processor_count)
        _SM_COUNT_CACHE[index] = count
    return count


def _device_ctx(tensor: torch.Tensor):
    return torch.cuda.device(tensor.device) if tensor.is_cuda else nullcontext()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _block_size(dim: int, maximum: int | None = None) -> int:
    block = triton.next_power_of_2(dim)
    if maximum is not None:
        block = min(block, maximum)
    return int(block)


def _modality_counts_and_grouped(
    modality_ids: torch.Tensor, num_modalities: int
) -> tuple[tuple[int, ...], bool]:
    if (
        HAS_TRITON
        and modality_ids.is_cuda
        and modality_ids.ndim == 1
        and num_modalities == 3
        and modality_ids.numel() > 0
    ):
        rows = int(modality_ids.numel())
        blocks = triton.cdiv(rows, 4096)
        partials = torch.empty((blocks, 5), dtype=torch.int32, device=modality_ids.device)
        _modality_meta_kernel[(blocks,)](
            modality_ids, partials, rows, BLOCK=4096, num_warps=8
        )
        values = partials.tolist()
        if not any(row[4] for row in values):
            return (
                tuple(sum(row[col] for row in values) for col in range(3)),
                not any(row[3] for row in values),
            )
    counts = torch.bincount(modality_ids, minlength=num_modalities)
    if modality_ids.numel() > 1:
        grouped = torch.all(modality_ids[1:] >= modality_ids[:-1]).to(counts.dtype)
    else:
        grouped = torch.ones((), dtype=counts.dtype, device=modality_ids.device)
    values = torch.cat([counts[:num_modalities], grouped.reshape(1)]).tolist()
    return tuple(int(v) for v in values[:num_modalities]), bool(values[num_modalities])


if HAS_TRITON:

    @triton.jit
    def _modality_meta_kernel(
        mods_ptr,
        out_ptr,
        R,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < R
        m = tl.load(mods_ptr + offs, mask=mask, other=0)
        c0 = tl.sum(tl.where(mask & (m == 0), 1, 0), axis=0).to(tl.int32)
        c1 = tl.sum(tl.where(mask & (m == 1), 1, 0), axis=0).to(tl.int32)
        c2 = tl.sum(tl.where(mask & (m == 2), 1, 0), axis=0).to(tl.int32)
        prev = tl.load(mods_ptr + offs - 1, mask=mask & (offs > 0), other=0)
        bad = tl.sum(tl.where(mask & (offs > 0) & (m < prev), 1, 0), axis=0).to(tl.int32)
        range_bad = tl.sum(
            tl.where(mask & ((m < 0) | (m >= 3)), 1, 0), axis=0
        ).to(tl.int32)
        base = pid * 5
        tl.store(out_ptr + base + 0, c0)
        tl.store(out_ptr + base + 1, c1)
        tl.store(out_ptr + base + 2, c2)
        tl.store(out_ptr + base + 3, tl.where(bad == 0, 0, 1))
        tl.store(out_ptr + base + 4, tl.where(range_bad == 0, 0, 1))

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
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        local = pid % num_pid_in_group
        pid_m = first_pid_m + (local % group_size_m)
        pid_n = local // group_size_m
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
    def _bf16_det_modal_gemm_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        N,
        K,
        c0,
        c1,
        c2,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        stride_bm,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tm0 = tl.cdiv(c0, BLOCK_M)
        tm01 = tm0 + tl.cdiv(c1, BLOCK_M)
        num_pid_m = tm01 + tl.cdiv(c2, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        local = pid % num_pid_in_group
        pid_m = first_pid_m + (local % group_size_m)
        pid_n = local // group_size_m
        if pid_m < tm0:
            mod = 0
            local_m = pid_m
            count = c0
            row_start = 0
        elif pid_m < tm01:
            mod = 1
            local_m = pid_m - tm0
            count = c1
            row_start = c0
        else:
            mod = 2
            local_m = pid_m - tm01
            count = c2
            row_start = c0 + c1
        om = local_m * BLOCK_M + tl.arange(0, BLOCK_M)
        on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = om < count
        n_mask = on < N
        a_rows = (row_start + om).to(tl.int64)
        on64 = on.to(tl.int64)
        b_base = b_ptr + mod.to(tl.int64) * stride_bm
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            ok = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
            k_mask = ok < K
            a = tl.load(
                a_ptr + a_rows[:, None] * stride_am + ok[None, :] * stride_ak,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                b_base + ok[:, None] * stride_bk + on64[None, :] * stride_bn,
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
        c_rows = (row_start + om).to(tl.int64)
        tl.store(
            c_ptr + c_rows[:, None] * stride_cm + on64[None, :] * stride_cn,
            acc.to(c_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _bf16_det_modal_dw_kernel(
        dy_ptr,
        x_ptr,
        dw_ptr,
        n_out,
        k_in,
        c0,
        c1,
        c2,
        stride_dy,
        stride_x,
        stride_dw_m,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        mod = pid % 3
        tile = pid // 3
        num_pid_m = tl.cdiv(n_out, BLOCK_M)
        num_pid_n = tl.cdiv(k_in, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = tile // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        local = tile % num_pid_in_group
        pid_m = first_pid_m + (local % group_size_m)
        pid_n = local // group_size_m
        if mod == 0:
            count = c0
            row_start = 0
        elif mod == 1:
            count = c1
            row_start = c0
        else:
            count = c2
            row_start = c0 + c1
        om = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = om < n_out
        n_mask = on < k_in
        om64 = om.to(tl.int64)
        on64 = on.to(tl.int64)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, count, BLOCK_K):
            ok = k0 + tl.arange(0, BLOCK_K)
            k_mask = ok < count
            tok_rows = (row_start + ok).to(tl.int64)
            a = tl.load(
                dy_ptr + tok_rows[None, :] * stride_dy + om64[:, None],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                x_ptr + tok_rows[:, None] * stride_x + on64[None, :],
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
        dw_base = dw_ptr + mod.to(tl.int64) * stride_dw_m
        tl.store(
            dw_base + om64[:, None] * k_in + on64[None, :],
            acc.to(dw_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _modal_rmsnorm_fwd_kernel(
        x_ptr,
        mods_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        D,
        eps,
        BLOCK_D: tl.constexpr,
        SINGLE_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        mod = tl.load(mods_ptr + row).to(tl.int64)
        base = row * D
        wbase = mod * D
        if SINGLE_D:
            od = tl.arange(0, BLOCK_D)
            mask = od < D
            xv = tl.load(x_ptr + base + od, mask=mask, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + wbase + od, mask=mask, other=0.0).to(tl.float32) + 1.0
            ssq = tl.zeros((BLOCK_D,), dtype=tl.float32) + xv * xv
            rstd = tl.rsqrt(tl.sum(ssq, axis=0) / D.to(tl.float32) + eps)
            tl.store(rstd_ptr + row, rstd)
            tl.store(
                y_ptr + base + od,
                (xv * rstd * wv).to(y_ptr.dtype.element_ty),
                mask=mask,
            )
        else:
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
                wv = tl.load(w_ptr + wbase + od, mask=mask, other=0.0).to(tl.float32) + 1.0
                tl.store(
                    y_ptr + base + od,
                    (xv * rstd * wv).to(y_ptr.dtype.element_ty),
                    mask=mask,
                )

    @triton.jit
    def _modal_rmsnorm_bwd_dx_kernel(
        x_ptr,
        mods_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        D,
        BLOCK_D: tl.constexpr,
        SINGLE_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        mod = tl.load(mods_ptr + row).to(tl.int64)
        base = row * D
        wbase = mod * D
        rstd = tl.load(rstd_ptr + row)
        if SINGLE_D:
            od = tl.arange(0, BLOCK_D)
            mask = od < D
            xv = tl.load(x_ptr + base + od, mask=mask, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + wbase + od, mask=mask, other=0.0).to(tl.float32) + 1.0
            dyv = tl.load(dy_ptr + base + od, mask=mask, other=0.0).to(tl.float32)
            dot_acc = tl.zeros((BLOCK_D,), dtype=tl.float32) + (dyv * wv) * xv
            coeff = tl.sum(dot_acc, axis=0) * (rstd * rstd) / D.to(tl.float32)
            dxv = (dyv * wv - xv * coeff) * rstd
            tl.store(
                dx_ptr + base + od,
                dxv.to(dx_ptr.dtype.element_ty),
                mask=mask,
            )
        else:
            dot_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                od = d0 + tl.arange(0, BLOCK_D)
                mask = od < D
                xv = tl.load(x_ptr + base + od, mask=mask, other=0.0).to(tl.float32)
                wv = tl.load(w_ptr + wbase + od, mask=mask, other=0.0).to(tl.float32) + 1.0
                dyv = tl.load(dy_ptr + base + od, mask=mask, other=0.0).to(tl.float32)
                dot_acc = dot_acc + (dyv * wv) * xv
            coeff = tl.sum(dot_acc, axis=0) * (rstd * rstd) / D.to(tl.float32)
            for d0 in range(0, D, BLOCK_D):
                od = d0 + tl.arange(0, BLOCK_D)
                mask = od < D
                xv = tl.load(x_ptr + base + od, mask=mask, other=0.0).to(tl.float32)
                wv = tl.load(w_ptr + wbase + od, mask=mask, other=0.0).to(tl.float32) + 1.0
                dyv = tl.load(dy_ptr + base + od, mask=mask, other=0.0).to(tl.float32)
                dxv = (dyv * wv - xv * coeff) * rstd
                tl.store(
                    dx_ptr + base + od,
                    dxv.to(dx_ptr.dtype.element_ty),
                    mask=mask,
                )

    @triton.jit
    def _rmsnorm_dw_chunk_kernel(
        x_ptr,
        dy_ptr,
        rstd_ptr,
        part_ptr,
        R,
        D,
        CHUNK_ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        od = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = od < D
        t_start = pid_c * CHUNK_ROWS
        t_end = tl.minimum(t_start + CHUNK_ROWS, R)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for t in range(t_start, t_end):
            rstd = tl.load(rstd_ptr + t)
            xv = tl.load(x_ptr + t * D + od, mask=d_mask, other=0.0).to(tl.float32)
            dyv = tl.load(dy_ptr + t * D + od, mask=d_mask, other=0.0).to(tl.float32)
            acc = acc + dyv * xv * rstd
        tl.store(part_ptr + pid_c * D + od, acc, mask=d_mask)

    @triton.jit
    def _reduce_chunks_kernel(
        part_ptr,
        out_ptr,
        num_chunks,
        D,
        BLOCK_D: tl.constexpr,
    ):
        pid_d = tl.program_id(0).to(tl.int64)
        od = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = od < D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for c in range(0, num_chunks):
            acc = acc + tl.load(part_ptr + c * D + od, mask=d_mask, other=0.0)
        tl.store(out_ptr + od, acc, mask=d_mask)

    @triton.jit
    def _rope_fwd_kernel(
        x_ptr,
        rope_ptr,
        y_ptr,
        H,
        D,
        HALF,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid = tl.program_id(1).to(tl.int64)
        tok = row // H
        j = pid * BLOCK + tl.arange(0, BLOCK)
        mask = j < HALF
        xbase = row * D
        rbase = tok * (2 * HALF)
        x1 = tl.load(x_ptr + xbase + j, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + xbase + HALF + j, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(rope_ptr + rbase + j, mask=mask, other=0.0).to(tl.float32)
        cos = tl.load(rope_ptr + rbase + HALF + j, mask=mask, other=0.0).to(tl.float32)
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin
        tl.store(y_ptr + xbase + j, y1.to(y_ptr.dtype.element_ty), mask=mask)
        tl.store(y_ptr + xbase + HALF + j, y2.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rope_bwd_dx_kernel(
        dy_ptr,
        rope_ptr,
        dx_ptr,
        H,
        D,
        HALF,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid = tl.program_id(1).to(tl.int64)
        tok = row // H
        j = pid * BLOCK + tl.arange(0, BLOCK)
        mask = j < HALF
        base = row * D
        rbase = tok * (2 * HALF)
        dy1 = tl.load(dy_ptr + base + j, mask=mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dy_ptr + base + HALF + j, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(rope_ptr + rbase + j, mask=mask, other=0.0).to(tl.float32)
        cos = tl.load(rope_ptr + rbase + HALF + j, mask=mask, other=0.0).to(tl.float32)
        dx1 = dy1 * cos + dy2 * sin
        dx2 = -dy1 * sin + dy2 * cos
        tl.store(dx_ptr + base + j, dx1.to(dx_ptr.dtype.element_ty), mask=mask)
        tl.store(dx_ptr + base + HALF + j, dx2.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rope_bwd_rope_kernel(
        x_ptr,
        dy_ptr,
        drope_ptr,
        H,
        D,
        HALF,
        BLOCK: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        pid = tl.program_id(1).to(tl.int64)
        j = pid * BLOCK + tl.arange(0, BLOCK)
        mask = j < HALF
        dsin = tl.zeros((BLOCK,), dtype=tl.float32)
        dcos = tl.zeros((BLOCK,), dtype=tl.float32)
        for h in range(0, H):
            row = tok * H + h
            base = row * D
            x1 = tl.load(x_ptr + base + j, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + base + HALF + j, mask=mask, other=0.0).to(tl.float32)
            dy1 = tl.load(dy_ptr + base + j, mask=mask, other=0.0).to(tl.float32)
            dy2 = tl.load(dy_ptr + base + HALF + j, mask=mask, other=0.0).to(tl.float32)
            dsin = dsin + (-dy1 * x2 + dy2 * x1)
            dcos = dcos + (dy1 * x1 + dy2 * x2)
        rbase = tok * (2 * HALF)
        tl.store(
            drope_ptr + rbase + j,
            dsin.to(drope_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            drope_ptr + rbase + HALF + j,
            dcos.to(drope_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _gate_mul_fwd_kernel(
        attn_ptr,
        g_ptr,
        out_ptr,
        D,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        od = tl.arange(0, BLOCK_D)
        mask = od < D
        g = tl.load(g_ptr + row).to(tl.float32)
        gate = 1.0 / (1.0 + tl.exp(-g))
        xv = tl.load(attn_ptr + row * D + od, mask=mask, other=0.0).to(tl.float32)
        tl.store(
            out_ptr + row * D + od,
            (xv * gate).to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _gate_mul_bwd_kernel(
        dy_ptr,
        attn_ptr,
        g_ptr,
        dattn_ptr,
        dg_ptr,
        D,
        NEED_DATTN: tl.constexpr,
        NEED_DG: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        od = tl.arange(0, BLOCK_D)
        mask = od < D
        g = tl.load(g_ptr + row).to(tl.float32)
        gate = 1.0 / (1.0 + tl.exp(-g))
        dyv = tl.load(dy_ptr + row * D + od, mask=mask, other=0.0).to(tl.float32)
        xv = tl.load(attn_ptr + row * D + od, mask=mask, other=0.0).to(tl.float32)
        if NEED_DATTN:
            dattn = dyv * gate
            tl.store(
                dattn_ptr + row * D + od,
                dattn.to(dattn_ptr.dtype.element_ty),
                mask=mask,
            )
        if NEED_DG:
            dg = tl.sum(dyv * xv, axis=0) * gate * (1.0 - gate)
            tl.store(dg_ptr + row, dg.to(dg_ptr.dtype.element_ty))


def bf16_det_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    a_t: bool = False,
    b_t: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    _require(HAS_TRITON, "Triton is required for MAGI-2 attention IO kernels")
    a2 = a.t() if a_t else a
    b2 = b.t() if b_t else b
    m, k = int(a2.shape[0]), int(a2.shape[1])
    kb, n = int(b2.shape[0]), int(b2.shape[1])
    _require(k == kb, f"reduction axes differ: {k} vs {kb}")
    if out is None:
        out = torch.empty((m, n), dtype=out_dtype, device=a2.device)
    else:
        _require(
            out.shape == (m, n)
            and out.dtype == out_dtype
            and out.device == a2.device
            and out.is_contiguous(),
            "bf16_det_gemm out must be a contiguous matching tensor",
        )
    if m == 0 or n == 0 or k == 0:
        return out.zero_()
    grid_m = triton.cdiv(m, _BF16_GEMM_CFG["BLOCK_M"])
    grid_n = triton.cdiv(n, _BF16_GEMM_CFG["BLOCK_N"])
    total_tiles = grid_m * grid_n
    num_stages = (
        _BF16_GEMM_SMALL_TILE_STAGES
        if total_tiles <= 2 * _sm_count(a2.device)
        else _BF16_GEMM_CFG["num_stages"]
    )
    with _device_ctx(a2):
        _bf16_det_gemm_kernel[(total_tiles,)](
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
            GROUP_M=_BF16_GEMM_GROUP_M,
            num_warps=_BF16_GEMM_CFG["num_warps"],
            num_stages=num_stages,
            enable_fp_fusion=False,
        )
    return out


def bf16_det_modal_gemm(
    a: torch.Tensor,
    w3d: torch.Tensor,
    counts: tuple[int, int, int],
    *,
    out: torch.Tensor,
    b_t: bool = True,
) -> torch.Tensor:
    _require(HAS_TRITON, "Triton is required for MAGI-2 attention IO kernels")
    _require(
        len(counts) == 3 and w3d.ndim == 3 and int(w3d.shape[0]) == 3,
        "modal GEMM requires 3 modality counts and weights",
    )
    _require(
        a.ndim == 2 and out.ndim == 2 and out.is_contiguous() and w3d.is_contiguous(),
        "modal GEMM expects contiguous 2-D A/out and 3-D weights",
    )
    tokens, k_red = int(a.shape[0]), int(a.shape[1])
    _require(sum(counts) == tokens, f"modal counts {counts} != tokens {tokens}")
    if b_t:
        n_out = int(w3d.shape[1])
        _require(
            w3d.shape[2] == k_red and tuple(out.shape) == (tokens, n_out),
            "modal GEMM b_t=True weight/output shapes do not match A",
        )
        stride_bk, stride_bn = 1, k_red
    else:
        n_out = int(w3d.shape[2])
        _require(
            w3d.shape[1] == k_red and tuple(out.shape) == (tokens, n_out),
            "modal GEMM b_t=False weight/output shapes do not match A",
        )
        stride_bk, stride_bn = n_out, 1
    _require(out.dtype == a.dtype and out.device == a.device, "modal GEMM output mismatch")
    grid_m = sum(triton.cdiv(int(count), _BF16_GEMM_CFG["BLOCK_M"]) for count in counts)
    grid_n = triton.cdiv(n_out, _BF16_GEMM_CFG["BLOCK_N"])
    total_tiles = grid_m * grid_n
    if total_tiles == 0:
        return out
    num_stages = (
        _BF16_GEMM_SMALL_TILE_STAGES
        if total_tiles <= 2 * _sm_count(a.device)
        else _BF16_GEMM_CFG["num_stages"]
    )
    w_mod_stride = int(w3d.shape[1]) * int(w3d.shape[2])
    with _device_ctx(a):
        _bf16_det_modal_gemm_kernel[(total_tiles,)](
            a,
            w3d,
            out,
            n_out,
            k_red,
            int(counts[0]),
            int(counts[1]),
            int(counts[2]),
            a.stride(0),
            a.stride(1),
            stride_bk,
            stride_bn,
            out.stride(0),
            out.stride(1),
            w_mod_stride,
            BLOCK_M=_BF16_GEMM_CFG["BLOCK_M"],
            BLOCK_N=_BF16_GEMM_CFG["BLOCK_N"],
            BLOCK_K=_BF16_GEMM_CFG["BLOCK_K"],
            GROUP_M=_BF16_GEMM_GROUP_M,
            num_warps=_BF16_GEMM_CFG["num_warps"],
            num_stages=num_stages,
            enable_fp_fusion=False,
        )
    return out


def bf16_det_modal_dw(
    dy: torch.Tensor,
    x: torch.Tensor,
    counts: tuple[int, int, int],
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    _require(HAS_TRITON, "Triton is required for MAGI-2 attention IO kernels")
    _require(
        len(counts) == 3
        and dy.ndim == 2
        and x.ndim == 2
        and out.ndim == 3
        and int(out.shape[0]) == 3
        and dy.is_contiguous()
        and x.is_contiguous()
        and out.is_contiguous(),
        "modal dW expects 3 modality counts, contiguous 2-D dy/x, and 3-D out",
    )
    tokens = int(dy.shape[0])
    _require(int(x.shape[0]) == tokens and sum(counts) == tokens, "modal dW token mismatch")
    n_out, k_in = int(dy.shape[1]), int(x.shape[1])
    _require(
        tuple(out.shape) == (3, n_out, k_in)
        and out.dtype == dy.dtype
        and out.device == dy.device,
        "modal dW output shape/dtype/device mismatch",
    )
    grid_m = triton.cdiv(n_out, _BF16_GEMM_CFG["BLOCK_M"])
    grid_n = triton.cdiv(k_in, _BF16_GEMM_CFG["BLOCK_N"])
    total_tiles = 3 * grid_m * grid_n
    if tokens == 0 or total_tiles == 0:
        return out
    num_stages = (
        _BF16_GEMM_SMALL_TILE_STAGES
        if total_tiles <= 2 * _sm_count(dy.device)
        else _BF16_GEMM_CFG["num_stages"]
    )
    with _device_ctx(dy):
        _bf16_det_modal_dw_kernel[(total_tiles,)](
            dy,
            x,
            out,
            n_out,
            k_in,
            int(counts[0]),
            int(counts[1]),
            int(counts[2]),
            dy.stride(0),
            x.stride(0),
            n_out * k_in,
            BLOCK_M=_BF16_GEMM_CFG["BLOCK_M"],
            BLOCK_N=_BF16_GEMM_CFG["BLOCK_N"],
            BLOCK_K=_BF16_GEMM_CFG["BLOCK_K"],
            GROUP_M=_BF16_GEMM_GROUP_M,
            num_warps=_BF16_GEMM_CFG["num_warps"],
            num_stages=num_stages,
            enable_fp_fusion=False,
        )
    return out


def modal_rmsnorm_fwd(
    x: torch.Tensor,
    modality_ids: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    _require(HAS_TRITON, "Triton is required for MAGI-2 attention IO kernels")
    _require(x.ndim == 2 and x.is_contiguous(), "x must be contiguous 2-D [R, D]")
    _require(modality_ids.ndim == 1 and modality_ids.numel() == x.shape[0], "bad modality_ids")
    _require(weight.ndim == 2 and weight.shape[1] == x.shape[1], "bad norm weight shape")
    r, d = int(x.shape[0]), int(x.shape[1])
    y = torch.empty((r, d), dtype=out_dtype, device=x.device)
    rstd = torch.empty((r,), dtype=torch.float32, device=x.device)
    if r == 0:
        return y, rstd
    block_d = _block_size(d, _RMS_BLOCK_MAX)
    num_warps = 4 if block_d <= 128 else 8
    with _device_ctx(x):
        _modal_rmsnorm_fwd_kernel[(r,)](
            x,
            modality_ids,
            weight,
            y,
            rstd,
            d,
            float(eps),
            BLOCK_D=block_d,
            SINGLE_D=d <= block_d,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
    return y, rstd


def modal_rmsnorm_bwd_dx(
    x: torch.Tensor,
    modality_ids: torch.Tensor,
    weight: torch.Tensor,
    dy: torch.Tensor,
    rstd: torch.Tensor,
    *,
    dx_dtype: torch.dtype,
) -> torch.Tensor:
    _require(HAS_TRITON, "Triton is required for MAGI-2 attention IO kernels")
    r, d = int(x.shape[0]), int(x.shape[1])
    dx = torch.empty((r, d), dtype=dx_dtype, device=x.device)
    if r == 0:
        return dx
    block_d = _block_size(d, _RMS_BLOCK_MAX)
    num_warps = 4 if block_d <= 128 else 8
    with _device_ctx(x):
        _modal_rmsnorm_bwd_dx_kernel[(r,)](
            x,
            modality_ids,
            weight,
            dy.contiguous(),
            rstd,
            dx,
            d,
            BLOCK_D=block_d,
            SINGLE_D=d <= block_d,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
    return dx


def modal_rmsnorm_bwd_dw(
    x: torch.Tensor,
    modality_ids: torch.Tensor,
    dy: torch.Tensor,
    rstd: torch.Tensor,
    num_modalities: int,
    *,
    meta: tuple[tuple[int, ...], bool] | None = None,
) -> torch.Tensor:
    _require(HAS_TRITON, "Triton is required for MAGI-2 attention IO kernels")
    r, d = int(x.shape[0]), int(x.shape[1])
    dw = torch.zeros((num_modalities, d), dtype=torch.float32, device=x.device)
    if r == 0:
        return dw
    if meta is None:
        counts, grouped = _modality_counts_and_grouped(modality_ids, num_modalities)
    else:
        counts, grouped = meta
    grouped_fast_path = (
        grouped and x.is_contiguous() and dy.is_contiguous() and rstd.is_contiguous()
    )
    cursor = 0
    for m, count in enumerate(counts):
        if grouped_fast_path:
            row_start = cursor
            cursor += count
            if count == 0:
                continue
            x_m = x[row_start : row_start + count]
            dy_m = dy[row_start : row_start + count]
            rstd_m = rstd[row_start : row_start + count]
            r_m = count
        else:
            idx = (modality_ids == m).nonzero(as_tuple=False).flatten()
            if idx.numel() == 0:
                continue
            x_m = x.index_select(0, idx).contiguous()
            dy_m = dy.index_select(0, idx).contiguous()
            rstd_m = rstd.index_select(0, idx).contiguous()
            r_m = int(idx.numel())
        num_chunks = int(triton.cdiv(r_m, _RMS_CHUNK_ROWS))
        part = torch.empty((num_chunks, d), dtype=torch.float32, device=x.device)
        out_m = torch.empty((d,), dtype=torch.float32, device=x.device)
        grid1 = (num_chunks, triton.cdiv(d, _RMS_BLOCK_DW))
        with _device_ctx(x):
            _rmsnorm_dw_chunk_kernel[grid1](
                x_m,
                dy_m,
                rstd_m,
                part,
                r_m,
                d,
                CHUNK_ROWS=_RMS_CHUNK_ROWS,
                BLOCK_D=_RMS_BLOCK_DW,
                num_warps=4,
                enable_fp_fusion=False,
            )
            _reduce_chunks_kernel[(triton.cdiv(d, _RMS_BLOCK_DW),)](
                part,
                out_m,
                num_chunks,
                d,
                BLOCK_D=_RMS_BLOCK_DW,
                num_warps=4,
                enable_fp_fusion=False,
            )
        dw[m] = out_m
    return dw


def rope_fwd(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    _require(HAS_TRITON, "Triton is required for MAGI-2 attention IO kernels")
    _require(x.ndim == 3, f"x must be [T, H, D], got {tuple(x.shape)}")
    _require(rope.ndim == 2 and rope.shape[0] == x.shape[0], "bad rope shape")
    _require(rope.shape[1] % 2 == 0, "rope last dim must be even")
    tokens, heads, dim = (int(v) for v in x.shape)
    half = int(rope.shape[1]) // 2
    _require(2 * half <= dim, f"rope dim {2 * half} exceeds head dim {dim}")
    if tokens == 0 or heads == 0 or half == 0:
        return x.clone().contiguous()
    x_c = x.contiguous()
    y = torch.empty_like(x_c)
    if 2 * half < dim:
        rows = tokens * heads
        y.view(rows, dim)[:, 2 * half :].copy_(x_c.view(rows, dim)[:, 2 * half :])
    block = _block_size(half)
    grid = (tokens * heads, triton.cdiv(half, block))
    with _device_ctx(x):
        _rope_fwd_kernel[grid](
            x_c,
            rope.contiguous(),
            y,
            heads,
            dim,
            half,
            BLOCK=block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return y


def rope_bwd(
    x: torch.Tensor,
    rope: torch.Tensor,
    dy: torch.Tensor,
    *,
    need_rope_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    _require(HAS_TRITON, "Triton is required for MAGI-2 attention IO kernels")
    tokens, heads, dim = (int(v) for v in x.shape)
    half = int(rope.shape[1]) // 2
    dy_f = dy.to(torch.float32).contiguous()
    drope = None
    if tokens == 0 or heads == 0 or half == 0:
        dx = dy_f.clone()
        if need_rope_grad:
            drope = torch.zeros_like(rope)
        return dx, drope
    dx = torch.empty_like(dy_f)
    if 2 * half < dim:
        rows = tokens * heads
        dx.view(rows, dim)[:, 2 * half :].copy_(dy_f.view(rows, dim)[:, 2 * half :])
    block = _block_size(half)
    grid = (tokens * heads, triton.cdiv(half, block))
    with _device_ctx(x):
        _rope_bwd_dx_kernel[grid](
            dy_f,
            rope.contiguous(),
            dx,
            heads,
            dim,
            half,
            BLOCK=block,
            num_warps=4,
            enable_fp_fusion=False,
        )
        if need_rope_grad:
            drope = torch.zeros_like(rope)
            _rope_bwd_rope_kernel[(tokens, triton.cdiv(half, block))](
                x.contiguous(),
                dy_f,
                drope,
                heads,
                dim,
                half,
                BLOCK=block,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return dx, drope


def gate_mul_fwd(attn_out: torch.Tensor, g_logits: torch.Tensor) -> torch.Tensor:
    _require(HAS_TRITON, "Triton is required for MAGI-2 attention IO kernels")
    _require(attn_out.ndim == 3, "attn_out must be [T, H, D]")
    tokens, heads, dim = (int(v) for v in attn_out.shape)
    _require(g_logits.shape == (tokens, heads), "g_logits must match [T, H]")
    out = torch.empty_like(attn_out)
    rows = tokens * heads
    if rows == 0 or dim == 0:
        return out
    block_d = _block_size(dim)
    with _device_ctx(attn_out):
        _gate_mul_fwd_kernel[(rows,)](
            attn_out.contiguous(),
            g_logits.contiguous(),
            out,
            dim,
            BLOCK_D=block_d,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def gate_mul_bwd(
    dy: torch.Tensor,
    attn_out: torch.Tensor,
    g_logits: torch.Tensor,
    *,
    need_attn_grad: bool,
    need_g_grad: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    _require(HAS_TRITON, "Triton is required for MAGI-2 attention IO kernels")
    tokens, heads, dim = (int(v) for v in attn_out.shape)
    dattn = torch.empty_like(attn_out) if need_attn_grad else attn_out
    dg = torch.empty_like(g_logits) if need_g_grad else g_logits
    rows = tokens * heads
    if rows == 0 or dim == 0:
        if need_g_grad:
            dg.zero_()
        return (dattn if need_attn_grad else None), (dg if need_g_grad else None)
    block_d = _block_size(dim)
    with _device_ctx(attn_out):
        _gate_mul_bwd_kernel[(rows,)](
            dy.contiguous(),
            attn_out.contiguous(),
            g_logits.contiguous(),
            dattn,
            dg,
            dim,
            NEED_DATTN=need_attn_grad,
            NEED_DG=need_g_grad,
            BLOCK_D=block_d,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return (dattn if need_attn_grad else None), (dg if need_g_grad else None)


__all__ = [
    "HAS_TRITON",
    "bf16_det_gemm",
    "gate_mul_bwd",
    "gate_mul_fwd",
    "modal_rmsnorm_bwd_dw",
    "modal_rmsnorm_bwd_dx",
    "modal_rmsnorm_fwd",
    "rope_bwd",
    "rope_fwd",
]
