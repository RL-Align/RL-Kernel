# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Per-frame deterministic Triton kernels for Streaming Wan (RFC #1354 row 04).

Every reduction over a frame's ``P`` tokens uses fixed ``CHUNK_P = 256`` /
``BLOCK_H = 128`` 2-stage trees per ``(batch, frame)`` independently, so a
frame evaluated alone (``F=1, S=P``) or inside any chunk (``F=3, S=3*P``)
produces bitwise-identical outputs, gates, and per-frame gradients.
"""

from __future__ import annotations

import torch

from rl_engine.backends.shared.triton.norm.wan_adaln_gate import _center_and_rstd

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

CHUNK_P = 256
BLOCK_H = 128

if HAS_TRITON:

    @triton.jit
    def _frame_adaln_fwd_kernel(
        X,
        TIME_PROJ,
        TABLE,
        Y,
        GATE,
        F: tl.constexpr,
        P,
        H: tl.constexpr,
        OFFSET: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK: tl.constexpr,
        LOG: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        s = F * P
        batch = row // s
        frame = (row % s) // P
        tok_in_frame = row % P
        col = tl.arange(0, BLOCK)
        h_mask = col < H

        x = tl.load(X + row * H + col, h_mask, other=0.0).to(tl.float32)
        centered, rstd = _center_and_rstd(x, H, EPS, BLOCK, LOG)
        norm = centered * rstd

        tp_base = (batch * F + frame) * 6 * H
        shift = tl.load(TABLE + OFFSET * H + col, h_mask, other=0.0).to(tl.float32) + tl.load(
            TIME_PROJ + tp_base + OFFSET * H + col, h_mask, other=0.0
        ).to(tl.float32)
        scale = tl.load(TABLE + (OFFSET + 1) * H + col, h_mask, other=0.0).to(tl.float32) + tl.load(
            TIME_PROJ + tp_base + (OFFSET + 1) * H + col, h_mask, other=0.0
        ).to(tl.float32)
        y = norm * (1.0 + scale) + shift
        tl.store(Y + row * H + col, y.to(Y.dtype.element_ty), h_mask)

        if tok_in_frame == 0:
            gate = tl.load(TABLE + (OFFSET + 2) * H + col, h_mask, other=0.0).to(
                tl.float32
            ) + tl.load(TIME_PROJ + tp_base + (OFFSET + 2) * H + col, h_mask, other=0.0).to(
                tl.float32
            )
            tl.store(GATE + (batch * F + frame) * H + col, gate, h_mask)

    @triton.jit
    def _frame_adaln_bwd_rows_kernel(
        X,
        TIME_PROJ,
        TABLE,
        DY,
        DX,
        PART_SHIFT,
        PART_SCALE,
        F: tl.constexpr,
        P,
        H: tl.constexpr,
        OFFSET: tl.constexpr,
        EPS: tl.constexpr,
        NEED_MOD: tl.constexpr,
        BLOCK: tl.constexpr,
        LOG: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        s = F * P
        batch = row // s
        frame = (row % s) // P
        col = tl.arange(0, BLOCK)
        h_mask = col < H

        x = tl.load(X + row * H + col, h_mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + row * H + col, h_mask, other=0.0).to(tl.float32)
        centered, rstd = _center_and_rstd(x, H, EPS, BLOCK, LOG)
        norm = centered * rstd

        tp_base = (batch * F + frame) * 6 * H
        scale = tl.load(TABLE + (OFFSET + 1) * H + col, h_mask, other=0.0).to(tl.float32) + tl.load(
            TIME_PROJ + tp_base + (OFFSET + 1) * H + col, h_mask, other=0.0
        ).to(tl.float32)
        wdy = dy * (1.0 + scale)
        sum_wdy = tl.sum(tl.where(h_mask, wdy, 0.0), axis=0)
        sum_wdy_norm = tl.sum(tl.where(h_mask, wdy * norm, 0.0), axis=0)
        dx = (wdy - (sum_wdy + norm * sum_wdy_norm) / H) * rstd
        tl.store(DX + row * H + col, dx.to(DX.dtype.element_ty), h_mask)
        if NEED_MOD:
            tl.store(PART_SHIFT + row * H + col, dy, h_mask)
            tl.store(PART_SCALE + row * H + col, dy * norm, h_mask)

    @triton.jit
    def _frame_reduce_stage1_kernel(
        SRC,
        STAGE1,
        P,
        NUM_CHUNKS,
        H: tl.constexpr,
        CHUNK_P_C: tl.constexpr,
        BLOCK_H_C: tl.constexpr,
    ):
        bf = tl.program_id(0).to(tl.int64)
        cid = tl.program_id(1).to(tl.int64)
        hid = tl.program_id(2).to(tl.int64)
        col = hid * BLOCK_H_C + tl.arange(0, BLOCK_H_C)
        h_mask = col < H
        p_start = cid * CHUNK_P_C
        p_end = tl.minimum(p_start + CHUNK_P_C, P)
        base = bf * P * H
        acc = tl.zeros((BLOCK_H_C,), dtype=tl.float32)
        for p in range(p_start, p_end):
            acc = acc + tl.load(SRC + base + p * H + col, h_mask, other=0.0).to(tl.float32)
        tl.store(STAGE1 + (bf * NUM_CHUNKS + cid) * H + col, acc, h_mask)

    @triton.jit
    def _frame_reduce_stage2_kernel(
        STAGE1,
        OUT,
        NUM_CHUNKS,
        H: tl.constexpr,
        BLOCK_H_C: tl.constexpr,
    ):
        bf = tl.program_id(0).to(tl.int64)
        hid = tl.program_id(1).to(tl.int64)
        col = hid * BLOCK_H_C + tl.arange(0, BLOCK_H_C)
        h_mask = col < H
        acc = tl.zeros((BLOCK_H_C,), dtype=tl.float32)
        for cid in range(0, NUM_CHUNKS):
            acc = acc + tl.load(STAGE1 + (bf * NUM_CHUNKS + cid) * H + col, h_mask, other=0.0)
        tl.store(OUT + bf * H + col, acc, h_mask)

    @triton.jit
    def _frame_gated_residual_fwd_kernel(
        RES,
        BR,
        GATE,
        OUT,
        F: tl.constexpr,
        P,
        H: tl.constexpr,
        BLOCK_H_C: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        hid = tl.program_id(1).to(tl.int64)
        col = hid * BLOCK_H_C + tl.arange(0, BLOCK_H_C)
        h_mask = col < H
        s = F * P
        batch = row // s
        frame = (row % s) // P
        r = tl.load(RES + row * H + col, h_mask, other=0.0).to(tl.float32)
        b = tl.load(BR + row * H + col, h_mask, other=0.0).to(tl.float32)
        g = tl.load(GATE + (batch * F + frame) * H + col, h_mask, other=0.0).to(tl.float32)
        tl.store(OUT + row * H + col, (r + b * g).to(OUT.dtype.element_ty), h_mask)

    @triton.jit
    def _frame_gated_residual_bwd_dbranch_kernel(
        GATE,
        DY,
        DBR,
        F: tl.constexpr,
        P,
        H: tl.constexpr,
        BLOCK_H_C: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        hid = tl.program_id(1).to(tl.int64)
        col = hid * BLOCK_H_C + tl.arange(0, BLOCK_H_C)
        h_mask = col < H
        s = F * P
        batch = row // s
        frame = (row % s) // P
        dy = tl.load(DY + row * H + col, h_mask, other=0.0).to(tl.float32)
        g = tl.load(GATE + (batch * F + frame) * H + col, h_mask, other=0.0).to(tl.float32)
        tl.store(DBR + row * H + col, (dy * g).to(DBR.dtype.element_ty), h_mask)

    @triton.jit
    def _frame_gated_residual_dgate_stage1_kernel(
        BR,
        DY,
        STAGE1,
        P,
        NUM_CHUNKS,
        H: tl.constexpr,
        CHUNK_P_C: tl.constexpr,
        BLOCK_H_C: tl.constexpr,
    ):
        bf = tl.program_id(0).to(tl.int64)
        cid = tl.program_id(1).to(tl.int64)
        hid = tl.program_id(2).to(tl.int64)
        col = hid * BLOCK_H_C + tl.arange(0, BLOCK_H_C)
        h_mask = col < H
        p_start = cid * CHUNK_P_C
        p_end = tl.minimum(p_start + CHUNK_P_C, P)
        base = bf * P * H
        acc = tl.zeros((BLOCK_H_C,), dtype=tl.float32)
        for p in range(p_start, p_end):
            bv = tl.load(BR + base + p * H + col, h_mask, other=0.0).to(tl.float32)
            dyv = tl.load(DY + base + p * H + col, h_mask, other=0.0).to(tl.float32)
            acc = acc + bv * dyv
        tl.store(STAGE1 + (bf * NUM_CHUNKS + cid) * H + col, acc, h_mask)

    @triton.jit
    def _frame_final_adaln_fwd_kernel(
        X,
        TEMB,
        TABLE,
        Y,
        F: tl.constexpr,
        P,
        H: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK: tl.constexpr,
        LOG: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        s = F * P
        batch = row // s
        frame = (row % s) // P
        col = tl.arange(0, BLOCK)
        h_mask = col < H

        x = tl.load(X + row * H + col, h_mask, other=0.0).to(tl.float32)
        centered, rstd = _center_and_rstd(x, H, EPS, BLOCK, LOG)
        norm = centered * rstd

        t_base = (batch * F + frame) * H
        tv = tl.load(TEMB + t_base + col, h_mask, other=0.0).to(tl.float32)
        tbl_sh = tl.load(TABLE + col, h_mask, other=0.0).to(tl.float32)
        tbl_sc = tl.load(TABLE + H + col, h_mask, other=0.0).to(tl.float32)
        sh_bf16 = (tbl_sh + tv).to(tl.bfloat16)
        sc_bf16 = (tbl_sc + tv).to(tl.bfloat16)
        one_bf16 = tl.full((BLOCK,), 1.0, dtype=tl.bfloat16)
        sh = sh_bf16.to(tl.float32)
        one_p_sc = (one_bf16 + sc_bf16).to(tl.float32)
        y = norm * one_p_sc + sh
        tl.store(Y + row * H + col, y.to(Y.dtype.element_ty), h_mask)

    @triton.jit
    def _frame_final_adaln_bwd_rows_kernel(
        X,
        TEMB,
        TABLE,
        DY,
        DX,
        PART_SH,
        PART_SC,
        F: tl.constexpr,
        P,
        H: tl.constexpr,
        EPS: tl.constexpr,
        NEED_MOD: tl.constexpr,
        BLOCK: tl.constexpr,
        LOG: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        s = F * P
        batch = row // s
        frame = (row % s) // P
        col = tl.arange(0, BLOCK)
        h_mask = col < H

        x = tl.load(X + row * H + col, h_mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + row * H + col, h_mask, other=0.0).to(tl.float32)
        centered, rstd = _center_and_rstd(x, H, EPS, BLOCK, LOG)
        norm = centered * rstd

        t_base = (batch * F + frame) * H
        tv = tl.load(TEMB + t_base + col, h_mask, other=0.0).to(tl.float32)
        tbl_sc = tl.load(TABLE + H + col, h_mask, other=0.0).to(tl.float32)
        sc_bf16 = (tbl_sc + tv).to(tl.bfloat16)
        one_bf16 = tl.full((BLOCK,), 1.0, dtype=tl.bfloat16)
        one_p_sc = (one_bf16 + sc_bf16).to(tl.float32)
        wdy = dy * one_p_sc
        sum_wdy = tl.sum(tl.where(h_mask, wdy, 0.0), axis=0)
        sum_wdy_norm = tl.sum(tl.where(h_mask, wdy * norm, 0.0), axis=0)
        dx = (wdy - (sum_wdy + norm * sum_wdy_norm) / H) * rstd
        tl.store(DX + row * H + col, dx.to(DX.dtype.element_ty), h_mask)
        if NEED_MOD:
            tl.store(PART_SH + row * H + col, dy, h_mask)
            tl.store(PART_SC + row * H + col, dy * norm, h_mask)

    @triton.jit
    def _frame_ieee_linear_kernel(
        A,
        W,
        BIAS,
        OUT,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_wn,
        stride_wk,
        stride_om,
        stride_on,
        HAS_BIAS: tl.constexpr,
        APPLY_SILU_IN: tl.constexpr,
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
                A + om[:, None] * stride_am + ok[None, :] * stride_ak,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            if APPLY_SILU_IN:
                a = a * tl.sigmoid(a)
            w = tl.load(
                W + on[None, :] * stride_wn + ok[:, None] * stride_wk,
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = tl.dot(a, w, acc=acc, input_precision="ieee", out_dtype=tl.float32)
        if HAS_BIAS:
            acc = acc + tl.load(BIAS + on, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        tl.store(
            OUT + om[:, None] * stride_om + on[None, :] * stride_on,
            acc.to(OUT.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


def frame_ieee_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    apply_silu_in: bool = False,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Single-launch row-independent IEEE FP32 linear for ``(B*F, K)`` frames."""
    orig_shape = x.shape[:-1]
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    w_c = weight.contiguous()
    b_c = bias.contiguous() if bias is not None else x_2d
    m, k = x_2d.shape
    n = w_c.shape[0]
    out = torch.empty((m, n), device=x.device, dtype=out_dtype)
    if m == 0 or n == 0:
        return out.view(*orig_shape, n)
    if n <= 2048 and k >= 512:
        block_m, block_n, block_k, num_warps, num_stages = 16, 32, 64, 2, 3
    else:
        block_m, block_n, block_k, num_warps, num_stages = 16, 128, 32, 4, 2
    with torch.cuda.device(x.device):
        _frame_ieee_linear_kernel[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
            x_2d,
            w_c,
            b_c,
            out,
            m,
            n,
            k,
            x_2d.stride(0),
            x_2d.stride(1),
            w_c.stride(0),
            w_c.stride(1),
            out.stride(0),
            out.stride(1),
            HAS_BIAS=bias is not None,
            APPLY_SILU_IN=apply_silu_in,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_fp_fusion=False,
        )
    return out.view(*orig_shape, n)


def _num_warps_for(block: int) -> int:
    if block <= 2048:
        return 8
    return 16


def _reduce_per_frame_2stage(src: torch.Tensor, b: int, f: int, p: int, h: int) -> torch.Tensor:
    num_chunks = triton.cdiv(p, CHUNK_P)
    stage1 = torch.empty((b * f, num_chunks, h), device=src.device, dtype=torch.float32)
    out = torch.empty((b, f, h), device=src.device, dtype=torch.float32)
    h_grid = triton.cdiv(h, BLOCK_H)
    with torch.cuda.device(src.device):
        _frame_reduce_stage1_kernel[(b * f, num_chunks, h_grid)](
            src,
            stage1,
            p,
            num_chunks,
            H=h,
            CHUNK_P_C=CHUNK_P,
            BLOCK_H_C=BLOCK_H,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _frame_reduce_stage2_kernel[(b * f, h_grid)](
            stage1,
            out,
            num_chunks,
            H=h,
            BLOCK_H_C=BLOCK_H,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def frame_adaln_fwd(
    x: torch.Tensor,
    time_proj: torch.Tensor,
    table: torch.Tensor,
    *,
    num_frames: int,
    offset: int,
    eps: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, s, h = x.shape
    p = s // num_frames
    y = torch.empty((b, s, h), device=x.device, dtype=out_dtype)
    gate = torch.empty((b, num_frames, h), device=x.device, dtype=torch.float32)
    block = triton.next_power_of_2(h)
    with torch.cuda.device(x.device):
        _frame_adaln_fwd_kernel[(b * s,)](
            x,
            time_proj,
            table,
            y,
            gate,
            F=num_frames,
            P=p,
            H=h,
            OFFSET=offset,
            EPS=eps,
            BLOCK=block,
            LOG=block.bit_length() - 1,
            num_warps=_num_warps_for(block),
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
        )
    return y, gate


def frame_adaln_bwd(
    x: torch.Tensor,
    time_proj: torch.Tensor,
    table: torch.Tensor,
    dy: torch.Tensor,
    *,
    num_frames: int,
    offset: int,
    eps: float,
    need_mod: bool,
    dx_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    b, s, h = x.shape
    p = s // num_frames
    dx = torch.empty((b, s, h), device=x.device, dtype=dx_dtype)
    part_sh = torch.empty((b, s, h), device=x.device, dtype=torch.float32) if need_mod else dx
    part_sc = torch.empty((b, s, h), device=x.device, dtype=torch.float32) if need_mod else dx
    block = triton.next_power_of_2(h)
    with torch.cuda.device(x.device):
        _frame_adaln_bwd_rows_kernel[(b * s,)](
            x,
            time_proj,
            table,
            dy,
            dx,
            part_sh,
            part_sc,
            F=num_frames,
            P=p,
            H=h,
            OFFSET=offset,
            EPS=eps,
            NEED_MOD=need_mod,
            BLOCK=block,
            LOG=block.bit_length() - 1,
            num_warps=_num_warps_for(block),
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
        )
    if not need_mod:
        return dx, None, None
    d_sh = _reduce_per_frame_2stage(part_sh, b, num_frames, p, h)
    d_sc = _reduce_per_frame_2stage(part_sc, b, num_frames, p, h)
    return dx, d_sh, d_sc


def frame_gated_residual_fwd(
    residual: torch.Tensor,
    branch_out: torch.Tensor,
    gate: torch.Tensor,
    *,
    num_frames: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    b, s, h = residual.shape
    p = s // num_frames
    out = torch.empty((b, s, h), device=residual.device, dtype=out_dtype)
    with torch.cuda.device(residual.device):
        _frame_gated_residual_fwd_kernel[(b * s, triton.cdiv(h, BLOCK_H))](
            residual,
            branch_out,
            gate,
            out,
            F=num_frames,
            P=p,
            H=h,
            BLOCK_H_C=BLOCK_H,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def frame_gated_residual_bwd(
    branch_out: torch.Tensor,
    gate: torch.Tensor,
    dy: torch.Tensor,
    *,
    num_frames: int,
    need_branch: bool,
    need_gate: bool,
    dbranch_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    b, s, h = branch_out.shape
    p = s // num_frames
    d_br = None
    d_gate = None
    h_grid = triton.cdiv(h, BLOCK_H)
    if need_branch:
        d_br = torch.empty((b, s, h), device=branch_out.device, dtype=dbranch_dtype)
        with torch.cuda.device(branch_out.device):
            _frame_gated_residual_bwd_dbranch_kernel[(b * s, h_grid)](
                gate,
                dy,
                d_br,
                F=num_frames,
                P=p,
                H=h,
                BLOCK_H_C=BLOCK_H,
                num_warps=4,
                enable_fp_fusion=False,
            )
    if need_gate:
        num_chunks = triton.cdiv(p, CHUNK_P)
        stage1 = torch.empty((b * num_frames, num_chunks, h), device=dy.device, dtype=torch.float32)
        d_gate = torch.empty((b, num_frames, h), device=dy.device, dtype=torch.float32)
        with torch.cuda.device(dy.device):
            _frame_gated_residual_dgate_stage1_kernel[(b * num_frames, num_chunks, h_grid)](
                branch_out,
                dy,
                stage1,
                p,
                num_chunks,
                H=h,
                CHUNK_P_C=CHUNK_P,
                BLOCK_H_C=BLOCK_H,
                num_warps=4,
                enable_fp_fusion=False,
            )
            _frame_reduce_stage2_kernel[(b * num_frames, h_grid)](
                stage1,
                d_gate,
                num_chunks,
                H=h,
                BLOCK_H_C=BLOCK_H,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return d_br, d_gate


def frame_final_adaln_fwd(
    x: torch.Tensor,
    temb: torch.Tensor,
    table: torch.Tensor,
    *,
    num_frames: int,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    b, s, h = x.shape
    p = s // num_frames
    y = torch.empty((b, s, h), device=x.device, dtype=out_dtype)
    block = triton.next_power_of_2(h)
    with torch.cuda.device(x.device):
        _frame_final_adaln_fwd_kernel[(b * s,)](
            x,
            temb,
            table,
            y,
            F=num_frames,
            P=p,
            H=h,
            EPS=eps,
            BLOCK=block,
            LOG=block.bit_length() - 1,
            num_warps=_num_warps_for(block),
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
        )
    return y


def frame_final_adaln_bwd(
    x: torch.Tensor,
    temb: torch.Tensor,
    table: torch.Tensor,
    dy: torch.Tensor,
    *,
    num_frames: int,
    eps: float,
    need_mod: bool,
    dx_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    b, s, h = x.shape
    p = s // num_frames
    dx = torch.empty((b, s, h), device=x.device, dtype=dx_dtype)
    part_sh = torch.empty((b, s, h), device=x.device, dtype=torch.float32) if need_mod else dx
    part_sc = torch.empty((b, s, h), device=x.device, dtype=torch.float32) if need_mod else dx
    block = triton.next_power_of_2(h)
    with torch.cuda.device(x.device):
        _frame_final_adaln_bwd_rows_kernel[(b * s,)](
            x,
            temb,
            table,
            dy,
            dx,
            part_sh,
            part_sc,
            F=num_frames,
            P=p,
            H=h,
            EPS=eps,
            NEED_MOD=need_mod,
            BLOCK=block,
            LOG=block.bit_length() - 1,
            num_warps=_num_warps_for(block),
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
        )
    if not need_mod:
        return dx, None, None
    d_sh = _reduce_per_frame_2stage(part_sh, b, num_frames, p, h)
    d_sc = _reduce_per_frame_2stage(part_sc, b, num_frames, p, h)
    return dx, d_sh, d_sc
