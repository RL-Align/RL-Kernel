# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic Triton kernels for the GLM-5.4 loop damp gate (RFC #1388 row 22).

Contract ``glm54-loop-damp-gate-triton-v1``:
- Follows the mathematical formula and initialization of upstream Miles
  ``miles_plugins/models/glm_loop/reference.py`` (``96842d30a508``), with an
  explicit WS1 single-cast blend rounding authority:
  1. Weightless RMSNorm of ``cycle_input`` (``x``) with pinned ``eps``
     (defaulting to ``torch.finfo(x.dtype).eps`` to match ``F.rms_norm(x, (H,))``).
  2. Pinned cast of the normalized gate input to ``gate_input_dtype`` (residual dtype
     BF16 in strict mode, or FP32 for pre-rounding verification).
  3. Scalar gate projection ``logit = dot(gate_input, weight) + bias`` in FP32 and
     ``beta = sigmoid(logit)`` via precise ``libdevice.exp`` with pinned cast
     to ``gate_dtype``.
  4. Blend ``out = x + beta * (y - x)`` evaluated in FP32 with a **single** cast to
     ``out_dtype`` on store. Note: upstream Miles evaluates ``damp_blend`` as three
     separate BF16 tensor ops (subtract, multiply, add), so on BF16 rounding
     boundaries (e.g. ``x=16, y=-16.125, beta=0.5`` -> ``-0.0625`` vs Miles ``0``)
     this single-cast contract is intentionally closer to FP64 and matches
     ``out_dtype=float32`` cast once, rather than bit-matching Miles's intermediate
     BF16 casts.
- Every hidden-dimension reduction uses fixed ``BLOCK_H=1024`` ascending chunks with
  ``enable_fp_fusion=False`` and no atomics, so each token row's ``out``, ``beta``,
  ``dx``, and ``dy`` are bitwise invariant to batch size and token order.
- Parameter gradients ``dw`` and ``db`` use deterministic 2-stage ascending-row FP32
  reductions (``CHUNK_T=256``), with no atomics.
"""

from __future__ import annotations

import torch

try:  # pragma: no cover - mirrors repo Triton import guard
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    HAS_TRITON = False

CONTRACT = "glm54-loop-damp-gate-triton-v1"
FWD_KERNEL_ID = "rl_engine.backends.cuda.model_specific.glm_loop.damp_gate._damp_gate_fwd_kernel"
BWD_DX_DY_KERNEL_ID = (
    "rl_engine.backends.cuda.model_specific.glm_loop.damp_gate._damp_gate_bwd_dx_dy_kernel"
)
BWD_DW_STAGE1_KERNEL_ID = (
    "rl_engine.backends.cuda.model_specific.glm_loop.damp_gate._dw_stage1_kernel"
)
BWD_DW_STAGE2_KERNEL_ID = (
    "rl_engine.backends.cuda.model_specific.glm_loop.damp_gate._dw_stage2_kernel"
)
BWD_DB_STAGE1_KERNEL_ID = (
    "rl_engine.backends.cuda.model_specific.glm_loop.damp_gate._db_stage1_kernel"
)
BWD_DB_STAGE2_KERNEL_ID = (
    "rl_engine.backends.cuda.model_specific.glm_loop.damp_gate._db_stage2_kernel"
)

# Pinned launch constants (no autotuning; changing any changes bytes).
BLOCK_H = 1024
REDUCE_CHUNK_T = 256
REDUCE_BLOCK_H = 128

if HAS_TRITON:

    @triton.jit
    def _damp_gate_fwd_kernel(
        x_ptr,
        y_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        beta_ptr,
        beta_f32_ptr,
        rstd_ptr,
        stride_xm,
        stride_ym,
        stride_om,
        H,
        eps,
        HAS_BIAS: tl.constexpr,
        CAST_GATE_IN_BF16: tl.constexpr,
        CAST_BETA_BF16: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs_base = tl.arange(0, BLOCK_H).to(tl.int64)

        # Pass 1: fixed ascending sum of squares over H.
        ss_vec = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + offs_base
            mask = offs < H
            xv = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
            ss_vec = ss_vec + xv * xv
        mean_sq = tl.sum(ss_vec, axis=0) / H
        rstd = tl.rsqrt(mean_sq + eps)
        tl.store(rstd_ptr + row, rstd)

        # Pass 2: fixed ascending dot(rms_norm(x), w) + bias -> beta = sigmoid(logit).
        dot_vec = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + offs_base
            mask = offs < H
            xv = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            gin = xv * rstd
            if CAST_GATE_IN_BF16:
                gin = gin.to(tl.bfloat16).to(tl.float32)
            dot_vec = dot_vec + gin * wv
        logit = tl.sum(dot_vec, axis=0)
        if HAS_BIAS:
            logit = logit + tl.load(b_ptr).to(tl.float32)
        beta_f32 = 1.0 / (1.0 + libdevice.exp(-logit))
        tl.store(beta_f32_ptr + row, beta_f32)
        beta_use = beta_f32.to(tl.bfloat16).to(tl.float32) if CAST_BETA_BF16 else beta_f32
        beta_out = beta_f32.to(tl.bfloat16) if CAST_BETA_BF16 else beta_f32
        tl.store(beta_ptr + row, beta_out)

        # Pass 3: blend out = x + beta * (y - x).
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + offs_base
            mask = offs < H
            xv = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
            yv = tl.load(y_ptr + row * stride_ym + offs, mask=mask, other=0.0).to(tl.float32)
            blended = xv + beta_use * (yv - xv)
            store_val = blended.to(tl.bfloat16) if OUT_BF16 else blended
            tl.store(out_ptr + row * stride_om + offs, store_val, mask=mask)

    @triton.jit
    def _damp_gate_bwd_dx_dy_kernel(
        dout_ptr,
        dbeta_in_ptr,
        x_ptr,
        y_ptr,
        w_ptr,
        beta_ptr,
        beta_f32_ptr,
        rstd_ptr,
        dx_ptr,
        dy_ptr,
        dlogit_ptr,
        stride_dom,
        stride_xm,
        stride_ym,
        stride_dxm,
        stride_dym,
        H,
        HAS_DOUT: tl.constexpr,
        HAS_DBETA_IN: tl.constexpr,
        DX_BF16: tl.constexpr,
        DY_BF16: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs_base = tl.arange(0, BLOCK_H).to(tl.int64)

        beta_use = tl.load(beta_ptr + row).to(tl.float32)
        beta_f32 = tl.load(beta_f32_ptr + row).to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)

        # Pass 1: d_beta = sum_h dout * (y - x) + optional external dbeta,
        #         and x_dot_w = sum_h x * w (for weightless RMSNorm VJP).
        dbeta_vec = tl.zeros((BLOCK_H,), dtype=tl.float32)
        xw_vec = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + offs_base
            mask = offs < H
            xv = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_DOUT:
                dov = tl.load(dout_ptr + row * stride_dom + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                yv = tl.load(y_ptr + row * stride_ym + offs, mask=mask, other=0.0).to(tl.float32)
                dbeta_vec = dbeta_vec + dov * (yv - xv)
            xw_vec = xw_vec + xv * wv

        d_beta = tl.sum(dbeta_vec, axis=0) if HAS_DOUT else 0.0
        if HAS_DBETA_IN:
            d_beta = d_beta + tl.load(dbeta_in_ptr + row).to(tl.float32)
        d_logit = d_beta * beta_f32 * (1.0 - beta_f32)
        tl.store(dlogit_ptr + row, d_logit)

        # Weightless RMSNorm VJP coefficient: -(rstd^3 / H) * sum_j (d_logit * w_j * x_j).
        dot_x_dgin = d_logit * tl.sum(xw_vec, axis=0)
        rstd3_over_h = (rstd * rstd * rstd) / H
        norm_scale = rstd3_over_h * dot_x_dgin
        one_minus_beta = 1.0 - beta_use

        # Pass 2: emit dx (blend branch + RMSNorm/gate branch) and dy (beta * dout).
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + offs_base
            mask = offs < H
            xv = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_DOUT:
                dov = tl.load(dout_ptr + row * stride_dom + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
            else:
                dov = tl.zeros((BLOCK_H,), dtype=tl.float32)

            dy_val = beta_use * dov
            dx_norm = rstd * (d_logit * wv) - xv * norm_scale
            dx_val = one_minus_beta * dov + dx_norm

            tl.store(
                dy_ptr + row * stride_dym + offs,
                dy_val.to(tl.bfloat16) if DY_BF16 else dy_val,
                mask=mask,
            )
            tl.store(
                dx_ptr + row * stride_dxm + offs,
                dx_val.to(tl.bfloat16) if DX_BF16 else dx_val,
                mask=mask,
            )

    @triton.jit
    def _dw_stage1_kernel(
        dlogit_ptr,
        x_ptr,
        rstd_ptr,
        part_ptr,
        T,
        H,
        stride_xm,
        CAST_GATE_IN_BF16: tl.constexpr,
        CHUNK_T: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        oh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        h_mask = oh < H
        t_start = pid_c * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, T)
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for t in range(t_start, t_end):
            dl = tl.load(dlogit_ptr + t).to(tl.float32)
            rstd = tl.load(rstd_ptr + t).to(tl.float32)
            xv = tl.load(x_ptr + t * stride_xm + oh, mask=h_mask, other=0.0).to(tl.float32)
            gin = xv * rstd
            if CAST_GATE_IN_BF16:
                gin = gin.to(tl.bfloat16).to(tl.float32)
            acc = acc + dl * gin
        tl.store(part_ptr + pid_c * H + oh, acc, mask=h_mask)

    @triton.jit
    def _dw_stage2_kernel(
        part_ptr,
        dw_ptr,
        num_chunks,
        H,
        OUT_BF16: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_h = tl.program_id(0).to(tl.int64)
        oh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        h_mask = oh < H
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for c in range(0, num_chunks):
            c64 = tl.cast(c, tl.int64)
            acc = acc + tl.load(part_ptr + c64 * H + oh, mask=h_mask, other=0.0)
        out = acc.to(tl.bfloat16) if OUT_BF16 else acc
        tl.store(dw_ptr + oh, out, mask=h_mask)

    @triton.jit
    def _db_stage1_kernel(
        dlogit_ptr,
        part_ptr,
        T,
        CHUNK_T: tl.constexpr,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        offs = pid_c * CHUNK_T + tl.arange(0, CHUNK_T).to(tl.int64)
        vals = tl.load(dlogit_ptr + offs, mask=offs < T, other=0.0).to(tl.float32)
        tl.store(part_ptr + pid_c, tl.sum(vals, axis=0))

    @triton.jit
    def _db_stage2_kernel(
        part_ptr,
        db_ptr,
        num_chunks,
        OUT_BF16: tl.constexpr,
    ):
        acc = tl.full((), 0.0, dtype=tl.float32)
        for c in range(0, num_chunks):
            c64 = tl.cast(c, tl.int64)
            acc = acc + tl.load(part_ptr + c64).to(tl.float32)
        out = acc.to(tl.bfloat16) if OUT_BF16 else acc
        tl.store(db_ptr, out)


def available() -> bool:
    return bool(HAS_TRITON and torch.cuda.is_available())


def damp_gate_triton_forward(
    x_2d: torch.Tensor,
    y_2d: torch.Tensor,
    weight_1d: torch.Tensor,
    bias_1d: torch.Tensor | None,
    *,
    eps: float,
    cast_gate_in_bf16: bool,
    gate_dtype: torch.dtype,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch deterministic fused damp-gate forward; returns ``(out, beta, beta_f32, rstd)``."""
    if not HAS_TRITON:
        raise RuntimeError("triton is required for GLM-5.4 loop_damp_gate CUDA path")
    x_2d = x_2d.contiguous()
    y_2d = y_2d.contiguous()
    weight_1d = weight_1d.contiguous()
    bias_1d = None if bias_1d is None else bias_1d.contiguous()
    t_rows, hidden = x_2d.shape
    out = torch.empty((t_rows, hidden), device=x_2d.device, dtype=out_dtype)
    beta = torch.empty((t_rows, 1), device=x_2d.device, dtype=gate_dtype)
    beta_f32 = torch.empty((t_rows,), device=x_2d.device, dtype=torch.float32)
    rstd = torch.empty((t_rows,), device=x_2d.device, dtype=torch.float32)
    if t_rows == 0:
        return out, beta, beta_f32, rstd
    with torch.cuda.device(x_2d.device):
        _damp_gate_fwd_kernel[(t_rows,)](
            x_2d,
            y_2d,
            weight_1d,
            bias_1d if bias_1d is not None else weight_1d,
            out,
            beta,
            beta_f32,
            rstd,
            x_2d.stride(0),
            y_2d.stride(0),
            out.stride(0),
            hidden,
            float(eps),
            HAS_BIAS=bias_1d is not None,
            CAST_GATE_IN_BF16=cast_gate_in_bf16,
            CAST_BETA_BF16=(gate_dtype == torch.bfloat16),
            OUT_BF16=(out_dtype == torch.bfloat16),
            BLOCK_H=BLOCK_H,
            num_warps=8,
            enable_fp_fusion=False,
        )
    return out, beta, beta_f32, rstd


def damp_gate_triton_backward(
    dout_2d: torch.Tensor | None,
    dbeta_in: torch.Tensor | None,
    x_2d: torch.Tensor,
    y_2d: torch.Tensor,
    weight_1d: torch.Tensor,
    beta_2d: torch.Tensor,
    beta_f32: torch.Tensor,
    rstd: torch.Tensor,
    *,
    cast_gate_in_bf16: bool,
    dx_dtype: torch.dtype,
    dy_dtype: torch.dtype,
    dw_dtype: torch.dtype,
    db_dtype: torch.dtype | None,
    need_dw: bool,
    need_db: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Launch deterministic damp-gate backward returning ``(dx, dy, dw, db)``."""
    if not HAS_TRITON:
        raise RuntimeError("triton is required for GLM-5.4 loop_damp_gate CUDA backward")
    x_2d = x_2d.contiguous()
    y_2d = y_2d.contiguous()
    weight_1d = weight_1d.contiguous()
    if dout_2d is not None:
        dout_2d = dout_2d.contiguous()
    t_rows, hidden = x_2d.shape
    dx = torch.empty((t_rows, hidden), device=x_2d.device, dtype=dx_dtype)
    dy = torch.empty((t_rows, hidden), device=x_2d.device, dtype=dy_dtype)
    if t_rows == 0:
        dw = torch.zeros((1, hidden), device=x_2d.device, dtype=dw_dtype) if need_dw else None
        db = (
            torch.zeros((1,), device=x_2d.device, dtype=db_dtype)
            if (need_db and db_dtype is not None)
            else None
        )
        return dx, dy, dw, db

    dlogit = torch.empty((t_rows,), device=x_2d.device, dtype=torch.float32)
    dbeta_flat = None if dbeta_in is None else dbeta_in.reshape(-1).contiguous()
    with torch.cuda.device(x_2d.device):
        _damp_gate_bwd_dx_dy_kernel[(t_rows,)](
            dout_2d if dout_2d is not None else x_2d,
            dbeta_flat if dbeta_flat is not None else dlogit,
            x_2d,
            y_2d,
            weight_1d,
            beta_2d.reshape(-1),
            beta_f32,
            rstd,
            dx,
            dy,
            dlogit,
            dout_2d.stride(0) if dout_2d is not None else 0,
            x_2d.stride(0),
            y_2d.stride(0),
            dx.stride(0),
            dy.stride(0),
            hidden,
            HAS_DOUT=dout_2d is not None,
            HAS_DBETA_IN=dbeta_flat is not None,
            DX_BF16=(dx_dtype == torch.bfloat16),
            DY_BF16=(dy_dtype == torch.bfloat16),
            BLOCK_H=BLOCK_H,
            num_warps=8,
            enable_fp_fusion=False,
        )

        dw = None
        if need_dw:
            num_chunks = triton.cdiv(t_rows, REDUCE_CHUNK_T)
            partials = torch.empty((num_chunks, hidden), device=x_2d.device, dtype=torch.float32)
            h_grid = triton.cdiv(hidden, REDUCE_BLOCK_H)
            _dw_stage1_kernel[(num_chunks, h_grid)](
                dlogit,
                x_2d,
                rstd,
                partials,
                t_rows,
                hidden,
                x_2d.stride(0),
                CAST_GATE_IN_BF16=cast_gate_in_bf16,
                CHUNK_T=REDUCE_CHUNK_T,
                BLOCK_H=REDUCE_BLOCK_H,
                num_warps=4,
                enable_fp_fusion=False,
            )
            dw_1d = torch.empty((hidden,), device=x_2d.device, dtype=dw_dtype)
            _dw_stage2_kernel[(h_grid,)](
                partials,
                dw_1d,
                num_chunks,
                hidden,
                OUT_BF16=(dw_dtype == torch.bfloat16),
                BLOCK_H=REDUCE_BLOCK_H,
                num_warps=4,
                enable_fp_fusion=False,
            )
            dw = dw_1d.unsqueeze(0)

        db = None
        if need_db and db_dtype is not None:
            num_chunks = triton.cdiv(t_rows, REDUCE_CHUNK_T)
            db_partials = torch.empty((num_chunks,), device=x_2d.device, dtype=torch.float32)
            _db_stage1_kernel[(num_chunks,)](
                dlogit,
                db_partials,
                t_rows,
                CHUNK_T=REDUCE_CHUNK_T,
                num_warps=4,
                enable_fp_fusion=False,
            )
            db = torch.empty((1,), device=x_2d.device, dtype=db_dtype)
            _db_stage2_kernel[(1,)](
                db_partials,
                db,
                num_chunks,
                OUT_BF16=(db_dtype == torch.bfloat16),
                num_warps=1,
                enable_fp_fusion=False,
            )

    return dx, dy, dw, db


__all__ = [
    "BLOCK_H",
    "BWD_DB_STAGE1_KERNEL_ID",
    "BWD_DB_STAGE2_KERNEL_ID",
    "BWD_DW_STAGE1_KERNEL_ID",
    "BWD_DW_STAGE2_KERNEL_ID",
    "BWD_DX_DY_KERNEL_ID",
    "CONTRACT",
    "FWD_KERNEL_ID",
    "HAS_TRITON",
    "REDUCE_BLOCK_H",
    "REDUCE_CHUNK_T",
    "available",
    "damp_gate_triton_backward",
    "damp_gate_triton_forward",
]
