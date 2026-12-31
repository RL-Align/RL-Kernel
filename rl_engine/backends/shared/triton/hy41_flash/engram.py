# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic Triton kernels for Hy4.1-flash Engram lookup & 4-stream injection (RFC #1408 #18).

All kernels use pinned tile schedules, precise ``libdevice.exp`` / ``libdevice.sqrt`` /
``libdevice.rsqrt``, zero atomics, and ``enable_fp_fusion=False`` — with fixed
ascending-chunk ``BLOCK_D = 1024`` FP32 reductions for hidden-dim injection kernels and
single-tile ``next_power_of_2(head_dim)`` FP32 reductions for per-head lookup RMSNorm.

Every forward and token-gradient kernel is strictly row-local over tokens ``T``,
guaranteeing 0-bit batch and permutation invariance and exact zero update / zero
gradient leakage into Engram parameters on ``~ple_mask`` positions.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    libdevice = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

CONTRACT = "hy41-engram-triton-v1"
LOOKUP_NORM_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.engram._hy41_engram_per_head_rmsnorm_kernel"
)
LOOKUP_NORM_BWD_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.engram._hy41_engram_per_head_rmsnorm_bwd_kernel"
)
INJECT_FWD_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.engram._hy41_engram_inject_fwd_kernel"
)
INJECT_BWD_STREAM_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.engram._hy41_engram_inject_bwd_stream_kernel"
)
INJECT_BWD_VAL_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.engram._hy41_engram_inject_bwd_value_kernel"
)
INJECT_BWD_REDUCE_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.engram._hy41_engram_param_reduce_kernel"
)

_BLOCK_D = 1024
_GATE_CLAMP_EPS = 1e-6
_DEFAULT_ENGRAM_EPS = float(torch.finfo(torch.float32).eps)
_MAX_CUDA_GRID_Y = 65535


if _TRITON_AVAILABLE:

    @triton.jit
    def _stable_sigmoid_f32(x):
        pos = 1.0 / (1.0 + libdevice.exp(-x))
        ex = libdevice.exp(x)
        return tl.where(x >= 0.0, pos, ex / (1.0 + ex))

    @triton.jit
    def _hy41_engram_per_head_rmsnorm_kernel(
        x_ptr,
        gamma_ptr,
        out_ptr,
        T,
        HEADS,
        DIM,
        eps,
        BLOCK_D: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        th = tl.program_id(0).to(tl.int64)
        t = th // HEADS
        h = th - t * HEADS
        if t >= T:
            return
        d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = d < DIM
        row_base = (t * HEADS + h) * DIM
        x = tl.load(x_ptr + row_base + d, mask=mask, other=0.0).to(tl.float32)
        ss = tl.sum(x * x, axis=0)
        rstd = libdevice.rsqrt(ss / DIM + eps)
        g = tl.load(gamma_ptr + h * DIM + d, mask=mask, other=0.0).to(tl.float32)
        y = x * rstd * g
        out = y.to(tl.bfloat16) if OUT_BF16 else y
        tl.store(out_ptr + row_base + d, out, mask=mask)

    @triton.jit
    def _hy41_engram_per_head_rmsnorm_bwd_kernel(
        x_ptr,
        gamma_ptr,
        dy_ptr,
        dx_ptr,
        dg_tok_ptr,
        T,
        HEADS,
        DIM,
        eps,
        NEED_X: tl.constexpr,
        NEED_G: tl.constexpr,
        BLOCK_D: tl.constexpr,
        X_BF16: tl.constexpr,
    ):
        th = tl.program_id(0).to(tl.int64)
        t = th // HEADS
        h = th - t * HEADS
        if t >= T:
            return
        d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = d < DIM
        row_base = (t * HEADS + h) * DIM
        x = tl.load(x_ptr + row_base + d, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row_base + d, mask=mask, other=0.0).to(tl.float32)
        ss = tl.sum(x * x, axis=0)
        rstd = libdevice.rsqrt(ss / DIM + eps)
        x_hat = x * rstd
        if NEED_G:
            tl.store(dg_tok_ptr + row_base + d, dy * x_hat, mask=mask)
        if NEED_X:
            g = tl.load(gamma_ptr + h * DIM + d, mask=mask, other=0.0).to(tl.float32)
            dy_g = dy * g
            c = tl.sum(dy_g * x_hat, axis=0) / DIM
            dx = rstd * (dy_g - x_hat * c)
            tl.store(dx_ptr + row_base + d, dx.to(tl.bfloat16) if X_BF16 else dx, mask=mask)

    @triton.jit
    def _hy41_engram_inject_fwd_kernel(
        hidden_ptr,
        keys_ptr,
        value_ptr,
        norm_key_w_ptr,
        norm_query_w_ptr,
        pre_gamma_ptr,
        hc_scales_ptr,
        ple_mask_ptr,
        out_ptr,
        gates_ptr,
        rstd_v_ptr,
        rstd_k_ptr,
        rstd_q_ptr,
        dot_ptr,
        T,
        HC_MULT: tl.constexpr,
        H: tl.constexpr,
        eps,
        inv_sqrt_h,
        ADD_RESIDUAL: tl.constexpr,
        BLOCK_D: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        if t >= T or c >= HC_MULT:
            return

        live = tl.load(ple_mask_ptr + t) != 0
        h_base = (t * HC_MULT + c) * H
        v_base = t * H
        c_base = c * H
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)

        if not live:
            for d0 in range(0, H, BLOCK_D):
                d = d0 + offs_d
                mask = d < H
                if ADD_RESIDUAL:
                    hv = tl.load(hidden_ptr + h_base + d, mask=mask, other=0.0)
                    tl.store(out_ptr + h_base + d, hv, mask=mask)
                else:
                    z = tl.zeros((BLOCK_D,), dtype=tl.bfloat16 if OUT_BF16 else tl.float32)
                    tl.store(out_ptr + h_base + d, z, mask=mask)
            tl.store(gates_ptr + t * HC_MULT + c, 0.0)
            tl.store(rstd_k_ptr + t * HC_MULT + c, 0.0)
            tl.store(rstd_q_ptr + t * HC_MULT + c, 0.0)
            tl.store(dot_ptr + t * HC_MULT + c, 0.0)
            if c == 0:
                tl.store(rstd_v_ptr + t, 0.0)
            return

        # Pass 1: fixed ascending-chunk FP32 RMS sums for query, key, value.
        ss_q = 0.0
        ss_k = 0.0
        ss_v = 0.0
        for d0 in range(0, H, BLOCK_D):
            d = d0 + offs_d
            mask = d < H
            qv = tl.load(hidden_ptr + h_base + d, mask=mask, other=0.0).to(tl.float32)
            kv = tl.load(keys_ptr + h_base + d, mask=mask, other=0.0).to(tl.float32)
            vv = tl.load(value_ptr + v_base + d, mask=mask, other=0.0).to(tl.float32)
            ss_q = ss_q + tl.sum(qv * qv, axis=0)
            ss_k = ss_k + tl.sum(kv * kv, axis=0)
            ss_v = ss_v + tl.sum(vv * vv, axis=0)

        rstd_q = libdevice.rsqrt(ss_q / H + eps)
        rstd_k = libdevice.rsqrt(ss_k / H + eps)
        rstd_v = libdevice.rsqrt(ss_v / H + eps)

        # Pass 2: fixed ascending-chunk FP32 dot product of normalized key & query.
        dot_acc = 0.0
        for d0 in range(0, H, BLOCK_D):
            d = d0 + offs_d
            mask = d < H
            qv = tl.load(hidden_ptr + h_base + d, mask=mask, other=0.0).to(tl.float32)
            kv = tl.load(keys_ptr + h_base + d, mask=mask, other=0.0).to(tl.float32)
            gqw = tl.load(norm_query_w_ptr + c_base + d, mask=mask, other=0.0).to(tl.float32)
            gkw = tl.load(norm_key_w_ptr + c_base + d, mask=mask, other=0.0).to(tl.float32)
            qn = qv * rstd_q * gqw
            kn = kv * rstd_k * gkw
            dot_acc = dot_acc + tl.sum(kn * qn, axis=0)

        dot = dot_acc * inv_sqrt_h
        abs_dot = tl.abs(dot)
        mag = libdevice.sqrt(tl.maximum(abs_dot, 1e-6))
        sign = tl.where(dot > 0.0, 1.0, tl.where(dot < 0.0, -1.0, 0.0))
        gate = _stable_sigmoid_f32(sign * mag)

        tl.store(gates_ptr + t * HC_MULT + c, gate)
        tl.store(rstd_k_ptr + t * HC_MULT + c, rstd_k)
        tl.store(rstd_q_ptr + t * HC_MULT + c, rstd_q)
        tl.store(dot_ptr + t * HC_MULT + c, dot)
        if c == 0:
            tl.store(rstd_v_ptr + t, rstd_v)

        # Pass 3: compute (gate + hc_scale) * main_signal and add residual (single cast).
        for d0 in range(0, H, BLOCK_D):
            d = d0 + offs_d
            mask = d < H
            vv = tl.load(value_ptr + v_base + d, mask=mask, other=0.0).to(tl.float32)
            pg = tl.load(pre_gamma_ptr + d, mask=mask, other=0.0).to(tl.float32)
            hs = tl.load(hc_scales_ptr + c_base + d, mask=mask, other=0.0).to(tl.float32)
            signal = pg * (vv * rstd_v)
            delta = (gate + hs) * signal
            if ADD_RESIDUAL:
                hv = tl.load(hidden_ptr + h_base + d, mask=mask, other=0.0).to(tl.float32)
                res = hv + delta
            else:
                res = delta
            out = res.to(tl.bfloat16) if OUT_BF16 else res
            tl.store(out_ptr + h_base + d, out, mask=mask)

    @triton.jit
    def _hy41_engram_inject_bwd_stream_kernel(
        hidden_ptr,
        keys_ptr,
        value_ptr,
        norm_key_w_ptr,
        norm_query_w_ptr,
        pre_gamma_ptr,
        hc_scales_ptr,
        ple_mask_ptr,
        dout_ptr,
        gates_ptr,
        rstd_v_ptr,
        rstd_k_ptr,
        rstd_q_ptr,
        dot_ptr,
        dhidden_ptr,
        dkeys_ptr,
        d_nkw_tok_ptr,
        d_nqw_tok_ptr,
        d_hcs_tok_ptr,
        T,
        HC_MULT: tl.constexpr,
        H: tl.constexpr,
        inv_sqrt_h,
        ADD_RESIDUAL: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HIDDEN_BF16: tl.constexpr,
        KEYS_BF16: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        if t >= T or c >= HC_MULT:
            return
        live = tl.load(ple_mask_ptr + t) != 0
        h_base = (t * HC_MULT + c) * H
        v_base = t * H
        c_base = c * H
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)

        if not live:
            for d0 in range(0, H, BLOCK_D):
                d = d0 + offs_d
                mask = d < H
                if ADD_RESIDUAL:
                    do_v = tl.load(dout_ptr + h_base + d, mask=mask, other=0.0).to(tl.float32)
                    tl.store(
                        dhidden_ptr + h_base + d,
                        do_v.to(tl.bfloat16) if HIDDEN_BF16 else do_v,
                        mask=mask,
                    )
                else:
                    z_h = tl.zeros((BLOCK_D,), dtype=tl.bfloat16 if HIDDEN_BF16 else tl.float32)
                    tl.store(dhidden_ptr + h_base + d, z_h, mask=mask)
                z_k = tl.zeros((BLOCK_D,), dtype=tl.bfloat16 if KEYS_BF16 else tl.float32)
                z_f = tl.zeros((BLOCK_D,), dtype=tl.float32)
                tl.store(dkeys_ptr + h_base + d, z_k, mask=mask)
                tl.store(d_nkw_tok_ptr + h_base + d, z_f, mask=mask)
                tl.store(d_nqw_tok_ptr + h_base + d, z_f, mask=mask)
                tl.store(d_hcs_tok_ptr + h_base + d, z_f, mask=mask)
            return

        gate = tl.load(gates_ptr + t * HC_MULT + c).to(tl.float32)
        rstd_v = tl.load(rstd_v_ptr + t).to(tl.float32)
        rstd_k = tl.load(rstd_k_ptr + t * HC_MULT + c).to(tl.float32)
        rstd_q = tl.load(rstd_q_ptr + t * HC_MULT + c).to(tl.float32)
        dot = tl.load(dot_ptr + t * HC_MULT + c).to(tl.float32)

        # Pass 1: d_gate = sum_d (dout * main_signal)
        dgate_acc = 0.0
        for d0 in range(0, H, BLOCK_D):
            d = d0 + offs_d
            mask = d < H
            do_v = tl.load(dout_ptr + h_base + d, mask=mask, other=0.0).to(tl.float32)
            vv = tl.load(value_ptr + v_base + d, mask=mask, other=0.0).to(tl.float32)
            pg = tl.load(pre_gamma_ptr + d, mask=mask, other=0.0).to(tl.float32)
            signal = pg * (vv * rstd_v)
            dgate_acc = dgate_acc + tl.sum(do_v * signal, axis=0)

        abs_dot = tl.abs(dot)
        dm_du = tl.where(
            abs_dot > 1e-6,
            0.5 / libdevice.sqrt(tl.maximum(abs_dot, 1e-6)),
            0.0,
        )
        du = dgate_acc * gate * (1.0 - gate) * dm_du
        du_scaled = du * inv_sqrt_h

        # Pass 2: RMSNorm backward scalar contractions c_k and c_q
        ck_acc = 0.0
        cq_acc = 0.0
        for d0 in range(0, H, BLOCK_D):
            d = d0 + offs_d
            mask = d < H
            qv = tl.load(hidden_ptr + h_base + d, mask=mask, other=0.0).to(tl.float32)
            kv = tl.load(keys_ptr + h_base + d, mask=mask, other=0.0).to(tl.float32)
            gqw = tl.load(norm_query_w_ptr + c_base + d, mask=mask, other=0.0).to(tl.float32)
            gkw = tl.load(norm_key_w_ptr + c_base + d, mask=mask, other=0.0).to(tl.float32)
            q_hat = qv * rstd_q
            k_hat = kv * rstd_k
            qn = q_hat * gqw
            kn = k_hat * gkw
            dkn = du_scaled * qn
            dqn = du_scaled * kn
            ck_acc = ck_acc + tl.sum(dkn * gkw * k_hat, axis=0)
            cq_acc = cq_acc + tl.sum(dqn * gqw * q_hat, axis=0)
        ck = ck_acc / H
        cq = cq_acc / H

        # Pass 3: write d_hidden, d_keys, and per-token param gradient partials.
        for d0 in range(0, H, BLOCK_D):
            d = d0 + offs_d
            mask = d < H
            do_v = tl.load(dout_ptr + h_base + d, mask=mask, other=0.0).to(tl.float32)
            qv = tl.load(hidden_ptr + h_base + d, mask=mask, other=0.0).to(tl.float32)
            kv = tl.load(keys_ptr + h_base + d, mask=mask, other=0.0).to(tl.float32)
            vv = tl.load(value_ptr + v_base + d, mask=mask, other=0.0).to(tl.float32)
            gqw = tl.load(norm_query_w_ptr + c_base + d, mask=mask, other=0.0).to(tl.float32)
            gkw = tl.load(norm_key_w_ptr + c_base + d, mask=mask, other=0.0).to(tl.float32)
            pg = tl.load(pre_gamma_ptr + d, mask=mask, other=0.0).to(tl.float32)
            q_hat = qv * rstd_q
            k_hat = kv * rstd_k
            qn = q_hat * gqw
            kn = k_hat * gkw
            dkn = du_scaled * qn
            dqn = du_scaled * kn

            dk = rstd_k * (dkn * gkw - k_hat * ck)
            dh_gate = rstd_q * (dqn * gqw - q_hat * cq)
            dh = (do_v + dh_gate) if ADD_RESIDUAL else dh_gate
            signal = pg * (vv * rstd_v)

            tl.store(
                dhidden_ptr + h_base + d,
                dh.to(tl.bfloat16) if HIDDEN_BF16 else dh,
                mask=mask,
            )
            tl.store(
                dkeys_ptr + h_base + d,
                dk.to(tl.bfloat16) if KEYS_BF16 else dk,
                mask=mask,
            )
            tl.store(d_nkw_tok_ptr + h_base + d, dkn * k_hat, mask=mask)
            tl.store(d_nqw_tok_ptr + h_base + d, dqn * q_hat, mask=mask)
            tl.store(d_hcs_tok_ptr + h_base + d, do_v * signal, mask=mask)

    @triton.jit
    def _hy41_engram_inject_bwd_value_kernel(
        value_ptr,
        pre_gamma_ptr,
        hc_scales_ptr,
        ple_mask_ptr,
        dout_ptr,
        gates_ptr,
        rstd_v_ptr,
        dvalue_ptr,
        d_pg_tok_ptr,
        T,
        HC_MULT: tl.constexpr,
        H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        if t >= T:
            return
        live = tl.load(ple_mask_ptr + t) != 0
        v_base = t * H
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        if not live:
            for d0 in range(0, H, BLOCK_D):
                d = d0 + offs_d
                mask = d < H
                z_v = tl.zeros((BLOCK_D,), dtype=tl.bfloat16 if OUT_BF16 else tl.float32)
                z_f = tl.zeros((BLOCK_D,), dtype=tl.float32)
                tl.store(dvalue_ptr + v_base + d, z_v, mask=mask)
                tl.store(d_pg_tok_ptr + v_base + d, z_f, mask=mask)
            return

        rstd_v = tl.load(rstd_v_ptr + t).to(tl.float32)
        # Pass 1: c_v = (1/H) * sum_d (d_signal[d] * pre_gamma[d] * v_hat[d])
        cv_acc = 0.0
        for d0 in range(0, H, BLOCK_D):
            d = d0 + offs_d
            mask = d < H
            ds = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for c in range(HC_MULT):
                h_base = (t * HC_MULT + c) * H
                do_v = tl.load(dout_ptr + h_base + d, mask=mask, other=0.0).to(tl.float32)
                gate = tl.load(gates_ptr + t * HC_MULT + c).to(tl.float32)
                hs = tl.load(hc_scales_ptr + c * H + d, mask=mask, other=0.0).to(tl.float32)
                ds = ds + do_v * (gate + hs)
            vv = tl.load(value_ptr + v_base + d, mask=mask, other=0.0).to(tl.float32)
            pg = tl.load(pre_gamma_ptr + d, mask=mask, other=0.0).to(tl.float32)
            v_hat = vv * rstd_v
            cv_acc = cv_acc + tl.sum(ds * pg * v_hat, axis=0)
        cv = cv_acc / H

        # Pass 2: store d_value and per-token d_pre_gamma partial.
        for d0 in range(0, H, BLOCK_D):
            d = d0 + offs_d
            mask = d < H
            ds = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for c in range(HC_MULT):
                h_base = (t * HC_MULT + c) * H
                do_v = tl.load(dout_ptr + h_base + d, mask=mask, other=0.0).to(tl.float32)
                gate = tl.load(gates_ptr + t * HC_MULT + c).to(tl.float32)
                hs = tl.load(hc_scales_ptr + c * H + d, mask=mask, other=0.0).to(tl.float32)
                ds = ds + do_v * (gate + hs)
            vv = tl.load(value_ptr + v_base + d, mask=mask, other=0.0).to(tl.float32)
            pg = tl.load(pre_gamma_ptr + d, mask=mask, other=0.0).to(tl.float32)
            v_hat = vv * rstd_v
            dv = rstd_v * (ds * pg - v_hat * cv)
            tl.store(
                dvalue_ptr + v_base + d,
                dv.to(tl.bfloat16) if OUT_BF16 else dv,
                mask=mask,
            )
            tl.store(d_pg_tok_ptr + v_base + d, ds * v_hat, mask=mask)

    @triton.jit
    def _hy41_engram_param_reduce_kernel(
        tok_ptr,
        out_ptr,
        T,
        COLS,
        BLOCK_C: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        c = pid * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask = c < COLS
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        cols_i64 = tl.cast(COLS, tl.int64)
        for t in range(T):
            acc = acc + tl.load(
                tok_ptr + tl.cast(t, tl.int64) * cols_i64 + c, mask=mask, other=0.0
            ).to(tl.float32)
        out = acc.to(tl.bfloat16) if OUT_BF16 else acc
        tl.store(out_ptr + c, out, mask=mask)


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is required for Hy4.1-flash Engram kernels")


def _check_grid_y(grid_y: int, label: str) -> None:
    if grid_y > _MAX_CUDA_GRID_Y:
        raise ValueError(f"{label}={grid_y} exceeds CUDA gridDim.y limit ({_MAX_CUDA_GRID_Y})")


def _validate_cuda_device(ref_device: torch.device, tensors: dict[str, Tensor]) -> None:
    if ref_device.type != "cuda":
        raise ValueError(f"Expected CUDA tensors, got {ref_device}")
    for name, t in tensors.items():
        if not t.is_cuda:
            raise ValueError(f"{name} must be on CUDA, got {t.device}")
        if t.device != ref_device:
            raise ValueError(f"{name} must be on {ref_device}, got {t.device}")


def engram_per_head_rmsnorm_triton(
    x: Tensor, gamma: Tensor, *, eps: float = _DEFAULT_ENGRAM_EPS
) -> Tensor:
    """Deterministic per-head RMSNorm over ``[T, HEADS, DIM]``."""
    _require_triton()
    if x.ndim != 3:
        raise ValueError(f"x must be 3-D [T, HEADS, DIM], got {tuple(x.shape)}")
    t_size, heads, dim = x.shape
    if dim <= 0:
        raise ValueError(f"x last dim must be > 0, got {dim}")
    if gamma.shape != (heads, dim):
        raise ValueError(f"gamma shape {tuple(gamma.shape)} != {(heads, dim)}")
    _validate_cuda_device(x.device, {"x": x, "gamma": gamma})
    with torch.amp.autocast(device_type="cuda", enabled=False):
        xc = x.contiguous()
        gc = gamma.contiguous()
        out = torch.empty_like(xc)
        if t_size == 0 or heads == 0:
            return out
        block_d = triton.next_power_of_2(dim)
        with torch.cuda.device(xc.device):
            _hy41_engram_per_head_rmsnorm_kernel[(t_size * heads,)](
                xc,
                gc,
                out,
                t_size,
                heads,
                dim,
                float(eps),
                BLOCK_D=block_d,
                OUT_BF16=(xc.dtype == torch.bfloat16),
                num_warps=4,
                enable_fp_fusion=False,
            )
        return out


def engram_per_head_rmsnorm_backward_triton(
    x: Tensor,
    gamma: Tensor,
    dy: Tensor,
    *,
    eps: float = _DEFAULT_ENGRAM_EPS,
    need_x: bool = True,
    need_gamma: bool = True,
) -> tuple[Tensor | None, Tensor | None]:
    """Deterministic backward for per-head RMSNorm over ``[T, HEADS, DIM]``."""
    _require_triton()
    if x.ndim != 3:
        raise ValueError(f"x must be 3-D [T, HEADS, DIM], got {tuple(x.shape)}")
    t_size, heads, dim = x.shape
    if dim <= 0:
        raise ValueError(f"x last dim must be > 0, got {dim}")
    if gamma.shape != (heads, dim) or dy.shape != x.shape:
        raise ValueError(
            f"incompatible shapes x={tuple(x.shape)}, gamma={tuple(gamma.shape)}, "
            f"dy={tuple(dy.shape)}"
        )
    _validate_cuda_device(x.device, {"x": x, "gamma": gamma, "dy": dy})
    with torch.amp.autocast(device_type="cuda", enabled=False):
        xc = x.contiguous()
        gc = gamma.contiguous()
        dyc = dy.contiguous()
        dx = torch.empty_like(xc) if need_x else None
        dgamma = torch.zeros_like(gc) if need_gamma else None
        if t_size == 0 or heads == 0 or not (need_x or need_gamma):
            return dx, dgamma
        block_d = triton.next_power_of_2(dim)
        dx_buf = dx if dx is not None else torch.empty(1, device=xc.device, dtype=xc.dtype)
        dg_tok = (
            torch.empty((t_size, heads, dim), device=xc.device, dtype=torch.float32)
            if need_gamma
            else torch.empty(1, device=xc.device, dtype=torch.float32)
        )
        with torch.cuda.device(xc.device):
            _hy41_engram_per_head_rmsnorm_bwd_kernel[(t_size * heads,)](
                xc,
                gc,
                dyc,
                dx_buf,
                dg_tok,
                t_size,
                heads,
                dim,
                float(eps),
                NEED_X=bool(need_x),
                NEED_G=bool(need_gamma),
                BLOCK_D=block_d,
                X_BF16=(xc.dtype == torch.bfloat16),
                num_warps=4,
                enable_fp_fusion=False,
            )
        if need_gamma:
            dgamma = _reduce_param_tok(dg_tok, gc.dtype)
        return dx, dgamma


def engram_reduce_rows_triton(rows: Tensor, out_dtype: torch.dtype) -> Tensor:
    """Deterministic ascending-row FP32 reduction over dim 0 (used for projection bias grads)."""
    _require_triton()
    if rows.ndim < 1:
        raise ValueError(f"rows must be at least 1-D, got {tuple(rows.shape)}")
    if not rows.is_cuda:
        raise ValueError(f"rows must be on CUDA, got {rows.device}")
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _reduce_param_tok(rows.to(torch.float32), out_dtype)


def engram_inject_forward_triton(
    hidden: Tensor,
    keys: Tensor,
    value: Tensor,
    norm_key_w: Tensor,
    norm_query_w: Tensor,
    pre_gamma: Tensor,
    hc_scales: Tensor,
    ple_mask: Tensor,
    *,
    eps: float = _DEFAULT_ENGRAM_EPS,
    add_residual: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Deterministic Triton 4-stream Engram gated injection forward."""
    _require_triton()
    if hidden.ndim != 3:
        raise ValueError(f"hidden must be 3-D [T, hc_mult, H], got {tuple(hidden.shape)}")
    t_size, hc_mult, h_dim = hidden.shape
    if h_dim <= 0:
        raise ValueError(f"hidden last dim H must be > 0, got {h_dim}")
    if keys.shape != (t_size, hc_mult, h_dim):
        raise ValueError(f"keys shape {tuple(keys.shape)} != {(t_size, hc_mult, h_dim)}")
    if value.shape != (t_size, h_dim):
        raise ValueError(f"value shape {tuple(value.shape)} != {(t_size, h_dim)}")
    if norm_key_w.shape != (hc_mult, h_dim) or norm_query_w.shape != (hc_mult, h_dim):
        raise ValueError(
            f"norm_key_w/norm_query_w must have shape {(hc_mult, h_dim)}, got "
            f"{tuple(norm_key_w.shape)}/{tuple(norm_query_w.shape)}"
        )
    if pre_gamma.shape != (h_dim,):
        raise ValueError(f"pre_gamma shape {tuple(pre_gamma.shape)} != {(h_dim,)}")
    if hc_scales.shape != (hc_mult, h_dim):
        raise ValueError(f"hc_scales shape {tuple(hc_scales.shape)} != {(hc_mult, h_dim)}")
    if ple_mask.shape != (t_size,):
        raise ValueError(f"ple_mask shape {tuple(ple_mask.shape)} != {(t_size,)}")
    _validate_cuda_device(
        hidden.device,
        {
            "hidden": hidden,
            "keys": keys,
            "value": value,
            "norm_key_w": norm_key_w,
            "norm_query_w": norm_query_w,
            "pre_gamma": pre_gamma,
            "hc_scales": hc_scales,
            "ple_mask": ple_mask,
        },
    )
    _check_grid_y(hc_mult, "hc_mult")
    with torch.amp.autocast(device_type="cuda", enabled=False):
        hc = hidden.contiguous()
        kc = keys.contiguous()
        vc = value.contiguous()
        nkw = norm_key_w.contiguous()
        nqw = norm_query_w.contiguous()
        pg = pre_gamma.contiguous()
        hcs = hc_scales.contiguous()
        pm = ple_mask.to(torch.uint8).contiguous()

        out = torch.empty_like(hc)
        gates = torch.empty((t_size, hc_mult), device=hc.device, dtype=torch.float32)
        rstd_v = torch.empty((t_size,), device=hc.device, dtype=torch.float32)
        rstd_k = torch.empty((t_size, hc_mult), device=hc.device, dtype=torch.float32)
        rstd_q = torch.empty((t_size, hc_mult), device=hc.device, dtype=torch.float32)
        dot = torch.empty((t_size, hc_mult), device=hc.device, dtype=torch.float32)
        if t_size == 0 or hc_mult == 0:
            return out, gates, rstd_v, rstd_k, rstd_q, dot

        with torch.cuda.device(hc.device):
            _hy41_engram_inject_fwd_kernel[(t_size, hc_mult)](
                hc,
                kc,
                vc,
                nkw,
                nqw,
                pg,
                hcs,
                pm,
                out,
                gates,
                rstd_v,
                rstd_k,
                rstd_q,
                dot,
                t_size,
                HC_MULT=int(hc_mult),
                H=int(h_dim),
                eps=float(eps),
                inv_sqrt_h=float(h_dim ** (-0.5)),
                ADD_RESIDUAL=bool(add_residual),
                BLOCK_D=_BLOCK_D,
                OUT_BF16=(hc.dtype == torch.bfloat16),
                num_warps=4,
                enable_fp_fusion=False,
            )
        return out, gates, rstd_v, rstd_k, rstd_q, dot


def _reduce_param_tok(tok: Tensor, out_dtype: torch.dtype) -> Tensor:
    t_size = tok.shape[0]
    tail = tok.shape[1:]
    cols = int(tok.numel() // max(1, t_size)) if t_size > 0 else int(torch.Size(tail).numel())
    out = torch.zeros(tail, device=tok.device, dtype=out_dtype)
    if t_size == 0 or cols == 0:
        return out
    block_c = 256
    with torch.cuda.device(tok.device):
        _hy41_engram_param_reduce_kernel[(triton.cdiv(cols, block_c),)](
            tok.contiguous(),
            out,
            t_size,
            cols,
            BLOCK_C=block_c,
            OUT_BF16=(out_dtype == torch.bfloat16),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def engram_inject_backward_triton(
    hidden: Tensor,
    keys: Tensor,
    value: Tensor,
    norm_key_w: Tensor,
    norm_query_w: Tensor,
    pre_gamma: Tensor,
    hc_scales: Tensor,
    ple_mask: Tensor,
    dout: Tensor,
    gates: Tensor,
    rstd_v: Tensor,
    rstd_k: Tensor,
    rstd_q: Tensor,
    dot: Tensor,
    *,
    add_residual: bool = True,
    need_hidden: bool = True,
    need_keys: bool = True,
    need_value: bool = True,
    need_norm_key_w: bool = True,
    need_norm_query_w: bool = True,
    need_pre_gamma: bool = True,
    need_hc_scales: bool = True,
) -> tuple[
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
]:
    """Deterministic atomic-free backward for 4-stream Engram gated injection."""
    _require_triton()
    if hidden.ndim != 3:
        raise ValueError(f"hidden must be 3-D [T, hc_mult, H], got {tuple(hidden.shape)}")
    t_size, hc_mult, h_dim = hidden.shape
    if h_dim <= 0:
        raise ValueError(f"hidden last dim H must be > 0, got {h_dim}")
    if (
        keys.shape != (t_size, hc_mult, h_dim)
        or value.shape != (t_size, h_dim)
        or dout.shape != (t_size, hc_mult, h_dim)
        or norm_key_w.shape != (hc_mult, h_dim)
        or norm_query_w.shape != (hc_mult, h_dim)
        or pre_gamma.shape != (h_dim,)
        or hc_scales.shape != (hc_mult, h_dim)
        or ple_mask.shape != (t_size,)
        or gates.shape != (t_size, hc_mult)
        or rstd_v.shape != (t_size,)
        or rstd_k.shape != (t_size, hc_mult)
        or rstd_q.shape != (t_size, hc_mult)
        or dot.shape != (t_size, hc_mult)
    ):
        raise ValueError(f"incompatible Engram backward shapes for hidden={tuple(hidden.shape)}")
    _validate_cuda_device(
        hidden.device,
        {
            "hidden": hidden,
            "keys": keys,
            "value": value,
            "norm_key_w": norm_key_w,
            "norm_query_w": norm_query_w,
            "pre_gamma": pre_gamma,
            "hc_scales": hc_scales,
            "ple_mask": ple_mask,
            "dout": dout,
            "gates": gates,
            "rstd_v": rstd_v,
            "rstd_k": rstd_k,
            "rstd_q": rstd_q,
            "dot": dot,
        },
    )
    _check_grid_y(hc_mult, "hc_mult")
    with torch.amp.autocast(device_type="cuda", enabled=False):
        hc = hidden.contiguous()
        kc = keys.contiguous()
        vc = value.contiguous()
        doc = dout.contiguous()
        pm = ple_mask.to(torch.uint8).contiguous()

        need_stream = (
            need_hidden or need_keys or need_norm_key_w or need_norm_query_w or need_hc_scales
        )
        need_val = need_value or need_pre_gamma

        dhidden = torch.empty_like(hc) if need_hidden else None
        dkeys = torch.empty_like(kc) if need_keys else None
        dvalue = torch.empty_like(vc) if need_value else None
        d_nkw = torch.zeros_like(norm_key_w) if need_norm_key_w else None
        d_nqw = torch.zeros_like(norm_query_w) if need_norm_query_w else None
        d_pg = torch.zeros_like(pre_gamma) if need_pre_gamma else None
        d_hcs = torch.zeros_like(hc_scales) if need_hc_scales else None

        if t_size > 0 and hc_mult > 0 and need_stream:
            dhidden_buf = dhidden if dhidden is not None else torch.empty_like(hc)
            dkeys_buf = dkeys if dkeys is not None else torch.empty_like(kc)
            d_nkw_tok = torch.empty((t_size, hc_mult, h_dim), device=hc.device, dtype=torch.float32)
            d_nqw_tok = torch.empty((t_size, hc_mult, h_dim), device=hc.device, dtype=torch.float32)
            d_hcs_tok = torch.empty((t_size, hc_mult, h_dim), device=hc.device, dtype=torch.float32)
            with torch.cuda.device(hc.device):
                _hy41_engram_inject_bwd_stream_kernel[(t_size, hc_mult)](
                    hc,
                    kc,
                    vc,
                    norm_key_w.contiguous(),
                    norm_query_w.contiguous(),
                    pre_gamma.contiguous(),
                    hc_scales.contiguous(),
                    pm,
                    doc,
                    gates.contiguous(),
                    rstd_v.contiguous(),
                    rstd_k.contiguous(),
                    rstd_q.contiguous(),
                    dot.contiguous(),
                    dhidden_buf,
                    dkeys_buf,
                    d_nkw_tok,
                    d_nqw_tok,
                    d_hcs_tok,
                    t_size,
                    HC_MULT=int(hc_mult),
                    H=int(h_dim),
                    inv_sqrt_h=float(h_dim ** (-0.5)),
                    ADD_RESIDUAL=bool(add_residual),
                    BLOCK_D=_BLOCK_D,
                    HIDDEN_BF16=(hc.dtype == torch.bfloat16),
                    KEYS_BF16=(kc.dtype == torch.bfloat16),
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            if need_norm_key_w:
                d_nkw = _reduce_param_tok(d_nkw_tok, norm_key_w.dtype)
            if need_norm_query_w:
                d_nqw = _reduce_param_tok(d_nqw_tok, norm_query_w.dtype)
            if need_hc_scales:
                d_hcs = _reduce_param_tok(d_hcs_tok, hc_scales.dtype)

        if t_size > 0 and need_val:
            dvalue_buf = dvalue if dvalue is not None else torch.empty_like(vc)
            d_pg_tok = torch.empty((t_size, h_dim), device=hc.device, dtype=torch.float32)
            with torch.cuda.device(hc.device):
                _hy41_engram_inject_bwd_value_kernel[(t_size,)](
                    vc,
                    pre_gamma.contiguous(),
                    hc_scales.contiguous(),
                    pm,
                    doc,
                    gates.contiguous(),
                    rstd_v.contiguous(),
                    dvalue_buf,
                    d_pg_tok,
                    t_size,
                    HC_MULT=int(hc_mult),
                    H=int(h_dim),
                    BLOCK_D=_BLOCK_D,
                    OUT_BF16=(vc.dtype == torch.bfloat16),
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            if need_pre_gamma:
                d_pg = _reduce_param_tok(d_pg_tok, pre_gamma.dtype)

        return dhidden, dkeys, dvalue, d_nkw, d_nqw, d_pg, d_hcs


__all__ = [
    "CONTRACT",
    "INJECT_BWD_REDUCE_KERNEL_ID",
    "INJECT_BWD_STREAM_KERNEL_ID",
    "INJECT_BWD_VAL_KERNEL_ID",
    "INJECT_FWD_KERNEL_ID",
    "LOOKUP_NORM_BWD_KERNEL_ID",
    "LOOKUP_NORM_KERNEL_ID",
    "_TRITON_AVAILABLE",
    "engram_inject_backward_triton",
    "engram_inject_forward_triton",
    "engram_per_head_rmsnorm_backward_triton",
    "engram_per_head_rmsnorm_triton",
    "engram_reduce_rows_triton",
]
