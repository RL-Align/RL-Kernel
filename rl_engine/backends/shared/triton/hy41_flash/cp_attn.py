# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic Triton kernels for Hy4.1-flash Context Parallel SWA & Sparse MLA (RFC #1408 #31).

Guarantees **0-bit parity** between CP1, CP2, and CP4 (both forward and backward):
- **31a (CP SWA-512 halo)**: anchors ``BLOCK_N = 32`` key-tile boundaries to
  sample-local global position ``0`` (never rank-local ``0``) and reads prefix/tail
  halos so every logical query and key executes the exact same floating-point
  reduction order on CP2/CP4 as on unsplit CP1.
- **31b (CP Sparse IndexPool gather)**: iterates over the canonical 2,048-slot
  selected KV index buffer in fixed ascending slot order (strictly masking ``-1``
  sentinels, FP32 ``learnable_sink_param`` in denominator only), with atomic-free
  canonical global-query-order backward for ``dQ``, ``dK``, ``dV``, and ``d_sink``.
"""

from __future__ import annotations

import math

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

CONTRACT = "hy41-cp-window-group-triton-v1"
CP_SWA_FWD_KERNEL_ID = "rl_engine.backends.shared.triton.hy41_flash.cp_attn._hy41_cp_swa_fwd_kernel"
CP_SWA_BWD_DQ_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.cp_attn._hy41_cp_swa_bwd_dq_kernel"
)
CP_SWA_BWD_DKV_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.cp_attn._hy41_cp_swa_bwd_dkv_kernel"
)
CP_SPARSE_FWD_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.cp_attn._hy41_cp_sparse_fwd_kernel"
)
CP_SPARSE_BWD_DQ_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.cp_attn._hy41_cp_sparse_bwd_dq_kernel"
)
CP_DSINK_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.cp_attn._hy41_cp_dsink_reduce_kernel"
)
CP_INDEXPOOL_COMPRESS_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.cp_attn._hy41_cp_indexpool_compress_kernel"
)
CP_INDEXPOOL_SCORE_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.cp_attn._hy41_cp_indexpool_score_kernel"
)


if _TRITON_AVAILABLE:

    @triton.jit
    def _hy41_cp_swa_fwd_kernel(
        q_ptr,
        k_ext_ptr,
        v_ext_ptr,
        sink_ptr,
        q_global_pos_ptr,
        q_sample_start_ptr,
        out_ptr,
        lse_ptr,
        S_Q,
        H,
        ext_start,
        ext_len,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_ot,
        stride_oh,
        stride_od,
        stride_lt,
        stride_lh,
        scale,
        WINDOW_SIZE: tl.constexpr,
        D_QK: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_D_QK: tl.constexpr,
        BLOCK_D_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        if q_idx >= S_Q or h >= H:
            return
        g_pos = tl.load(q_global_pos_ptr + q_idx).to(tl.int64)
        s_start = tl.load(q_sample_start_ptr + q_idx).to(tl.int64)
        local_q = g_pos - s_start

        d_qk = tl.arange(0, BLOCK_D_QK).to(tl.int64)
        d_v = tl.arange(0, BLOCK_D_V).to(tl.int64)
        dqk_mask = d_qk < D_QK
        dv_mask = d_v < D_V
        q_vec = tl.load(
            q_ptr + q_idx * stride_qt + h * stride_qh + d_qk * stride_qd,
            mask=dqk_mask,
            other=0.0,
        ).to(tl.float32)

        neg_inf = float("-inf")
        sink_h = tl.load(sink_ptr + h).to(tl.float32)
        m_i = sink_h
        l_i = tl.where(sink_h == neg_inf, 0.0, 1.0)
        acc = tl.zeros((BLOCK_D_V,), dtype=tl.float32)

        k_lo = tl.maximum(0, local_q - (WINDOW_SIZE - 1))
        k_hi = local_q
        k0_start = (k_lo // BLOCK_N) * BLOCK_N
        on_base = tl.arange(0, BLOCK_N).to(tl.int64)

        for k0 in range(k0_start, k_hi + 1, BLOCK_N):
            on = k0 + on_base
            g_k = s_start + on
            phys_k = g_k - ext_start
            valid = (on >= k_lo) & (on <= k_hi) & (phys_k >= 0) & (phys_k < ext_len)
            safe_k = tl.where(valid, phys_k, 0)
            k_blk = tl.load(
                k_ext_ptr + safe_k[:, None] * stride_kt + h * stride_kh + d_qk[None, :] * stride_kd,
                mask=valid[:, None] & dqk_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            v_blk = tl.load(
                v_ext_ptr + safe_k[:, None] * stride_vt + h * stride_vh + d_v[None, :] * stride_vd,
                mask=valid[:, None] & dv_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            qk = tl.sum(q_vec[None, :] * k_blk, axis=1) * scale
            qk = tl.where(valid, qk, neg_inf)

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_new == neg_inf, 0.0, libdevice.exp(m_i - m_new))
            p = tl.where(valid & (m_new != neg_inf), libdevice.exp(qk - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
            m_i = m_new

        out = tl.where(l_i > 0.0, acc / l_i, 0.0)
        lse = tl.where(l_i > 0.0, m_i + libdevice.log(l_i), neg_inf)
        tl.store(
            out_ptr + q_idx * stride_ot + h * stride_oh + d_v * stride_od,
            out.to(tl.bfloat16) if OUT_BF16 else out,
            mask=dv_mask,
        )
        tl.store(lse_ptr + q_idx * stride_lt + h * stride_lh, lse)

    @triton.jit
    def _hy41_cp_bwd_prep_kernel(
        o_ptr,
        do_ptr,
        lse_ptr,
        sink_ptr,
        delta_ptr,
        dsink_tok_ptr,
        S_Q,
        H,
        stride_ot,
        stride_oh,
        stride_od,
        stride_dot,
        stride_doh,
        stride_dod,
        stride_lt,
        stride_lh,
        D_V: tl.constexpr,
        BLOCK_D_V: tl.constexpr,
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        if q_idx >= S_Q or h >= H:
            return
        d_v = tl.arange(0, BLOCK_D_V).to(tl.int64)
        dv_mask = d_v < D_V
        o = tl.load(
            o_ptr + q_idx * stride_ot + h * stride_oh + d_v * stride_od,
            mask=dv_mask,
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            do_ptr + q_idx * stride_dot + h * stride_doh + d_v * stride_dod,
            mask=dv_mask,
            other=0.0,
        ).to(tl.float32)
        delta = tl.sum(o * do, axis=0)
        lse = tl.load(lse_ptr + q_idx * stride_lt + h * stride_lh).to(tl.float32)
        sink_h = tl.load(sink_ptr + h).to(tl.float32)
        neg_inf = float("-inf")
        p_sink = tl.where((sink_h == neg_inf) | (lse == neg_inf), 0.0, libdevice.exp(sink_h - lse))
        idx = q_idx * tl.cast(H, tl.int64) + h
        tl.store(delta_ptr + idx, delta)
        tl.store(dsink_tok_ptr + idx, -p_sink * delta)

    @triton.jit
    def _hy41_cp_dsink_part_kernel(
        dsink_tok_ptr,
        partial_ptr,
        T_TOTAL,
        H,
        NUM_BLOCKS,
        BLOCK_T: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        if h >= H or b >= NUM_BLOCKS:
            return
        h_i64 = tl.cast(H, tl.int64)
        t_offs = b * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
        mask = t_offs < T_TOTAL
        vals = tl.load(dsink_tok_ptr + t_offs * h_i64 + h, mask=mask, other=0.0).to(tl.float32)
        part = tl.sum(vals, axis=0)
        tl.store(partial_ptr + h * tl.cast(NUM_BLOCKS, tl.int64) + b, part)

    @triton.jit
    def _hy41_cp_dsink_reduce_kernel(
        partial_ptr,
        dsink_ptr,
        NUM_BLOCKS,
        H,
    ):
        h = tl.program_id(0).to(tl.int64)
        if h >= H:
            return
        nb_i64 = tl.cast(NUM_BLOCKS, tl.int64)
        base = h * nb_i64
        acc = 0.0
        for b in range(NUM_BLOCKS):
            acc = acc + tl.load(partial_ptr + base + tl.cast(b, tl.int64)).to(tl.float32)
        tl.store(dsink_ptr + h, acc)

    @triton.jit
    def _hy41_cp_swa_bwd_dq_kernel(
        q_ptr,
        k_ext_ptr,
        v_ext_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        q_global_pos_ptr,
        q_sample_start_ptr,
        dq_ptr,
        S_Q,
        H,
        ext_start,
        ext_len,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_dot,
        stride_doh,
        stride_dod,
        stride_lt,
        stride_lh,
        stride_dqt,
        stride_dqh,
        stride_dqd,
        scale,
        WINDOW_SIZE: tl.constexpr,
        D_QK: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_D_QK: tl.constexpr,
        BLOCK_D_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        if q_idx >= S_Q or h >= H:
            return
        g_pos = tl.load(q_global_pos_ptr + q_idx).to(tl.int64)
        s_start = tl.load(q_sample_start_ptr + q_idx).to(tl.int64)
        local_q = g_pos - s_start

        d_qk = tl.arange(0, BLOCK_D_QK).to(tl.int64)
        d_v = tl.arange(0, BLOCK_D_V).to(tl.int64)
        dqk_mask = d_qk < D_QK
        dv_mask = d_v < D_V
        q_vec = tl.load(
            q_ptr + q_idx * stride_qt + h * stride_qh + d_qk * stride_qd,
            mask=dqk_mask,
            other=0.0,
        ).to(tl.float32)
        do_vec = tl.load(
            do_ptr + q_idx * stride_dot + h * stride_doh + d_v * stride_dod,
            mask=dv_mask,
            other=0.0,
        ).to(tl.float32)
        lse = tl.load(lse_ptr + q_idx * stride_lt + h * stride_lh).to(tl.float32)
        delta = tl.load(delta_ptr + q_idx * tl.cast(H, tl.int64) + h).to(tl.float32)

        dq = tl.zeros((BLOCK_D_QK,), dtype=tl.float32)
        k_lo = tl.maximum(0, local_q - (WINDOW_SIZE - 1))
        k_hi = local_q
        k0_start = (k_lo // BLOCK_N) * BLOCK_N
        on_base = tl.arange(0, BLOCK_N).to(tl.int64)
        neg_inf = float("-inf")

        for k0 in range(k0_start, k_hi + 1, BLOCK_N):
            on = k0 + on_base
            g_k = s_start + on
            phys_k = g_k - ext_start
            valid = (on >= k_lo) & (on <= k_hi) & (phys_k >= 0) & (phys_k < ext_len)
            safe_k = tl.where(valid, phys_k, 0)
            k_blk = tl.load(
                k_ext_ptr + safe_k[:, None] * stride_kt + h * stride_kh + d_qk[None, :] * stride_kd,
                mask=valid[:, None] & dqk_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            v_blk = tl.load(
                v_ext_ptr + safe_k[:, None] * stride_vt + h * stride_vh + d_v[None, :] * stride_vd,
                mask=valid[:, None] & dv_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            qk = tl.sum(q_vec[None, :] * k_blk, axis=1) * scale
            p = tl.where(valid & (lse != neg_inf), libdevice.exp(qk - lse), 0.0)
            dp = tl.sum(do_vec[None, :] * v_blk, axis=1)
            ds = p * (dp - delta) * scale
            dq = dq + tl.sum(ds[:, None] * k_blk, axis=0)

        tl.store(
            dq_ptr + q_idx * stride_dqt + h * stride_dqh + d_qk * stride_dqd,
            dq.to(tl.bfloat16) if OUT_BF16 else dq,
            mask=dqk_mask,
        )

    @triton.jit
    def _hy41_cp_swa_bwd_dkv_kernel(
        q_ext_ptr,
        k_ptr,
        v_ptr,
        do_ext_ptr,
        lse_ext_ptr,
        delta_ext_ptr,
        k_global_pos_ptr,
        k_sample_end_ptr,
        dk_ptr,
        dv_ptr,
        S_K,
        H,
        q_ext_start,
        q_ext_len,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_dot,
        stride_doh,
        stride_dod,
        stride_lt,
        stride_lh,
        stride_dkt,
        stride_dkh,
        stride_dkd,
        stride_dvt,
        stride_dvh,
        stride_dvd,
        scale,
        WINDOW_SIZE: tl.constexpr,
        D_QK: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_D_QK: tl.constexpr,
        BLOCK_D_V: tl.constexpr,
        BLOCK_M: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        k_idx = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        if k_idx >= S_K or h >= H:
            return
        g_k = tl.load(k_global_pos_ptr + k_idx).to(tl.int64)
        s_end = tl.load(k_sample_end_ptr + k_idx).to(tl.int64)

        d_qk = tl.arange(0, BLOCK_D_QK).to(tl.int64)
        d_v = tl.arange(0, BLOCK_D_V).to(tl.int64)
        dqk_mask = d_qk < D_QK
        dv_mask = d_v < D_V
        k_vec = tl.load(
            k_ptr + k_idx * stride_kt + h * stride_kh + d_qk * stride_kd,
            mask=dqk_mask,
            other=0.0,
        ).to(tl.float32)
        v_vec = tl.load(
            v_ptr + k_idx * stride_vt + h * stride_vh + d_v * stride_vd,
            mask=dv_mask,
            other=0.0,
        ).to(tl.float32)

        dk = tl.zeros((BLOCK_D_QK,), dtype=tl.float32)
        dv = tl.zeros((BLOCK_D_V,), dtype=tl.float32)

        q_lo = g_k
        q_hi = tl.minimum(s_end - 1, g_k + (WINDOW_SIZE - 1))
        om_base = tl.arange(0, BLOCK_M).to(tl.int64)
        h_i64 = tl.cast(H, tl.int64)
        neg_inf = float("-inf")

        for q0 in range(q_lo, q_hi + 1, BLOCK_M):
            g_q = q0 + om_base
            phys_q = g_q - q_ext_start
            valid = (g_q >= q_lo) & (g_q <= q_hi) & (phys_q >= 0) & (phys_q < q_ext_len)
            safe_q = tl.where(valid, phys_q, 0)
            q_blk = tl.load(
                q_ext_ptr + safe_q[:, None] * stride_qt + h * stride_qh + d_qk[None, :] * stride_qd,
                mask=valid[:, None] & dqk_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            do_blk = tl.load(
                do_ext_ptr
                + safe_q[:, None] * stride_dot
                + h * stride_doh
                + d_v[None, :] * stride_dod,
                mask=valid[:, None] & dv_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            lse = tl.load(
                lse_ext_ptr + safe_q * stride_lt + h * stride_lh, mask=valid, other=0.0
            ).to(tl.float32)
            delta = tl.load(delta_ext_ptr + safe_q * h_i64 + h, mask=valid, other=0.0).to(
                tl.float32
            )

            qk = tl.sum(q_blk * k_vec[None, :], axis=1) * scale
            p = tl.where(valid & (lse != neg_inf), libdevice.exp(qk - lse), 0.0)
            dv = dv + tl.sum(p[:, None] * do_blk, axis=0)
            dp = tl.sum(do_blk * v_vec[None, :], axis=1)
            ds = p * (dp - delta) * scale
            dk = dk + tl.sum(ds[:, None] * q_blk, axis=0)

        tl.store(
            dk_ptr + k_idx * stride_dkt + h * stride_dkh + d_qk * stride_dkd,
            dk.to(tl.bfloat16) if OUT_BF16 else dk,
            mask=dqk_mask,
        )
        tl.store(
            dv_ptr + k_idx * stride_dvt + h * stride_dvh + d_v * stride_dvd,
            dv.to(tl.bfloat16) if OUT_BF16 else dv,
            mask=dv_mask,
        )

    @triton.jit
    def _hy41_cp_sparse_fwd_kernel(
        q_ptr,
        k_global_ptr,
        v_global_ptr,
        sink_ptr,
        indices_ptr,
        out_ptr,
        lse_ptr,
        S_Q,
        S_K,
        H,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_it,
        stride_is,
        stride_ot,
        stride_oh,
        stride_od,
        stride_lt,
        stride_lh,
        scale,
        BUDGET: tl.constexpr,
        D_QK: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_D_QK: tl.constexpr,
        BLOCK_D_V: tl.constexpr,
        BLOCK_S: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        if q_idx >= S_Q or h >= H:
            return
        d_qk = tl.arange(0, BLOCK_D_QK).to(tl.int64)
        d_v = tl.arange(0, BLOCK_D_V).to(tl.int64)
        dqk_mask = d_qk < D_QK
        dv_mask = d_v < D_V
        q_vec = tl.load(
            q_ptr + q_idx * stride_qt + h * stride_qh + d_qk * stride_qd,
            mask=dqk_mask,
            other=0.0,
        ).to(tl.float32)

        neg_inf = float("-inf")
        sink_h = tl.load(sink_ptr + h).to(tl.float32)
        m_i = sink_h
        l_i = tl.where(sink_h == neg_inf, 0.0, 1.0)
        acc = tl.zeros((BLOCK_D_V,), dtype=tl.float32)

        os_base = tl.arange(0, BLOCK_S).to(tl.int64)
        for s0 in range(0, BUDGET, BLOCK_S):
            os_ = s0 + os_base
            s_mask = os_ < BUDGET
            k_ids = tl.load(
                indices_ptr + q_idx * stride_it + os_ * stride_is,
                mask=s_mask,
                other=-1,
            ).to(tl.int64)
            valid = s_mask & (k_ids >= 0) & (k_ids < S_K)
            safe_k = tl.where(valid, k_ids, 0)
            k_blk = tl.load(
                k_global_ptr
                + safe_k[:, None] * stride_kt
                + h * stride_kh
                + d_qk[None, :] * stride_kd,
                mask=valid[:, None] & dqk_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            v_blk = tl.load(
                v_global_ptr
                + safe_k[:, None] * stride_vt
                + h * stride_vh
                + d_v[None, :] * stride_vd,
                mask=valid[:, None] & dv_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            qk = tl.sum(q_vec[None, :] * k_blk, axis=1) * scale
            qk = tl.where(valid, qk, neg_inf)
            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_new == neg_inf, 0.0, libdevice.exp(m_i - m_new))
            p = tl.where(valid & (m_new != neg_inf), libdevice.exp(qk - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
            m_i = m_new

        out = tl.where(l_i > 0.0, acc / l_i, 0.0)
        lse = tl.where(l_i > 0.0, m_i + libdevice.log(l_i), neg_inf)
        tl.store(
            out_ptr + q_idx * stride_ot + h * stride_oh + d_v * stride_od,
            out.to(tl.bfloat16) if OUT_BF16 else out,
            mask=dv_mask,
        )
        tl.store(lse_ptr + q_idx * stride_lt + h * stride_lh, lse)

    @triton.jit
    def _hy41_cp_sparse_bwd_dq_kernel(
        q_ptr,
        k_global_ptr,
        v_global_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        indices_ptr,
        dq_ptr,
        S_Q,
        S_K,
        H,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_dot,
        stride_doh,
        stride_dod,
        stride_lt,
        stride_lh,
        stride_it,
        stride_is,
        stride_dqt,
        stride_dqh,
        stride_dqd,
        scale,
        BUDGET: tl.constexpr,
        D_QK: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_D_QK: tl.constexpr,
        BLOCK_D_V: tl.constexpr,
        BLOCK_S: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        if q_idx >= S_Q or h >= H:
            return
        d_qk = tl.arange(0, BLOCK_D_QK).to(tl.int64)
        d_v = tl.arange(0, BLOCK_D_V).to(tl.int64)
        dqk_mask = d_qk < D_QK
        dv_mask = d_v < D_V
        q_vec = tl.load(
            q_ptr + q_idx * stride_qt + h * stride_qh + d_qk * stride_qd,
            mask=dqk_mask,
            other=0.0,
        ).to(tl.float32)
        do_vec = tl.load(
            do_ptr + q_idx * stride_dot + h * stride_doh + d_v * stride_dod,
            mask=dv_mask,
            other=0.0,
        ).to(tl.float32)
        lse = tl.load(lse_ptr + q_idx * stride_lt + h * stride_lh).to(tl.float32)
        delta = tl.load(delta_ptr + q_idx * tl.cast(H, tl.int64) + h).to(tl.float32)

        dq = tl.zeros((BLOCK_D_QK,), dtype=tl.float32)
        os_base = tl.arange(0, BLOCK_S).to(tl.int64)
        neg_inf = float("-inf")
        for s0 in range(0, BUDGET, BLOCK_S):
            os_ = s0 + os_base
            s_mask = os_ < BUDGET
            k_ids = tl.load(
                indices_ptr + q_idx * stride_it + os_ * stride_is,
                mask=s_mask,
                other=-1,
            ).to(tl.int64)
            valid = s_mask & (k_ids >= 0) & (k_ids < S_K)
            safe_k = tl.where(valid, k_ids, 0)
            k_blk = tl.load(
                k_global_ptr
                + safe_k[:, None] * stride_kt
                + h * stride_kh
                + d_qk[None, :] * stride_kd,
                mask=valid[:, None] & dqk_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            v_blk = tl.load(
                v_global_ptr
                + safe_k[:, None] * stride_vt
                + h * stride_vh
                + d_v[None, :] * stride_vd,
                mask=valid[:, None] & dv_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            qk = tl.sum(q_vec[None, :] * k_blk, axis=1) * scale
            p = tl.where(valid & (lse != neg_inf), libdevice.exp(qk - lse), 0.0)
            dp = tl.sum(do_vec[None, :] * v_blk, axis=1)
            ds = p * (dp - delta) * scale
            dq = dq + tl.sum(ds[:, None] * k_blk, axis=0)

        tl.store(
            dq_ptr + q_idx * stride_dqt + h * stride_dqh + d_qk * stride_dqd,
            dq.to(tl.bfloat16) if OUT_BF16 else dq,
            mask=dqk_mask,
        )

    @triton.jit
    def _hy41_cp_sparse_bwd_dkv_canonical_kernel(
        q_global_ptr,
        k_local_ptr,
        v_local_ptr,
        do_global_ptr,
        lse_global_ptr,
        delta_global_ptr,
        q_list_ptr,
        k_q_starts_ptr,
        k_q_counts_ptr,
        dk_ptr,
        dv_ptr,
        S_K_LOCAL,
        H,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_dot,
        stride_doh,
        stride_dod,
        stride_lt,
        stride_lh,
        stride_dkt,
        stride_dkh,
        stride_dkd,
        stride_dvt,
        stride_dvh,
        stride_dvd,
        scale,
        D_QK: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_D_QK: tl.constexpr,
        BLOCK_D_V: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        """Atomic-free sparse dK/dV accumulating attending queries in ascending global Q order."""
        k_idx = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        if k_idx >= S_K_LOCAL or h >= H:
            return
        q_start = tl.load(k_q_starts_ptr + k_idx).to(tl.int64)
        q_count = tl.load(k_q_counts_ptr + k_idx).to(tl.int64)
        d_qk = tl.arange(0, BLOCK_D_QK).to(tl.int64)
        d_v = tl.arange(0, BLOCK_D_V).to(tl.int64)
        dqk_mask = d_qk < D_QK
        dv_mask = d_v < D_V
        k_vec = tl.load(
            k_local_ptr + k_idx * stride_kt + h * stride_kh + d_qk * stride_kd,
            mask=dqk_mask,
            other=0.0,
        ).to(tl.float32)
        v_vec = tl.load(
            v_local_ptr + k_idx * stride_vt + h * stride_vh + d_v * stride_vd,
            mask=dv_mask,
            other=0.0,
        ).to(tl.float32)

        dk = tl.zeros((BLOCK_D_QK,), dtype=tl.float32)
        dv = tl.zeros((BLOCK_D_V,), dtype=tl.float32)
        oq_base = tl.arange(0, BLOCK_Q).to(tl.int64)
        h_i64 = tl.cast(H, tl.int64)
        neg_inf = float("-inf")

        for off in range(0, q_count, BLOCK_Q):
            pos = off + oq_base
            valid = pos < q_count
            q_ids = tl.load(q_list_ptr + q_start + pos, mask=valid, other=0).to(tl.int64)
            q_blk = tl.load(
                q_global_ptr
                + q_ids[:, None] * stride_qt
                + h * stride_qh
                + d_qk[None, :] * stride_qd,
                mask=valid[:, None] & dqk_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            do_blk = tl.load(
                do_global_ptr
                + q_ids[:, None] * stride_dot
                + h * stride_doh
                + d_v[None, :] * stride_dod,
                mask=valid[:, None] & dv_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            lse = tl.load(
                lse_global_ptr + q_ids * stride_lt + h * stride_lh, mask=valid, other=0.0
            ).to(tl.float32)
            delta = tl.load(delta_global_ptr + q_ids * h_i64 + h, mask=valid, other=0.0).to(
                tl.float32
            )

            qk = tl.sum(q_blk * k_vec[None, :], axis=1) * scale
            p = tl.where(valid & (lse != neg_inf), libdevice.exp(qk - lse), 0.0)
            dv = dv + tl.sum(p[:, None] * do_blk, axis=0)
            dp = tl.sum(do_blk * v_vec[None, :], axis=1)
            ds = p * (dp - delta) * scale
            dk = dk + tl.sum(ds[:, None] * q_blk, axis=0)

        tl.store(
            dk_ptr + k_idx * stride_dkt + h * stride_dkh + d_qk * stride_dkd,
            dk.to(tl.bfloat16) if OUT_BF16 else dk,
            mask=dqk_mask,
        )
        tl.store(
            dv_ptr + k_idx * stride_dvt + h * stride_dvh + d_v * stride_dvd,
            dv.to(tl.bfloat16) if OUT_BF16 else dv,
            mask=dv_mask,
        )

    @triton.jit
    def _hy41_cp_indexpool_compress_kernel(
        k_ptr,
        group_starts_ptr,
        vp_w_ptr,
        gp_w_ptr,
        pos_bias_ptr,
        norm_w_ptr,
        out_ptr,
        G,
        D,
        stride_kt,
        stride_kd,
        stride_vpo,
        stride_vpk,
        stride_gpo,
        stride_gpk,
        stride_pbm,
        stride_pbd,
        stride_og,
        stride_od,
        eps,
        BLOCK_O: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Pinned-tile deterministic FP32 4-token gated pooling + RMSNorm per group."""
        g = tl.program_id(0).to(tl.int64)
        if g >= G:
            return
        t0 = tl.load(group_starts_ptr + g).to(tl.int64)
        oo_base = tl.arange(0, BLOCK_O).to(tl.int64)
        kk_base = tl.arange(0, BLOCK_K).to(tl.int64)

        sq_sum = 0.0
        for o0 in range(0, D, BLOCK_O):
            oo = o0 + oo_base
            o_mask = oo < D
            v0 = tl.zeros((BLOCK_O,), dtype=tl.float32)
            v1 = tl.zeros((BLOCK_O,), dtype=tl.float32)
            v2 = tl.zeros((BLOCK_O,), dtype=tl.float32)
            v3 = tl.zeros((BLOCK_O,), dtype=tl.float32)
            g0 = tl.zeros((BLOCK_O,), dtype=tl.float32)
            g1 = tl.zeros((BLOCK_O,), dtype=tl.float32)
            g2 = tl.zeros((BLOCK_O,), dtype=tl.float32)
            g3 = tl.zeros((BLOCK_O,), dtype=tl.float32)

            for k0 in range(0, D, BLOCK_K):
                kk = k0 + kk_base
                k_mask = kk < D
                w_mask = o_mask[:, None] & k_mask[None, :]
                x0 = tl.load(
                    k_ptr + (t0 + 0) * stride_kt + kk * stride_kd, mask=k_mask, other=0.0
                ).to(tl.float32)
                x1 = tl.load(
                    k_ptr + (t0 + 1) * stride_kt + kk * stride_kd, mask=k_mask, other=0.0
                ).to(tl.float32)
                x2 = tl.load(
                    k_ptr + (t0 + 2) * stride_kt + kk * stride_kd, mask=k_mask, other=0.0
                ).to(tl.float32)
                x3 = tl.load(
                    k_ptr + (t0 + 3) * stride_kt + kk * stride_kd, mask=k_mask, other=0.0
                ).to(tl.float32)
                vw = tl.load(
                    vp_w_ptr + oo[:, None] * stride_vpo + kk[None, :] * stride_vpk,
                    mask=w_mask,
                    other=0.0,
                ).to(tl.float32)
                gw = tl.load(
                    gp_w_ptr + oo[:, None] * stride_gpo + kk[None, :] * stride_gpk,
                    mask=w_mask,
                    other=0.0,
                ).to(tl.float32)
                v0 = v0 + tl.sum(vw * x0[None, :], axis=1)
                v1 = v1 + tl.sum(vw * x1[None, :], axis=1)
                v2 = v2 + tl.sum(vw * x2[None, :], axis=1)
                v3 = v3 + tl.sum(vw * x3[None, :], axis=1)
                g0 = g0 + tl.sum(gw * x0[None, :], axis=1)
                g1 = g1 + tl.sum(gw * x1[None, :], axis=1)
                g2 = g2 + tl.sum(gw * x2[None, :], axis=1)
                g3 = g3 + tl.sum(gw * x3[None, :], axis=1)

            pb0 = tl.load(
                pos_bias_ptr + 0 * stride_pbm + oo * stride_pbd, mask=o_mask, other=0.0
            ).to(tl.float32)
            pb1 = tl.load(
                pos_bias_ptr + 1 * stride_pbm + oo * stride_pbd, mask=o_mask, other=0.0
            ).to(tl.float32)
            pb2 = tl.load(
                pos_bias_ptr + 2 * stride_pbm + oo * stride_pbd, mask=o_mask, other=0.0
            ).to(tl.float32)
            pb3 = tl.load(
                pos_bias_ptr + 3 * stride_pbm + oo * stride_pbd, mask=o_mask, other=0.0
            ).to(tl.float32)
            g0 = g0 + pb0
            g1 = g1 + pb1
            g2 = g2 + pb2
            g3 = g3 + pb3
            g_max = tl.maximum(tl.maximum(g0, g1), tl.maximum(g2, g3))
            e0 = libdevice.exp(g0 - g_max)
            e1 = libdevice.exp(g1 - g_max)
            e2 = libdevice.exp(g2 - g_max)
            e3 = libdevice.exp(g3 - g_max)
            e_sum = (e0 + e1) + (e2 + e3)
            pooled = (v0 * (e0 / e_sum) + v1 * (e1 / e_sum)) + (
                v2 * (e2 / e_sum) + v3 * (e3 / e_sum)
            )
            tl.store(out_ptr + g * stride_og + oo * stride_od, pooled, mask=o_mask)
            sq_sum = sq_sum + tl.sum(tl.where(o_mask, pooled * pooled, 0.0), axis=0)

        tl.debug_barrier()
        rstd = libdevice.rsqrt(sq_sum / D + eps)
        for o0 in range(0, D, BLOCK_O):
            oo = o0 + oo_base
            o_mask = oo < D
            pooled = tl.load(out_ptr + g * stride_og + oo * stride_od, mask=o_mask, other=0.0).to(
                tl.float32
            )
            nw = tl.load(norm_w_ptr + oo, mask=o_mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + g * stride_og + oo * stride_od, pooled * rstd * nw, mask=o_mask)

    @triton.jit
    def _hy41_cp_indexpool_score_kernel(
        q_ptr,
        qw_ptr,
        gk_ptr,
        scores_ptr,
        S_Q,
        G,
        H_IDX,
        D_IDX,
        num_g_tiles,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_qwt,
        stride_qwh,
        stride_gkg,
        stride_gkd,
        stride_st,
        stride_sg,
        BLOCK_G: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Pinned-tile deterministic FP32 multi-head ReLU-weighted indexer scoring."""
        q_idx = tl.program_id(0).to(tl.int64)
        g_tile = tl.program_id(1).to(tl.int64)
        if q_idx >= S_Q or g_tile >= num_g_tiles:
            return
        g_offs = g_tile * BLOCK_G + tl.arange(0, BLOCK_G).to(tl.int64)
        g_mask = g_offs < G
        d_base = tl.arange(0, BLOCK_D).to(tl.int64)
        score_acc = tl.zeros((BLOCK_G,), dtype=tl.float32)

        for h in range(H_IDX):
            w_qh = tl.load(qw_ptr + q_idx * stride_qwt + h * stride_qwh).to(tl.float32)
            dot = tl.zeros((BLOCK_G,), dtype=tl.float32)
            for d0 in range(0, D_IDX, BLOCK_D):
                d_offs = d0 + d_base
                d_mask = d_offs < D_IDX
                q_vec = tl.load(
                    q_ptr + q_idx * stride_qt + h * stride_qh + d_offs * stride_qd,
                    mask=d_mask,
                    other=0.0,
                ).to(tl.float32)
                gk_blk = tl.load(
                    gk_ptr + g_offs[:, None] * stride_gkg + d_offs[None, :] * stride_gkd,
                    mask=g_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                dot = dot + tl.sum(gk_blk * q_vec[None, :], axis=1)
            # Preserve NaN semantics matching CPU torch.relu (PTX max.f32 suppresses NaN).
            score_acc = score_acc + tl.where(dot < 0.0, 0.0, dot) * w_qh

        tl.store(
            scores_ptr + q_idx * stride_st + g_offs * stride_sg,
            score_acc,
            mask=g_mask,
        )


_MAX_CUDA_GRID_Y = 65535
_MAX_HEAD_DIM = 256


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is required for Hy4.1-flash CP attention kernels")


def _check_grid_y(grid_y: int, label: str) -> None:
    if grid_y > _MAX_CUDA_GRID_Y:
        raise ValueError(f"{label}={grid_y} exceeds CUDA gridDim.y limit ({_MAX_CUDA_GRID_Y})")


def _require_cuda(tensor: Tensor, name: str) -> None:
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor, got device {tensor.device}")


def _require_same_device(ref_dev: torch.device, *pairs: tuple[str, Tensor]) -> None:
    for name, tensor in pairs:
        if tensor.device != ref_dev:
            raise ValueError(f"{name} must be on device {ref_dev}, got {tensor.device}")


def _require_attn_dtype(tensor: Tensor, name: str) -> None:
    if tensor.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"{name} must have dtype bfloat16 or float32, got {tensor.dtype}")


def _require_head_dim(dim: int, name: str) -> int:
    if dim < 1 or dim > _MAX_HEAD_DIM:
        raise ValueError(f"{name} must be in [1, {_MAX_HEAD_DIM}], got {dim}")
    return max(16, int(triton.next_power_of_2(dim)))


def _require_index_dtype(indices: Tensor, name: str = "indices") -> None:
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"{name} must have dtype int32 or int64, got {indices.dtype}")


def _require_fp32_sinks(sinks: Tensor, h_size: int) -> None:
    if sinks.dtype != torch.float32:
        raise TypeError(f"sinks must have dtype torch.float32, got {sinks.dtype}")
    if sinks.ndim != 1 or sinks.shape[0] != h_size:
        raise ValueError(f"sinks must have shape ({h_size},), got {tuple(sinks.shape)}")


def _require_valid_window(window_size: int) -> None:
    if int(window_size) < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")


def _require_positive_finite_eps(eps: float) -> float:
    val = float(eps)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps}")
    return val


def _require_valid_sparse_indices(indices: Tensor, s_k: int, name: str = "indices") -> None:
    if indices.numel() == 0:
        return
    lo = int(indices.min().item())
    hi = int(indices.max().item())
    if lo < -1 or hi >= s_k:
        raise ValueError(f"{name} entries must be in [-1, {s_k - 1}], got min={lo}, max={hi}")


def cp_bwd_prep_triton(
    out: Tensor, grad_out: Tensor, lse: Tensor, sinks: Tensor
) -> tuple[Tensor, Tensor]:
    _require_triton()
    _require_cuda(out, "out")
    if out.ndim != 3:
        raise ValueError(f"out must be 3D (S_q, H, D_v), got {tuple(out.shape)}")
    s_q, h_size, d_v = out.shape
    _check_grid_y(h_size, "h_size")
    block_d_v = _require_head_dim(int(d_v), "d_v")
    _require_fp32_sinks(sinks, h_size)
    if grad_out.shape != (s_q, h_size, d_v):
        raise ValueError(
            f"grad_out must have shape {(s_q, h_size, d_v)}, got {tuple(grad_out.shape)}"
        )
    if lse.shape != (s_q, h_size):
        raise ValueError(f"lse must have shape {(s_q, h_size)}, got {tuple(lse.shape)}")
    dev = out.device
    _require_same_device(dev, ("grad_out", grad_out), ("lse", lse), ("sinks", sinks))
    oc = out.contiguous()
    doc = grad_out.contiguous()
    lsec = lse.to(torch.float32).contiguous()
    sc = sinks.contiguous()
    delta = torch.empty((s_q, h_size), device=dev, dtype=torch.float32)
    dsink_tok = torch.empty((s_q, h_size), device=dev, dtype=torch.float32)
    if s_q > 0 and h_size > 0:
        with torch.cuda.device(dev):
            _hy41_cp_bwd_prep_kernel[(s_q, h_size)](
                oc,
                doc,
                lsec,
                sc,
                delta,
                dsink_tok,
                s_q,
                h_size,
                oc.stride(0),
                oc.stride(1),
                oc.stride(2),
                doc.stride(0),
                doc.stride(1),
                doc.stride(2),
                lsec.stride(0),
                lsec.stride(1),
                D_V=int(d_v),
                BLOCK_D_V=block_d_v,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return delta, dsink_tok


def cp_dsink_reduce_triton(dsink_tok_global: Tensor) -> Tensor:
    _require_triton()
    _require_cuda(dsink_tok_global, "dsink_tok_global")
    if dsink_tok_global.ndim != 2:
        raise ValueError(
            f"dsink_tok_global must be 2D (T_total, H), got {tuple(dsink_tok_global.shape)}"
        )
    t_total, h_size = dsink_tok_global.shape
    _check_grid_y(h_size, "h_size")
    dsink = torch.zeros((h_size,), device=dsink_tok_global.device, dtype=torch.float32)
    if t_total > 0 and h_size > 0:
        block_t = 256
        num_blocks = triton.cdiv(t_total, block_t)
        partial = torch.empty(
            (h_size, num_blocks), device=dsink_tok_global.device, dtype=torch.float32
        )
        tok_c = dsink_tok_global.to(torch.float32).contiguous()
        with torch.cuda.device(dsink_tok_global.device):
            _hy41_cp_dsink_part_kernel[(num_blocks, h_size)](
                tok_c,
                partial,
                t_total,
                h_size,
                num_blocks,
                BLOCK_T=block_t,
                num_warps=4,
                enable_fp_fusion=False,
            )
            _hy41_cp_dsink_reduce_kernel[(h_size,)](
                partial,
                dsink,
                num_blocks,
                h_size,
                num_warps=1,
                enable_fp_fusion=False,
            )
    return dsink


def cp_swa_fwd_triton(
    q_local: Tensor,
    k_ext: Tensor,
    v_ext: Tensor,
    sinks: Tensor,
    *,
    q_global_pos: Tensor,
    q_sample_start: Tensor,
    ext_start: int,
    scale: float,
    window_size: int = 512,
) -> tuple[Tensor, Tensor]:
    _require_triton()
    _require_valid_window(window_size)
    _require_cuda(q_local, "q_local")
    if q_local.ndim != 3 or k_ext.ndim != 3 or v_ext.ndim != 3:
        raise ValueError(
            f"q_local, k_ext, v_ext must be 3D, got "
            f"q={tuple(q_local.shape)}, k={tuple(k_ext.shape)}, v={tuple(v_ext.shape)}"
        )
    s_q, h_size, d_qk = q_local.shape
    ext_len, _, d_v = v_ext.shape
    _check_grid_y(h_size, "h_size")
    block_d_qk = _require_head_dim(int(d_qk), "d_qk")
    block_d_v = _require_head_dim(int(d_v), "d_v")
    _require_attn_dtype(q_local, "q_local")
    _require_attn_dtype(k_ext, "k_ext")
    _require_attn_dtype(v_ext, "v_ext")
    if k_ext.shape != (ext_len, h_size, d_qk):
        raise ValueError(
            f"k_ext must have shape {(ext_len, h_size, d_qk)}, got {tuple(k_ext.shape)}"
        )
    if v_ext.shape[1] != h_size:
        raise ValueError(f"v_ext head count {v_ext.shape[1]} != {h_size}")
    _require_fp32_sinks(sinks, h_size)
    _require_index_dtype(q_global_pos, "q_global_pos")
    _require_index_dtype(q_sample_start, "q_sample_start")
    if q_global_pos.shape != (s_q,) or q_sample_start.shape != (s_q,):
        raise ValueError(
            f"q_global_pos/q_sample_start must have shape ({s_q},), got "
            f"{tuple(q_global_pos.shape)} and {tuple(q_sample_start.shape)}"
        )
    dev = q_local.device
    _require_same_device(
        dev,
        ("k_ext", k_ext),
        ("v_ext", v_ext),
        ("sinks", sinks),
        ("q_global_pos", q_global_pos),
        ("q_sample_start", q_sample_start),
    )
    qc, kc, vc = q_local.contiguous(), k_ext.contiguous(), v_ext.contiguous()
    sc = sinks.contiguous()
    out = torch.empty((s_q, h_size, d_v), device=dev, dtype=q_local.dtype)
    lse = torch.empty((s_q, h_size), device=dev, dtype=torch.float32)
    if s_q == 0 or h_size == 0:
        return out, lse
    with torch.cuda.device(dev):
        _hy41_cp_swa_fwd_kernel[(s_q, h_size)](
            qc,
            kc,
            vc,
            sc,
            q_global_pos.to(torch.int64).contiguous(),
            q_sample_start.to(torch.int64).contiguous(),
            out,
            lse,
            s_q,
            h_size,
            int(ext_start),
            ext_len,
            qc.stride(0),
            qc.stride(1),
            qc.stride(2),
            kc.stride(0),
            kc.stride(1),
            kc.stride(2),
            vc.stride(0),
            vc.stride(1),
            vc.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            lse.stride(0),
            lse.stride(1),
            float(scale),
            WINDOW_SIZE=int(window_size),
            D_QK=int(d_qk),
            D_V=int(d_v),
            BLOCK_D_QK=block_d_qk,
            BLOCK_D_V=block_d_v,
            BLOCK_N=32,
            OUT_BF16=(q_local.dtype == torch.bfloat16),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out, lse


def cp_swa_bwd_dq_triton(
    q_local: Tensor,
    k_ext: Tensor,
    v_ext: Tensor,
    do_local: Tensor,
    lse_local: Tensor,
    delta_local: Tensor,
    *,
    q_global_pos: Tensor,
    q_sample_start: Tensor,
    ext_start: int,
    scale: float,
    window_size: int = 512,
) -> Tensor:
    _require_triton()
    _require_valid_window(window_size)
    _require_cuda(q_local, "q_local")
    if q_local.ndim != 3 or k_ext.ndim != 3 or v_ext.ndim != 3 or do_local.ndim != 3:
        raise ValueError("q_local, k_ext, v_ext, do_local must all be 3D")
    s_q, h_size, d_qk = q_local.shape
    ext_len, _, d_v = v_ext.shape
    _check_grid_y(h_size, "h_size")
    block_d_qk = _require_head_dim(int(d_qk), "d_qk")
    block_d_v = _require_head_dim(int(d_v), "d_v")
    _require_attn_dtype(q_local, "q_local")
    if k_ext.shape != (ext_len, h_size, d_qk):
        raise ValueError(
            f"k_ext must have shape {(ext_len, h_size, d_qk)}, got {tuple(k_ext.shape)}"
        )
    if v_ext.shape[1] != h_size:
        raise ValueError(f"v_ext head count {v_ext.shape[1]} != {h_size}")
    if do_local.shape != (s_q, h_size, d_v):
        raise ValueError(
            f"do_local must have shape {(s_q, h_size, d_v)}, got {tuple(do_local.shape)}"
        )
    if lse_local.shape != (s_q, h_size) or delta_local.shape != (s_q, h_size):
        raise ValueError(
            f"lse_local/delta_local must have shape {(s_q, h_size)}, got "
            f"{tuple(lse_local.shape)} and {tuple(delta_local.shape)}"
        )
    _require_index_dtype(q_global_pos, "q_global_pos")
    _require_index_dtype(q_sample_start, "q_sample_start")
    if q_global_pos.shape != (s_q,) or q_sample_start.shape != (s_q,):
        raise ValueError(
            f"q_global_pos/q_sample_start must have shape ({s_q},), got "
            f"{tuple(q_global_pos.shape)} and {tuple(q_sample_start.shape)}"
        )
    dev = q_local.device
    _require_same_device(
        dev,
        ("k_ext", k_ext),
        ("v_ext", v_ext),
        ("do_local", do_local),
        ("lse_local", lse_local),
        ("delta_local", delta_local),
        ("q_global_pos", q_global_pos),
        ("q_sample_start", q_sample_start),
    )
    qc, kc, vc, doc = (
        q_local.contiguous(),
        k_ext.contiguous(),
        v_ext.contiguous(),
        do_local.contiguous(),
    )
    lsec = lse_local.to(torch.float32).contiguous()
    dc = delta_local.to(torch.float32).contiguous()
    dq = torch.empty_like(qc)
    if s_q == 0 or h_size == 0:
        return dq
    with torch.cuda.device(dev):
        _hy41_cp_swa_bwd_dq_kernel[(s_q, h_size)](
            qc,
            kc,
            vc,
            doc,
            lsec,
            dc,
            q_global_pos.to(torch.int64).contiguous(),
            q_sample_start.to(torch.int64).contiguous(),
            dq,
            s_q,
            h_size,
            int(ext_start),
            ext_len,
            qc.stride(0),
            qc.stride(1),
            qc.stride(2),
            kc.stride(0),
            kc.stride(1),
            kc.stride(2),
            vc.stride(0),
            vc.stride(1),
            vc.stride(2),
            doc.stride(0),
            doc.stride(1),
            doc.stride(2),
            lsec.stride(0),
            lsec.stride(1),
            dq.stride(0),
            dq.stride(1),
            dq.stride(2),
            float(scale),
            WINDOW_SIZE=int(window_size),
            D_QK=int(d_qk),
            D_V=int(d_v),
            BLOCK_D_QK=block_d_qk,
            BLOCK_D_V=block_d_v,
            BLOCK_N=32,
            OUT_BF16=(q_local.dtype == torch.bfloat16),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return dq


def cp_swa_bwd_dkv_triton(
    q_ext: Tensor,
    k_local: Tensor,
    v_local: Tensor,
    do_ext: Tensor,
    lse_ext: Tensor,
    delta_ext: Tensor,
    *,
    k_global_pos: Tensor,
    k_sample_end: Tensor,
    q_ext_start: int,
    scale: float,
    window_size: int = 512,
) -> tuple[Tensor, Tensor]:
    _require_triton()
    _require_valid_window(window_size)
    _require_cuda(k_local, "k_local")
    if q_ext.ndim != 3 or k_local.ndim != 3 or v_local.ndim != 3 or do_ext.ndim != 3:
        raise ValueError("q_ext, k_local, v_local, do_ext must all be 3D")
    s_k, h_size, d_qk = k_local.shape
    q_ext_len, _, d_v = do_ext.shape
    _check_grid_y(h_size, "h_size")
    block_d_qk = _require_head_dim(int(d_qk), "d_qk")
    block_d_v = _require_head_dim(int(d_v), "d_v")
    _require_attn_dtype(k_local, "k_local")
    if v_local.dtype != k_local.dtype:
        raise TypeError(f"v_local dtype {v_local.dtype} != k_local dtype {k_local.dtype}")
    if q_ext.shape != (q_ext_len, h_size, d_qk):
        raise ValueError(
            f"q_ext must have shape {(q_ext_len, h_size, d_qk)}, got {tuple(q_ext.shape)}"
        )
    if v_local.shape != (s_k, h_size, d_v):
        raise ValueError(
            f"v_local must have shape {(s_k, h_size, d_v)}, got {tuple(v_local.shape)}"
        )
    if do_ext.shape[1] != h_size:
        raise ValueError(f"do_ext head count {do_ext.shape[1]} != {h_size}")
    if lse_ext.shape != (q_ext_len, h_size) or delta_ext.shape != (q_ext_len, h_size):
        raise ValueError(
            f"lse_ext/delta_ext must have shape {(q_ext_len, h_size)}, got "
            f"{tuple(lse_ext.shape)} and {tuple(delta_ext.shape)}"
        )
    _require_index_dtype(k_global_pos, "k_global_pos")
    _require_index_dtype(k_sample_end, "k_sample_end")
    if k_global_pos.shape != (s_k,) or k_sample_end.shape != (s_k,):
        raise ValueError(
            f"k_global_pos/k_sample_end must have shape ({s_k},), got "
            f"{tuple(k_global_pos.shape)} and {tuple(k_sample_end.shape)}"
        )
    dev = k_local.device
    _require_same_device(
        dev,
        ("q_ext", q_ext),
        ("v_local", v_local),
        ("do_ext", do_ext),
        ("lse_ext", lse_ext),
        ("delta_ext", delta_ext),
        ("k_global_pos", k_global_pos),
        ("k_sample_end", k_sample_end),
    )
    qc, kc, vc, doc = (
        q_ext.contiguous(),
        k_local.contiguous(),
        v_local.contiguous(),
        do_ext.contiguous(),
    )
    lsec = lse_ext.to(torch.float32).contiguous()
    dc = delta_ext.to(torch.float32).contiguous()
    dk = torch.empty_like(kc)
    dv = torch.empty_like(vc)
    if s_k == 0 or h_size == 0:
        return dk, dv
    with torch.cuda.device(dev):
        _hy41_cp_swa_bwd_dkv_kernel[(s_k, h_size)](
            qc,
            kc,
            vc,
            doc,
            lsec,
            dc,
            k_global_pos.to(torch.int64).contiguous(),
            k_sample_end.to(torch.int64).contiguous(),
            dk,
            dv,
            s_k,
            h_size,
            int(q_ext_start),
            q_ext_len,
            qc.stride(0),
            qc.stride(1),
            qc.stride(2),
            kc.stride(0),
            kc.stride(1),
            kc.stride(2),
            vc.stride(0),
            vc.stride(1),
            vc.stride(2),
            doc.stride(0),
            doc.stride(1),
            doc.stride(2),
            lsec.stride(0),
            lsec.stride(1),
            dk.stride(0),
            dk.stride(1),
            dk.stride(2),
            dv.stride(0),
            dv.stride(1),
            dv.stride(2),
            float(scale),
            WINDOW_SIZE=int(window_size),
            D_QK=int(d_qk),
            D_V=int(d_v),
            BLOCK_D_QK=block_d_qk,
            BLOCK_D_V=block_d_v,
            BLOCK_M=32,
            OUT_BF16=(k_local.dtype == torch.bfloat16),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return dk, dv


def cp_sparse_fwd_triton(
    q_local: Tensor,
    k_global: Tensor,
    v_global: Tensor,
    sinks: Tensor,
    indices_local: Tensor,
    *,
    scale: float,
    validate_indices: bool = True,
) -> tuple[Tensor, Tensor]:
    _require_triton()
    _require_cuda(q_local, "q_local")
    _require_index_dtype(indices_local, "indices_local")
    if q_local.ndim != 3 or k_global.ndim != 3 or v_global.ndim != 3:
        raise ValueError("q_local, k_global, v_global must all be 3D")
    s_q, h_size, d_qk = q_local.shape
    s_k, _, d_v = v_global.shape
    _check_grid_y(h_size, "h_size")
    block_d_qk = _require_head_dim(int(d_qk), "d_qk")
    block_d_v = _require_head_dim(int(d_v), "d_v")
    _require_attn_dtype(q_local, "q_local")
    _require_attn_dtype(k_global, "k_global")
    _require_attn_dtype(v_global, "v_global")
    if k_global.shape != (s_k, h_size, d_qk):
        raise ValueError(
            f"k_global must have shape {(s_k, h_size, d_qk)}, got {tuple(k_global.shape)}"
        )
    if v_global.shape[1] != h_size:
        raise ValueError(f"v_global head count {v_global.shape[1]} != {h_size}")
    if indices_local.ndim != 2 or indices_local.shape[0] != s_q:
        raise ValueError(
            f"indices_local must have shape ({s_q}, budget), got {tuple(indices_local.shape)}"
        )
    _require_fp32_sinks(sinks, h_size)
    dev = q_local.device
    _require_same_device(
        dev,
        ("k_global", k_global),
        ("v_global", v_global),
        ("sinks", sinks),
        ("indices_local", indices_local),
    )
    if validate_indices:
        _require_valid_sparse_indices(indices_local, s_k, "indices_local")
    budget = indices_local.shape[1]
    qc, kc, vc = q_local.contiguous(), k_global.contiguous(), v_global.contiguous()
    ic = indices_local.to(torch.int64).contiguous()
    sc = sinks.contiguous()
    out = torch.empty((s_q, h_size, d_v), device=dev, dtype=q_local.dtype)
    lse = torch.empty((s_q, h_size), device=dev, dtype=torch.float32)
    if s_q == 0 or h_size == 0:
        return out, lse
    with torch.cuda.device(dev):
        _hy41_cp_sparse_fwd_kernel[(s_q, h_size)](
            qc,
            kc,
            vc,
            sc,
            ic,
            out,
            lse,
            s_q,
            s_k,
            h_size,
            qc.stride(0),
            qc.stride(1),
            qc.stride(2),
            kc.stride(0),
            kc.stride(1),
            kc.stride(2),
            vc.stride(0),
            vc.stride(1),
            vc.stride(2),
            ic.stride(0),
            ic.stride(1),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            lse.stride(0),
            lse.stride(1),
            float(scale),
            BUDGET=int(budget),
            D_QK=int(d_qk),
            D_V=int(d_v),
            BLOCK_D_QK=block_d_qk,
            BLOCK_D_V=block_d_v,
            BLOCK_S=32,
            OUT_BF16=(q_local.dtype == torch.bfloat16),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out, lse


def cp_sparse_bwd_dq_triton(
    q_local: Tensor,
    k_global: Tensor,
    v_global: Tensor,
    do_local: Tensor,
    lse_local: Tensor,
    delta_local: Tensor,
    indices_local: Tensor,
    *,
    scale: float,
    validate_indices: bool = True,
) -> Tensor:
    _require_triton()
    _require_cuda(q_local, "q_local")
    _require_index_dtype(indices_local, "indices_local")
    if q_local.ndim != 3 or k_global.ndim != 3 or v_global.ndim != 3 or do_local.ndim != 3:
        raise ValueError("q_local, k_global, v_global, do_local must all be 3D")
    s_q, h_size, d_qk = q_local.shape
    s_k, _, d_v = v_global.shape
    _check_grid_y(h_size, "h_size")
    block_d_qk = _require_head_dim(int(d_qk), "d_qk")
    block_d_v = _require_head_dim(int(d_v), "d_v")
    _require_attn_dtype(q_local, "q_local")
    if k_global.shape != (s_k, h_size, d_qk):
        raise ValueError(
            f"k_global must have shape {(s_k, h_size, d_qk)}, got {tuple(k_global.shape)}"
        )
    if v_global.shape[1] != h_size:
        raise ValueError(f"v_global head count {v_global.shape[1]} != {h_size}")
    if do_local.shape != (s_q, h_size, d_v):
        raise ValueError(
            f"do_local must have shape {(s_q, h_size, d_v)}, got {tuple(do_local.shape)}"
        )
    if lse_local.shape != (s_q, h_size) or delta_local.shape != (s_q, h_size):
        raise ValueError(
            f"lse_local/delta_local must have shape {(s_q, h_size)}, got "
            f"{tuple(lse_local.shape)} and {tuple(delta_local.shape)}"
        )
    if indices_local.ndim != 2 or indices_local.shape[0] != s_q:
        raise ValueError(
            f"indices_local must have shape ({s_q}, budget), got {tuple(indices_local.shape)}"
        )
    dev = q_local.device
    _require_same_device(
        dev,
        ("k_global", k_global),
        ("v_global", v_global),
        ("do_local", do_local),
        ("lse_local", lse_local),
        ("delta_local", delta_local),
        ("indices_local", indices_local),
    )
    if validate_indices:
        _require_valid_sparse_indices(indices_local, s_k, "indices_local")
    budget = indices_local.shape[1]
    qc, kc, vc, doc = (
        q_local.contiguous(),
        k_global.contiguous(),
        v_global.contiguous(),
        do_local.contiguous(),
    )
    lsec = lse_local.to(torch.float32).contiguous()
    dc = delta_local.to(torch.float32).contiguous()
    ic = indices_local.to(torch.int64).contiguous()
    dq = torch.empty_like(qc)
    if s_q == 0 or h_size == 0:
        return dq
    with torch.cuda.device(dev):
        _hy41_cp_sparse_bwd_dq_kernel[(s_q, h_size)](
            qc,
            kc,
            vc,
            doc,
            lsec,
            dc,
            ic,
            dq,
            s_q,
            s_k,
            h_size,
            qc.stride(0),
            qc.stride(1),
            qc.stride(2),
            kc.stride(0),
            kc.stride(1),
            kc.stride(2),
            vc.stride(0),
            vc.stride(1),
            vc.stride(2),
            doc.stride(0),
            doc.stride(1),
            doc.stride(2),
            lsec.stride(0),
            lsec.stride(1),
            ic.stride(0),
            ic.stride(1),
            dq.stride(0),
            dq.stride(1),
            dq.stride(2),
            float(scale),
            BUDGET=int(budget),
            D_QK=int(d_qk),
            D_V=int(d_v),
            BLOCK_D_QK=block_d_qk,
            BLOCK_D_V=block_d_v,
            BLOCK_S=32,
            OUT_BF16=(q_local.dtype == torch.bfloat16),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return dq


def cp_sparse_bwd_dkv_canonical_triton(
    q_global: Tensor,
    k_local: Tensor,
    v_local: Tensor,
    do_global: Tensor,
    lse_global: Tensor,
    delta_global: Tensor,
    indices_global: Tensor,
    *,
    k_rank_start: int,
    scale: float,
) -> tuple[Tensor, Tensor]:
    """Build CSR of attending global queries in ascending global Q order for each local key."""
    _require_triton()
    _require_cuda(k_local, "k_local")
    _require_index_dtype(indices_global, "indices_global")
    if int(k_rank_start) < 0:
        raise ValueError(f"k_rank_start must be >= 0, got {k_rank_start}")
    if q_global.ndim != 3 or k_local.ndim != 3 or v_local.ndim != 3 or do_global.ndim != 3:
        raise ValueError("q_global, k_local, v_local, do_global must all be 3D")
    s_k_local, h_size, d_qk = k_local.shape
    s_q_total = int(q_global.shape[0])
    _, _, d_v = v_local.shape
    _check_grid_y(h_size, "h_size")
    block_d_qk = _require_head_dim(int(d_qk), "d_qk")
    block_d_v = _require_head_dim(int(d_v), "d_v")
    _require_attn_dtype(k_local, "k_local")
    if v_local.dtype != k_local.dtype:
        raise TypeError(f"v_local dtype {v_local.dtype} != k_local dtype {k_local.dtype}")
    if q_global.shape != (s_q_total, h_size, d_qk):
        raise ValueError(
            f"q_global must have shape {(s_q_total, h_size, d_qk)}, got {tuple(q_global.shape)}"
        )
    if v_local.shape != (s_k_local, h_size, d_v):
        raise ValueError(
            f"v_local must have shape {(s_k_local, h_size, d_v)}, got {tuple(v_local.shape)}"
        )
    if do_global.shape != (s_q_total, h_size, d_v):
        raise ValueError(
            f"do_global must have shape {(s_q_total, h_size, d_v)}, got {tuple(do_global.shape)}"
        )
    if lse_global.shape != (s_q_total, h_size) or delta_global.shape != (s_q_total, h_size):
        raise ValueError(
            f"lse_global/delta_global must have shape {(s_q_total, h_size)}, got "
            f"{tuple(lse_global.shape)} and {tuple(delta_global.shape)}"
        )
    if indices_global.ndim != 2 or indices_global.shape[0] != s_q_total:
        raise ValueError(
            f"indices_global must have shape ({s_q_total}, budget), "
            f"got {tuple(indices_global.shape)}"
        )
    dev = k_local.device
    _require_same_device(
        dev,
        ("q_global", q_global),
        ("v_local", v_local),
        ("do_global", do_global),
        ("lse_global", lse_global),
        ("delta_global", delta_global),
        ("indices_global", indices_global),
    )
    dk = torch.zeros_like(k_local)
    dv = torch.zeros_like(v_local)
    if s_k_local == 0 or h_size == 0 or s_q_total == 0:
        return dk, dv

    # Map every valid (global_q, k_id) hitting local range [k_rank_start, k_rank_start + s_k_local)
    # and sort stably by (local_k, global_q) -> exact ascending global_q order per local key!
    k_start = int(k_rank_start)
    k_hit_q, k_hit_s = torch.nonzero(
        (indices_global >= k_start) & (indices_global < k_start + s_k_local), as_tuple=True
    )
    local_k = indices_global[k_hit_q, k_hit_s].to(torch.int64) - k_start
    attending_q = k_hit_q.to(torch.int64)

    if local_k.numel() == 0:
        return dk, dv

    # Composite key sorts strictly by local_k then ascending global q; keep CSR in int64.
    sort_key = local_k * s_q_total + attending_q
    order = torch.argsort(sort_key, stable=True)
    sorted_k = local_k[order]
    q_list = attending_q[order].to(torch.int64).contiguous()
    counts = torch.bincount(sorted_k, minlength=s_k_local).to(torch.int64).contiguous()
    starts = torch.zeros((s_k_local,), device=dev, dtype=torch.int64)
    if s_k_local > 1:
        starts[1:] = torch.cumsum(counts[:-1], dim=0, dtype=torch.int64)

    qc = q_global.contiguous()
    kc, vc = k_local.contiguous(), v_local.contiguous()
    doc = do_global.contiguous()
    lsec = lse_global.to(torch.float32).contiguous()
    dc = delta_global.to(torch.float32).contiguous()
    with torch.cuda.device(dev):
        _hy41_cp_sparse_bwd_dkv_canonical_kernel[(s_k_local, h_size)](
            qc,
            kc,
            vc,
            doc,
            lsec,
            dc,
            q_list,
            starts,
            counts,
            dk,
            dv,
            s_k_local,
            h_size,
            qc.stride(0),
            qc.stride(1),
            qc.stride(2),
            kc.stride(0),
            kc.stride(1),
            kc.stride(2),
            vc.stride(0),
            vc.stride(1),
            vc.stride(2),
            doc.stride(0),
            doc.stride(1),
            doc.stride(2),
            lsec.stride(0),
            lsec.stride(1),
            dk.stride(0),
            dk.stride(1),
            dk.stride(2),
            dv.stride(0),
            dv.stride(1),
            dv.stride(2),
            float(scale),
            D_QK=int(d_qk),
            D_V=int(d_v),
            BLOCK_D_QK=block_d_qk,
            BLOCK_D_V=block_d_v,
            BLOCK_Q=32,
            OUT_BF16=(k_local.dtype == torch.bfloat16),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return dk, dv


def cp_indexpool_compress_triton(
    k_all: Tensor,
    group_token_starts: Tensor,
    value_proj_w: Tensor,
    gate_proj_w: Tensor,
    position_bias: Tensor,
    norm_weight: Tensor,
    *,
    eps: float = 1e-5,
    validate_starts: bool = True,
) -> Tensor:
    """Pinned-tile deterministic FP32 4-token gated IndexPool key compression."""
    _require_triton()
    eps_val = _require_positive_finite_eps(eps)
    _require_cuda(k_all, "k_all")
    if k_all.ndim != 2:
        raise ValueError(f"k_all must be 2D (S, D_idx), got {tuple(k_all.shape)}")
    if group_token_starts.ndim != 1:
        raise ValueError(
            f"group_token_starts must be 1D (G,), got {tuple(group_token_starts.shape)}"
        )
    _require_index_dtype(group_token_starts, "group_token_starts")
    s_k = int(k_all.shape[0])
    g_count = int(group_token_starts.shape[0])
    d_idx = int(k_all.shape[-1])
    dev = k_all.device
    if value_proj_w.shape != (d_idx, d_idx):
        raise ValueError(
            f"value_proj_w must have shape ({d_idx}, {d_idx}), got {tuple(value_proj_w.shape)}"
        )
    if gate_proj_w.shape != (d_idx, d_idx):
        raise ValueError(
            f"gate_proj_w must have shape ({d_idx}, {d_idx}), got {tuple(gate_proj_w.shape)}"
        )
    if position_bias.shape != (4, d_idx):
        raise ValueError(
            f"position_bias must have shape (4, {d_idx}), got {tuple(position_bias.shape)}"
        )
    if norm_weight.shape != (d_idx,):
        raise ValueError(f"norm_weight must have shape ({d_idx},), got {tuple(norm_weight.shape)}")
    _require_same_device(
        dev,
        ("group_token_starts", group_token_starts),
        ("value_proj_w", value_proj_w),
        ("gate_proj_w", gate_proj_w),
        ("position_bias", position_bias),
        ("norm_weight", norm_weight),
    )
    if g_count > 0:
        if s_k < 4:
            raise ValueError(
                f"k_all must have at least 4 rows when g_count={g_count} > 0, got {s_k}"
            )
        if validate_starts:
            lo = int(group_token_starts.min().item())
            hi = int(group_token_starts.max().item())
            if lo < 0 or hi > s_k - 4:
                raise ValueError(
                    f"group_token_starts must be in [0, {s_k - 4}], got min={lo}, max={hi}"
                )
    out = torch.empty((g_count, d_idx), device=dev, dtype=torch.float32)
    if g_count == 0 or d_idx == 0:
        return out
    kc = k_all.contiguous()
    gs = group_token_starts.to(torch.int64).contiguous()
    vpw = value_proj_w.to(torch.float32).contiguous()
    gpw = gate_proj_w.to(torch.float32).contiguous()
    pb = position_bias.to(torch.float32).contiguous()
    nw = norm_weight.to(torch.float32).contiguous()
    with torch.cuda.device(dev):
        _hy41_cp_indexpool_compress_kernel[(g_count,)](
            kc,
            gs,
            vpw,
            gpw,
            pb,
            nw,
            out,
            g_count,
            d_idx,
            kc.stride(0),
            kc.stride(1),
            vpw.stride(0),
            vpw.stride(1),
            gpw.stride(0),
            gpw.stride(1),
            pb.stride(0),
            pb.stride(1),
            out.stride(0),
            out.stride(1),
            eps_val,
            BLOCK_O=32,
            BLOCK_K=32,
            num_warps=2,
            enable_fp_fusion=False,
        )
    return out


def cp_indexpool_score_triton(
    q_idx_local: Tensor,
    q_weights_local: Tensor,
    group_keys_global: Tensor,
) -> Tensor:
    """Pinned-tile deterministic FP32 multi-head ReLU-weighted indexer scoring."""
    _require_triton()
    _require_cuda(q_idx_local, "q_idx_local")
    if q_idx_local.ndim != 3:
        raise ValueError(
            f"q_idx_local must be 3D (S_q, H_idx, D_idx), got {tuple(q_idx_local.shape)}"
        )
    s_q, h_idx, d_idx = q_idx_local.shape
    dev = q_idx_local.device
    if q_weights_local.shape != (s_q, h_idx):
        raise ValueError(
            f"q_weights_local must have shape ({s_q}, {h_idx}), got {tuple(q_weights_local.shape)}"
        )
    if group_keys_global.ndim != 2 or group_keys_global.shape[1] != d_idx:
        raise ValueError(
            f"group_keys_global must have shape (G, {d_idx}), got {tuple(group_keys_global.shape)}"
        )
    _require_same_device(
        dev,
        ("q_weights_local", q_weights_local),
        ("group_keys_global", group_keys_global),
    )
    g_count = int(group_keys_global.shape[0])
    scores = torch.empty((s_q, g_count), device=dev, dtype=torch.float32)
    if s_q == 0 or g_count == 0:
        return scores
    qc = q_idx_local.contiguous()
    qwc = q_weights_local.to(torch.float32).contiguous()
    gkc = group_keys_global.to(torch.float32).contiguous()
    block_g = 32
    num_g_tiles = triton.cdiv(g_count, block_g)
    _check_grid_y(num_g_tiles, "num_g_tiles")
    with torch.cuda.device(dev):
        _hy41_cp_indexpool_score_kernel[(s_q, num_g_tiles)](
            qc,
            qwc,
            gkc,
            scores,
            s_q,
            g_count,
            h_idx,
            d_idx,
            num_g_tiles,
            qc.stride(0),
            qc.stride(1),
            qc.stride(2),
            qwc.stride(0),
            qwc.stride(1),
            gkc.stride(0),
            gkc.stride(1),
            scores.stride(0),
            scores.stride(1),
            BLOCK_G=block_g,
            BLOCK_D=32,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return scores


__all__ = [
    "CONTRACT",
    "CP_DSINK_KERNEL_ID",
    "CP_INDEXPOOL_COMPRESS_KERNEL_ID",
    "CP_INDEXPOOL_SCORE_KERNEL_ID",
    "CP_SPARSE_BWD_DQ_KERNEL_ID",
    "CP_SPARSE_FWD_KERNEL_ID",
    "CP_SWA_BWD_DKV_KERNEL_ID",
    "CP_SWA_BWD_DQ_KERNEL_ID",
    "CP_SWA_FWD_KERNEL_ID",
    "_TRITON_AVAILABLE",
    "cp_bwd_prep_triton",
    "cp_dsink_reduce_triton",
    "cp_indexpool_compress_triton",
    "cp_indexpool_score_triton",
    "cp_sparse_bwd_dkv_canonical_triton",
    "cp_sparse_bwd_dq_triton",
    "cp_sparse_fwd_triton",
    "cp_swa_bwd_dkv_triton",
    "cp_swa_bwd_dq_triton",
    "cp_swa_fwd_triton",
]
