# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic Triton kernels for Hy4.1-flash Gated MLA core (RFC #1408 item 10).

Provides pinned-tile, atomic-free, batch-invariant kernels (``enable_fp_fusion=False``):
1. Interleaved MRoPE ``[12, 10, 10]`` forward & inverse-rotation backward in FP32
   using precise ``libdevice.cos`` / ``libdevice.sin`` (paired ``(2i, 2i+1)`` rotation
   matching ``HYV4FlashRotaryEmbedding`` + ``apply_rotary_pos_emb``).
2. Causal Attention with FP32 ``learnable_sink_param`` in the softmax denominator
   ONLY (never added to the value numerator), supporting arbitrary optional causal
   window size (``WINDOW_SIZE = -1`` for full causal) and exact atomic-free backward
   for ``dQ``, ``dK``, ``dV``, and ``d_sink``.
3. Elementwise sigmoid gate multiply ``attn_out * sigmoid(gate)`` forward & backward
   using precise ``libdevice.exp``.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    libdevice = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

CONTRACT = "hy41-gated-mla-triton-v1"
MROPE_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.gated_mla._hy41_interleaved_mrope_kernel"
)
ATTN_FWD_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.gated_mla._hy41_sink_attn_fwd_kernel"
)
ATTN_BWD_DQ_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.gated_mla._hy41_sink_attn_bwd_dq_kernel"
)
ATTN_BWD_DKV_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.gated_mla._hy41_sink_attn_bwd_dkv_kernel"
)
ATTN_BWD_DSINK_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.gated_mla._hy41_sink_attn_bwd_dsink_kernel"
)
GATE_MUL_FWD_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.gated_mla._hy41_sigmoid_gate_mul_fwd_kernel"
)
GATE_MUL_BWD_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.gated_mla._hy41_sigmoid_gate_mul_bwd_kernel"
)


if _TRITON_AVAILABLE:

    @triton.jit
    def _hy41_interleaved_mrope_kernel(
        x_ptr,
        cos_ptr,
        sin_ptr,
        out_ptr,
        B,
        H,
        S,
        stride_xb,
        stride_xh,
        stride_xs,
        stride_xd,
        stride_cb,
        stride_cs,
        stride_cd,
        stride_ob,
        stride_oh,
        stride_os,
        stride_od,
        HALF_D: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        INVERSE: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        s = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        b = bh // H
        h = bh - b * H
        if b >= B or s >= S:
            return
        i = tl.arange(0, BLOCK_HALF).to(tl.int64)
        mask = i < HALF_D
        x_base = b * stride_xb + h * stride_xh + s * stride_xs
        o_base = b * stride_ob + h * stride_oh + s * stride_os
        c_base = b * stride_cb + s * stride_cs

        even = tl.load(x_ptr + x_base + (2 * i) * stride_xd, mask=mask, other=0.0).to(tl.float32)
        odd = tl.load(x_ptr + x_base + (2 * i + 1) * stride_xd, mask=mask, other=0.0).to(tl.float32)
        c = tl.load(cos_ptr + c_base + i * stride_cd, mask=mask, other=1.0).to(tl.float32)
        sn = tl.load(sin_ptr + c_base + i * stride_cd, mask=mask, other=0.0).to(tl.float32)

        if INVERSE:
            out_even = even * c + odd * sn
            out_odd = odd * c - even * sn
        else:
            out_even = even * c - odd * sn
            out_odd = odd * c + even * sn

        if OUT_BF16:
            out_even = out_even.to(tl.bfloat16)
            out_odd = out_odd.to(tl.bfloat16)
        tl.store(out_ptr + o_base + (2 * i) * stride_od, out_even, mask=mask)
        tl.store(out_ptr + o_base + (2 * i + 1) * stride_od, out_odd, mask=mask)

    @triton.jit
    def _hy41_sink_attn_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        sink_ptr,
        out_ptr,
        lse_ptr,
        B,
        H,
        S_Q,
        S_K,
        stride_qb,
        stride_qh,
        stride_qs,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vs,
        stride_vd,
        stride_ob,
        stride_oh,
        stride_os,
        stride_od,
        stride_lb,
        stride_lh,
        stride_ls,
        scale,
        q_offset,
        WINDOW_SIZE: tl.constexpr,
        D_QK: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        b = bh // H
        h = bh - b * H
        if b >= B:
            return

        q_row0 = pid_m * BLOCK_M
        om_local = tl.arange(0, BLOCK_M)
        om = q_row0 + om_local
        m_mask = om < S_Q
        q_pos = om + q_offset
        d_qk = tl.arange(0, D_QK)
        d_v = tl.arange(0, D_V)

        q = tl.load(
            (q_ptr + b * stride_qb + h * stride_qh + q_row0 * stride_qs)
            + om_local[:, None] * stride_qs
            + d_qk[None, :] * stride_qd,
            mask=m_mask[:, None],
            other=0.0,
        )

        # Initialize online softmax with FP32 learnable_sink_param in denominator ONLY.
        # Even if a query sees zero valid keys, m = sink_h, l = 1.0, acc = 0.0 -> out = 0, finite!
        sink_h = tl.load(sink_ptr + h).to(tl.float32)
        m_i = tl.full((BLOCK_M,), sink_h, dtype=tl.float32)
        l_i = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D_V), dtype=tl.float32)

        q_max = q_row0 + BLOCK_M - 1 + q_offset
        k_end = tl.minimum(S_K.to(tl.int64), q_max + 1)
        if WINDOW_SIZE > 0:
            q_min = q_row0 + q_offset
            k_start = tl.maximum(tl.full((), 0, tl.int64), q_min - (WINDOW_SIZE - 1))
            k_start = (k_start // BLOCK_N) * BLOCK_N
        else:
            k_start = tl.full((), 0, tl.int64)

        on_local = tl.arange(0, BLOCK_N)
        k_tile_offs = on_local[:, None] * stride_ks + d_qk[None, :] * stride_kd
        v_tile_offs = on_local[:, None] * stride_vs + d_v[None, :] * stride_vd
        k_base = k_ptr + b * stride_kb + h * stride_kh + k_start * stride_ks
        v_base = v_ptr + b * stride_vb + h * stride_vh + k_start * stride_vs
        k_step = tl.full((), BLOCK_N, tl.int64) * stride_ks
        v_step = tl.full((), BLOCK_N, tl.int64) * stride_vs
        neg_inf = float("-inf")

        for k0 in range(k_start, k_end, BLOCK_N):
            on = k0 + on_local
            n_mask = on < S_K
            k = tl.load(k_base + k_tile_offs, mask=n_mask[:, None], other=0.0)
            v = tl.load(v_base + v_tile_offs, mask=n_mask[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
            valid = m_mask[:, None] & n_mask[None, :] & (on[None, :] <= q_pos[:, None])
            if WINDOW_SIZE > 0:
                valid = valid & (on[None, :] >= (q_pos[:, None] - (WINDOW_SIZE - 1)))
            qk = tl.where(valid, qk, neg_inf)

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = libdevice.exp(m_i - m_new)
            p = tl.where(valid, libdevice.exp(qk - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
            m_i = m_new
            k_base = k_base + k_step
            v_base = v_base + v_step

        out = acc / l_i[:, None]
        lse = m_i + libdevice.log(l_i)
        out_store = out.to(tl.bfloat16) if OUT_BF16 else out
        tl.store(
            (out_ptr + b * stride_ob + h * stride_oh + q_row0 * stride_os)
            + om_local[:, None] * stride_os
            + d_v[None, :] * stride_od,
            out_store,
            mask=m_mask[:, None],
        )
        tl.store(
            (lse_ptr + b * stride_lb + h * stride_lh + q_row0 * stride_ls) + om_local * stride_ls,
            lse,
            mask=m_mask,
        )

    @triton.jit
    def _hy41_sink_attn_bwd_prep_kernel(
        o_ptr,
        do_ptr,
        lse_ptr,
        sink_ptr,
        delta_ptr,
        dsink_tok_ptr,
        B,
        H,
        S_Q,
        stride_ob,
        stride_oh,
        stride_os,
        stride_od,
        stride_dob,
        stride_doh,
        stride_dos,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_ls,
        D_V: tl.constexpr,
    ):
        s = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        b = bh // H
        h = bh - b * H
        if b >= B or s >= S_Q:
            return
        d_v = tl.arange(0, D_V).to(tl.int64)
        o = tl.load(o_ptr + b * stride_ob + h * stride_oh + s * stride_os + d_v * stride_od).to(
            tl.float32
        )
        do = tl.load(
            do_ptr + b * stride_dob + h * stride_doh + s * stride_dos + d_v * stride_dod
        ).to(tl.float32)
        delta = tl.sum(o * do, axis=0)
        lse = tl.load(lse_ptr + b * stride_lb + h * stride_lh + s * stride_ls).to(tl.float32)
        sink_h = tl.load(sink_ptr + h).to(tl.float32)
        p_sink = libdevice.exp(sink_h - lse)
        idx = (b * H + h) * S_Q + s
        tl.store(delta_ptr + idx, delta)
        tl.store(dsink_tok_ptr + idx, -p_sink * delta)

    @triton.jit
    def _hy41_sink_attn_bwd_dsink_kernel(
        dsink_tok_ptr,
        dsink_ptr,
        B,
        H,
        S_Q,
    ):
        h = tl.program_id(0).to(tl.int64)
        if h >= H:
            return
        acc = 0.0
        for b in range(B):
            base = (b * H + h) * S_Q
            for s in range(S_Q):
                acc = acc + tl.load(dsink_tok_ptr + base + s).to(tl.float32)
        tl.store(dsink_ptr + h, acc)

    @triton.jit
    def _hy41_sink_attn_bwd_dq_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        dq_ptr,
        B,
        H,
        S_Q,
        S_K,
        stride_qb,
        stride_qh,
        stride_qs,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vs,
        stride_vd,
        stride_dob,
        stride_doh,
        stride_dos,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_ls,
        stride_dqb,
        stride_dqh,
        stride_dqs,
        stride_dqd,
        scale,
        q_offset,
        WINDOW_SIZE: tl.constexpr,
        D_QK: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        b = bh // H
        h = bh - b * H
        if b >= B:
            return
        q_row0 = pid_m * BLOCK_M
        om_local = tl.arange(0, BLOCK_M)
        om = q_row0 + om_local
        m_mask = om < S_Q
        q_pos = om + q_offset
        d_qk = tl.arange(0, D_QK)
        d_v = tl.arange(0, D_V)

        q = tl.load(
            (q_ptr + b * stride_qb + h * stride_qh + q_row0 * stride_qs)
            + om_local[:, None] * stride_qs
            + d_qk[None, :] * stride_qd,
            mask=m_mask[:, None],
            other=0.0,
        )
        do = tl.load(
            (do_ptr + b * stride_dob + h * stride_doh + q_row0 * stride_dos)
            + om_local[:, None] * stride_dos
            + d_v[None, :] * stride_dod,
            mask=m_mask[:, None],
            other=0.0,
        )
        lse = tl.load(
            (lse_ptr + b * stride_lb + h * stride_lh + q_row0 * stride_ls) + om_local * stride_ls,
            mask=m_mask,
            other=0.0,
        ).to(tl.float32)
        delta = tl.load(
            (delta_ptr + bh * S_Q + q_row0) + om_local,
            mask=m_mask,
            other=0.0,
        ).to(tl.float32)

        dq = tl.zeros((BLOCK_M, D_QK), dtype=tl.float32)
        q_max = q_row0 + BLOCK_M - 1 + q_offset
        k_end = tl.minimum(S_K.to(tl.int64), q_max + 1)
        if WINDOW_SIZE > 0:
            q_min = q_row0 + q_offset
            k_start = tl.maximum(tl.full((), 0, tl.int64), q_min - (WINDOW_SIZE - 1))
            k_start = (k_start // BLOCK_N) * BLOCK_N
        else:
            k_start = tl.full((), 0, tl.int64)

        on_local = tl.arange(0, BLOCK_N)
        k_tile_offs = on_local[:, None] * stride_ks + d_qk[None, :] * stride_kd
        v_tile_offs = on_local[:, None] * stride_vs + d_v[None, :] * stride_vd
        k_base = k_ptr + b * stride_kb + h * stride_kh + k_start * stride_ks
        v_base = v_ptr + b * stride_vb + h * stride_vh + k_start * stride_vs
        k_step = tl.full((), BLOCK_N, tl.int64) * stride_ks
        v_step = tl.full((), BLOCK_N, tl.int64) * stride_vs

        for k0 in range(k_start, k_end, BLOCK_N):
            on = k0 + on_local
            n_mask = on < S_K
            k = tl.load(k_base + k_tile_offs, mask=n_mask[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
            valid = m_mask[:, None] & n_mask[None, :] & (on[None, :] <= q_pos[:, None])
            if WINDOW_SIZE > 0:
                valid = valid & (on[None, :] >= (q_pos[:, None] - (WINDOW_SIZE - 1)))
            p = tl.where(valid, libdevice.exp(qk - lse[:, None]), 0.0)
            v = tl.load(v_base + v_tile_offs, mask=n_mask[:, None], other=0.0)
            dp = tl.dot(do, tl.trans(v), input_precision="ieee")
            ds = p * (dp - delta[:, None]) * scale
            dq = dq + tl.dot(ds, k, input_precision="ieee")
            k_base = k_base + k_step
            v_base = v_base + v_step

        dq_out = dq.to(tl.bfloat16) if OUT_BF16 else dq
        tl.store(
            (dq_ptr + b * stride_dqb + h * stride_dqh + q_row0 * stride_dqs)
            + om_local[:, None] * stride_dqs
            + d_qk[None, :] * stride_dqd,
            dq_out,
            mask=m_mask[:, None],
        )

    @triton.jit
    def _hy41_sink_attn_bwd_dkv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        dk_ptr,
        dv_ptr,
        B,
        H,
        S_Q,
        S_K,
        stride_qb,
        stride_qh,
        stride_qs,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vs,
        stride_vd,
        stride_dob,
        stride_doh,
        stride_dos,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_ls,
        stride_dkb,
        stride_dkh,
        stride_dks,
        stride_dkd,
        stride_dvb,
        stride_dvh,
        stride_dvs,
        stride_dvd,
        scale,
        q_offset,
        WINDOW_SIZE: tl.constexpr,
        D_QK: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        b = bh // H
        h = bh - b * H
        if b >= B:
            return
        k_row0 = pid_n * BLOCK_N
        on_local = tl.arange(0, BLOCK_N)
        on = k_row0 + on_local
        n_mask = on < S_K
        d_qk = tl.arange(0, D_QK)
        d_v = tl.arange(0, D_V)

        k = tl.load(
            (k_ptr + b * stride_kb + h * stride_kh + k_row0 * stride_ks)
            + on_local[:, None] * stride_ks
            + d_qk[None, :] * stride_kd,
            mask=n_mask[:, None],
            other=0.0,
        )
        v = tl.load(
            (v_ptr + b * stride_vb + h * stride_vh + k_row0 * stride_vs)
            + on_local[:, None] * stride_vs
            + d_v[None, :] * stride_vd,
            mask=n_mask[:, None],
            other=0.0,
        )

        dk = tl.zeros((BLOCK_N, D_QK), dtype=tl.float32)
        dv = tl.zeros((BLOCK_N, D_V), dtype=tl.float32)

        k_min = k_row0
        k_max = k_min + BLOCK_N - 1
        q_start = tl.maximum(tl.full((), 0, tl.int64), k_min - q_offset)
        q_start = (q_start // BLOCK_M) * BLOCK_M
        if WINDOW_SIZE > 0:
            q_end = tl.minimum(S_Q.to(tl.int64), k_max + WINDOW_SIZE - q_offset)
        else:
            q_end = S_Q.to(tl.int64)

        om_local = tl.arange(0, BLOCK_M)
        q_tile_offs = om_local[:, None] * stride_qs + d_qk[None, :] * stride_qd
        do_tile_offs = om_local[:, None] * stride_dos + d_v[None, :] * stride_dod
        q_base = q_ptr + b * stride_qb + h * stride_qh + q_start * stride_qs
        do_base = do_ptr + b * stride_dob + h * stride_doh + q_start * stride_dos
        lse_base = lse_ptr + b * stride_lb + h * stride_lh + q_start * stride_ls
        delta_base = delta_ptr + bh * S_Q + q_start
        q_step = tl.full((), BLOCK_M, tl.int64) * stride_qs
        do_step = tl.full((), BLOCK_M, tl.int64) * stride_dos
        lse_step = tl.full((), BLOCK_M, tl.int64) * stride_ls

        for m0 in range(q_start, q_end, BLOCK_M):
            om = m0 + om_local
            m_mask = om < S_Q
            q_pos = om + q_offset
            q = tl.load(q_base + q_tile_offs, mask=m_mask[:, None], other=0.0)
            do = tl.load(do_base + do_tile_offs, mask=m_mask[:, None], other=0.0)
            lse = tl.load(lse_base + om_local * stride_ls, mask=m_mask, other=0.0).to(tl.float32)
            delta = tl.load(delta_base + om_local, mask=m_mask, other=0.0).to(tl.float32)

            qk = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
            valid = m_mask[:, None] & n_mask[None, :] & (on[None, :] <= q_pos[:, None])
            if WINDOW_SIZE > 0:
                valid = valid & (on[None, :] >= (q_pos[:, None] - (WINDOW_SIZE - 1)))
            p = tl.where(valid, libdevice.exp(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision="ieee")
            dv = dv + tl.dot(tl.trans(p), do, input_precision="ieee")
            ds = p * (dp - delta[:, None]) * scale
            dk = dk + tl.dot(tl.trans(ds), q, input_precision="ieee")
            q_base = q_base + q_step
            do_base = do_base + do_step
            lse_base = lse_base + lse_step
            delta_base = delta_base + BLOCK_M

        dk_out = dk.to(tl.bfloat16) if OUT_BF16 else dk
        dv_out = dv.to(tl.bfloat16) if OUT_BF16 else dv
        tl.store(
            (dk_ptr + b * stride_dkb + h * stride_dkh + k_row0 * stride_dks)
            + on_local[:, None] * stride_dks
            + d_qk[None, :] * stride_dkd,
            dk_out,
            mask=n_mask[:, None],
        )
        tl.store(
            (dv_ptr + b * stride_dvb + h * stride_dvh + k_row0 * stride_dvs)
            + on_local[:, None] * stride_dvs
            + d_v[None, :] * stride_dvd,
            dv_out,
            mask=n_mask[:, None],
        )

    @triton.jit
    def _hy41_sigmoid_gate_mul_fwd_kernel(
        x_ptr,
        g_ptr,
        out_ptr,
        numel,
        OUT_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gv = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        pos = 1.0 / (1.0 + libdevice.exp(-gv))
        eg = libdevice.exp(gv)
        s = tl.where(gv >= 0.0, pos, eg / (1.0 + eg))
        y = xv * s
        out = y.to(tl.bfloat16) if OUT_BF16 else y
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _hy41_sigmoid_gate_mul_bwd_kernel(
        x_ptr,
        g_ptr,
        dy_ptr,
        dx_ptr,
        dg_ptr,
        numel,
        NEED_X: tl.constexpr,
        NEED_G: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gv = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dyv = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        pos = 1.0 / (1.0 + libdevice.exp(-gv))
        eg = libdevice.exp(gv)
        s = tl.where(gv >= 0.0, pos, eg / (1.0 + eg))
        if NEED_X:
            dx = dyv * s
            tl.store(dx_ptr + offs, dx.to(tl.bfloat16) if OUT_BF16 else dx, mask=mask)
        if NEED_G:
            dg = dyv * xv * s * (1.0 - s)
            tl.store(dg_ptr + offs, dg.to(tl.bfloat16) if OUT_BF16 else dg, mask=mask)


_MAX_CUDA_GRID_Y = 65535


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is required for Hy4.1-flash Gated MLA kernels")


def _check_grid_y(grid_y: int, label: str) -> None:
    if grid_y > _MAX_CUDA_GRID_Y:
        raise ValueError(f"{label}={grid_y} exceeds CUDA gridDim.y limit ({_MAX_CUDA_GRID_Y})")


def interleaved_mrope_triton(
    x: Tensor,
    cos_half: Tensor,
    sin_half: Tensor,
    *,
    inverse: bool = False,
) -> Tensor:
    """Apply interleaved paired rotation ``(2i, 2i+1)`` in FP32 to ``[B, H, S, D]``."""
    _require_triton()
    b_size, h_size, s_len, d_rope = x.shape
    _check_grid_y(b_size * h_size, "b_size * h_size")
    half_d = d_rope // 2
    xc = x.contiguous()
    cc = cos_half.to(torch.float32).contiguous()
    sc = sin_half.to(torch.float32).contiguous()
    out = torch.empty_like(xc)
    if b_size == 0 or h_size == 0 or s_len == 0:
        return out
    block_half = triton.next_power_of_2(half_d)
    grid = (s_len, b_size * h_size)
    with torch.cuda.device(xc.device):
        _hy41_interleaved_mrope_kernel[grid](
            xc,
            cc,
            sc,
            out,
            b_size,
            h_size,
            s_len,
            xc.stride(0),
            xc.stride(1),
            xc.stride(2),
            xc.stride(3),
            cc.stride(0),
            cc.stride(1),
            cc.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            HALF_D=half_d,
            BLOCK_HALF=block_half,
            INVERSE=bool(inverse),
            OUT_BF16=(xc.dtype == torch.bfloat16),
            num_warps=2,
            enable_fp_fusion=False,
        )
    return out


def sink_attention_forward_triton(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sinks: Tensor,
    *,
    scale: float,
    window_size: int = -1,
    q_offset: int = 0,
) -> tuple[Tensor, Tensor]:
    """Deterministic causal/windowed attention with FP32 learnable sink (denominator only)."""
    _require_triton()
    b_size, h_size, s_q, d_qk = q.shape
    _, _, s_k, d_v = v.shape
    _check_grid_y(b_size * h_size, "b_size * h_size")
    out = torch.empty((b_size, h_size, s_q, d_v), device=q.device, dtype=q.dtype)
    lse = torch.empty((b_size, h_size, s_q), device=q.device, dtype=torch.float32)
    if b_size == 0 or h_size == 0 or s_q == 0:
        return out, lse
    # Pre-cast Q/K/V to FP32 on host so every tl.dot(..., input_precision="ieee")
    # receives native FP32 operands (avoids SM100 + Triton 3.7.1 in-kernel BF16->FP32
    # lowering to TF32 tensor cores while preserving q.dtype on output).
    qc = q.to(torch.float32).contiguous()
    kc = k.to(torch.float32).contiguous()
    vc = v.to(torch.float32).contiguous()
    sc = sinks.to(torch.float32).contiguous()
    block_m, block_n = 16, 16
    grid = (triton.cdiv(s_q, block_m), b_size * h_size)
    with torch.cuda.device(q.device):
        _hy41_sink_attn_fwd_kernel[grid](
            qc,
            kc,
            vc,
            sc,
            out,
            lse,
            b_size,
            h_size,
            s_q,
            s_k,
            qc.stride(0),
            qc.stride(1),
            qc.stride(2),
            qc.stride(3),
            kc.stride(0),
            kc.stride(1),
            kc.stride(2),
            kc.stride(3),
            vc.stride(0),
            vc.stride(1),
            vc.stride(2),
            vc.stride(3),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            float(scale),
            int(q_offset),
            WINDOW_SIZE=int(window_size),
            D_QK=int(d_qk),
            D_V=int(d_v),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            OUT_BF16=(q.dtype == torch.bfloat16),
            num_warps=4,
            num_stages=2,
            enable_fp_fusion=False,
        )
    return out, lse


def sink_attention_backward_triton(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sinks: Tensor,
    out: Tensor,
    lse: Tensor,
    grad_out: Tensor,
    *,
    scale: float,
    window_size: int = -1,
    q_offset: int = 0,
    need_dq: bool = True,
    need_dkv: bool = True,
    need_dsink: bool = True,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    """Deterministic atomic-free backward for ``dQ``, ``dK``, ``dV``, and ``d_sink``."""
    _require_triton()
    b_size, h_size, s_q, d_qk = q.shape
    _, _, s_k, d_v = v.shape
    _check_grid_y(b_size * h_size, "b_size * h_size")
    # Pre-cast Q/K/V/dO to FP32 on host so every tl.dot(..., input_precision="ieee")
    # receives native FP32 operands; allocate dQ/dK/dV in input dtypes.
    qc = q.to(torch.float32).contiguous()
    kc = k.to(torch.float32).contiguous()
    vc = v.to(torch.float32).contiguous()
    oc = out.contiguous()
    doc = grad_out.to(torch.float32).contiguous()
    lsec = lse.to(torch.float32).contiguous()
    sc = sinks.to(torch.float32).contiguous()

    delta = torch.empty((b_size * h_size, s_q), device=q.device, dtype=torch.float32)
    dsink_tok = torch.empty((b_size * h_size, s_q), device=q.device, dtype=torch.float32)
    if b_size > 0 and h_size > 0 and s_q > 0:
        with torch.cuda.device(q.device):
            _hy41_sink_attn_bwd_prep_kernel[(s_q, b_size * h_size)](
                oc,
                doc,
                lsec,
                sc,
                delta,
                dsink_tok,
                b_size,
                h_size,
                s_q,
                oc.stride(0),
                oc.stride(1),
                oc.stride(2),
                oc.stride(3),
                doc.stride(0),
                doc.stride(1),
                doc.stride(2),
                doc.stride(3),
                lsec.stride(0),
                lsec.stride(1),
                lsec.stride(2),
                D_V=int(d_v),
                num_warps=4,
                enable_fp_fusion=False,
            )

    dq = dk = dv = dsink = None
    block_m, block_n = 16, 16

    if need_dsink:
        dsink = torch.zeros((h_size,), device=q.device, dtype=torch.float32)
        if b_size > 0 and h_size > 0 and s_q > 0:
            with torch.cuda.device(q.device):
                _hy41_sink_attn_bwd_dsink_kernel[(h_size,)](
                    dsink_tok, dsink, b_size, h_size, s_q, num_warps=1, enable_fp_fusion=False
                )

    if need_dq:
        dq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        if b_size > 0 and h_size > 0 and s_q > 0:
            with torch.cuda.device(q.device):
                _hy41_sink_attn_bwd_dq_kernel[(triton.cdiv(s_q, block_m), b_size * h_size)](
                    qc,
                    kc,
                    vc,
                    doc,
                    lsec,
                    delta,
                    dq,
                    b_size,
                    h_size,
                    s_q,
                    s_k,
                    qc.stride(0),
                    qc.stride(1),
                    qc.stride(2),
                    qc.stride(3),
                    kc.stride(0),
                    kc.stride(1),
                    kc.stride(2),
                    kc.stride(3),
                    vc.stride(0),
                    vc.stride(1),
                    vc.stride(2),
                    vc.stride(3),
                    doc.stride(0),
                    doc.stride(1),
                    doc.stride(2),
                    doc.stride(3),
                    lsec.stride(0),
                    lsec.stride(1),
                    lsec.stride(2),
                    dq.stride(0),
                    dq.stride(1),
                    dq.stride(2),
                    dq.stride(3),
                    float(scale),
                    int(q_offset),
                    WINDOW_SIZE=int(window_size),
                    D_QK=int(d_qk),
                    D_V=int(d_v),
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    OUT_BF16=(q.dtype == torch.bfloat16),
                    num_warps=4,
                    num_stages=2,
                    enable_fp_fusion=False,
                )

    if need_dkv:
        dk = torch.empty(k.shape, device=k.device, dtype=k.dtype)
        dv = torch.empty(v.shape, device=v.device, dtype=v.dtype)
        if b_size > 0 and h_size > 0 and s_k > 0:
            if s_q == 0:
                dk.zero_()
                dv.zero_()
            else:
                with torch.cuda.device(q.device):
                    _hy41_sink_attn_bwd_dkv_kernel[(triton.cdiv(s_k, block_n), b_size * h_size)](
                        qc,
                        kc,
                        vc,
                        doc,
                        lsec,
                        delta,
                        dk,
                        dv,
                        b_size,
                        h_size,
                        s_q,
                        s_k,
                        qc.stride(0),
                        qc.stride(1),
                        qc.stride(2),
                        qc.stride(3),
                        kc.stride(0),
                        kc.stride(1),
                        kc.stride(2),
                        kc.stride(3),
                        vc.stride(0),
                        vc.stride(1),
                        vc.stride(2),
                        vc.stride(3),
                        doc.stride(0),
                        doc.stride(1),
                        doc.stride(2),
                        doc.stride(3),
                        lsec.stride(0),
                        lsec.stride(1),
                        lsec.stride(2),
                        dk.stride(0),
                        dk.stride(1),
                        dk.stride(2),
                        dk.stride(3),
                        dv.stride(0),
                        dv.stride(1),
                        dv.stride(2),
                        dv.stride(3),
                        float(scale),
                        int(q_offset),
                        WINDOW_SIZE=int(window_size),
                        D_QK=int(d_qk),
                        D_V=int(d_v),
                        BLOCK_M=block_m,
                        BLOCK_N=block_n,
                        OUT_BF16=(k.dtype == torch.bfloat16),
                        num_warps=4,
                        num_stages=1,
                        enable_fp_fusion=False,
                    )

    return dq, dk, dv, dsink


def sigmoid_gate_mul_forward_triton(x: Tensor, gate: Tensor) -> Tensor:
    """Deterministic elementwise ``x * sigmoid(gate)`` in FP32, single cast."""
    _require_triton()
    xc = x.contiguous()
    gc = gate.contiguous()
    out = torch.empty_like(xc)
    numel = xc.numel()
    if numel == 0:
        return out
    block = 1024
    with torch.cuda.device(xc.device):
        _hy41_sigmoid_gate_mul_fwd_kernel[(triton.cdiv(numel, block),)](
            xc,
            gc,
            out,
            numel,
            OUT_BF16=(xc.dtype == torch.bfloat16),
            BLOCK=block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def sigmoid_gate_mul_backward_triton(
    x: Tensor,
    gate: Tensor,
    grad_out: Tensor,
    *,
    need_x: bool,
    need_g: bool,
) -> tuple[Tensor | None, Tensor | None]:
    """Deterministic elementwise backward for ``x * sigmoid(gate)``."""
    _require_triton()
    xc = x.contiguous()
    gc = gate.contiguous()
    dyc = grad_out.contiguous()
    dx = torch.empty_like(xc) if need_x else None
    dg = torch.empty_like(gc) if need_g else None
    numel = xc.numel()
    if numel == 0 or not (need_x or need_g):
        return dx, dg
    dummy = torch.empty(1, device=xc.device, dtype=xc.dtype)
    block = 1024
    with torch.cuda.device(xc.device):
        _hy41_sigmoid_gate_mul_bwd_kernel[(triton.cdiv(numel, block),)](
            xc,
            gc,
            dyc,
            dx if dx is not None else dummy,
            dg if dg is not None else dummy,
            numel,
            NEED_X=bool(need_x),
            NEED_G=bool(need_g),
            OUT_BF16=(xc.dtype == torch.bfloat16),
            BLOCK=block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return dx, dg


__all__ = [
    "ATTN_BWD_DKV_KERNEL_ID",
    "ATTN_BWD_DQ_KERNEL_ID",
    "ATTN_BWD_DSINK_KERNEL_ID",
    "ATTN_FWD_KERNEL_ID",
    "CONTRACT",
    "GATE_MUL_BWD_KERNEL_ID",
    "GATE_MUL_FWD_KERNEL_ID",
    "MROPE_KERNEL_ID",
    "_TRITON_AVAILABLE",
    "interleaved_mrope_triton",
    "sigmoid_gate_mul_backward_triton",
    "sigmoid_gate_mul_forward_triton",
    "sink_attention_backward_triton",
    "sink_attention_forward_triton",
]
