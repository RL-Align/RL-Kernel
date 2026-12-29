# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic Triton kernels for Hy4.1-flash 512-token SWA Gated MLA + Sink (RFC #1408 item 14).

Guarantees **0-bit parity** across:
- full prefill,
- arbitrary chunked prefill,
- cached decode (including a 512-slot evicting ring-buffer KV cache), and
- packed multi-sample sequences (``[t - 511, t] ∩ sample_bounds``).

Each Triton program owns a single ``(query_token, head)`` (forward & ``dQ``) or
``(key_token, head)`` (``dK`` / ``dV``), anchoring its ``BLOCK_N = 32`` key-tile
boundaries strictly to sample-local logical position ``0`` (``k0_start = (k_lo // 32) * 32``).
Thus any logical query token ``q_pos`` executes the exact same instruction and
reduction sequence regardless of batch size, chunk size, sample packing, or
ring-buffer eviction, with zero ``atomicAdd`` and ``enable_fp_fusion=False``.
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

CONTRACT = "hy41-swa-512-mla-triton-v1"
SWA_FWD_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.swa_mla._hy41_swa_packed_fwd_kernel"
)
SWA_BWD_DQ_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.swa_mla._hy41_swa_packed_bwd_dq_kernel"
)
SWA_BWD_DKV_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.swa_mla._hy41_swa_packed_bwd_dkv_kernel"
)
SWA_BWD_DSINK_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.swa_mla._hy41_swa_packed_bwd_dsink_kernel"
)
SWA_GATE_FWD_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.swa_mla._hy41_swa_sigmoid_gate_fwd_kernel"
)
SWA_GATE_BWD_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.swa_mla._hy41_swa_sigmoid_gate_bwd_kernel"
)


if _TRITON_AVAILABLE:

    @triton.jit
    def _hy41_swa_packed_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        sink_ptr,
        q_seq_ids_ptr,
        q_logical_pos_ptr,
        k_seq_starts_ptr,
        k_seq_lens_ptr,
        out_ptr,
        lse_ptr,
        T_Q,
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
        stride_ot,
        stride_oh,
        stride_od,
        stride_lt,
        stride_lh,
        scale,
        WINDOW_SIZE: tl.constexpr,
        RING_CAP: tl.constexpr,
        D_QK: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        if q_idx >= T_Q or h >= H:
            return

        r = tl.load(q_seq_ids_ptr + q_idx).to(tl.int64)
        q_pos = tl.load(q_logical_pos_ptr + q_idx).to(tl.int64)
        k_base = tl.load(k_seq_starts_ptr + r).to(tl.int64)
        k_len = tl.load(k_seq_lens_ptr + r).to(tl.int64)

        d_qk = tl.arange(0, D_QK)
        d_v = tl.arange(0, D_V)
        q_vec = tl.load(q_ptr + q_idx * stride_qt + h * stride_qh + d_qk * stride_qd).to(tl.float32)

        # Initialize online softmax with FP32 learnable_sink_param in denominator ONLY.
        sink_h = tl.load(sink_ptr + h).to(tl.float32)
        m_i = sink_h
        l_i = 1.0
        acc = tl.zeros((D_V,), dtype=tl.float32)

        k_lo = tl.maximum(0, q_pos - (WINDOW_SIZE - 1))
        k_hi = tl.minimum(q_pos, k_len - 1)
        k0_start = (k_lo // BLOCK_N) * BLOCK_N
        on_base = tl.arange(0, BLOCK_N).to(tl.int64)
        k_head_ptr = k_ptr + h * stride_kh
        v_head_ptr = v_ptr + h * stride_vh
        neg_inf = float("-inf")

        for k0 in range(k0_start, k_hi + 1, BLOCK_N):
            on = k0 + on_base
            valid = (on >= k_lo) & (on <= k_hi)
            if RING_CAP > 0:
                phys_k = k_base + (on % RING_CAP)
            else:
                phys_k = k_base + on

            k_blk = tl.load(
                k_head_ptr + phys_k[:, None] * stride_kt + d_qk[None, :] * stride_kd,
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            qk = tl.sum(q_vec[None, :] * k_blk, axis=1) * scale
            qk = tl.where(valid, qk, neg_inf)

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = libdevice.exp(m_i - m_new)
            p = tl.where(valid, libdevice.exp(qk - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v_blk = tl.load(
                v_head_ptr + phys_k[:, None] * stride_vt + d_v[None, :] * stride_vd,
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
            m_i = m_new

        out = acc / l_i
        lse = m_i + libdevice.log(l_i)
        out_store = out.to(tl.bfloat16) if OUT_BF16 else out
        tl.store(out_ptr + q_idx * stride_ot + h * stride_oh + d_v * stride_od, out_store)
        tl.store(lse_ptr + q_idx * stride_lt + h * stride_lh, lse)

    @triton.jit
    def _hy41_swa_packed_bwd_prep_kernel(
        o_ptr,
        do_ptr,
        lse_ptr,
        sink_ptr,
        delta_ptr,
        dsink_tok_ptr,
        T_Q,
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
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        if q_idx >= T_Q or h >= H:
            return
        d_v = tl.arange(0, D_V).to(tl.int64)
        o = tl.load(o_ptr + q_idx * stride_ot + h * stride_oh + d_v * stride_od).to(tl.float32)
        do = tl.load(do_ptr + q_idx * stride_dot + h * stride_doh + d_v * stride_dod).to(tl.float32)
        delta = tl.sum(o * do, axis=0)
        lse = tl.load(lse_ptr + q_idx * stride_lt + h * stride_lh).to(tl.float32)
        sink_h = tl.load(sink_ptr + h).to(tl.float32)
        p_sink = libdevice.exp(sink_h - lse)
        idx = q_idx * H + h
        tl.store(delta_ptr + idx, delta)
        tl.store(dsink_tok_ptr + idx, -p_sink * delta)

    @triton.jit
    def _hy41_swa_packed_bwd_dsink_kernel(
        dsink_tok_ptr,
        dsink_ptr,
        T_Q,
        H,
    ):
        h = tl.program_id(0).to(tl.int64)
        if h >= H:
            return
        acc = 0.0
        for q_idx in range(T_Q):
            acc = acc + tl.load(dsink_tok_ptr + q_idx * H + h).to(tl.float32)
        tl.store(dsink_ptr + h, acc)

    @triton.jit
    def _hy41_swa_packed_bwd_dq_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        q_seq_ids_ptr,
        q_logical_pos_ptr,
        k_seq_starts_ptr,
        k_seq_lens_ptr,
        dq_ptr,
        T_Q,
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
        stride_dqt,
        stride_dqh,
        stride_dqd,
        scale,
        WINDOW_SIZE: tl.constexpr,
        D_QK: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        if q_idx >= T_Q or h >= H:
            return
        r = tl.load(q_seq_ids_ptr + q_idx).to(tl.int64)
        q_pos = tl.load(q_logical_pos_ptr + q_idx).to(tl.int64)
        k_base = tl.load(k_seq_starts_ptr + r).to(tl.int64)
        k_len = tl.load(k_seq_lens_ptr + r).to(tl.int64)

        d_qk = tl.arange(0, D_QK)
        d_v = tl.arange(0, D_V)
        q_vec = tl.load(q_ptr + q_idx * stride_qt + h * stride_qh + d_qk * stride_qd).to(tl.float32)
        do_vec = tl.load(do_ptr + q_idx * stride_dot + h * stride_doh + d_v * stride_dod).to(
            tl.float32
        )
        lse = tl.load(lse_ptr + q_idx * stride_lt + h * stride_lh).to(tl.float32)
        delta = tl.load(delta_ptr + q_idx * H + h).to(tl.float32)

        dq = tl.zeros((D_QK,), dtype=tl.float32)
        k_lo = tl.maximum(0, q_pos - (WINDOW_SIZE - 1))
        k_hi = tl.minimum(q_pos, k_len - 1)
        k0_start = (k_lo // BLOCK_N) * BLOCK_N
        on_base = tl.arange(0, BLOCK_N).to(tl.int64)
        k_head_ptr = k_ptr + h * stride_kh
        v_head_ptr = v_ptr + h * stride_vh

        for k0 in range(k0_start, k_hi + 1, BLOCK_N):
            on = k0 + on_base
            valid = (on >= k_lo) & (on <= k_hi)
            phys_k = k_base + on
            k_blk = tl.load(
                k_head_ptr + phys_k[:, None] * stride_kt + d_qk[None, :] * stride_kd,
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            qk = tl.sum(q_vec[None, :] * k_blk, axis=1) * scale
            p = tl.where(valid, libdevice.exp(qk - lse), 0.0)
            v_blk = tl.load(
                v_head_ptr + phys_k[:, None] * stride_vt + d_v[None, :] * stride_vd,
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            dp = tl.sum(do_vec[None, :] * v_blk, axis=1)
            ds = p * (dp - delta) * scale
            dq = dq + tl.sum(ds[:, None] * k_blk, axis=0)

        dq_store = dq.to(tl.bfloat16) if OUT_BF16 else dq
        tl.store(dq_ptr + q_idx * stride_dqt + h * stride_dqh + d_qk * stride_dqd, dq_store)

    @triton.jit
    def _hy41_swa_packed_bwd_dkv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        k_seq_ids_ptr,
        k_logical_pos_ptr,
        q_seq_starts_ptr,
        q_seq_lens_ptr,
        q_seq_offsets_ptr,
        dk_ptr,
        dv_ptr,
        T_K,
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
        WINDOW_SIZE: tl.constexpr,
        D_QK: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_M: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        k_idx = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        if k_idx >= T_K or h >= H:
            return
        r = tl.load(k_seq_ids_ptr + k_idx).to(tl.int64)
        k_pos = tl.load(k_logical_pos_ptr + k_idx).to(tl.int64)
        q_base = tl.load(q_seq_starts_ptr + r).to(tl.int64)
        q_len = tl.load(q_seq_lens_ptr + r).to(tl.int64)
        q_off = tl.load(q_seq_offsets_ptr + r).to(tl.int64)

        d_qk = tl.arange(0, D_QK).to(tl.int64)
        d_v = tl.arange(0, D_V).to(tl.int64)
        k_vec = tl.load(k_ptr + k_idx * stride_kt + h * stride_kh + d_qk * stride_kd).to(tl.float32)
        v_vec = tl.load(v_ptr + k_idx * stride_vt + h * stride_vh + d_v * stride_vd).to(tl.float32)

        dk = tl.zeros((D_QK,), dtype=tl.float32)
        dv = tl.zeros((D_V,), dtype=tl.float32)

        # Valid query logical positions attending to k_pos: [k_pos, k_pos + WINDOW_SIZE - 1]
        # intersected with [q_off, q_off + q_len - 1].
        q_lo = tl.maximum(q_off, k_pos)
        q_hi = tl.minimum(q_off + q_len - 1, k_pos + (WINDOW_SIZE - 1))
        om_base = tl.arange(0, BLOCK_M).to(tl.int64)

        for q0 in range(q_lo, q_hi + 1, BLOCK_M):
            oq_pos = q0 + om_base
            valid = (oq_pos >= q_lo) & (oq_pos <= q_hi)
            phys_q = q_base + (oq_pos - q_off)
            q_blk = tl.load(
                q_ptr + phys_q[:, None] * stride_qt + h * stride_qh + d_qk[None, :] * stride_qd,
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            do_blk = tl.load(
                do_ptr + phys_q[:, None] * stride_dot + h * stride_doh + d_v[None, :] * stride_dod,
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            lse = tl.load(lse_ptr + phys_q * stride_lt + h * stride_lh, mask=valid, other=0.0).to(
                tl.float32
            )
            delta = tl.load(delta_ptr + phys_q * H + h, mask=valid, other=0.0).to(tl.float32)

            qk = tl.sum(q_blk * k_vec[None, :], axis=1) * scale
            p = tl.where(valid, libdevice.exp(qk - lse), 0.0)
            dv = dv + tl.sum(p[:, None] * do_blk, axis=0)
            dp = tl.sum(do_blk * v_vec[None, :], axis=1)
            ds = p * (dp - delta) * scale
            dk = dk + tl.sum(ds[:, None] * q_blk, axis=0)

        dk_store = dk.to(tl.bfloat16) if OUT_BF16 else dk
        dv_store = dv.to(tl.bfloat16) if OUT_BF16 else dv
        tl.store(dk_ptr + k_idx * stride_dkt + h * stride_dkh + d_qk * stride_dkd, dk_store)
        tl.store(dv_ptr + k_idx * stride_dvt + h * stride_dvh + d_v * stride_dvd, dv_store)

    @triton.jit
    def _hy41_swa_sigmoid_gate_fwd_kernel(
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
        tl.store(out_ptr + offs, y.to(tl.bfloat16) if OUT_BF16 else y, mask=mask)

    @triton.jit
    def _hy41_swa_sigmoid_gate_bwd_kernel(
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
        raise RuntimeError("Triton is required for Hy4.1-flash SWA-512 MLA kernels")


def _check_grid_y(grid_y: int, label: str) -> None:
    if grid_y > _MAX_CUDA_GRID_Y:
        raise ValueError(f"{label}={grid_y} exceeds CUDA gridDim.y limit ({_MAX_CUDA_GRID_Y})")


def swa_packed_forward_triton(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sinks: Tensor,
    *,
    q_seq_ids: Tensor,
    q_logical_pos: Tensor,
    k_seq_starts: Tensor,
    k_seq_lens: Tensor,
    scale: float,
    window_size: int = 512,
    ring_capacity: int = 0,
) -> tuple[Tensor, Tensor]:
    """Deterministic packed/cached SWA + FP32 sink attention forward."""
    _require_triton()
    t_q, h_size, d_qk = q.shape
    _check_grid_y(h_size, "h_size")
    d_v = v.shape[2]
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    sc = sinks.to(torch.float32).contiguous()
    out = torch.empty((t_q, h_size, d_v), device=q.device, dtype=q.dtype)
    lse = torch.empty((t_q, h_size), device=q.device, dtype=torch.float32)
    if t_q == 0 or h_size == 0:
        return out, lse
    with torch.cuda.device(q.device):
        _hy41_swa_packed_fwd_kernel[(t_q, h_size)](
            qc,
            kc,
            vc,
            sc,
            q_seq_ids.to(torch.int32).contiguous(),
            q_logical_pos.to(torch.int32).contiguous(),
            k_seq_starts.to(torch.int32).contiguous(),
            k_seq_lens.to(torch.int32).contiguous(),
            out,
            lse,
            t_q,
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
            out.stride(0),
            out.stride(1),
            out.stride(2),
            lse.stride(0),
            lse.stride(1),
            float(scale),
            WINDOW_SIZE=int(window_size),
            RING_CAP=int(ring_capacity),
            D_QK=int(d_qk),
            D_V=int(d_v),
            BLOCK_N=32,
            OUT_BF16=(q.dtype == torch.bfloat16),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out, lse


def swa_packed_backward_triton(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sinks: Tensor,
    out: Tensor,
    lse: Tensor,
    grad_out: Tensor,
    *,
    q_seq_ids: Tensor,
    q_logical_pos: Tensor,
    k_seq_ids: Tensor,
    k_logical_pos: Tensor,
    q_seq_starts: Tensor,
    q_seq_lens: Tensor,
    q_seq_offsets: Tensor,
    k_seq_starts: Tensor,
    k_seq_lens: Tensor,
    scale: float,
    window_size: int = 512,
    need_dq: bool = True,
    need_dkv: bool = True,
    need_dsink: bool = True,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    """Deterministic atomic-free packed SWA + FP32 sink backward."""
    _require_triton()
    t_q, h_size, d_qk = q.shape
    t_k, _, d_v = v.shape
    _check_grid_y(h_size, "h_size")
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    oc = out.contiguous()
    doc = grad_out.contiguous()
    lsec = lse.to(torch.float32).contiguous()
    sc = sinks.to(torch.float32).contiguous()

    delta = torch.empty((t_q, h_size), device=q.device, dtype=torch.float32)
    dsink_tok = torch.empty((t_q, h_size), device=q.device, dtype=torch.float32)
    if t_q > 0 and h_size > 0:
        with torch.cuda.device(q.device):
            _hy41_swa_packed_bwd_prep_kernel[(t_q, h_size)](
                oc,
                doc,
                lsec,
                sc,
                delta,
                dsink_tok,
                t_q,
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
                num_warps=4,
                enable_fp_fusion=False,
            )

    dq = dk = dv = dsink = None
    if need_dsink:
        dsink = torch.zeros((h_size,), device=q.device, dtype=torch.float32)
        if t_q > 0 and h_size > 0:
            with torch.cuda.device(q.device):
                _hy41_swa_packed_bwd_dsink_kernel[(h_size,)](
                    dsink_tok, dsink, t_q, h_size, num_warps=1, enable_fp_fusion=False
                )

    if need_dq:
        dq = torch.empty_like(qc)
        if t_q > 0 and h_size > 0:
            with torch.cuda.device(q.device):
                _hy41_swa_packed_bwd_dq_kernel[(t_q, h_size)](
                    qc,
                    kc,
                    vc,
                    doc,
                    lsec,
                    delta,
                    q_seq_ids.to(torch.int32).contiguous(),
                    q_logical_pos.to(torch.int32).contiguous(),
                    k_seq_starts.to(torch.int32).contiguous(),
                    k_seq_lens.to(torch.int32).contiguous(),
                    dq,
                    t_q,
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
                    dq.stride(0),
                    dq.stride(1),
                    dq.stride(2),
                    float(scale),
                    WINDOW_SIZE=int(window_size),
                    D_QK=int(d_qk),
                    D_V=int(d_v),
                    BLOCK_N=32,
                    OUT_BF16=(q.dtype == torch.bfloat16),
                    num_warps=4,
                    enable_fp_fusion=False,
                )

    if need_dkv:
        dk = torch.empty_like(kc)
        dv = torch.empty_like(vc)
        if t_k > 0 and h_size > 0:
            if t_q == 0:
                dk.zero_()
                dv.zero_()
            else:
                with torch.cuda.device(q.device):
                    _hy41_swa_packed_bwd_dkv_kernel[(t_k, h_size)](
                        qc,
                        kc,
                        vc,
                        doc,
                        lsec,
                        delta,
                        k_seq_ids.to(torch.int32).contiguous(),
                        k_logical_pos.to(torch.int32).contiguous(),
                        q_seq_starts.to(torch.int32).contiguous(),
                        q_seq_lens.to(torch.int32).contiguous(),
                        q_seq_offsets.to(torch.int32).contiguous(),
                        dk,
                        dv,
                        t_k,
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
                        WINDOW_SIZE=int(window_size),
                        D_QK=int(d_qk),
                        D_V=int(d_v),
                        BLOCK_M=32,
                        OUT_BF16=(k.dtype == torch.bfloat16),
                        num_warps=4,
                        enable_fp_fusion=False,
                    )

    return dq, dk, dv, dsink


def swa_sigmoid_gate_forward_triton(x: Tensor, gate: Tensor) -> Tensor:
    _require_triton()
    xc = x.contiguous()
    gc = gate.contiguous()
    out = torch.empty_like(xc)
    numel = xc.numel()
    if numel == 0:
        return out
    block = 1024
    with torch.cuda.device(xc.device):
        _hy41_swa_sigmoid_gate_fwd_kernel[(triton.cdiv(numel, block),)](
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


def swa_sigmoid_gate_backward_triton(
    x: Tensor, gate: Tensor, grad_out: Tensor, *, need_x: bool, need_g: bool
) -> tuple[Tensor | None, Tensor | None]:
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
        _hy41_swa_sigmoid_gate_bwd_kernel[(triton.cdiv(numel, block),)](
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
    "CONTRACT",
    "SWA_BWD_DKV_KERNEL_ID",
    "SWA_BWD_DQ_KERNEL_ID",
    "SWA_BWD_DSINK_KERNEL_ID",
    "SWA_FWD_KERNEL_ID",
    "SWA_GATE_BWD_KERNEL_ID",
    "SWA_GATE_FWD_KERNEL_ID",
    "_TRITON_AVAILABLE",
    "swa_packed_backward_triton",
    "swa_packed_forward_triton",
    "swa_sigmoid_gate_backward_triton",
    "swa_sigmoid_gate_forward_triton",
]
