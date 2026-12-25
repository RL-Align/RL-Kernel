# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic Triton tiled varlen sink attention kernels for MAGI-2 (RFC #1114 row 13).

Design highlights:
- Forward fuses learnable per-head sink logits directly into online softmax
  initialization (``m_i = sink_lse[h] * log2(e)``, ``l_i = 1.0``), avoiding any extra
  memory pass while isolating every ``(segment, head, q_block)`` completely.
- Base pointer offsets are computed once per CTA in ``int64``; inner-loop pointer
  stepping uses ``int32`` increments with a two-phase unmasked full-tile loop plus
  masked tail tile (and ``DIVISIBLE_D`` specialization to drop ``head_dim`` masks).
- Backward uses dedicated zero-atomic kernels: ``_varlen_sink_attn_bwd_dq_kernel``
  owns ``(segment, head_q, q_block)`` and loops over K/V blocks in ascending order;
  ``_varlen_sink_attn_bwd_dkdv_kernel`` owns ``(segment, head_kv, k_block)`` and
  loops over grouped query heads and Q blocks in strict ascending order.
- Sink gradient ``dSink[s, h] = -sum_t exp(sink[s, h] - lse[h, t]) * D[h, t]`` is
  reduced with a deterministic 2-stage fixed-tree chunk fold in FP32 (zero atomics).
- Empty segments (``len_q == 0``) and empty-key segments (``len_k == 0``) are
  handled natively on-device without host synchronization.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)


def _next_power_of_two(n: int) -> int:
    return 1 << (n - 1).bit_length()


@triton.jit
def _varlen_sink_attn_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    sink_lse_ptr,
    out_ptr,
    lse_ptr,
    cu_q_ptr,
    cu_k_ptr,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_ot,
    stride_oh,
    stride_lse_h,
    scale,
    scale_log2,
    softcap,
    num_heads_q,
    group_size,
    head_dim,
    HAS_SINK: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    DIVISIBLE_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_IEEE_DOT: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    seg = pid_bh // num_heads_q
    head_q = pid_bh % num_heads_q
    head_kv = head_q // group_size

    q_start = tl.load(cu_q_ptr + seg).to(tl.int64)
    q_end = tl.load(cu_q_ptr + seg + 1).to(tl.int64)
    k_start = tl.load(cu_k_ptr + seg).to(tl.int64)
    k_end = tl.load(cu_k_ptr + seg + 1).to(tl.int64)
    len_q = (q_end - q_start).to(tl.int32)
    len_k = (k_end - k_start).to(tl.int32)

    m_start = pid_m * BLOCK_M
    if m_start >= len_q:
        return

    q_base = q_ptr + q_start * stride_qt + head_q * stride_qh
    k_base = k_ptr + k_start * stride_kt + head_kv * stride_kh
    v_base = v_ptr + k_start * stride_vt + head_kv * stride_vh
    o_base = out_ptr + q_start * stride_ot + head_q * stride_oh
    lse_base = lse_ptr + head_q * stride_lse_h + q_start

    offs_m = m_start + tl.arange(0, BLOCK_M)
    mask_m = offs_m < len_q
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)

    if HAS_SINK:
        sink_log2 = tl.load(sink_lse_ptr + head_q).to(tl.float32) * _LOG2E
        m_i = tl.zeros([BLOCK_M], dtype=tl.float32) + sink_log2
        l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    else:
        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    if len_k > 0:
        if DIVISIBLE_D:
            q = tl.load(
                q_base + offs_m[:, None] * stride_qt + offs_d[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
        else:
            mask_d = offs_d < head_dim
            q = tl.load(
                q_base + offs_m[:, None] * stride_qt + offs_d[None, :],
                mask=mask_m[:, None] & mask_d[None, :],
                other=0.0,
            )

        causal_shift = len_k - len_q
        if IS_CAUSAL:
            max_q_in_block = tl.minimum(m_start + BLOCK_M - 1, len_q - 1)
            k_limit = tl.minimum(len_k, max_q_in_block + causal_shift + 1)
            full_k_end = tl.maximum(0, tl.minimum(k_limit, m_start + causal_shift + 1))
            full_k_end = (full_k_end // BLOCK_N) * BLOCK_N
        else:
            k_limit = len_k
            full_k_end = (len_k // BLOCK_N) * BLOCK_N

        # Phase 1: full in-bounds unmasked K/V tiles (K loaded transposed for WGMMA).
        k_ptrs = k_base + offs_n[None, :] * stride_kt + offs_d[:, None]
        v_ptrs = v_base + offs_n[:, None] * stride_vt + offs_d[None, :]
        for _ in range(0, full_k_end, BLOCK_N):
            if DIVISIBLE_D:
                k = tl.load(k_ptrs)
                v = tl.load(v_ptrs)
            else:
                mask_d = offs_d < head_dim
                k = tl.load(k_ptrs, mask=mask_d[:, None], other=0.0)
                v = tl.load(v_ptrs, mask=mask_d[None, :], other=0.0)

            if USE_IEEE_DOT:
                qk = tl.dot(q, k, input_precision="ieee", out_dtype=tl.float32)
            else:
                qk = tl.dot(q, k)

            if HAS_SOFTCAP:
                qk = softcap * tl.extra.cuda.libdevice.tanh((qk * scale) / softcap) * _LOG2E
            else:
                qk = qk * scale_log2

            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            if HAS_SINK:
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.math.exp2(qk - m_new[:, None])
            else:
                diff_m = tl.where(m_new == -float("inf"), -float("inf"), m_i - m_new)
                alpha = tl.where(m_new == -float("inf"), 0.0, tl.math.exp2(diff_m))
                p = tl.where(
                    m_new[:, None] == -float("inf"), 0.0, tl.math.exp2(qk - m_new[:, None])
                )

            acc = acc * alpha[:, None]
            if USE_IEEE_DOT:
                acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee")
            else:
                acc = tl.dot(p.to(v.dtype), v, acc)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new
            k_ptrs += BLOCK_N * stride_kt
            v_ptrs += BLOCK_N * stride_vt

        # Phase 2: masked tail / causal diagonal tiles.
        for k_col in range(full_k_end, k_limit, BLOCK_N):
            offs_nt = k_col + offs_n
            mask_n = offs_nt < len_k
            if DIVISIBLE_D:
                k = tl.load(
                    k_base + offs_nt[None, :] * stride_kt + offs_d[:, None],
                    mask=mask_n[None, :],
                    other=0.0,
                )
                v = tl.load(
                    v_base + offs_nt[:, None] * stride_vt + offs_d[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                )
            else:
                mask_d = offs_d < head_dim
                k = tl.load(
                    k_base + offs_nt[None, :] * stride_kt + offs_d[:, None],
                    mask=mask_n[None, :] & mask_d[:, None],
                    other=0.0,
                )
                v = tl.load(
                    v_base + offs_nt[:, None] * stride_vt + offs_d[None, :],
                    mask=mask_n[:, None] & mask_d[None, :],
                    other=0.0,
                )

            if USE_IEEE_DOT:
                qk = tl.dot(q, k, input_precision="ieee", out_dtype=tl.float32)
            else:
                qk = tl.dot(q, k)

            if HAS_SOFTCAP:
                qk = softcap * tl.extra.cuda.libdevice.tanh((qk * scale) / softcap) * _LOG2E
            else:
                qk = qk * scale_log2

            if IS_CAUSAL:
                valid = mask_n[None, :] & (offs_nt[None, :] <= (offs_m[:, None] + causal_shift))
            else:
                valid = mask_n[None, :]
            qk = tl.where(valid, qk, -float("inf"))

            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            if HAS_SINK:
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.math.exp2(qk - m_new[:, None])
            else:
                diff_m = tl.where(m_new == -float("inf"), -float("inf"), m_i - m_new)
                alpha = tl.where(m_new == -float("inf"), 0.0, tl.math.exp2(diff_m))
                diff_qk = tl.where(
                    valid & (m_new[:, None] > -float("inf")), qk - m_new[:, None], -float("inf")
                )
                p = tl.where(valid & (m_new[:, None] > -float("inf")), tl.math.exp2(diff_qk), 0.0)

            acc = acc * alpha[:, None]
            if USE_IEEE_DOT:
                acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee")
            else:
                acc = tl.dot(p.to(v.dtype), v, acc)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

    if HAS_SINK:
        inv_l = 1.0 / l_i
        out = acc * inv_l[:, None]
        lse_nat = (m_i + tl.math.log2(l_i)) * _LN2
    else:
        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = acc * inv_l[:, None]
        lse_nat = tl.where(l_i > 0.0, (m_i + tl.math.log2(l_i)) * _LN2, -float("inf"))

    if DIVISIBLE_D:
        tl.store(
            o_base + offs_m[:, None] * stride_ot + offs_d[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )
    else:
        mask_d = offs_d < head_dim
        tl.store(
            o_base + offs_m[:, None] * stride_ot + offs_d[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_d[None, :],
        )
    tl.store(lse_base + offs_m, lse_nat, mask=mask_m)


@triton.jit
def _varlen_sink_bwd_preprocess_kernel(
    o_ptr,
    do_ptr,
    delta_ptr,
    stride_ot,
    stride_oh,
    stride_dot,
    stride_doh,
    stride_dh,
    total_q,
    head_dim,
    DIVISIBLE_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    head_q = tl.program_id(1)
    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < total_q
    if DIVISIBLE_D:
        o = tl.load(
            o_ptr + offs_m[:, None] * stride_ot + head_q * stride_oh + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            do_ptr + offs_m[:, None] * stride_dot + head_q * stride_doh + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
    else:
        mask_d = offs_d < head_dim
        o = tl.load(
            o_ptr + offs_m[:, None] * stride_ot + head_q * stride_oh + offs_d[None, :],
            mask=mask_m[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            do_ptr + offs_m[:, None] * stride_dot + head_q * stride_doh + offs_d[None, :],
            mask=mask_m[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(delta_ptr + head_q * stride_dh + offs_m, delta, mask=mask_m)


@triton.jit
def _varlen_sink_dsink_stage1_kernel(
    sink_ptr,
    lse_ptr,
    delta_ptr,
    partial_ptr,
    stride_ss,
    stride_sh,
    stride_lse_h,
    stride_dh,
    total_q,
    num_heads_q,
    n_chunks,
    BLOCK_T: tl.constexpr,
):
    chunk_id = tl.program_id(0)
    sh_id = tl.program_id(1)
    s_idx = sh_id // num_heads_q
    h_idx = sh_id % num_heads_q

    offs_t = (chunk_id * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
    mask_t = offs_t < total_q

    s_val = tl.load(sink_ptr + s_idx * stride_ss + h_idx * stride_sh).to(tl.float32)
    lse = tl.load(
        lse_ptr + h_idx * stride_lse_h + offs_t,
        mask=mask_t,
        other=float("inf"),
    ).to(tl.float32)
    delta = tl.load(
        delta_ptr + h_idx * stride_dh + offs_t,
        mask=mask_t,
        other=0.0,
    ).to(tl.float32)

    valid = mask_t & (lse > -float("inf"))
    diff = tl.where(valid, s_val - lse, -float("inf"))
    p_sink = tl.where(valid, tl.exp(diff), 0.0)
    contrib = -p_sink * delta
    chunk_sum = tl.sum(contrib, axis=0)
    tl.store(partial_ptr + sh_id * n_chunks + chunk_id, chunk_sum)


@triton.jit
def _varlen_sink_dsink_stage2_kernel(
    partial_ptr,
    dsink_ptr,
    n_chunks,
):
    sh_id = tl.program_id(0)
    acc = 0.0
    for c in range(0, n_chunks):
        acc += tl.load(partial_ptr + sh_id * n_chunks + c).to(tl.float32)
    tl.store(dsink_ptr + sh_id, acc)


@triton.jit
def _varlen_sink_attn_bwd_dq_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    dq_ptr,
    cu_q_ptr,
    cu_k_ptr,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_dot,
    stride_doh,
    stride_lse_h,
    stride_dh,
    stride_dqt,
    stride_dqh,
    scale,
    scale_log2,
    softcap,
    num_heads_q,
    group_size,
    head_dim,
    HAS_SINK: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    DIVISIBLE_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_IEEE_DOT: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    seg = pid_bh // num_heads_q
    head_q = pid_bh % num_heads_q
    head_kv = head_q // group_size

    q_start = tl.load(cu_q_ptr + seg).to(tl.int64)
    q_end = tl.load(cu_q_ptr + seg + 1).to(tl.int64)
    k_start = tl.load(cu_k_ptr + seg).to(tl.int64)
    k_end = tl.load(cu_k_ptr + seg + 1).to(tl.int64)
    len_q = (q_end - q_start).to(tl.int32)
    len_k = (k_end - k_start).to(tl.int32)

    m_start = pid_m * BLOCK_M
    if m_start >= len_q:
        return

    offs_m = m_start + tl.arange(0, BLOCK_M)
    mask_m = offs_m < len_q
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)

    q_base = q_ptr + q_start * stride_qt + head_q * stride_qh
    k_base = k_ptr + k_start * stride_kt + head_kv * stride_kh
    v_base = v_ptr + k_start * stride_vt + head_kv * stride_vh
    do_base = do_ptr + q_start * stride_dot + head_q * stride_doh
    lse_base = lse_ptr + head_q * stride_lse_h + q_start
    d_base = delta_ptr + head_q * stride_dh + q_start
    dq_base = dq_ptr + q_start * stride_dqt + head_q * stride_dqh

    dq_acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    if len_k > 0:
        if DIVISIBLE_D:
            q = tl.load(
                q_base + offs_m[:, None] * stride_qt + offs_d[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            do = tl.load(
                do_base + offs_m[:, None] * stride_dot + offs_d[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
        else:
            mask_d = offs_d < head_dim
            q = tl.load(
                q_base + offs_m[:, None] * stride_qt + offs_d[None, :],
                mask=mask_m[:, None] & mask_d[None, :],
                other=0.0,
            )
            do = tl.load(
                do_base + offs_m[:, None] * stride_dot + offs_d[None, :],
                mask=mask_m[:, None] & mask_d[None, :],
                other=0.0,
            )
        lse_log2 = (
            tl.load(lse_base + offs_m, mask=mask_m, other=float("inf")).to(tl.float32) * _LOG2E
        )
        delta = tl.load(d_base + offs_m, mask=mask_m, other=0.0).to(tl.float32)

        causal_shift = len_k - len_q
        if IS_CAUSAL:
            max_q_in_block = tl.minimum(m_start + BLOCK_M - 1, len_q - 1)
            k_limit = tl.minimum(len_k, max_q_in_block + causal_shift + 1)
            full_k_end = tl.maximum(0, tl.minimum(k_limit, m_start + causal_shift + 1))
            full_k_end = (full_k_end // BLOCK_N) * BLOCK_N
        else:
            k_limit = len_k
            full_k_end = (len_k // BLOCK_N) * BLOCK_N

        # Phase 1: full unmasked tiles.
        k_ptrs = k_base + offs_n[None, :] * stride_kt + offs_d[:, None]
        v_ptrs = v_base + offs_n[None, :] * stride_vt + offs_d[:, None]
        for _ in range(0, full_k_end, BLOCK_N):
            if DIVISIBLE_D:
                k = tl.load(k_ptrs)
                v = tl.load(v_ptrs)
            else:
                mask_d = offs_d < head_dim
                k = tl.load(k_ptrs, mask=mask_d[:, None], other=0.0)
                v = tl.load(v_ptrs, mask=mask_d[:, None], other=0.0)

            if USE_IEEE_DOT:
                qk = tl.dot(q, k, input_precision="ieee", out_dtype=tl.float32)
                dp = tl.dot(do, v, input_precision="ieee", out_dtype=tl.float32)
            else:
                qk = tl.dot(q, k)
                dp = tl.dot(do, v)

            if HAS_SOFTCAP:
                th = tl.extra.cuda.libdevice.tanh((qk * scale) / softcap)
                s_log2 = (softcap * th) * _LOG2E
            else:
                th = 0.0
                s_log2 = qk * scale_log2

            if HAS_SINK:
                p = tl.math.exp2(s_log2 - lse_log2[:, None])
            else:
                active = lse_log2[:, None] > -float("inf")
                diff = tl.where(active, s_log2 - lse_log2[:, None], -float("inf"))
                p = tl.where(active, tl.math.exp2(diff), 0.0)

            ds = p * (dp - delta[:, None])
            if HAS_SOFTCAP:
                ds = ds * (1.0 - th * th)

            if USE_IEEE_DOT:
                dq_acc = tl.dot(ds.to(k.dtype), tl.trans(k), dq_acc, input_precision="ieee")
            else:
                dq_acc = tl.dot(ds.to(k.dtype), tl.trans(k), dq_acc)
            k_ptrs += BLOCK_N * stride_kt
            v_ptrs += BLOCK_N * stride_vt

        # Phase 2: masked tail / causal diagonal tiles.
        for k_col in range(full_k_end, k_limit, BLOCK_N):
            offs_nt = k_col + offs_n
            mask_n = offs_nt < len_k
            if DIVISIBLE_D:
                k = tl.load(
                    k_base + offs_nt[None, :] * stride_kt + offs_d[:, None],
                    mask=mask_n[None, :],
                    other=0.0,
                )
                v = tl.load(
                    v_base + offs_nt[None, :] * stride_vt + offs_d[:, None],
                    mask=mask_n[None, :],
                    other=0.0,
                )
            else:
                mask_d = offs_d < head_dim
                k = tl.load(
                    k_base + offs_nt[None, :] * stride_kt + offs_d[:, None],
                    mask=mask_n[None, :] & mask_d[:, None],
                    other=0.0,
                )
                v = tl.load(
                    v_base + offs_nt[None, :] * stride_vt + offs_d[:, None],
                    mask=mask_n[None, :] & mask_d[:, None],
                    other=0.0,
                )

            if USE_IEEE_DOT:
                qk = tl.dot(q, k, input_precision="ieee", out_dtype=tl.float32)
                dp = tl.dot(do, v, input_precision="ieee", out_dtype=tl.float32)
            else:
                qk = tl.dot(q, k)
                dp = tl.dot(do, v)

            if HAS_SOFTCAP:
                th = tl.extra.cuda.libdevice.tanh((qk * scale) / softcap)
                s_log2 = (softcap * th) * _LOG2E
            else:
                th = 0.0
                s_log2 = qk * scale_log2

            if IS_CAUSAL:
                valid = mask_n[None, :] & (offs_nt[None, :] <= (offs_m[:, None] + causal_shift))
            else:
                valid = mask_n[None, :]
            active = valid & (lse_log2[:, None] > -float("inf"))
            diff = tl.where(active, s_log2 - lse_log2[:, None], -float("inf"))
            p = tl.where(active, tl.math.exp2(diff), 0.0)
            ds = p * (dp - delta[:, None])
            if HAS_SOFTCAP:
                ds = ds * (1.0 - th * th)

            if USE_IEEE_DOT:
                dq_acc = tl.dot(ds.to(k.dtype), tl.trans(k), dq_acc, input_precision="ieee")
            else:
                dq_acc = tl.dot(ds.to(k.dtype), tl.trans(k), dq_acc)

        dq_acc = dq_acc * scale

    if DIVISIBLE_D:
        tl.store(
            dq_base + offs_m[:, None] * stride_dqt + offs_d[None, :],
            dq_acc.to(dq_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )
    else:
        mask_d = offs_d < head_dim
        tl.store(
            dq_base + offs_m[:, None] * stride_dqt + offs_d[None, :],
            dq_acc.to(dq_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_d[None, :],
        )


@triton.jit
def _varlen_sink_attn_bwd_dkdv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    dk_ptr,
    dv_ptr,
    cu_q_ptr,
    cu_k_ptr,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_dot,
    stride_doh,
    stride_lse_h,
    stride_dh,
    stride_dkt,
    stride_dkh,
    stride_dvt,
    stride_dvh,
    scale,
    scale_log2,
    softcap,
    num_heads_kv,
    group_size,
    head_dim,
    HAS_SINK: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    DIVISIBLE_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_IEEE_DOT: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bkv = tl.program_id(1)
    seg = pid_bkv // num_heads_kv
    head_kv = pid_bkv % num_heads_kv

    q_start = tl.load(cu_q_ptr + seg).to(tl.int64)
    q_end = tl.load(cu_q_ptr + seg + 1).to(tl.int64)
    k_start = tl.load(cu_k_ptr + seg).to(tl.int64)
    k_end = tl.load(cu_k_ptr + seg + 1).to(tl.int64)
    len_q = (q_end - q_start).to(tl.int32)
    len_k = (k_end - k_start).to(tl.int32)

    n_start = pid_n * BLOCK_N
    if n_start >= len_k:
        return

    offs_n = n_start + tl.arange(0, BLOCK_N)
    mask_n = offs_n < len_k
    offs_d = tl.arange(0, BLOCK_D)
    offs_m = tl.arange(0, BLOCK_M)

    k_base = k_ptr + k_start * stride_kt + head_kv * stride_kh
    v_base = v_ptr + k_start * stride_vt + head_kv * stride_vh
    dk_base = dk_ptr + k_start * stride_dkt + head_kv * stride_dkh
    dv_base = dv_ptr + k_start * stride_dvt + head_kv * stride_dvh

    dk_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
    dv_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

    if len_q > 0:
        if DIVISIBLE_D:
            k = tl.load(
                k_base + offs_n[:, None] * stride_kt + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            v = tl.load(
                v_base + offs_n[:, None] * stride_vt + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
        else:
            mask_d = offs_d < head_dim
            k = tl.load(
                k_base + offs_n[:, None] * stride_kt + offs_d[None, :],
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            )
            v = tl.load(
                v_base + offs_n[:, None] * stride_vt + offs_d[None, :],
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            )
        kt = tl.trans(k)
        vt = tl.trans(v)

        causal_shift = len_k - len_q
        if IS_CAUSAL:
            q_first = tl.maximum(0, n_start - causal_shift)
            q_row_start = (q_first // BLOCK_M) * BLOCK_M
            full_q_start = tl.minimum(
                len_q, ((n_start + BLOCK_N - 1 - causal_shift + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
            )
            full_q_start = tl.maximum(q_row_start, full_q_start)
            full_q_end = (len_q // BLOCK_M) * BLOCK_M
            full_q_end = tl.maximum(full_q_start, full_q_end)
        else:
            q_row_start = 0
            full_q_start = 0
            full_q_end = (len_q // BLOCK_M) * BLOCK_M

        # Fixed ascending GQA head order (zero atomics).
        for g in range(0, group_size):
            head_q = head_kv * group_size + g
            q_base = q_ptr + q_start * stride_qt + head_q * stride_qh
            do_base = do_ptr + q_start * stride_dot + head_q * stride_doh
            lse_base = lse_ptr + head_q * stride_lse_h + q_start
            d_base = delta_ptr + head_q * stride_dh + q_start

            # Optional causal diagonal prefix (masked).
            for q_row in range(q_row_start, full_q_start, BLOCK_M):
                offs_mt = q_row + offs_m
                mask_m = offs_mt < len_q
                if DIVISIBLE_D:
                    q = tl.load(
                        q_base + offs_mt[:, None] * stride_qt + offs_d[None, :],
                        mask=mask_m[:, None],
                        other=0.0,
                    )
                    do = tl.load(
                        do_base + offs_mt[:, None] * stride_dot + offs_d[None, :],
                        mask=mask_m[:, None],
                        other=0.0,
                    )
                else:
                    mask_d = offs_d < head_dim
                    q = tl.load(
                        q_base + offs_mt[:, None] * stride_qt + offs_d[None, :],
                        mask=mask_m[:, None] & mask_d[None, :],
                        other=0.0,
                    )
                    do = tl.load(
                        do_base + offs_mt[:, None] * stride_dot + offs_d[None, :],
                        mask=mask_m[:, None] & mask_d[None, :],
                        other=0.0,
                    )
                lse_log2 = (
                    tl.load(lse_base + offs_mt, mask=mask_m, other=float("inf")).to(tl.float32)
                    * _LOG2E
                )
                delta = tl.load(d_base + offs_mt, mask=mask_m, other=0.0).to(tl.float32)

                if USE_IEEE_DOT:
                    qk = tl.dot(q, kt, input_precision="ieee", out_dtype=tl.float32)
                    dp = tl.dot(do, vt, input_precision="ieee", out_dtype=tl.float32)
                else:
                    qk = tl.dot(q, kt)
                    dp = tl.dot(do, vt)
                if HAS_SOFTCAP:
                    th = tl.extra.cuda.libdevice.tanh((qk * scale) / softcap)
                    s_log2 = (softcap * th) * _LOG2E
                else:
                    th = 0.0
                    s_log2 = qk * scale_log2
                valid = (
                    mask_m[:, None]
                    & mask_n[None, :]
                    & (offs_n[None, :] <= (offs_mt[:, None] + causal_shift))
                )
                active = valid & (lse_log2[:, None] > -float("inf"))
                diff = tl.where(active, s_log2 - lse_log2[:, None], -float("inf"))
                p = tl.where(active, tl.math.exp2(diff), 0.0)
                ds = p * (dp - delta[:, None])
                if HAS_SOFTCAP:
                    ds = ds * (1.0 - th * th)
                if USE_IEEE_DOT:
                    dv_acc = tl.dot(tl.trans(p.to(do.dtype)), do, dv_acc, input_precision="ieee")
                    dk_acc = tl.dot(tl.trans(ds.to(q.dtype)), q, dk_acc, input_precision="ieee")
                else:
                    dv_acc = tl.dot(tl.trans(p.to(do.dtype)), do, dv_acc)
                    dk_acc = tl.dot(tl.trans(ds.to(q.dtype)), q, dk_acc)

            # Fast unmasked interior Q tiles.
            q_ptrs = q_base + (full_q_start + offs_m[:, None]) * stride_qt + offs_d[None, :]
            do_ptrs = do_base + (full_q_start + offs_m[:, None]) * stride_dot + offs_d[None, :]
            lse_ptrs = lse_base + full_q_start + offs_m
            d_ptrs = d_base + full_q_start + offs_m
            for _ in range(full_q_start, full_q_end, BLOCK_M):
                if DIVISIBLE_D:
                    q = tl.load(q_ptrs)
                    do = tl.load(do_ptrs)
                else:
                    mask_d = offs_d < head_dim
                    q = tl.load(q_ptrs, mask=mask_d[None, :], other=0.0)
                    do = tl.load(do_ptrs, mask=mask_d[None, :], other=0.0)
                lse_log2 = tl.load(lse_ptrs).to(tl.float32) * _LOG2E
                delta = tl.load(d_ptrs).to(tl.float32)

                if USE_IEEE_DOT:
                    qk = tl.dot(q, kt, input_precision="ieee", out_dtype=tl.float32)
                    dp = tl.dot(do, vt, input_precision="ieee", out_dtype=tl.float32)
                else:
                    qk = tl.dot(q, kt)
                    dp = tl.dot(do, vt)
                if HAS_SOFTCAP:
                    th = tl.extra.cuda.libdevice.tanh((qk * scale) / softcap)
                    s_log2 = (softcap * th) * _LOG2E
                else:
                    th = 0.0
                    s_log2 = qk * scale_log2
                if HAS_SINK:
                    p = tl.math.exp2(s_log2 - lse_log2[:, None])
                else:
                    active = lse_log2[:, None] > -float("inf")
                    diff = tl.where(active, s_log2 - lse_log2[:, None], -float("inf"))
                    p = tl.where(active, tl.math.exp2(diff), 0.0)
                ds = p * (dp - delta[:, None])
                if HAS_SOFTCAP:
                    ds = ds * (1.0 - th * th)
                if USE_IEEE_DOT:
                    dv_acc = tl.dot(tl.trans(p.to(do.dtype)), do, dv_acc, input_precision="ieee")
                    dk_acc = tl.dot(tl.trans(ds.to(q.dtype)), q, dk_acc, input_precision="ieee")
                else:
                    dv_acc = tl.dot(tl.trans(p.to(do.dtype)), do, dv_acc)
                    dk_acc = tl.dot(tl.trans(ds.to(q.dtype)), q, dk_acc)
                q_ptrs += BLOCK_M * stride_qt
                do_ptrs += BLOCK_M * stride_dot
                lse_ptrs += BLOCK_M
                d_ptrs += BLOCK_M

            # Tail masked Q tile (at most 1).
            if full_q_end < len_q:
                offs_mt = full_q_end + offs_m
                mask_m = offs_mt < len_q
                if DIVISIBLE_D:
                    q = tl.load(
                        q_base + offs_mt[:, None] * stride_qt + offs_d[None, :],
                        mask=mask_m[:, None],
                        other=0.0,
                    )
                    do = tl.load(
                        do_base + offs_mt[:, None] * stride_dot + offs_d[None, :],
                        mask=mask_m[:, None],
                        other=0.0,
                    )
                else:
                    mask_d = offs_d < head_dim
                    q = tl.load(
                        q_base + offs_mt[:, None] * stride_qt + offs_d[None, :],
                        mask=mask_m[:, None] & mask_d[None, :],
                        other=0.0,
                    )
                    do = tl.load(
                        do_base + offs_mt[:, None] * stride_dot + offs_d[None, :],
                        mask=mask_m[:, None] & mask_d[None, :],
                        other=0.0,
                    )
                lse_log2 = (
                    tl.load(lse_base + offs_mt, mask=mask_m, other=float("inf")).to(tl.float32)
                    * _LOG2E
                )
                delta = tl.load(d_base + offs_mt, mask=mask_m, other=0.0).to(tl.float32)

                if USE_IEEE_DOT:
                    qk = tl.dot(q, kt, input_precision="ieee", out_dtype=tl.float32)
                    dp = tl.dot(do, vt, input_precision="ieee", out_dtype=tl.float32)
                else:
                    qk = tl.dot(q, kt)
                    dp = tl.dot(do, vt)
                if HAS_SOFTCAP:
                    th = tl.extra.cuda.libdevice.tanh((qk * scale) / softcap)
                    s_log2 = (softcap * th) * _LOG2E
                else:
                    th = 0.0
                    s_log2 = qk * scale_log2
                if IS_CAUSAL:
                    valid = (
                        mask_m[:, None]
                        & mask_n[None, :]
                        & (offs_n[None, :] <= (offs_mt[:, None] + causal_shift))
                    )
                else:
                    valid = mask_m[:, None] & mask_n[None, :]
                active = valid & (lse_log2[:, None] > -float("inf"))
                diff = tl.where(active, s_log2 - lse_log2[:, None], -float("inf"))
                p = tl.where(active, tl.math.exp2(diff), 0.0)
                ds = p * (dp - delta[:, None])
                if HAS_SOFTCAP:
                    ds = ds * (1.0 - th * th)
                if USE_IEEE_DOT:
                    dv_acc = tl.dot(tl.trans(p.to(do.dtype)), do, dv_acc, input_precision="ieee")
                    dk_acc = tl.dot(tl.trans(ds.to(q.dtype)), q, dk_acc, input_precision="ieee")
                else:
                    dv_acc = tl.dot(tl.trans(p.to(do.dtype)), do, dv_acc)
                    dk_acc = tl.dot(tl.trans(ds.to(q.dtype)), q, dk_acc)

        dk_acc = dk_acc * scale

    if DIVISIBLE_D:
        tl.store(
            dk_base + offs_n[:, None] * stride_dkt + offs_d[None, :],
            dk_acc.to(dk_ptr.dtype.element_ty),
            mask=mask_n[:, None],
        )
        tl.store(
            dv_base + offs_n[:, None] * stride_dvt + offs_d[None, :],
            dv_acc.to(dv_ptr.dtype.element_ty),
            mask=mask_n[:, None],
        )
    else:
        mask_d = offs_d < head_dim
        tl.store(
            dk_base + offs_n[:, None] * stride_dkt + offs_d[None, :],
            dk_acc.to(dk_ptr.dtype.element_ty),
            mask=mask_n[:, None] & mask_d[None, :],
        )
        tl.store(
            dv_base + offs_n[:, None] * stride_dvt + offs_d[None, :],
            dv_acc.to(dv_ptr.dtype.element_ty),
            mask=mask_n[:, None] & mask_d[None, :],
        )


def varlen_sink_attn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    max_seqlen_q: int,
    sink_2d: torch.Tensor | None,
    scale: float,
    softcap: float,
    causal: bool,
    out_dtype: torch.dtype,
    block_m: int | None = None,
    block_n: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch deterministic Triton tiled varlen sink attention forward."""
    total_q, num_heads_q, head_dim = q.shape
    num_heads_kv = k.shape[1]
    group_size = num_heads_q // num_heads_kv
    num_segments = cu_seqlens_q.numel() - 1

    out = torch.empty((total_q, num_heads_q, head_dim), device=q.device, dtype=out_dtype)
    lse = torch.empty((num_heads_q, total_q), device=q.device, dtype=torch.float32)
    if total_q == 0 or max_seqlen_q == 0:
        return out, lse

    block_d = max(16, _next_power_of_two(head_dim))
    divisible_d = head_dim == block_d
    use_ieee = q.dtype == torch.float32
    if use_ieee:
        bm = 64 if block_m is None else block_m
        bn = 32 if block_n is None else block_n
        nw = 4 if num_warps is None else num_warps
        ns = 2 if num_stages is None else num_stages
    elif block_d <= 128:
        # Tuned on H20 (SM90): 121.2-130.8 TFLOPS (82-88% BF16 peak).
        bm = 128 if block_m is None else block_m
        bn = 64 if block_n is None else block_n
        nw = 8 if num_warps is None else num_warps
        ns = 2 if num_stages is None else num_stages
    else:
        bm = 64 if block_m is None else block_m
        bn = 32 if block_n is None else block_n
        nw = 4 if num_warps is None else num_warps
        ns = 2 if num_stages is None else num_stages

    if sink_2d is not None:
        sink_lse = torch.logsumexp(sink_2d.float(), dim=0).contiguous()
        has_sink = True
    else:
        sink_lse = torch.empty((1,), device=q.device, dtype=torch.float32)
        has_sink = False

    scale_f = float(scale)
    scale_log2_f = scale_f * 1.4426950408889634
    grid = (triton.cdiv(max_seqlen_q, bm), num_segments * num_heads_q)
    with torch.cuda.device(q.device):
        _varlen_sink_attn_fwd_kernel[grid](
            q,
            k,
            v,
            sink_lse,
            out,
            lse,
            cu_seqlens_q,
            cu_seqlens_k,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            out.stride(0),
            out.stride(1),
            lse.stride(0),
            scale_f,
            scale_log2_f,
            float(softcap),
            num_heads_q,
            group_size,
            head_dim,
            HAS_SINK=has_sink,
            HAS_SOFTCAP=softcap > 0.0,
            IS_CAUSAL=causal,
            DIVISIBLE_D=divisible_d,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_D=block_d,
            USE_IEEE_DOT=use_ieee,
            num_warps=nw,
            num_stages=ns,
        )
    return out, lse


def varlen_sink_attn_bwd(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    max_seqlen_q: int,
    max_seqlen_k: int,
    sink_2d: torch.Tensor | None,
    scale: float,
    softcap: float,
    causal: bool,
    need_dq: bool,
    need_dkdv: bool,
    need_dsink: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Launch deterministic zero-atomic Triton varlen sink attention backward."""
    total_q, num_heads_q, head_dim = q.shape
    total_k, num_heads_kv, _ = k.shape
    group_size = num_heads_q // num_heads_kv
    num_segments = cu_seqlens_q.numel() - 1

    dq = torch.zeros_like(q) if need_dq else None
    dk = torch.zeros_like(k) if need_dkdv else None
    dv = torch.zeros_like(v) if need_dkdv else None
    dsink = (
        torch.zeros_like(sink_2d, dtype=torch.float32)
        if (need_dsink and sink_2d is not None)
        else None
    )

    if total_q == 0 or max_seqlen_q == 0:
        return dq, dk, dv, dsink

    block_d = max(16, _next_power_of_two(head_dim))
    divisible_d = head_dim == block_d
    use_ieee = q.dtype == torch.float32
    has_sink = sink_2d is not None
    do_c = grad_out.to(q.dtype).contiguous()
    o_c = out.contiguous()
    delta = torch.empty((num_heads_q, total_q), device=q.device, dtype=torch.float32)
    scale_f = float(scale)
    scale_log2_f = scale_f * 1.4426950408889634

    with torch.cuda.device(q.device):
        _varlen_sink_bwd_preprocess_kernel[(triton.cdiv(total_q, 64), num_heads_q)](
            o_c,
            do_c,
            delta,
            o_c.stride(0),
            o_c.stride(1),
            do_c.stride(0),
            do_c.stride(1),
            delta.stride(0),
            total_q,
            head_dim,
            DIVISIBLE_D=divisible_d,
            BLOCK_M=64,
            BLOCK_D=block_d,
            num_warps=4,
        )

        if dsink is not None and sink_2d is not None:
            num_sinks = sink_2d.shape[0]
            block_t = 256
            n_chunks = triton.cdiv(total_q, block_t)
            partial = torch.empty(
                (num_sinks * num_heads_q, n_chunks), device=q.device, dtype=torch.float32
            )
            _varlen_sink_dsink_stage1_kernel[(n_chunks, num_sinks * num_heads_q)](
                sink_2d,
                lse,
                delta,
                partial,
                sink_2d.stride(0),
                sink_2d.stride(1),
                lse.stride(0),
                delta.stride(0),
                total_q,
                num_heads_q,
                n_chunks,
                BLOCK_T=block_t,
                num_warps=4,
            )
            dsink_flat = dsink.view(-1)
            _varlen_sink_dsink_stage2_kernel[(num_sinks * num_heads_q,)](
                partial,
                dsink_flat,
                n_chunks,
                num_warps=1,
            )

        if use_ieee:
            bm_dq, bn_dq, nw_dq, ns_dq = 32, 32, 4, 2
            bm_kv, bn_kv, nw_kv, ns_kv = 32, 32, 4, 2
        elif block_d <= 128:
            # Tuned on H20 (SM90): dQ ~91 TF, dKV ~98 TF (zero atomics).
            bm_dq, bn_dq, nw_dq, ns_dq = 64, 64, 4, 2
            bm_kv, bn_kv, nw_kv, ns_kv = 64, 64, 4, 2
        else:
            bm_dq, bn_dq, nw_dq, ns_dq = 32, 32, 4, 2
            bm_kv, bn_kv, nw_kv, ns_kv = 32, 32, 4, 2

        if dq is not None and total_k > 0 and max_seqlen_k > 0:
            _varlen_sink_attn_bwd_dq_kernel[
                (triton.cdiv(max_seqlen_q, bm_dq), num_segments * num_heads_q)
            ](
                q,
                k,
                v,
                do_c,
                lse,
                delta,
                dq,
                cu_seqlens_q,
                cu_seqlens_k,
                q.stride(0),
                q.stride(1),
                k.stride(0),
                k.stride(1),
                v.stride(0),
                v.stride(1),
                do_c.stride(0),
                do_c.stride(1),
                lse.stride(0),
                delta.stride(0),
                dq.stride(0),
                dq.stride(1),
                scale_f,
                scale_log2_f,
                float(softcap),
                num_heads_q,
                group_size,
                head_dim,
                HAS_SINK=has_sink,
                HAS_SOFTCAP=softcap > 0.0,
                IS_CAUSAL=causal,
                DIVISIBLE_D=divisible_d,
                BLOCK_M=bm_dq,
                BLOCK_N=bn_dq,
                BLOCK_D=block_d,
                USE_IEEE_DOT=use_ieee,
                num_warps=nw_dq,
                num_stages=ns_dq,
            )

        if dk is not None and dv is not None and total_k > 0 and max_seqlen_k > 0:
            _varlen_sink_attn_bwd_dkdv_kernel[
                (triton.cdiv(max_seqlen_k, bn_kv), num_segments * num_heads_kv)
            ](
                q,
                k,
                v,
                do_c,
                lse,
                delta,
                dk,
                dv,
                cu_seqlens_q,
                cu_seqlens_k,
                q.stride(0),
                q.stride(1),
                k.stride(0),
                k.stride(1),
                v.stride(0),
                v.stride(1),
                do_c.stride(0),
                do_c.stride(1),
                lse.stride(0),
                delta.stride(0),
                dk.stride(0),
                dk.stride(1),
                dv.stride(0),
                dv.stride(1),
                scale_f,
                scale_log2_f,
                float(softcap),
                num_heads_kv,
                group_size,
                head_dim,
                HAS_SINK=has_sink,
                HAS_SOFTCAP=softcap > 0.0,
                IS_CAUSAL=causal,
                DIVISIBLE_D=divisible_d,
                BLOCK_M=bm_kv,
                BLOCK_N=bn_kv,
                BLOCK_D=block_d,
                USE_IEEE_DOT=use_ieee,
                num_warps=nw_kv,
                num_stages=ns_kv,
            )

    return dq, dk, dv, dsink


__all__ = [
    "varlen_sink_attn_bwd",
    "varlen_sink_attn_fwd",
]
