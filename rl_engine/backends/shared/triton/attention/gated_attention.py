# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Triton kernels for Muse Glimmer gated attention (RFC #501 F3 and F4).

Contract ``rlkernel.museglimmer.gated_attention.v1`` (docs/contracts/global-gated-attention.md),
global or sliding-window causal GQA with the elementwise sigmoid output gate fused into the
epilogue. The CUDA kernels in ``csrc/cuda/attention/gated_attention.cu`` implement the same
operation sequence and must agree with these kernels bit for bit.

Forward arithmetic (per query row):

* ``S = MMA(q, kᵀ)`` on BF16 operands with FP32 accumulation, ``x = S * C`` with
  ``C = fp32(128**-0.5 * log2 e)``; keys are visited in ascending 64-key blocks aligned to
  absolute key position 0, inside 512-key chunks that each start from an empty state.
* Online softmax in base 2: ``m_s`` guards ``-inf - -inf``, the block row sum is an
  adjacent-pair binary fold (``_fold64``), ``P`` is rounded to BF16 before ``P·V``, which
  accumulates onto ``acc * alpha``. Empty blocks and chunks leave the state unchanged by
  selection; a first non-empty chunk is copied.
* ``o = div_rn(acc, l) + 0`` (the ``+ 0`` canonicalizes the sign of an exact zero),
  ``O_b = B(o)``, ``s = div_rn(1, 1 + exp2(-g * log2 e))``,
  ``y = B(F(O_b) * s)``; ``lse2 = m + log2(l)``.

FP contraction is disabled for every kernel. Schedules (block sizes, warps) are fixed per
role and recorded in ``SCHEDULES``; every role visits the same key blocks and chunks, so
training, chunked prefill and decode produce identical bytes for a token.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without Triton
    _TRITON_AVAILABLE = False

from rl_engine.contracts.operators.gated_attention import (
    BLOCK_N,
    CANONICAL_HEAD_GROUP,
    CANONICAL_QUERY_CHUNKS,
    CHUNK_KV,
    CONTRACT_ID,
    GQA_GROUP,
    HEAD_DIM,
    LOCAL_WINDOW,
    LOG2E,
    MAX_CONTEXT,
    NUM_KV_HEADS,
    NUM_Q_HEADS,
    PAGE_SIZE,
    SCALE_LOG2,
    SCHEDULES,
    SM_SCALE,
)

GROUP = GQA_GROUP


if _TRITON_AVAILABLE:

    @triton.jit
    def _offset(index, stride):
        # The stride fits in int32 even when the product exceeds 2**31 elements.
        return index * stride.to(tl.int64)

    @triton.jit
    def _page_offset(seq, width):
        # Width can specialize to a Python integer for one-page tables.
        return seq.to(tl.int64) * width

    @triton.jit
    def _fold64(x, ROWS: tl.constexpr):
        """Adjacent-pair binary fold of ``x [ROWS, 64]`` along columns (contract section 4)."""

        a, b = tl.split(tl.reshape(x, (ROWS, 32, 2)))
        x = a + b
        a, b = tl.split(tl.reshape(x, (ROWS, 16, 2)))
        x = a + b
        a, b = tl.split(tl.reshape(x, (ROWS, 8, 2)))
        x = a + b
        a, b = tl.split(tl.reshape(x, (ROWS, 4, 2)))
        x = a + b
        a, b = tl.split(tl.reshape(x, (ROWS, 2, 2)))
        x = a + b
        a, b = tl.split(x)
        return a + b

    @triton.jit
    def _log2(x, PTX: tl.constexpr):
        """``lg2.approx.ftz.f32`` on CUDA, the instruction the CUDA kernels use; ``tl.log2``
        elsewhere. ``tl.log2`` lowers to a libdevice polynomial on CUDA that the CUDA C++ side
        cannot reproduce."""

        if PTX:
            return tl.inline_asm_elementwise(
                "lg2.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
            )
        else:
            return tl.log2(x)

    @triton.jit
    def _sigmoid(g, LOG2E_C):
        """``div_rn(1, 1 + exp2(-g * log2 e))`` in FP32."""

        e = tl.exp2(-g * LOG2E_C)
        return tl.div_rn(tl.full(g.shape, 1.0, tl.float32), 1.0 + e)

    @triton.jit
    def _kv_rows(
        seq,
        offs_n,
        kv_start_ptr,
        block_table_ptr,
        bt_stride,
        PAGED: tl.constexpr,
        PAGE: tl.constexpr,
    ):
        """Physical row index of keys ``offs_n`` of sequence ``seq``.

        Contiguous K/V: ``kv_start[seq] + n``. Paged K/V: ``page * PAGE + n % PAGE``.
        """

        if PAGED:
            page = tl.load(block_table_ptr + _page_offset(seq, bt_stride) + offs_n // PAGE)
            return page.to(tl.int64) * PAGE + (offs_n % PAGE)
        else:
            return tl.load(kv_start_ptr + seq).to(tl.int64) + offs_n

    @triton.jit
    def _chunk_state(
        q,
        q_pos,
        k_ptr,
        v_ptr,
        stride_kr,
        stride_kh,
        stride_vr,
        stride_vh,
        kv_head,
        seq,
        kv_start_ptr,
        block_table_ptr,
        bt_stride,
        chunk_start,
        chunk_end,
        kv_len,
        scale_log2,
        WINDOW: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        D: tl.constexpr,
        PAGED: tl.constexpr,
        PAGE: tl.constexpr,
    ):
        """Online softmax over keys ``[chunk_start, chunk_end)`` from the empty state."""

        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
        offs_d = tl.arange(0, D)
        for start_n in range(chunk_start, chunk_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            kv_valid = offs_n < kv_len
            rows = _kv_rows(
                seq,
                tl.where(kv_valid, offs_n, 0),
                kv_start_ptr,
                block_table_ptr,
                bt_stride,
                PAGED,
                PAGE,
            )
            k = tl.load(
                k_ptr + rows[:, None] * stride_kr + kv_head * stride_kh + offs_d[None, :],
                mask=kv_valid[:, None],
                other=0.0,
            )
            v = tl.load(
                v_ptr + rows[:, None] * stride_vr + kv_head * stride_vh + offs_d[None, :],
                mask=kv_valid[:, None],
                other=0.0,
            )
            x = tl.dot(q, tl.trans(k)) * scale_log2
            visible = kv_valid[None, :] & (offs_n[None, :] <= q_pos[:, None])
            if WINDOW:
                visible = visible & (offs_n[None, :] > q_pos[:, None] - WINDOW)
            x = tl.where(visible, x, float("-inf"))
            row_max = tl.max(x, 1)
            block_empty = row_max == float("-inf")
            m_new = tl.maximum(m_i, row_max)
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_safe)
            p = tl.exp2(x - m_safe[:, None])
            l_blk = _fold64(p, BLOCK_M)
            acc_new = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
            l_new = l_i * alpha + l_blk
            acc = tl.where(block_empty[:, None], acc, acc_new)
            l_i = tl.where(block_empty, l_i, l_new)
            m_i = tl.where(block_empty, m_i, m_new)
        return m_i, l_i, acc

    @triton.jit
    def _merge(m, l_i, acc, mc, lc, accc):
        """Merge chunk state ``(mc, lc, accc)`` into the running state (contract section 4.3)."""

        chunk_empty = mc == float("-inf")
        prev_empty = m == float("-inf")
        m_new = tl.maximum(m, mc)
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        a = tl.exp2(m - m_safe)
        b = tl.exp2(mc - m_safe)
        acc_merged = acc * a[:, None] + accc * b[:, None]
        l_merged = l_i * a + lc * b
        acc_out = tl.where(
            chunk_empty[:, None], acc, tl.where(prev_empty[:, None], accc, acc_merged)
        )
        l_out = tl.where(chunk_empty, l_i, tl.where(prev_empty, lc, l_merged))
        m_out = tl.where(chunk_empty, m, m_new)
        return m_out, l_out, acc_out

    @triton.jit
    def _epilogue(
        m_i,
        l_i,
        acc,
        g_ptr,
        y_ptr,
        ob_ptr,
        lse_ptr,
        tok,
        head,
        row_valid,
        stride_gt,
        stride_yt,
        stride_obt,
        stride_lh,
        log2e_c,
        D: tl.constexpr,
        SAVE_AUX: tl.constexpr,
        PTX: tl.constexpr,
    ):
        offs_d = tl.arange(0, D)
        nonempty = l_i > 0.0
        l_div = tl.where(nonempty, l_i, 1.0)
        o = tl.div_rn(acc, l_div[:, None]) + 0.0
        o = tl.where(nonempty[:, None], o, 0.0)
        ob = o.to(tl.bfloat16)
        col = head * D + offs_d
        g = tl.load(
            g_ptr + tok[:, None] * stride_gt + col[None, :], mask=row_valid[:, None], other=0.0
        ).to(tl.float32)
        s = _sigmoid(g, log2e_c)
        y = (ob.to(tl.float32) * s).to(tl.bfloat16)
        tl.store(y_ptr + tok[:, None] * stride_yt + col[None, :], y, mask=row_valid[:, None])
        if SAVE_AUX:
            tl.store(ob_ptr + tok[:, None] * stride_obt + col[None, :], ob, mask=row_valid[:, None])
            lse2 = tl.where(nonempty, m_i + _log2(l_div, PTX), float("-inf"))
            tl.store(lse_ptr + head * stride_lh + tok, lse2, mask=row_valid)

    @triton.jit
    def _fwd_monolithic_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        y_ptr,
        ob_ptr,
        lse_ptr,
        cu_q_ptr,
        seqlen_k_ptr,
        kv_start_ptr,
        block_table_ptr,
        bt_stride,
        stride_qt,
        stride_qh,
        stride_kr,
        stride_kh,
        stride_vr,
        stride_vh,
        stride_gt,
        stride_yt,
        stride_obt,
        stride_lh,
        scale_log2,
        log2e_c,
        GROUP_SIZE: tl.constexpr,
        WINDOW: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        CHUNK: tl.constexpr,
        D: tl.constexpr,
        PAGED: tl.constexpr,
        PAGE: tl.constexpr,
        SAVE_AUX: tl.constexpr,
        PTX: tl.constexpr,
    ):
        """One program per (query tile of one head, head, sequence); chunks evaluated in order."""

        tile = tl.program_id(0)
        head = tl.program_id(1)
        seq = tl.program_id(2)
        q_start = tl.load(cu_q_ptr + seq)
        q_len = tl.load(cu_q_ptr + seq + 1) - q_start
        start_m = tile * BLOCK_M
        if start_m >= q_len:
            return
        kv_len = tl.load(seqlen_k_ptr + seq)
        kv_head = head // GROUP_SIZE
        offs_m = start_m + tl.arange(0, BLOCK_M)
        row_valid = offs_m < q_len
        offs_d = tl.arange(0, D)
        tok = (q_start + offs_m).to(tl.int64)
        q = tl.load(
            q_ptr + tok[:, None] * stride_qt + head * stride_qh + offs_d[None, :],
            mask=row_valid[:, None],
            other=0.0,
        )
        q_pos = tl.where(row_valid, kv_len - q_len + offs_m, -1)
        tile_kv_end = tl.minimum(kv_len, kv_len - q_len + start_m + BLOCK_M)
        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
        num_chunks = tl.cdiv(tile_kv_end, CHUNK)
        first_chunk = 0
        if WINDOW:
            first_chunk = tl.maximum(kv_len - q_len + start_m - WINDOW + 1, 0) // CHUNK
        for chunk in range(first_chunk, num_chunks):
            chunk_start = chunk * CHUNK
            chunk_end = tl.minimum(chunk_start + CHUNK, tile_kv_end)
            mc, lc, accc = _chunk_state(
                q,
                q_pos,
                k_ptr,
                v_ptr,
                stride_kr,
                stride_kh,
                stride_vr,
                stride_vh,
                kv_head,
                seq,
                kv_start_ptr,
                block_table_ptr,
                bt_stride,
                chunk_start,
                chunk_end,
                kv_len,
                scale_log2,
                WINDOW,
                BLOCK_M,
                BLOCK_N,
                D,
                PAGED,
                PAGE,
            )
            m_i, l_i, acc = _merge(m_i, l_i, acc, mc, lc, accc)
        _epilogue(
            m_i,
            l_i,
            acc,
            g_ptr,
            y_ptr,
            ob_ptr,
            lse_ptr,
            tok,
            head,
            row_valid,
            stride_gt,
            stride_yt,
            stride_obt,
            stride_lh,
            log2e_c,
            D,
            SAVE_AUX,
            PTX,
        )

    @triton.jit
    def _fwd_split_partial_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        pm_ptr,
        pl_ptr,
        pacc_ptr,
        cu_q_ptr,
        seqlen_k_ptr,
        kv_start_ptr,
        block_table_ptr,
        bt_stride,
        stride_qt,
        stride_qh,
        stride_kr,
        stride_kh,
        stride_vr,
        stride_vh,
        stride_pc,
        stride_pt,
        stride_pacc_c,
        stride_pacc_t,
        scale_log2,
        GROUP_SIZE: tl.constexpr,
        WINDOW: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        CHUNK: tl.constexpr,
        D: tl.constexpr,
        PAGED: tl.constexpr,
        PAGE: tl.constexpr,
    ):
        """One program per (chunk, kv head, sequence); rows pack (query token, group head)."""

        chunk = tl.program_id(0)
        kv_head = tl.program_id(1)
        seq = tl.program_id(2)
        q_start = tl.load(cu_q_ptr + seq)
        q_len = tl.load(cu_q_ptr + seq + 1) - q_start
        kv_len = tl.load(seqlen_k_ptr + seq)
        # One query per live row. Only the scratch slots are rebased.
        first = tl.maximum(kv_len - WINDOW, 0) // CHUNK if WINDOW else 0
        chunk_start = (first + chunk) * CHUNK
        if chunk_start >= kv_len:
            return
        chunk_end = tl.minimum(chunk_start + CHUNK, kv_len)
        rows = tl.arange(0, BLOCK_M)
        row_q = rows // GROUP_SIZE
        row_h = rows % GROUP_SIZE
        row_valid = row_q < q_len
        head = kv_head * GROUP_SIZE + row_h
        offs_d = tl.arange(0, D)
        tok = (q_start + row_q).to(tl.int64)
        q = tl.load(
            q_ptr + tok[:, None] * stride_qt + head[:, None] * stride_qh + offs_d[None, :],
            mask=row_valid[:, None],
            other=0.0,
        )
        q_pos = tl.where(row_valid, kv_len - q_len + row_q, -1)
        mc, lc, accc = _chunk_state(
            q,
            q_pos,
            k_ptr,
            v_ptr,
            stride_kr,
            stride_kh,
            stride_vr,
            stride_vh,
            kv_head,
            seq,
            kv_start_ptr,
            block_table_ptr,
            bt_stride,
            chunk_start,
            chunk_end,
            kv_len,
            scale_log2,
            WINDOW,
            BLOCK_M,
            BLOCK_N,
            D,
            PAGED,
            PAGE,
        )
        state = _offset(chunk, stride_pc) + tok * stride_pt + head
        tl.store(pm_ptr + state, mc, mask=row_valid)
        tl.store(pl_ptr + state, lc, mask=row_valid)
        tl.store(
            pacc_ptr
            + _offset(chunk, stride_pacc_c)
            + tok[:, None] * stride_pacc_t
            + head[:, None] * D
            + offs_d[None, :],
            accc,
            mask=row_valid[:, None],
        )

    @triton.jit
    def _fwd_split_merge_kernel(
        pm_ptr,
        pl_ptr,
        pacc_ptr,
        g_ptr,
        y_ptr,
        ob_ptr,
        lse_ptr,
        seq_of_tok_ptr,
        seqlen_k_ptr,
        stride_pc,
        stride_pt,
        stride_pacc_c,
        stride_pacc_t,
        stride_gt,
        stride_yt,
        stride_obt,
        stride_lh,
        log2e_c,
        CHUNK: tl.constexpr,
        WINDOW: tl.constexpr,
        D: tl.constexpr,
        SAVE_AUX: tl.constexpr,
        PTX: tl.constexpr,
    ):
        """One program per (token, head). Keep each head's chunk reduction in ascending order."""

        tok = tl.program_id(0).to(tl.int64)
        seq = tl.load(seq_of_tok_ptr + tok)
        kv_len = tl.load(seqlen_k_ptr + seq)
        first = tl.maximum(kv_len - WINDOW, 0) // CHUNK if WINDOW else 0
        num_chunks = tl.cdiv(kv_len, CHUNK) - first
        heads = tl.program_id(1) + tl.arange(0, 1)
        offs_d = tl.arange(0, D)
        state = tok * stride_pt + heads
        acc_base = pacc_ptr + tok * stride_pacc_t + heads[:, None] * D + offs_d[None, :]
        m = tl.full((1,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((1,), dtype=tl.float32)
        acc = tl.zeros((1, D), dtype=tl.float32)
        for chunk in range(0, num_chunks):
            mc = tl.load(pm_ptr + _offset(chunk, stride_pc) + state)
            lc = tl.load(pl_ptr + _offset(chunk, stride_pc) + state)
            accc = tl.load(acc_base + _offset(chunk, stride_pacc_c))
            m, l_i, acc = _merge(m, l_i, acc, mc, lc, accc)
        toks = tl.full((1,), 0, tl.int64) + tok
        # Each program writes one head of the token.
        nonempty = l_i > 0.0
        l_div = tl.where(nonempty, l_i, 1.0)
        o = tl.div_rn(acc, l_div[:, None]) + 0.0
        o = tl.where(nonempty[:, None], o, 0.0)
        ob = o.to(tl.bfloat16)
        col = heads[:, None] * D + offs_d[None, :]
        g = tl.load(g_ptr + tok * stride_gt + col).to(tl.float32)
        s = _sigmoid(g, log2e_c)
        y = (ob.to(tl.float32) * s).to(tl.bfloat16)
        tl.store(y_ptr + tok * stride_yt + col, y)
        if SAVE_AUX:
            tl.store(ob_ptr + tok * stride_obt + col, ob)
            lse2 = tl.where(nonempty, m + _log2(l_div, PTX), float("-inf"))
            tl.store(lse_ptr + heads * stride_lh + toks, lse2)

    # ------------------------------------------------------------------ backward

    @triton.jit
    def _bwd_preprocess_kernel(
        dy_ptr,
        g_ptr,
        ob_ptr,
        do_ptr,
        do_lo_ptr,
        dg_ptr,
        T,
        log2e_c,
        NUM_HEADS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Per (token, head) row: ``dO = B(F(dy) s)`` and ``dg = B((F(dy) F(O_b)) (s (1 - s)))``."""

        pt = tl.program_id(0)
        head = tl.program_id(1)
        toks = pt * BLOCK_T + tl.arange(0, BLOCK_T)
        valid = toks < T
        offs_d = tl.arange(0, D)
        idx = toks[:, None].to(tl.int64) * (NUM_HEADS * D) + head * D + offs_d[None, :]
        dy = tl.load(dy_ptr + idx, mask=valid[:, None], other=0.0).to(tl.float32)
        g = tl.load(g_ptr + idx, mask=valid[:, None], other=0.0).to(tl.float32)
        ob = tl.load(ob_ptr + idx, mask=valid[:, None], other=0.0).to(tl.float32)
        s = _sigmoid(g, log2e_c)
        # Keep the low term for dP when two visible keys have nearly equal gradients.
        grad = dy * s
        do = grad.to(tl.bfloat16)
        do_lo = (grad - do.to(tl.float32)).to(tl.bfloat16)
        dg = ((dy * ob) * (s * (1.0 - s))).to(tl.bfloat16)
        tl.store(do_ptr + idx, do, mask=valid[:, None])
        tl.store(do_lo_ptr + idx, do_lo, mask=valid[:, None])
        tl.store(dg_ptr + idx, dg, mask=valid[:, None])

    @triton.jit
    def _bwd_delta_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        do_lo_ptr,
        lse_ptr,
        delta_ptr,
        cu_ptr,
        stride_qt,
        stride_qh,
        stride_kt,
        stride_kh,
        stride_vt,
        stride_vh,
        stride_dot,
        stride_doh,
        stride_lh,
        scale_log2,
        GROUP_SIZE: tl.constexpr,
        WINDOW: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        D: tl.constexpr,
    ):
        """Store the row mean of dP as a center and a residual (contract section 5)."""

        tile = tl.program_id(0)
        head = tl.program_id(1)
        seq = tl.program_id(2)
        start = tl.load(cu_ptr + seq)
        length = tl.load(cu_ptr + seq + 1) - start
        start_m = tile * BLOCK_M
        if start_m >= length:
            return
        kv_head = head // GROUP_SIZE
        offs_m = start_m + tl.arange(0, BLOCK_M)
        row_valid = offs_m < length
        offs_d = tl.arange(0, D)
        tok = (start + offs_m).to(tl.int64)
        q = tl.load(
            q_ptr + tok[:, None] * stride_qt + head * stride_qh + offs_d[None, :],
            mask=row_valid[:, None],
            other=0.0,
        )
        do_idx = tok[:, None] * stride_dot + head * stride_doh + offs_d[None, :]
        do = tl.load(do_ptr + do_idx, mask=row_valid[:, None], other=0.0)
        do_lo = tl.load(do_lo_ptr + do_idx, mask=row_valid[:, None], other=0.0)
        lse = tl.load(lse_ptr + head * stride_lh + tok, mask=row_valid, other=float("-inf"))
        row_live = row_valid & (lse > float("-inf"))
        lse_safe = tl.where(row_live, lse, 0.0)
        center = tl.zeros((BLOCK_M,), dtype=tl.float32)
        mass = tl.zeros((BLOCK_M,), dtype=tl.float32)
        delta = tl.zeros((BLOCK_M,), dtype=tl.float32)
        end_n = tl.minimum(length, start_m + BLOCK_M)
        first_n = tl.maximum(start_m - WINDOW, 0) if WINDOW else 0
        for start_n in range(first_n, end_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            kv_valid = offs_n < length
            ktok = (start + offs_n).to(tl.int64)
            k = tl.load(
                k_ptr + ktok[:, None] * stride_kt + kv_head * stride_kh + offs_d[None, :],
                mask=kv_valid[:, None],
                other=0.0,
            )
            v = tl.load(
                v_ptr + ktok[:, None] * stride_vt + kv_head * stride_vh + offs_d[None, :],
                mask=kv_valid[:, None],
                other=0.0,
            )
            x = tl.dot(q, tl.trans(k)) * scale_log2
            visible = row_live[:, None] & kv_valid[None, :] & (offs_n[None, :] <= offs_m[:, None])
            if WINDOW:
                visible = visible & (offs_n[None, :] > offs_m[:, None] - WINDOW)
            p = tl.where(visible, tl.exp2(x - lse_safe[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            dp = tl.dot(do_lo, tl.trans(v), dp)
            # If a key dominates, form the residual from the other keys directly.
            dominant = p > 0.75
            tail = tl.where(dominant, 0.0, p)
            center = center + _fold64(tl.where(dominant, dp, 0.0), BLOCK_M)
            mass = mass + _fold64(tail, BLOCK_M)
            delta = delta + _fold64(tail * dp, BLOCK_M)
        row = 2 * head.to(tl.int64) * stride_lh + tok
        tl.store(delta_ptr + row, center, mask=row_valid)
        tl.store(delta_ptr + row + stride_lh, delta - center * mass, mask=row_valid)

    @triton.jit
    def _bwd_dq_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        do_lo_ptr,
        lse_ptr,
        delta_ptr,
        dq_ptr,
        cu_ptr,
        stride_qt,
        stride_qh,
        stride_kt,
        stride_kh,
        stride_vt,
        stride_vh,
        stride_dot,
        stride_doh,
        stride_lh,
        stride_dqt,
        stride_dqh,
        scale_log2,
        sm_scale,
        GROUP_SIZE: tl.constexpr,
        WINDOW: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        D: tl.constexpr,
    ):
        tile = tl.program_id(0)
        head = tl.program_id(1)
        seq = tl.program_id(2)
        start = tl.load(cu_ptr + seq)
        length = tl.load(cu_ptr + seq + 1) - start
        start_m = tile * BLOCK_M
        if start_m >= length:
            return
        kv_head = head // GROUP_SIZE
        offs_m = start_m + tl.arange(0, BLOCK_M)
        row_valid = offs_m < length
        offs_d = tl.arange(0, D)
        tok = (start + offs_m).to(tl.int64)
        q = tl.load(
            q_ptr + tok[:, None] * stride_qt + head * stride_qh + offs_d[None, :],
            mask=row_valid[:, None],
            other=0.0,
        )
        do_idx = tok[:, None] * stride_dot + head * stride_doh + offs_d[None, :]
        do = tl.load(do_ptr + do_idx, mask=row_valid[:, None], other=0.0)
        do_lo = tl.load(do_lo_ptr + do_idx, mask=row_valid[:, None], other=0.0)
        lse = tl.load(lse_ptr + head * stride_lh + tok, mask=row_valid, other=float("-inf"))
        row_live = row_valid & (lse > float("-inf"))
        lse_safe = tl.where(row_live, lse, 0.0)
        row = 2 * head.to(tl.int64) * stride_lh + tok
        center = tl.load(delta_ptr + row, mask=row_valid, other=0.0)
        delta = tl.load(delta_ptr + row + stride_lh, mask=row_valid, other=0.0)
        dq = tl.zeros((BLOCK_M, D), dtype=tl.float32)
        end_n = tl.minimum(length, start_m + BLOCK_M)
        first_n = tl.maximum(start_m - WINDOW, 0) if WINDOW else 0
        for start_n in range(first_n, end_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            kv_valid = offs_n < length
            ktok = (start + offs_n).to(tl.int64)
            k = tl.load(
                k_ptr + ktok[:, None] * stride_kt + kv_head * stride_kh + offs_d[None, :],
                mask=kv_valid[:, None],
                other=0.0,
            )
            v = tl.load(
                v_ptr + ktok[:, None] * stride_vt + kv_head * stride_vh + offs_d[None, :],
                mask=kv_valid[:, None],
                other=0.0,
            )
            x = tl.dot(q, tl.trans(k)) * scale_log2
            visible = row_live[:, None] & kv_valid[None, :] & (offs_n[None, :] <= offs_m[:, None])
            if WINDOW:
                visible = visible & (offs_n[None, :] > offs_m[:, None] - WINDOW)
            p = tl.where(visible, tl.exp2(x - lse_safe[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            dp = tl.dot(do_lo, tl.trans(v), dp)
            ds = p * ((dp - center[:, None]) - delta[:, None])
            # ds as hi + lo BF16 halves on one accumulation chain (about 16 mantissa bits).
            ds_hi = ds.to(tl.bfloat16)
            dq = tl.dot(ds_hi, k, dq)
            dq = tl.dot((ds - ds_hi.to(tl.float32)).to(tl.bfloat16), k, dq)
        dq = (dq * sm_scale).to(tl.bfloat16)
        tl.store(
            dq_ptr + tok[:, None] * stride_dqt + head * stride_dqh + offs_d[None, :],
            dq,
            mask=row_valid[:, None],
        )

    @triton.jit
    def _bwd_dkdv_partial_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        do_lo_ptr,
        lse_ptr,
        delta_ptr,
        pdk_ptr,
        pdv_ptr,
        cu_ptr,
        key_start,
        stride_qt,
        stride_qh,
        stride_kt,
        stride_kh,
        stride_vt,
        stride_vh,
        stride_dot,
        stride_doh,
        stride_lh,
        stride_pc,
        stride_pg,
        stride_pt,
        stride_ph,
        scale_log2,
        GROUP_SIZE: tl.constexpr,
        HEAD_GROUP: tl.constexpr,
        NUM_CHUNKS: tl.constexpr,
        WINDOW: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        D: tl.constexpr,
    ):
        """One program per (key block, kv head x group x chunk, sequence).

        The partial covers the group's heads in ascending order and, for each head, the query
        rows of the chunk in ascending ``BLOCK_M`` tiles, all chained on one accumulator.
        """

        nb = tl.program_id(0)
        # Pack chunks with the fixed head groups so grid.z grows only with batch.
        hg = tl.program_id(1) // NUM_CHUNKS
        chunk = tl.program_id(1) % NUM_CHUNKS
        seq = tl.program_id(2)
        kv_head = hg // (GROUP_SIZE // HEAD_GROUP)
        grp = hg % (GROUP_SIZE // HEAD_GROUP)
        start = tl.load(cu_ptr + seq)
        length = tl.load(cu_ptr + seq + 1) - start
        start_n = key_start + nb * BLOCK_N
        if start_n >= length:
            return
        chunk_len = (length + NUM_CHUNKS - 1) // NUM_CHUNKS
        c0 = tl.minimum(chunk * chunk_len, length)
        c1 = tl.minimum(c0 + chunk_len, length)
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kv_valid = offs_n < length
        offs_d = tl.arange(0, D)
        ktok = (start + offs_n).to(tl.int64)
        k = tl.load(
            k_ptr + ktok[:, None] * stride_kt + kv_head * stride_kh + offs_d[None, :],
            mask=kv_valid[:, None],
            other=0.0,
        )
        v = tl.load(
            v_ptr + ktok[:, None] * stride_vt + kv_head * stride_vh + offs_d[None, :],
            mask=kv_valid[:, None],
            other=0.0,
        )
        dk = tl.zeros((BLOCK_N, D), dtype=tl.float32)
        dv = tl.zeros((BLOCK_N, D), dtype=tl.float32)
        # Tiles whose last query precedes the key block contribute nothing and are skipped.
        first_m = c0 + tl.maximum(((start_n - c0) // BLOCK_M) * BLOCK_M, 0)
        stop_m = tl.minimum(c1, start_n + BLOCK_N - 1 + WINDOW) if WINDOW else c1
        for hh in range(0, HEAD_GROUP):
            head = kv_head * GROUP_SIZE + grp * HEAD_GROUP + hh
            for start_m in range(first_m, stop_m, BLOCK_M):
                offs_m = start_m + tl.arange(0, BLOCK_M)
                row_valid = offs_m < c1
                tok = (start + offs_m).to(tl.int64)
                q = tl.load(
                    q_ptr + tok[:, None] * stride_qt + head * stride_qh + offs_d[None, :],
                    mask=row_valid[:, None],
                    other=0.0,
                )
                do_idx = tok[:, None] * stride_dot + head * stride_doh + offs_d[None, :]
                do = tl.load(do_ptr + do_idx, mask=row_valid[:, None], other=0.0)
                do_lo = tl.load(do_lo_ptr + do_idx, mask=row_valid[:, None], other=0.0)
                lse = tl.load(lse_ptr + head * stride_lh + tok, mask=row_valid, other=float("-inf"))
                row_live = row_valid & (lse > float("-inf"))
                lse_safe = tl.where(row_live, lse, 0.0)
                row = 2 * head.to(tl.int64) * stride_lh + tok
                center = tl.load(delta_ptr + row, mask=row_valid, other=0.0)
                delta = tl.load(delta_ptr + row + stride_lh, mask=row_valid, other=0.0)
                xt = tl.dot(k, tl.trans(q)) * scale_log2
                vis = kv_valid[:, None] & row_live[None, :] & (offs_n[:, None] <= offs_m[None, :])
                if WINDOW:
                    vis = vis & (offs_n[:, None] > offs_m[None, :] - WINDOW)
                pt = tl.where(vis, tl.exp2(xt - lse_safe[None, :]), 0.0)
                dv = tl.dot(pt.to(tl.bfloat16), do, dv)
                dpt = tl.dot(v, tl.trans(do))
                dpt = tl.dot(v, tl.trans(do_lo), dpt)
                dst = pt * ((dpt - center[None, :]) - delta[None, :])
                dst_hi = dst.to(tl.bfloat16)
                dk = tl.dot(dst_hi, q, dk)
                dk = tl.dot((dst - dst_hi.to(tl.float32)).to(tl.bfloat16), q, dk)
        base = (
            _offset(chunk, stride_pc)
            + _offset(grp, stride_pg)
            + (ktok[:, None] - key_start) * stride_pt
            + kv_head * stride_ph
        )
        tl.store(pdk_ptr + base + offs_d[None, :], dk, mask=kv_valid[:, None])
        tl.store(pdv_ptr + base + offs_d[None, :], dv, mask=kv_valid[:, None])

    @triton.jit
    def _tree8(p_ptr, base, stride_c, D: tl.constexpr):
        stride_c = stride_c.to(tl.int64)
        offs_d = tl.arange(0, D)
        c0 = tl.load(p_ptr + base + 0 * stride_c + offs_d)
        c1 = tl.load(p_ptr + base + 1 * stride_c + offs_d)
        c2 = tl.load(p_ptr + base + 2 * stride_c + offs_d)
        c3 = tl.load(p_ptr + base + 3 * stride_c + offs_d)
        c4 = tl.load(p_ptr + base + 4 * stride_c + offs_d)
        c5 = tl.load(p_ptr + base + 5 * stride_c + offs_d)
        c6 = tl.load(p_ptr + base + 6 * stride_c + offs_d)
        c7 = tl.load(p_ptr + base + 7 * stride_c + offs_d)
        return ((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7))

    @triton.jit
    def _bwd_combine_kernel(
        pdk_ptr,
        pdv_ptr,
        dk_ptr,
        dv_ptr,
        stride_pc,
        stride_pg,
        stride_pt,
        stride_ph,
        stride_dkt,
        stride_dkh,
        stride_dvt,
        stride_dvh,
        sm_scale,
        GROUPS: tl.constexpr,
        D: tl.constexpr,
    ):
        """Canonical tree: 8 chunk partials per group, then the 4 groups (contract section 5)."""

        tok = tl.program_id(0).to(tl.int64)
        kv_head = tl.program_id(1)
        offs_d = tl.arange(0, D)
        base = tok * stride_pt + kv_head * stride_ph
        # Only TP1/2 own all four groups. TP4/8 return FP32 subtree
        # roots to be combined in the replica set before scaling and casting.
        k0 = _tree8(pdk_ptr, base, stride_pc, D)
        v0 = _tree8(pdv_ptr, base, stride_pc, D)
        if GROUPS >= 2:
            k0 += _tree8(pdk_ptr, base + _offset(1, stride_pg), stride_pc, D)
            v0 += _tree8(pdv_ptr, base + _offset(1, stride_pg), stride_pc, D)
        if GROUPS == 4:
            k2 = _tree8(pdk_ptr, base + _offset(2, stride_pg), stride_pc, D)
            k3 = _tree8(pdk_ptr, base + _offset(3, stride_pg), stride_pc, D)
            v2 = _tree8(pdv_ptr, base + _offset(2, stride_pg), stride_pc, D)
            v3 = _tree8(pdv_ptr, base + _offset(3, stride_pg), stride_pc, D)
            k0 = (k0 + (k2 + k3)) * sm_scale
            v0 = v0 + (v2 + v3)
        tl.store(dk_ptr + tok * stride_dkt + kv_head * stride_dkh + offs_d, k0)
        tl.store(dv_ptr + tok * stride_dvt + kv_head * stride_dvh + offs_d, v0)

    @triton.jit
    def _check_pages_kernel(
        cu, lens, table, packed, pages, batch, width, PAGE: tl.constexpr, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0)
        n = tl.load(lens + row)
        col = tl.arange(0, BLOCK)
        used = (col < width) & (col * PAGE < n)
        page = tl.load(table + _page_offset(row, width) + col, mask=used, other=0)
        bad = used & ((page < 0) | (page >= pages))
        tl.store(packed + row, tl.load(cu + row))
        if row == 0:
            tl.store(packed + batch, tl.load(cu + batch))
        tl.store(packed + batch + 1 + row, n)
        tl.store(packed + 2 * batch + 1 + row, tl.max(bad.to(tl.int32), 0))

    @triton.jit
    def _write_kv_cache_kernel(
        k_ptr, v_ptr, kc_ptr, vc_ptr, slot_ptr, stride_kt, stride_vt, ROW: tl.constexpr
    ):
        tok = tl.program_id(0).to(tl.int64)
        slot = tl.load(slot_ptr + tok).to(tl.int64)
        if slot < 0:
            return
        offs = tl.arange(0, ROW)
        tl.store(kc_ptr + slot * ROW + offs, tl.load(k_ptr + tok * stride_kt + offs))
        tl.store(vc_ptr + slot * ROW + offs, tl.load(v_ptr + tok * stride_vt + offs))


_COMPILE = {"enable_fp_fusion": False}


def _ptx() -> bool:
    """Emit PTX ``lg2.approx.ftz`` (NVIDIA); ROCm uses ``tl.log2``."""

    return torch.version.hip is None


def _require_triton():
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is unavailable; the strict Triton gated attention cannot run")


def check_pages(cu, lens, table, pages):
    """Pack offsets, lengths and one invalid-page flag per row for one host read."""
    _require_triton()
    batch, width = table.shape
    packed = cu.new_empty(3 * batch + 1)
    # Longer sequences are rejected on the host before attention can read them.
    block = triton.next_power_of_2(max(1, min(width, MAX_CONTEXT // PAGE_SIZE)))
    with torch.cuda.device(cu.device):
        _check_pages_kernel[(batch,)](
            cu, lens, table, packed, pages, batch, width, PAGE_SIZE, block
        )
    return packed


def forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    seqlen_k: torch.Tensor,
    max_seqlen_q: int,
    kv_start: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    schedule: str = "auto",
    save_aux: bool = False,
    seq_of_token: torch.Tensor | None = None,
    max_seqlen_k: int | None = None,
    local: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Gated attention forward; inputs are validated by the caller (``rl_engine.ops``).

    Contiguous K/V (``kv_start`` given): ``k/v [Tk, Hk, D]``. Paged K/V (``block_table``
    given): ``k/v [pages, PAGE_SIZE, Hk, D]`` viewed as rows of ``Hk * D``.
    Returns ``(y [T, Hq * D], O_b or None, lse2 [Hq, T] or None)``.
    """

    _require_triton()
    hq, hk = q.shape[1], k.shape[-2]
    group = hq // hk
    total_q = q.shape[0]
    y = torch.empty((total_q, hq * HEAD_DIM), dtype=q.dtype, device=q.device)
    ob = torch.empty_like(y) if save_aux else y.new_empty(0)
    lse = (
        torch.empty((hq, total_q), dtype=torch.float32, device=q.device)
        if save_aux
        else torch.empty(0, dtype=torch.float32, device=q.device)
    )
    if total_q == 0:
        return y, (ob if save_aux else None), (lse if save_aux else None)
    paged = block_table is not None
    if block_table is not None:
        kr, vr = k.view(-1, hk, HEAD_DIM), v.view(-1, hk, HEAD_DIM)
        bt, bt_stride, kv_start_t = block_table, block_table.stride(0), seqlen_k
    else:
        kr, vr = k, v
        bt, bt_stride, kv_start_t = seqlen_k, 0, kv_start
    batch = cu_seqlens_q.numel() - 1
    if schedule == "auto":
        schedule = (
            "split" if max_seqlen_q * group <= SCHEDULES["fwd_split"]["BLOCK_M"] else ("monolithic")
        )
    common = dict(
        GROUP_SIZE=group, BLOCK_N=BLOCK_N, CHUNK=CHUNK_KV, D=HEAD_DIM, PAGED=paged, PAGE=PAGE_SIZE
    )
    if schedule == "monolithic":
        sch = SCHEDULES["fwd_monolithic"]
        grid = (triton.cdiv(max_seqlen_q, sch["BLOCK_M"]), hq, batch)
        _fwd_monolithic_kernel[grid](
            q,
            kr,
            vr,
            gate,
            y,
            ob if save_aux else y,
            lse if save_aux else y,
            cu_seqlens_q,
            seqlen_k,
            kv_start_t,
            bt,
            bt_stride,
            q.stride(0),
            q.stride(1),
            kr.stride(0),
            kr.stride(1),
            vr.stride(0),
            vr.stride(1),
            gate.stride(0),
            y.stride(0),
            y.stride(0),
            lse.stride(0) if save_aux else 0,
            SCALE_LOG2,
            LOG2E,
            WINDOW=LOCAL_WINDOW if local else 0,
            BLOCK_M=sch["BLOCK_M"],
            SAVE_AUX=save_aux,
            PTX=_ptx(),
            num_warps=sch["num_warps"],
            **common,
            **_COMPILE,
        )
        return y, (ob if save_aux else None), (lse if save_aux else None)
    if schedule != "split":
        raise ValueError("schedule must be 'auto', 'monolithic' or 'split'")
    sch = SCHEDULES["fwd_split"]
    if max_seqlen_q * group > sch["BLOCK_M"]:
        raise ValueError("split schedule requires max_seqlen_q * group <= BLOCK_M")
    max_kv = int(max_seqlen_k) if max_seqlen_k is not None else int(seqlen_k.max().item())
    if local:
        max_kv = min(max_kv, LOCAL_WINDOW + CHUNK_KV - 1)
    num_chunks = max(triton.cdiv(max_kv, CHUNK_KV), 1)
    pm = torch.empty((num_chunks, total_q, hq), dtype=torch.float32, device=q.device)
    pl = torch.empty_like(pm)
    pacc = torch.empty((num_chunks, total_q, hq, HEAD_DIM), dtype=torch.float32, device=q.device)
    # Merge reads only the chunks written for the current sequence.
    _fwd_split_partial_kernel[(num_chunks, hk, batch)](
        q,
        kr,
        vr,
        pm,
        pl,
        pacc,
        cu_seqlens_q,
        seqlen_k,
        kv_start_t,
        bt,
        bt_stride,
        q.stride(0),
        q.stride(1),
        kr.stride(0),
        kr.stride(1),
        vr.stride(0),
        vr.stride(1),
        pm.stride(0),
        pm.stride(1),
        pacc.stride(0),
        pacc.stride(1),
        SCALE_LOG2,
        WINDOW=LOCAL_WINDOW if local else 0,
        BLOCK_M=sch["BLOCK_M"],
        num_warps=sch["num_warps"],
        **common,
        **_COMPILE,
    )
    if seq_of_token is None:
        tokens = torch.arange(total_q, dtype=torch.int32, device=q.device)
        seq_of_token = torch.searchsorted(cu_seqlens_q[1:], tokens, right=True).to(torch.int32)
    _fwd_split_merge_kernel[(total_q, hq)](
        pm,
        pl,
        pacc,
        gate,
        y,
        ob if save_aux else y,
        lse if save_aux else y,
        seq_of_token,
        seqlen_k,
        pm.stride(0),
        pm.stride(1),
        pacc.stride(0),
        pacc.stride(1),
        gate.stride(0),
        y.stride(0),
        y.stride(0),
        lse.stride(0) if save_aux else 0,
        LOG2E,
        CHUNK=CHUNK_KV,
        WINDOW=LOCAL_WINDOW if local else 0,
        D=HEAD_DIM,
        SAVE_AUX=save_aux,
        PTX=_ptx(),
        num_warps=SCHEDULES["fwd_merge"]["num_warps"],
        **_COMPILE,
    )
    return y, (ob if save_aux else None), (lse if save_aux else None)


def backward(
    dy: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    ob: torch.Tensor,
    lse: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    local: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Training backward (contract section 5); returns ``(dq, dk, dv, dgate)``."""

    _require_triton()
    hq, hk = q.shape[1], k.shape[-2]
    group = hq // hk
    total = q.shape[0]
    dq = torch.empty_like(q)
    dk = torch.empty_like(k, dtype=torch.float32 if group < GQA_GROUP else k.dtype)
    dv = torch.empty_like(dk)
    dgate = torch.empty_like(gate)
    if total == 0:
        return dq, dk, dv, dgate
    dy = dy.contiguous()
    batch = cu_seqlens.numel() - 1
    do = torch.empty((total, hq, HEAD_DIM), dtype=q.dtype, device=q.device)
    do_lo = torch.empty_like(do)
    delta = torch.empty((hq, 2, total), dtype=torch.float32, device=q.device)
    sch = SCHEDULES["bwd_preprocess"]
    _bwd_preprocess_kernel[(triton.cdiv(total, sch["BLOCK_T"]), hq)](
        dy,
        gate,
        ob,
        do,
        do_lo,
        dgate,
        total,
        LOG2E,
        NUM_HEADS=hq,
        D=HEAD_DIM,
        BLOCK_T=sch["BLOCK_T"],
        num_warps=sch["num_warps"],
        **_COMPILE,
    )
    sch = SCHEDULES["bwd_dq"]
    # Deep pipelines spill registers on H20, especially with both dK and dV live.
    # Keep the MMA tile sizes and reduction order fixed across architectures.
    _bwd_delta_kernel[(triton.cdiv(max_seqlen, sch["BLOCK_M"]), hq, batch)](
        q,
        k,
        v,
        do,
        do_lo,
        lse,
        delta,
        cu_seqlens,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        do.stride(0),
        do.stride(1),
        lse.stride(0),
        SCALE_LOG2,
        GROUP_SIZE=group,
        WINDOW=LOCAL_WINDOW if local else 0,
        BLOCK_M=sch["BLOCK_M"],
        BLOCK_N=BLOCK_N,
        D=HEAD_DIM,
        num_warps=sch["num_warps"],
        num_stages=1,
        **_COMPILE,
    )
    _bwd_dq_kernel[(triton.cdiv(max_seqlen, sch["BLOCK_M"]), hq, batch)](
        q,
        k,
        v,
        do,
        do_lo,
        lse,
        delta,
        dq,
        cu_seqlens,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        do.stride(0),
        do.stride(1),
        lse.stride(0),
        dq.stride(0),
        dq.stride(1),
        SCALE_LOG2,
        SM_SCALE,
        GROUP_SIZE=group,
        WINDOW=LOCAL_WINDOW if local else 0,
        BLOCK_M=sch["BLOCK_M"],
        BLOCK_N=BLOCK_N,
        D=HEAD_DIM,
        num_warps=sch["num_warps"],
        num_stages=2,
        **_COMPILE,
    )
    groups = group // CANONICAL_HEAD_GROUP
    # Stripe independent keys while keeping all eight query leaves per key.
    rows = min(total, 16384) if batch == 1 else total
    pdk = torch.empty(
        (CANONICAL_QUERY_CHUNKS, groups, rows, hk, HEAD_DIM),
        dtype=torch.float32,
        device=q.device,
    )
    pdv = torch.empty_like(pdk)
    sch = SCHEDULES["bwd_dkdv"]
    for first in range(0, total, rows):
        count = min(rows, total - first)
        keys = count if batch == 1 else max_seqlen
        _bwd_dkdv_partial_kernel[
            (triton.cdiv(keys, BLOCK_N), hk * groups * CANONICAL_QUERY_CHUNKS, batch)
        ](
            q,
            k,
            v,
            do,
            do_lo,
            lse,
            delta,
            pdk,
            pdv,
            cu_seqlens,
            first,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            do.stride(0),
            do.stride(1),
            lse.stride(0),
            pdk.stride(0),
            pdk.stride(1),
            pdk.stride(2),
            pdk.stride(3),
            SCALE_LOG2,
            GROUP_SIZE=group,
            HEAD_GROUP=CANONICAL_HEAD_GROUP,
            NUM_CHUNKS=CANONICAL_QUERY_CHUNKS,
            WINDOW=LOCAL_WINDOW if local else 0,
            BLOCK_M=sch["BLOCK_M"],
            BLOCK_N=BLOCK_N,
            D=HEAD_DIM,
            num_warps=sch["num_warps"],
            num_stages=1,
            **_COMPILE,
        )
        _bwd_combine_kernel[(count, hk)](
            pdk,
            pdv,
            dk[first:],
            dv[first:],
            pdk.stride(0),
            pdk.stride(1),
            pdk.stride(2),
            pdk.stride(3),
            dk.stride(0),
            dk.stride(1),
            dv.stride(0),
            dv.stride(1),
            SM_SCALE,
            GROUPS=groups,
            D=HEAD_DIM,
            num_warps=SCHEDULES["bwd_combine"]["num_warps"],
            **_COMPILE,
        )
    return dq, dk, dv, dgate


def write_kv_cache(k, v, k_cache, v_cache, slot_mapping) -> None:
    """Copy token rows of ``k/v [T, Hk, D]`` into ``[pages, PAGE_SIZE, Hk, D]`` caches."""

    _require_triton()
    if k.shape[0] == 0:
        return
    _write_kv_cache_kernel[(k.shape[0],)](
        k,
        v,
        k_cache,
        v_cache,
        slot_mapping,
        k.stride(0),
        v.stride(0),
        ROW=k.size(1) * HEAD_DIM,
        num_warps=1,
    )


class TritonGlobalGatedAttentionOp:
    """Strict Triton backend of ``global_gated_attention`` (training layout, autograd)."""

    backend = "triton"

    def __call__(self, q, k, v, gate, cu_seqlens, max_seqlen):
        return self.forward(q, k, v, gate, cu_seqlens, max_seqlen)

    def forward(self, q, k, v, gate, cu_seqlens, max_seqlen):
        from rl_engine.ops.attention.gated_attention import global_gated_attention

        return global_gated_attention(q, k, v, gate, cu_seqlens, max_seqlen, backend=self.backend)


__all__ = [
    "TritonGlobalGatedAttentionOp",
    "TritonLocalGatedAttentionOp",
    "BLOCK_N",
    "CANONICAL_HEAD_GROUP",
    "CANONICAL_QUERY_CHUNKS",
    "CHUNK_KV",
    "CONTRACT_ID",
    "HEAD_DIM",
    "LOG2E",
    "NUM_KV_HEADS",
    "NUM_Q_HEADS",
    "PAGE_SIZE",
    "SCALE_LOG2",
    "SCHEDULES",
    "SM_SCALE",
    "backward",
    "forward",
    "write_kv_cache",
]


class TritonLocalGatedAttentionOp(TritonGlobalGatedAttentionOp):
    def forward(self, q, k, v, gate, cu_seqlens, max_seqlen):
        from rl_engine.ops.attention.local_gated_attention import local_gated_attention

        return local_gated_attention(q, k, v, gate, cu_seqlens, max_seqlen, backend=self.backend)
