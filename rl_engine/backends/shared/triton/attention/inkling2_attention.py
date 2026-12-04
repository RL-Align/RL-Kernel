# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Batch-invariant Inkling 2 relative-bias attention (Triton, forward + backward).

Semantics follow Miles TorchTitan ``relative_attention`` (Inkling 2):

    s[i, j] = scale * q[i] . k[j] + rel[i, h, pos_i - pos_j]   (bias only if 0 <= d < extent)
    keep    = same document, 0 <= pos_i - pos_j, and pos_i - pos_j <= window (local layers)
    out[i]  = softmax(s[i, keep]) @ v,  lse[i] = logsumexp(s[i, keep])  (natural log, fp32)

``pos`` is the position inside the document (it restarts at 0 for every packed
document).  GQA maps query head ``h`` to KV head ``h // (Hq // Hkv)``.

Batch invariance
----------------
Every program owns ``BLOCK_M`` consecutive query positions of one document and one
query head; the block starts at a multiple of ``BLOCK_M`` of the *document position*,
never at a packed-buffer offset.  Key tiles start at multiples of ``BLOCK_N`` of the
document position as well and are visited in ascending order, from
``max(block_start - window, 0) // BLOCK_N`` to the tile holding the block end.  With
``BLOCK_M == BLOCK_N`` that list depends only on the row's position, so a query row
sees the same tiles, in the same order, with the same values, whether it comes from a
packed training batch, a prefill chunk or a decode step.  Unpacked, it also sits in
the same row of the MMA tile every time.  With ``pack_gqa`` (decode / verify) the query
heads of one KV head share a tile: row r holds position ``block_start + r // 4`` of
head ``r % 4`` (group 3 padded to 4), a runtime row mapping in the same compiled kernel.
The row's slot and neighbours change, its inputs, key tiles and operations do not; MMA
rows are independent, and the tests check packed == unpacked == training bitwise.
Which code path a (block, key tile) pair takes is also a function of the block start
only: on local layers the tiles strictly inside every row's window and before the
diagonal run without masks (bias still added), on full layers the tiles whose keys are
all visible and all at distance >= extent run without masks and without bias; window
edge, extent edge and diagonal tiles take the masked path.  There is no split-KV, no
autotuning and no shape-dependent configuration.  K/V addressing is a constexpr:
contiguous (training, chunked prefill: one kernel) or paged (decode / paged prefill:
a second kernel, page size a multiple of 64 so a key tile lies in one page, next
page prefetched).  Both compile the same attention arithmetic; only the address of a
K/V row differs, and the tests check the two layouts bitwise.  K/V rows at
or past the last query position are never loaded (unwritten cache slots may hold
NaN), and ``+ 0.0`` makes the sign of an all-zero output canonical.

Backward (training layout only) uses two kernels without atomics: ``dq`` + ``d_rel``
per query block (each ``(row, head, distance)`` gradient is written by exactly one
lane), and ``dk``/``dv`` per key block, looping over the query heads of the KV group
and then the query blocks in ascending order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl

BLOCK_M = 64
BLOCK_N = 64
NUM_WARPS = 4
NUM_STAGES = 2
BWD_BLOCK_M = 64
BWD_BLOCK_N = 64
# fixed per kernel (B200): dq spills heavily with 4 warps; dk/dv is fastest with 4 warps
BWD_DQ_NUM_WARPS = 8
BWD_DQ_NUM_STAGES = 3
BWD_DKV_NUM_WARPS = 4
BWD_DKV_NUM_STAGES = 1

# auto GQA packing when sequences average at most this many query tokens (decode, verify)
PACK_GQA_MAX_TOKENS_PER_SEQ = 16
_LOG2E = 1.4426950408889634


@triton.jit
def _tile_page(PT, seq, pt_stride, t, kv_len, page_size, BLOCK_N: tl.constexpr):
    # Page of key tile t.  page_size is a multiple of BLOCK_N, so a tile lies in one page.
    return tl.load(
        PT + seq.to(tl.int64) * pt_stride + (t * BLOCK_N) // page_size,
        mask=t * BLOCK_N < kv_len,
        other=0,
    ).to(tl.int64)


@triton.jit
def _scores(
    q,
    k,
    REL,
    rel_rows,
    s_rt,
    head_off,
    offs_m,
    offs_n,
    row_ok,
    kmask,
    sm_scale,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
):
    """Base-2 logits of one [BLOCK_M, BLOCK_N] tile; masked entries are -inf."""
    s = tl.dot(q, tl.trans(k))
    dist = offs_m[:, None] - offs_n[None, :]
    keep = row_ok[:, None] & kmask[None, :] & (dist >= 0)
    if WINDOW >= 0:
        keep = keep & (dist <= WINDOW)
    has_bias = keep & (dist < EXTENT)
    # head_off is a scalar (one head per program) or a per-row vector (GQA-packed rows)
    row_off = rel_rows * s_rt + head_off
    bias = tl.load(REL + row_off[:, None] + dist, mask=has_bias, other=0.0).to(tl.float32)
    s = s * sm_scale
    s = tl.where(has_bias, s + bias, s)
    s2 = tl.where(keep, s * 1.4426950408889634, float("-inf"))
    return s2, keep, has_bias, dist


@triton.jit
def _fwd_tile(
    acc,
    l_i,
    m_i,
    q,
    t,
    pg,
    K,
    V,
    REL,
    PT,
    seq,
    pt_stride,
    kv_loc,
    page_size,
    kv_len,
    kvh,
    h,
    q_rows,
    offs_m,
    offs_d,
    row_ok,
    s_kt,
    s_kh,
    s_vt,
    s_vh,
    s_rt,
    s_rh,
    sm_scale,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    MODE: tl.constexpr,
    PAGED: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One key tile of the online softmax; returns the page of the next tile too.

    MODE 0: general tile (causal / window / extent / length masks, bias).
    MODE 1: every key is visible to every row and inside the bias extent (no masks).
    MODE 2: every key is visible to every row and beyond the bias extent (no bias).
    Which one a (query block, key tile) pair uses depends only on document positions,
    so a row runs the same code for the same tile in every entry point.  PAGED only
    changes how the K/V rows are addressed.
    """
    offs_n = t * BLOCK_N + tl.arange(0, BLOCK_N)
    kmask = offs_n < kv_len
    if PAGED:
        # this tile's page was loaded one iteration earlier; fetch the next one now
        pg_next = _tile_page(PT, seq, pt_stride, t + 1, kv_len, page_size, BLOCK_N)
        rows = pg * page_size + ((t * BLOCK_N) % page_size) + tl.arange(0, BLOCK_N)
    else:
        pg_next = pg
        rows = kv_loc.to(tl.int64) + offs_n
    if MODE == 0:
        k = tl.load(
            K + rows[:, None] * s_kt + kvh * s_kh + offs_d[None, :], mask=kmask[:, None], other=0.0
        )
        v = tl.load(
            V + rows[:, None] * s_vt + kvh * s_vh + offs_d[None, :], mask=kmask[:, None], other=0.0
        )
        s2, keep, has_bias, dist = _scores(
            q,
            k,
            REL,
            q_rows,
            s_rt,
            h * s_rh,
            offs_m,
            offs_n,
            row_ok,
            kmask,
            sm_scale,
            WINDOW,
            EXTENT,
        )
    elif MODE == 1:
        k = tl.load(K + rows[:, None] * s_kt + kvh * s_kh + offs_d[None, :])
        v = tl.load(V + rows[:, None] * s_vt + kvh * s_vh + offs_d[None, :])
        dist = offs_m[:, None] - offs_n[None, :]
        row_off = q_rows * s_rt + h * s_rh
        bias = tl.load(REL + row_off[:, None] + dist, mask=row_ok[:, None], other=0.0).to(
            tl.float32
        )
        s = tl.dot(q, tl.trans(k)) * sm_scale
        s2 = (s + bias) * 1.4426950408889634
    else:
        k = tl.load(K + rows[:, None] * s_kt + kvh * s_kh + offs_d[None, :])
        v = tl.load(V + rows[:, None] * s_vt + kvh * s_vh + offs_d[None, :])
        s2 = tl.dot(q, tl.trans(k)) * sm_scale * 1.4426950408889634
    m_new = tl.maximum(m_i, tl.max(s2, 1))
    m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.where(m_new == m_i, 1.0, tl.math.exp2(m_i - m_use))
    p = tl.math.exp2(s2 - m_use[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None]
    acc = tl.dot(p.to(v.dtype), v, acc)
    return acc, l_i, m_new, pg_next


@triton.jit
def _cdiv_pos(x, d: tl.constexpr):
    return (tl.maximum(x, 0) + d - 1) // d


@triton.jit(do_not_specialize=["num_seqs", "pt_stride", "page_size", "row_group", "heads_per_prog"])
def _ink2_attn_fwd_kernel(
    Q,
    K,
    V,
    REL,
    OUT,
    LSE,
    BLK_SEQ,
    CU_BLK,
    SEQ_Q_LOC,
    SEQ_Q_POS,
    SEQ_Q_LEN,
    SEQ_KV_LOC,
    PT,
    num_seqs,
    pt_stride,
    page_size,
    row_group,
    heads_per_prog,
    s_qt,
    s_qh,
    s_kt,
    s_kh,
    s_vt,
    s_vh,
    s_rt,
    s_rh,
    s_ot,
    s_oh,
    s_lt,
    s_lh,
    sm_scale,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    OUT_BF16: tl.constexpr,
    PAGED: tl.constexpr,
):
    bid = tl.program_id(0)
    hb = tl.program_id(1)
    seq = tl.load(BLK_SEQ + bid)
    if seq >= num_seqs:
        return
    q_loc = tl.load(SEQ_Q_LOC + seq)
    q_pos = tl.load(SEQ_Q_POS + seq)
    q_len = tl.load(SEQ_Q_LEN + seq)
    kv_loc = tl.load(SEQ_KV_LOC + seq)
    kv_len = q_pos + q_len
    # Row r of the tile is (position blk_start + r // row_group, head hb * heads_per_prog +
    # r % row_group).  Unpacked: row_group = heads_per_prog = 1, 64 positions of one query
    # head.  GQA-packed: row_group = next_pow2(GROUP), heads_per_prog = GROUP, so the query
    # heads of one KV head share the K/V tiles.  Both are runtime values (one compiled
    # kernel), and the key tiles of a row still come from its 64-aligned position block.
    tok_per_blk = BLOCK_M // row_group
    blk_start = (q_pos // tok_per_blk + (bid - tl.load(CU_BLK + seq))) * tok_per_blk
    if blk_start >= kv_len:
        return
    m_start = (blk_start // BLOCK_M) * BLOCK_M
    r = tl.arange(0, BLOCK_M)
    g = r % row_group
    offs_m = blk_start + r // row_group
    h = hb * heads_per_prog + tl.minimum(g, heads_per_prog - 1)
    kvh = (hb * heads_per_prog) // GROUP

    offs_d = tl.arange(0, HEAD_DIM)
    row_ok = (g < heads_per_prog) & (offs_m >= q_pos) & (offs_m < kv_len)
    q_rows = (q_loc + offs_m - q_pos).to(tl.int64)
    q = tl.load(
        Q + q_rows[:, None] * s_qt + h[:, None] * s_qh + offs_d[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    # Key tiles in ascending order.  When the bias extent can end inside the visible
    # range (full layers), tiles whose keys are all visible and all at distance >= extent
    # run without masks and bias: [lo, w0) masked | [w0, a1) plain | [a1, end) masked.
    # The split depends only on m_start (a document position), never on the batch.
    lo = 0
    if WINDOW >= 0:
        lo = tl.maximum(m_start - WINDOW, 0) // BLOCK_N
    end = (m_start + BLOCK_M - 1) // BLOCK_N + 1
    args = (
        K,
        V,
        REL,
        PT,
        seq,
        pt_stride,
        kv_loc,
        page_size,
        kv_len,
        kvh,
        h,
        q_rows,
        offs_m,
        offs_d,
        row_ok,
        s_kt,
        s_kh,
        s_vt,
        s_vh,
        s_rt,
        s_rh,
        sm_scale,
    )
    # Segment bounds; all depend only on m_start.  d0: first tile with a key after m_start
    # (diagonal), w0: first tile fully inside every row's window.
    d0 = tl.maximum((m_start + 1) // BLOCK_N, lo)
    w0 = lo
    if WINDOW >= 0:
        w0 = tl.minimum(tl.maximum(_cdiv_pos(m_start + BLOCK_M - 1 - WINDOW, BLOCK_N), lo), d0)
    pg = _tile_page(PT, seq, pt_stride, lo, kv_len, page_size, BLOCK_N)
    if WINDOW >= 0 and WINDOW < EXTENT:
        # local layers: [lo, w0) window edge | [w0, d0) mask-free with bias | [d0, end) diagonal
        for t in range(lo, w0):
            acc, l_i, m_i, pg = _fwd_tile(
                acc, l_i, m_i, q, t, pg, *args, WINDOW, EXTENT, 0, PAGED, BLOCK_N
            )
        for t in range(w0, d0):
            acc, l_i, m_i, pg = _fwd_tile(
                acc, l_i, m_i, q, t, pg, *args, WINDOW, EXTENT, 1, PAGED, BLOCK_N
            )
        for t in range(d0, end):
            acc, l_i, m_i, pg = _fwd_tile(
                acc, l_i, m_i, q, t, pg, *args, WINDOW, EXTENT, 0, PAGED, BLOCK_N
            )
    else:
        # full layers: [lo, w0) window edge | [w0, a1) mask-free beyond the extent |
        # [a1, end) masked (extent edge, bias region, diagonal)
        if WINDOW >= 0:
            for t in range(lo, w0):
                acc, l_i, m_i, pg = _fwd_tile(
                    acc, l_i, m_i, q, t, pg, *args, WINDOW, EXTENT, 0, PAGED, BLOCK_N
                )
        a1 = tl.minimum(tl.maximum(tl.maximum(m_start - EXTENT + 1, 0) // BLOCK_N, w0), d0)
        for t in range(w0, a1):
            acc, l_i, m_i, pg = _fwd_tile(
                acc, l_i, m_i, q, t, pg, *args, WINDOW, EXTENT, 2, PAGED, BLOCK_N
            )
        for t in range(a1, end):
            acc, l_i, m_i, pg = _fwd_tile(
                acc, l_i, m_i, q, t, pg, *args, WINDOW, EXTENT, 0, PAGED, BLOCK_N
            )

    has_mass = l_i > 0.0
    l_use = tl.where(has_mass, l_i, 1.0)
    # "+ 0.0" folds a possible -0.0 into +0.0 so the sign of an all-zero row is canonical.
    out = acc / l_use[:, None] + 0.0
    lse = tl.where(has_mass, (m_i + tl.math.log2(l_use)) * 0.6931471805599453, float("-inf"))
    if OUT_BF16:
        out = out.to(tl.bfloat16)
    tl.store(
        OUT + q_rows[:, None] * s_ot + h[:, None] * s_oh + offs_d[None, :],
        out,
        mask=row_ok[:, None],
    )
    tl.store(LSE + q_rows * s_lt + h * s_lh, lse, mask=row_ok)


@triton.jit
def _bwd_dq_tile(
    dq,
    q,
    do,
    lse2,
    delta,
    t,
    K,
    V,
    REL,
    DREL,
    loc,
    seq_len,
    kvh,
    h,
    rows_m,
    offs_m,
    offs_d,
    row_ok,
    s_kt,
    s_kh,
    s_rt,
    s_rh,
    sm_scale,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # MODE 0 masked; 2: all keys visible to all rows, at distance >= extent (no bias).
    offs_n = t * BLOCK_N + tl.arange(0, BLOCK_N)
    rows_n = (loc + offs_n).to(tl.int64)
    if MODE == 2:
        k = tl.load(K + rows_n[:, None] * s_kt + kvh * s_kh + offs_d[None, :])
        v = tl.load(V + rows_n[:, None] * s_kt + kvh * s_kh + offs_d[None, :])
        s2 = tl.dot(q, tl.trans(k)) * sm_scale * 1.4426950408889634
        p = tl.math.exp2(s2 - lse2[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
    else:
        kmask = offs_n < seq_len
        k = tl.load(
            K + rows_n[:, None] * s_kt + kvh * s_kh + offs_d[None, :],
            mask=kmask[:, None],
            other=0.0,
        )
        v = tl.load(
            V + rows_n[:, None] * s_kt + kvh * s_kh + offs_d[None, :],
            mask=kmask[:, None],
            other=0.0,
        )
        s2, keep, has_bias, dist = _scores(
            q,
            k,
            REL,
            rows_m,
            s_rt,
            h * s_rh,
            offs_m,
            offs_n,
            row_ok,
            kmask,
            sm_scale,
            WINDOW,
            EXTENT,
        )
        p = tl.where(keep, tl.math.exp2(s2 - lse2[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = tl.where(keep, p * (dp - delta[:, None]), 0.0)
        tl.store(
            DREL + rows_m[:, None] * s_rt + h * s_rh + dist,
            ds.to(DREL.dtype.element_ty),
            mask=has_bias,
        )
    return tl.dot(ds.to(k.dtype), k, dq)


@triton.jit
def _bwd_dkv_tile(
    dk,
    dv,
    k,
    v,
    mt,
    Q,
    DO,
    LSE2,
    DELTA,
    REL,
    loc,
    seq_len,
    h,
    offs_n,
    offs_d,
    kmask,
    s_qt,
    s_qh,
    s_rt,
    s_rh,
    s_dt,
    s_dh,
    sm_scale,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # MODE 0 masked.  MODE 1 / 2: every row of the query tile is valid and sees every
    # key of the block; 1 inside the extent (bias kept), 2 at distance >= extent.
    offs_m = mt * BLOCK_M + tl.arange(0, BLOCK_M)
    rows_m = (loc + offs_m).to(tl.int64)
    if MODE == 1:
        q = tl.load(Q + rows_m[:, None] * s_qt + h * s_qh + offs_d[None, :])
        do = tl.load(DO + rows_m[:, None] * s_qt + h * s_qh + offs_d[None, :])
        lse2 = tl.load(LSE2 + rows_m * s_dt + h * s_dh)
        delta = tl.load(DELTA + rows_m * s_dt + h * s_dh)
        dist = offs_m[:, None] - offs_n[None, :]
        row_off = rows_m * s_rt + h * s_rh
        # key columns past the document end are never stored; keep their reads in bounds
        bias = tl.load(REL + row_off[:, None] + dist, mask=kmask[None, :], other=0.0).to(tl.float32)
        s2 = (tl.dot(q, tl.trans(k)) * sm_scale + bias) * 1.4426950408889634
        p = tl.math.exp2(s2 - lse2[:, None])
        dv = tl.dot(tl.trans(p.to(do.dtype)), do, dv)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
    elif MODE == 2:
        q = tl.load(Q + rows_m[:, None] * s_qt + h * s_qh + offs_d[None, :])
        do = tl.load(DO + rows_m[:, None] * s_qt + h * s_qh + offs_d[None, :])
        lse2 = tl.load(LSE2 + rows_m * s_dt + h * s_dh)
        delta = tl.load(DELTA + rows_m * s_dt + h * s_dh)
        s2 = tl.dot(q, tl.trans(k)) * sm_scale * 1.4426950408889634
        p = tl.math.exp2(s2 - lse2[:, None])
        dv = tl.dot(tl.trans(p.to(do.dtype)), do, dv)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
    else:
        row_ok = offs_m < seq_len
        q = tl.load(
            Q + rows_m[:, None] * s_qt + h * s_qh + offs_d[None, :], mask=row_ok[:, None], other=0.0
        )
        do = tl.load(
            DO + rows_m[:, None] * s_qt + h * s_qh + offs_d[None, :],
            mask=row_ok[:, None],
            other=0.0,
        )
        lse2 = tl.load(LSE2 + rows_m * s_dt + h * s_dh, mask=row_ok, other=0.0)
        delta = tl.load(DELTA + rows_m * s_dt + h * s_dh, mask=row_ok, other=0.0)
        s2, keep, has_bias, dist = _scores(
            q,
            k,
            REL,
            rows_m,
            s_rt,
            h * s_rh,
            offs_m,
            offs_n,
            row_ok,
            kmask,
            sm_scale,
            WINDOW,
            EXTENT,
        )
        p = tl.where(keep, tl.math.exp2(s2 - lse2[:, None]), 0.0)
        dv = tl.dot(tl.trans(p.to(do.dtype)), do, dv)
        dp = tl.dot(do, tl.trans(v))
        ds = tl.where(keep, p * (dp - delta[:, None]), 0.0)
    dk = tl.dot(tl.trans(ds.to(q.dtype)), q, dk)
    return dk, dv


@triton.jit
def _ink2_attn_bwd_dq_kernel(
    Q,
    K,
    V,
    REL,
    DO,
    LSE2,
    DELTA,
    DQ,
    DREL,
    BLK_SEQ,
    CU_BLK,
    CU_SEQ,
    num_seqs,
    s_qt,
    s_qh,
    s_kt,
    s_kh,
    s_rt,
    s_rh,
    s_dt,
    s_dh,
    sm_scale,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    bid = tl.program_id(0)
    h = tl.program_id(1)
    seq = tl.load(BLK_SEQ + bid)
    if seq >= num_seqs:
        return
    loc = tl.load(CU_SEQ + seq)
    seq_len = tl.load(CU_SEQ + seq + 1) - loc
    m_start = (bid - tl.load(CU_BLK + seq)) * BLOCK_M
    kvh = h // GROUP
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    row_ok = offs_m < seq_len
    rows_m = (loc + offs_m).to(tl.int64)
    q = tl.load(
        Q + rows_m[:, None] * s_qt + h * s_qh + offs_d[None, :], mask=row_ok[:, None], other=0.0
    )
    do = tl.load(
        DO + rows_m[:, None] * s_qt + h * s_qh + offs_d[None, :], mask=row_ok[:, None], other=0.0
    )
    lse2 = tl.load(LSE2 + rows_m * s_dt + h * s_dh, mask=row_ok, other=0.0)
    delta = tl.load(DELTA + rows_m * s_dt + h * s_dh, mask=row_ok, other=0.0)
    dq = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    # d_rel is allocated uninitialised: the tile loop below writes every distance a row can
    # see (d <= min(pos, window)); zero the rest of the row (d up to extent) here.
    if WINDOW >= 0:
        z_row = tl.minimum(offs_m, WINDOW) + 1
        z_first = tl.minimum(m_start, WINDOW) + 1
    else:
        z_row = offs_m + 1
        z_first = m_start + 1
    rel_off = rows_m * s_rt + h * s_rh
    zeros = tl.zeros([BLOCK_M, BLOCK_N], DREL.dtype.element_ty)
    for e0 in range((z_first // BLOCK_N) * BLOCK_N, EXTENT, BLOCK_N):
        d = e0 + tl.arange(0, BLOCK_N)
        zmask = row_ok[:, None] & (d[None, :] >= z_row[:, None]) & (d[None, :] < EXTENT)
        tl.store(DREL + rel_off[:, None] + d[None, :], zeros, mask=zmask)

    lo = 0
    if WINDOW >= 0:
        lo = tl.maximum(m_start - WINDOW, 0) // BLOCK_N
    end = (m_start + BLOCK_M - 1) // BLOCK_N + 1
    args = (
        K,
        V,
        REL,
        DREL,
        loc,
        seq_len,
        kvh,
        h,
        rows_m,
        offs_m,
        offs_d,
        row_ok,
        s_kt,
        s_kh,
        s_rt,
        s_rh,
        sm_scale,
    )
    if WINDOW >= 0 and WINDOW < EXTENT:
        # local layers: one masked loop (a mask-free interior path measured slower for dq)
        for t in range(lo, end):
            dq = _bwd_dq_tile(dq, q, do, lse2, delta, t, *args, WINDOW, EXTENT, 0, BLOCK_N)
    else:
        # same split as the forward: [lo, w0) masked | [w0, a1) plain | [a1, end) masked
        d0 = tl.maximum((m_start + 1) // BLOCK_N, lo)
        w0 = lo
        if WINDOW >= 0:
            w0 = tl.minimum(tl.maximum(_cdiv_pos(m_start + BLOCK_M - 1 - WINDOW, BLOCK_N), lo), d0)
            for t in range(lo, w0):
                dq = _bwd_dq_tile(dq, q, do, lse2, delta, t, *args, WINDOW, EXTENT, 0, BLOCK_N)
        a1 = tl.minimum(tl.maximum(tl.maximum(m_start - EXTENT + 1, 0) // BLOCK_N, w0), d0)
        for t in range(w0, a1):
            dq = _bwd_dq_tile(dq, q, do, lse2, delta, t, *args, WINDOW, EXTENT, 2, BLOCK_N)
        for t in range(a1, end):
            dq = _bwd_dq_tile(dq, q, do, lse2, delta, t, *args, WINDOW, EXTENT, 0, BLOCK_N)

    dq = dq * sm_scale
    tl.store(
        DQ + rows_m[:, None] * s_qt + h * s_qh + offs_d[None, :],
        dq.to(DQ.dtype.element_ty),
        mask=row_ok[:, None],
    )


@triton.jit
def _ink2_attn_bwd_dkv_kernel(
    Q,
    K,
    V,
    REL,
    DO,
    LSE2,
    DELTA,
    DK,
    DV,
    BLK_SEQ,
    CU_BLK,
    CU_SEQ,
    num_seqs,
    s_qt,
    s_qh,
    s_kt,
    s_kh,
    s_rt,
    s_rh,
    s_dt,
    s_dh,
    sm_scale,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    bid = tl.program_id(0)
    kvh = tl.program_id(1)
    seq = tl.load(BLK_SEQ + bid)
    if seq >= num_seqs:
        return
    loc = tl.load(CU_SEQ + seq)
    seq_len = tl.load(CU_SEQ + seq + 1) - loc
    n_start = (bid - tl.load(CU_BLK + seq)) * BLOCK_N
    offs_n = n_start + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    kmask = offs_n < seq_len
    rows_n = (loc + offs_n).to(tl.int64)
    k = tl.load(
        K + rows_n[:, None] * s_kt + kvh * s_kh + offs_d[None, :], mask=kmask[:, None], other=0.0
    )
    v = tl.load(
        V + rows_n[:, None] * s_kt + kvh * s_kh + offs_d[None, :], mask=kmask[:, None], other=0.0
    )
    dk = tl.zeros([BLOCK_N, HEAD_DIM], tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], tl.float32)

    q_lo = n_start // BLOCK_M
    last_row = seq_len - 1
    if WINDOW >= 0:
        last_row = tl.minimum(last_row, n_start + BLOCK_N - 1 + WINDOW)
    q_hi = last_row // BLOCK_M
    # query tiles in ascending order: [q_lo, p0) masked | [p0, p1) mask-free | [p1, q_hi]
    # masked.  Mask-free tiles are entirely valid and every row sees every key of the block:
    # inside the window with bias on local layers, at distance >= extent on full layers.
    p0 = q_hi + 1
    p1 = q_hi + 1
    if WINDOW >= 0 and WINDOW < EXTENT:
        # local layers: query tiles entirely after the key block, entirely valid and whose
        # rows all have the whole block inside their window run mask-free (bias kept)
        p0 = tl.minimum(tl.maximum(_cdiv_pos(n_start + BLOCK_N - 1, BLOCK_M), q_lo), q_hi + 1)
        p1 = tl.minimum((n_start + WINDOW + 1) // BLOCK_M, seq_len // BLOCK_M)
        p1 = tl.minimum(tl.maximum(p1, p0), q_hi + 1)
    else:
        p0 = tl.minimum(
            tl.maximum(_cdiv_pos(n_start + BLOCK_N - 1 + EXTENT, BLOCK_M), q_lo), q_hi + 1
        )
        p1 = tl.minimum(tl.maximum(seq_len // BLOCK_M, p0), q_hi + 1)
        if WINDOW >= 0:
            # every row of a plain tile must also see the whole key block
            p1 = tl.minimum(p1, tl.maximum((n_start + WINDOW + 1) // BLOCK_M, p0))
    args = (Q, DO, LSE2, DELTA, REL, loc, seq_len)
    for g in range(GROUP):
        h = kvh * GROUP + g
        tail = (h, offs_n, offs_d, kmask, s_qt, s_qh, s_rt, s_rh, s_dt, s_dh, sm_scale)
        for mt in range(q_lo, p0):
            dk, dv = _bwd_dkv_tile(dk, dv, k, v, mt, *args, *tail, WINDOW, EXTENT, 0, BLOCK_M)
        for mt in range(p0, p1):
            if WINDOW >= 0 and WINDOW < EXTENT:  # compile-time choice
                dk, dv = _bwd_dkv_tile(dk, dv, k, v, mt, *args, *tail, WINDOW, EXTENT, 1, BLOCK_M)
            else:
                dk, dv = _bwd_dkv_tile(dk, dv, k, v, mt, *args, *tail, WINDOW, EXTENT, 2, BLOCK_M)
        for mt in range(p1, q_hi + 1):
            dk, dv = _bwd_dkv_tile(dk, dv, k, v, mt, *args, *tail, WINDOW, EXTENT, 0, BLOCK_M)

    dk = dk * sm_scale
    tl.store(
        DK + rows_n[:, None] * s_kt + kvh * s_kh + offs_d[None, :],
        dk.to(DK.dtype.element_ty),
        mask=kmask[:, None],
    )
    tl.store(
        DV + rows_n[:, None] * s_kt + kvh * s_kh + offs_d[None, :],
        dv.to(DV.dtype.element_ty),
        mask=kmask[:, None],
    )


# --------------------------------------------------------------------------------------
# host side
# --------------------------------------------------------------------------------------


def _check_common(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, rel: torch.Tensor) -> None:
    if q.ndim != 3 or k.ndim != 3 or v.shape != k.shape:
        raise ValueError("expected q [T, Hq, D] and matching k/v [Tk, Hkv, D]")
    if q.shape[-1] != k.shape[-1] or q.shape[-1] not in (16, 32, 64, 128, 256):
        raise ValueError("head_dim must match and be a power of two in [16, 256]")
    if q.shape[1] % k.shape[1]:
        raise ValueError("query heads must be a multiple of KV heads")
    if rel.ndim != 3 or rel.shape[:2] != q.shape[:2]:
        raise ValueError("rel must be [T, Hq, extent]")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("q/k/v must be bfloat16")
    if rel.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("rel must be bfloat16 or float32")
    for t in (q, k, v, rel):
        if t.stride(-1) != 1:
            raise ValueError("last dimension must be contiguous")
        if not t.is_cuda:
            raise RuntimeError("CUDA tensors required")


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """Row strides and base pointer 16-element aligned, so every entry point hits the
    same Triton specialisation (Triton keys compiled kernels on divisibility by 16)."""
    ok = t.data_ptr() % 16 == 0 and all(st % 16 == 0 for st in t.stride()[:-1])
    return t if ok else t.contiguous()


def _next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _window_arg(window: Optional[int]) -> int:
    if window is None:
        return -1
    if window < 0:
        raise ValueError("window must be >= 0 or None")
    return int(window)


def _block_table(
    q_starts: torch.Tensor, q_lens: torch.Tensor, n_query_rows: int, block_m: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Per-program sequence id and the cumulative block count, without host sync.

    A sequence whose queries cover positions [p0, p0 + n) owns the aligned blocks
    p0 // BLOCK_M .. (p0 + n - 1) // BLOCK_M.  The grid uses the upper bound
    rows // BLOCK_M + 2 * seqs; surplus programs see seq == num_seqs and exit.
    """
    num_seqs = q_lens.numel()
    first = torch.div(q_starts, block_m, rounding_mode="floor")
    last = torch.div(q_starts + q_lens - 1, block_m, rounding_mode="floor")
    counts = torch.where(q_lens > 0, last - first + 1, torch.zeros_like(q_lens))
    cu_blk = torch.zeros(num_seqs + 1, dtype=torch.int32, device=q_lens.device)
    cu_blk[1:] = torch.cumsum(counts, 0)
    grid = n_query_rows // block_m + 2 * num_seqs
    ids = torch.arange(grid, dtype=torch.int32, device=q_lens.device)
    blk_seq = torch.searchsorted(cu_blk[1:], ids, right=True).to(torch.int32)
    return blk_seq, cu_blk, grid


@dataclass(frozen=True)
class AttentionMeta:
    """Per-batch launch metadata, reusable by every attention call with the same layout.

    Build it once per batch (training) or per decode step with one of
    :func:`varlen_attention_meta`, :func:`chunk_attention_meta` or
    :func:`paged_attention_meta` and pass it as ``meta=`` to all 48 visits: this skips
    the per-call index kernels and Python work.  Everything stays on the GPU (no host
    sync, CUDA-graph capturable).  The bits of the result do not depend on it.
    """

    num_tokens: int
    group: int
    q_locs: torch.Tensor
    q_starts: torch.Tensor
    q_lens: torch.Tensor
    kv_locs: torch.Tensor
    page_table: Optional[torch.Tensor]
    page_size: int
    blk_seq: torch.Tensor
    cu_blk: torch.Tensor
    grid: int
    row_group: int
    heads_per_prog: int
    cu_seqlens: Optional[torch.Tensor] = None  # varlen only (backward)


def _build_meta(
    num_tokens: int,
    group: int,
    q_locs: torch.Tensor,
    q_starts: torch.Tensor,
    q_lens: torch.Tensor,
    kv_locs: torch.Tensor,
    page_table: Optional[torch.Tensor],
    page_size: int,
    pack_gqa: Optional[bool],
    cu_seqlens: Optional[torch.Tensor] = None,
) -> AttentionMeta:
    dev = q_lens.device
    q_locs, q_starts, q_lens, kv_locs = (
        t.to(device=dev, dtype=torch.int32).contiguous()
        for t in (q_locs, q_starts, q_lens, kv_locs)
    )
    num_seqs = q_lens.numel()
    if pack_gqa is None:
        # decode / speculative verify: few query tokens per sequence (shape-only, no sync)
        pack_gqa = group > 1 and num_tokens <= PACK_GQA_MAX_TOKENS_PER_SEQ * num_seqs
    row_group = _next_power_of_2(group) if pack_gqa else 1
    heads_per_prog = group if pack_gqa else 1
    if BLOCK_M % row_group:
        raise ValueError("GQA group too large to pack into one tile")
    blk_seq, cu_blk, grid = _block_table(q_starts, q_lens, num_tokens, BLOCK_M // row_group)
    if page_table is None:
        # contiguous K/V: the page table is not read (PAGED=False)
        pt: Optional[torch.Tensor] = None
        page_size = 1 << 30
    else:
        if page_size <= 0 or page_size % BLOCK_N:
            raise ValueError(f"page_size must be a positive multiple of {BLOCK_N}")
        if page_table.ndim != 2 or page_table.shape[0] != num_seqs:
            raise ValueError("page_table must be [num_seqs, max_pages]")
        pt = page_table.to(device=dev, dtype=torch.int32).contiguous()
    return AttentionMeta(
        num_tokens=num_tokens,
        group=group,
        q_locs=q_locs,
        q_starts=q_starts,
        q_lens=q_lens,
        kv_locs=kv_locs,
        page_table=pt,
        page_size=page_size,
        blk_seq=blk_seq,
        cu_blk=cu_blk,
        grid=grid,
        row_group=row_group,
        heads_per_prog=heads_per_prog,
        cu_seqlens=cu_seqlens,
    )


def varlen_attention_meta(
    cu_seqlens: torch.Tensor, num_tokens: int, group: int = 3
) -> AttentionMeta:
    """Metadata for :func:`inkling2_attention_varlen` (training layout, unpacked)."""
    cu = cu_seqlens.to(dtype=torch.int32).contiguous()
    locs = cu[:-1]
    return _build_meta(
        num_tokens, group, locs, torch.zeros_like(locs), cu[1:] - locs, locs, None, 1, False, cu
    )


def chunk_attention_meta(
    cu_q: torch.Tensor,
    q_start_positions: torch.Tensor,
    kv_starts: torch.Tensor,
    num_tokens: int,
    group: int = 3,
    pack_gqa: Optional[bool] = None,
) -> AttentionMeta:
    """Metadata for :func:`inkling2_attention_chunk`."""
    cu = cu_q.to(dtype=torch.int32)
    return _build_meta(
        num_tokens,
        group,
        cu[:-1],
        q_start_positions,
        cu[1:] - cu[:-1],
        kv_starts,
        None,
        1,
        pack_gqa,
    )


def paged_attention_meta(
    cu_q: torch.Tensor,
    q_start_positions: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
    num_tokens: int,
    group: int = 3,
    pack_gqa: Optional[bool] = None,
) -> AttentionMeta:
    """Metadata for :func:`inkling2_attention_paged`."""
    cu = cu_q.to(dtype=torch.int32)
    return _build_meta(
        num_tokens,
        group,
        cu[:-1],
        q_start_positions,
        cu[1:] - cu[:-1],
        torch.zeros_like(cu[:-1]),
        page_table,
        page_size,
        pack_gqa,
    )


def _launch_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel: torch.Tensor,
    meta: AttentionMeta,
    window: Optional[int],
    scale: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    _check_common(q, k, v, rel)
    q, k, v, rel = (_aligned(t) for t in (q, k, v, rel))
    if out_dtype not in (torch.float32, torch.bfloat16):
        raise TypeError("out_dtype must be float32 or bfloat16")
    tokens, q_heads, head_dim = q.shape
    if meta.num_tokens != tokens or meta.group != q_heads // k.shape[1]:
        raise ValueError("attention meta was built for another token count or GQA group")
    out = torch.empty((tokens, q_heads, head_dim), dtype=out_dtype, device=q.device)
    lse = torch.empty((tokens, q_heads), dtype=torch.float32, device=q.device)
    num_seqs = meta.q_lens.numel()
    if tokens == 0 or num_seqs == 0:
        return out, lse
    pt = meta.page_table if meta.page_table is not None else meta.q_lens
    pt_stride = meta.page_table.stride(0) if meta.page_table is not None else 0
    _ink2_attn_fwd_kernel[(meta.grid, q_heads // meta.heads_per_prog)](
        q,
        k,
        v,
        rel,
        out,
        lse,
        meta.blk_seq,
        meta.cu_blk,
        meta.q_locs,
        meta.q_starts,
        meta.q_lens,
        meta.kv_locs,
        pt,
        num_seqs,
        pt_stride,
        meta.page_size,
        meta.row_group,
        meta.heads_per_prog,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        rel.stride(0),
        rel.stride(1),
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        lse.stride(1),
        float(scale),
        WINDOW=_window_arg(window),
        EXTENT=rel.shape[-1],
        GROUP=q_heads // k.shape[1],
        HEAD_DIM=head_dim,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        OUT_BF16=out_dtype == torch.bfloat16,
        PAGED=meta.page_table is not None,
        num_warps=NUM_WARPS,
        num_stages=NUM_STAGES,
    )
    return out, lse


class _Inkling2VarlenAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, rel, meta, window, scale, out_dtype):
        q, k, v, rel = (t.contiguous() for t in (q, k, v, rel))
        if k.shape[0] != q.shape[0]:
            raise ValueError("varlen attention needs one K/V row per query row")
        if meta.cu_seqlens is None or meta.page_table is not None or meta.row_group != 1:
            raise ValueError("training attention needs varlen_attention_meta()")
        out, lse = _launch_fwd(q, k, v, rel, meta, window, scale, out_dtype)
        ctx.save_for_backward(q, k, v, rel, out, lse)
        ctx.meta = meta
        ctx.window = window
        ctx.scale = scale
        return out, lse

    @staticmethod
    def backward(ctx, grad_out, grad_lse):
        q, k, v, rel, out, lse = ctx.saved_tensors
        meta = ctx.meta
        tokens, q_heads, head_dim = q.shape
        do = torch.zeros_like(q) if grad_out is None else grad_out.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1)
        if grad_lse is not None:
            delta = delta - grad_lse.float()
        delta = delta.contiguous()
        lse2 = (lse * _LOG2E).contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        drel = torch.empty_like(rel)  # every element is written by the dq kernel
        # The backward reuses the forward's query-block table: blocks of 64 positions, which
        # are also the key blocks of the dk/dv grid.
        assert BWD_BLOCK_M == BWD_BLOCK_N == BLOCK_M
        common = dict(
            WINDOW=_window_arg(ctx.window),
            EXTENT=rel.shape[-1],
            GROUP=q_heads // k.shape[1],
            HEAD_DIM=head_dim,
            BLOCK_M=BWD_BLOCK_M,
            BLOCK_N=BWD_BLOCK_N,
        )
        strides = (
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            rel.stride(0),
            rel.stride(1),
            lse.stride(0),
            lse.stride(1),
            float(ctx.scale),
        )
        num_seqs = meta.q_lens.numel()
        _ink2_attn_bwd_dq_kernel[(meta.grid, q_heads)](
            q,
            k,
            v,
            rel,
            do,
            lse2,
            delta,
            dq,
            drel,
            meta.blk_seq,
            meta.cu_blk,
            meta.cu_seqlens,
            num_seqs,
            *strides,
            **common,
            num_warps=BWD_DQ_NUM_WARPS,
            num_stages=BWD_DQ_NUM_STAGES,
        )
        _ink2_attn_bwd_dkv_kernel[(meta.grid, k.shape[1])](
            q,
            k,
            v,
            rel,
            do,
            lse2,
            delta,
            dk,
            dv,
            meta.blk_seq,
            meta.cu_blk,
            meta.cu_seqlens,
            num_seqs,
            *strides,
            **common,
            num_warps=BWD_DKV_NUM_WARPS,
            num_stages=BWD_DKV_NUM_STAGES,
        )
        return dq, dk, dv, drel, None, None, None, None


def _scale(head_dim: int, scale: Optional[float]) -> float:
    return float(scale) if scale is not None else 1.0 / math.sqrt(head_dim)


def _group(q: torch.Tensor, k: torch.Tensor) -> int:
    if q.ndim != 3 or k.ndim != 3 or q.shape[1] % k.shape[1]:
        raise ValueError("expected q [T, Hq, D] and k [Tk, Hkv, D] with Hq % Hkv == 0")
    return q.shape[1] // k.shape[1]


_PACK_DOC = """
    ``pack_gqa``: put the query heads of one KV head in the same tile (fewer K/V reads,
    for decode / verify).  ``None`` picks it when sequences average at most
    ``PACK_GQA_MAX_TOKENS_PER_SEQ`` query tokens.  Results are bitwise the same either way.
    ``meta``: metadata from the matching ``*_attention_meta`` builder, to reuse across calls
    with the same layout (then the layout arguments and ``pack_gqa`` are ignored).
"""


def inkling2_attention_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor],
    *,
    window: Optional[int],
    scale: Optional[float] = None,
    out_dtype: torch.dtype = torch.float32,
    meta: Optional[AttentionMeta] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed training layout (differentiable in q, k, v, rel and through lse).

    q [T, Hq, D], k/v [T, Hkv, D] (bf16), rel [T, Hq, extent]; documents are the
    ranges ``cu_seqlens[i]:cu_seqlens[i + 1]`` and positions restart at 0 in each.
    ``window`` is the largest allowed ``pos_q - pos_k`` (Miles ``sliding_window - 1``)
    or ``None`` for full causal attention.  Returns ``(out [T, Hq, D] out_dtype,
    lse [T, Hq] fp32 natural log)``.  ``meta``: :func:`varlen_attention_meta` result to
    reuse across the layers of one batch (``cu_seqlens`` is then ignored).
    """
    if meta is None:
        if cu_seqlens is None:
            raise ValueError("pass cu_seqlens or meta")
        meta = varlen_attention_meta(cu_seqlens, q.shape[0], _group(q, k))
    return _Inkling2VarlenAttention.apply(
        q, k, v, rel, meta, window, _scale(q.shape[-1], scale), out_dtype
    )


def inkling2_attention_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel: torch.Tensor,
    cu_q: Optional[torch.Tensor],
    q_start_positions: Optional[torch.Tensor],
    kv_starts: Optional[torch.Tensor],
    *,
    window: Optional[int],
    scale: Optional[float] = None,
    out_dtype: torch.dtype = torch.float32,
    pack_gqa: Optional[bool] = None,
    meta: Optional[AttentionMeta] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked prefill over contiguous K/V (forward only).

    Sequence ``i`` has queries ``q[cu_q[i]:cu_q[i + 1]]`` at document positions
    ``q_start_positions[i] + j``; its K/V for positions ``0 .. q_start + n - 1``
    (history and the new chunk) are the rows ``kv_starts[i] + pos`` of ``k``/``v``.
    """
    if meta is None:
        if cu_q is None or q_start_positions is None or kv_starts is None:
            raise ValueError("pass the layout tensors or meta")
        meta = chunk_attention_meta(
            cu_q, q_start_positions, kv_starts, q.shape[0], _group(q, k), pack_gqa
        )
    elif meta.page_table is not None:
        raise ValueError("chunk attention needs chunk_attention_meta()")
    return _launch_fwd(q, k, v, rel, meta, window, _scale(q.shape[-1], scale), out_dtype)


def inkling2_attention_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    rel: torch.Tensor,
    cu_q: Optional[torch.Tensor],
    q_start_positions: Optional[torch.Tensor],
    page_table: Optional[torch.Tensor],
    *,
    page_size: int,
    window: Optional[int],
    scale: Optional[float] = None,
    out_dtype: torch.dtype = torch.float32,
    pack_gqa: Optional[bool] = None,
    meta: Optional[AttentionMeta] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode / prefill over a paged KV cache (forward only).

    ``k_cache``/``v_cache`` are [num_slots, Hkv, D]; position ``pos`` of sequence ``i``
    lives in slot ``page_table[i, pos // page_size] * page_size + pos % page_size``
    (``page_size`` a multiple of 64).  The cache must already hold K/V for every position
    up to the last query.
    """
    if meta is None:
        if cu_q is None or q_start_positions is None or page_table is None:
            raise ValueError("pass the layout tensors or meta")
        meta = paged_attention_meta(
            cu_q,
            q_start_positions,
            page_table,
            page_size,
            q.shape[0],
            _group(q, k_cache),
            pack_gqa,
        )
    elif meta.page_table is None:
        raise ValueError("paged attention needs paged_attention_meta()")
    return _launch_fwd(
        q, k_cache, v_cache, rel, meta, window, _scale(q.shape[-1], scale), out_dtype
    )


inkling2_attention_chunk.__doc__ = (inkling2_attention_chunk.__doc__ or "") + _PACK_DOC
inkling2_attention_paged.__doc__ = (inkling2_attention_paged.__doc__ or "") + _PACK_DOC


__all__ = [
    "AttentionMeta",
    "BLOCK_M",
    "BLOCK_N",
    "inkling2_attention_chunk",
    "inkling2_attention_paged",
    "inkling2_attention_varlen",
    "chunk_attention_meta",
    "paged_attention_meta",
    "varlen_attention_meta",
]
