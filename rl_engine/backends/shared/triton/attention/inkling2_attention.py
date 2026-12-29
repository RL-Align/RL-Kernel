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
A decode step on SM100 also uses 16-row tiles instead of 64 (``DECODE_ROW_TILE``): the key
tiles still come from the 64-aligned position block and the keys are summed in the order of
the 64-row tile, so the bits stay the same; the tests check that too.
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

import functools
import math
from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.tools.tensor_descriptor import TensorDescriptor

BLOCK_M = 64
BLOCK_N = 64
BWD_BLOCK_M = 64
BWD_BLOCK_N = 64
# Launch configs, fixed per GPU architecture (compute capability major): (num_warps,
# num_stages) of the forward, dq and dk/dv kernels.  A config never depends on the batch.
# SM100 values are measured on B200 (dq spills registers with 4 warps; dk/dv is fastest
# with 4 warps / 1 stage; more forward stages or 8 forward warps are slower).  SM90 values
# are measured on H100 (Miles image, Triton 3.8): the forward keeps (4, 2); dq and dk/dv
# are fastest with 4 warps / 2 stages (dq -29 %, dk/dv -14 % against the SM100 values).
LAUNCH_CONFIGS = {
    10: {"fwd": (4, 2), "fwd_small": (4, 3), "dq": (8, 3), "dkv": (4, 1)},
    9: {"fwd": (4, 2), "dq": (4, 2), "dkv": (4, 2)},
}
_DEFAULT_ARCH = 10

# auto GQA packing when sequences average at most this many query tokens (decode, verify)
PACK_GQA_MAX_TOKENS_PER_SEQ = 16
_LOG2E = 1.4426950408889634

# A decode step has one query position per sequence: 3 used rows in a 64-row tile. On SM100
# the packed paged forward then takes 16-row tiles (B200, 64 sequences: 146 -> 84 us on local
# layers, 389 -> 205 us on full layers). Its key sum repeats the order of the 64-row tile,
# read from the kernel Triton 3.8 compiles; another release may order that sum differently,
# so any other one keeps the 64-row tile. (16 rows with 2 warps do not give the same bits.)
DECODE_ROW_TILE = 16
DECODE_MAX_TOKENS = 512
DECODE_TILE_TRITON = "3.8."


@triton.jit
def _sigmoid_rn(x):
    # 1 / (1 + expf(-x)) with libdevice expf and an IEEE division: PyTorch's CUDA sigmoid,
    # and the expression of the strict sink/gate epilogue (apply_attention_sink_gate_strict).
    return tl.math.div_rn(1.0, 1.0 + libdevice.exp(-x))


@triton.jit
def _tile_page(PT, seq, pt_stride, t, kv_len, page_size, BLOCK_N: tl.constexpr):
    # Page of key tile t.  page_size is a multiple of BLOCK_N, so a tile lies in one page.
    return tl.load(
        PT + seq.to(tl.int64) * pt_stride + (t * BLOCK_N) // page_size,
        mask=t * BLOCK_N < kv_len,
        other=0,
    ).to(tl.int64)


@triton.jit
def _bias(
    REL,
    rel_off,
    RR,
    rr_off,
    PW,
    s_pw,
    dist,
    mask,
    row_mask,
    FUSED_REL: tl.constexpr,
    NCH: tl.constexpr,
):
    """Relative bias of one tile in fp32, as the value of a ``rel.dtype`` tensor.

    Unfused: gather ``rel[row, head, dist]``.  Fused: compute it from ``r`` [.., NCH] and
    the projection ``w`` [NCH, extent] exactly like ``project_relative_logits``: fp32
    ``out = r_0 * w_0``, then ``out = out + r_c * w_c`` channel by channel, each multiply
    and add rounded on its own (``mul_rn`` / ``add_rn`` are never contracted to an FMA),
    then rounded to ``r``'s dtype.  ``rel_off`` / ``rr_off`` are per-row element offsets.
    """
    if FUSED_REL:
        r_c = tl.load(RR + rr_off, mask=row_mask, other=0.0).to(tl.float32)
        w_c = tl.load(PW + dist, mask=mask, other=0.0).to(tl.float32)
        acc = libdevice.mul_rn(r_c[:, None], w_c)
        for c in range(1, NCH):  # not unrolled: fewer live registers, measured faster
            r_c = tl.load(RR + rr_off + c, mask=row_mask, other=0.0).to(tl.float32)
            w_c = tl.load(PW + c * s_pw + dist, mask=mask, other=0.0).to(tl.float32)
            acc = libdevice.add_rn(acc, libdevice.mul_rn(r_c[:, None], w_c))
        bias = acc.to(RR.dtype.element_ty).to(tl.float32)
    else:
        bias = tl.load(REL + rel_off[:, None] + dist, mask=mask, other=0.0).to(tl.float32)
    return bias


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
    RR,
    rr_off,
    PW,
    s_pw,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    FUSED_REL: tl.constexpr,
    NCH: tl.constexpr,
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
    bias = _bias(REL, row_off, RR, rr_off, PW, s_pw, dist, has_bias, row_ok, FUSED_REL, NCH)
    s = s * sm_scale
    s = tl.where(has_bias, s + bias, s)
    s2 = tl.where(keep, s * 1.4426950408889634, float("-inf"))
    return s2, keep, has_bias, dist


@triton.jit
def _pair_tree(x, M: tl.constexpr, N: tl.constexpr):
    """Adjacent-pair tree over axis 1 of [M, N], N a power of two; every step adds two values."""
    LOG: tl.constexpr = N.bit_length() - 1
    y = x
    for i in tl.static_range(LOG):
        y = tl.sum(tl.reshape(y, [M, N >> (i + 1), 2]), axis=2)
    return tl.reshape(y, [M])


@triton.jit
def _sum_keys(p, ROWS: tl.constexpr):
    """``tl.sum(p, 1)`` of a [ROWS, 64] tile in the order of the [64, 64] tile.

    ``tl.sum`` follows the register layout, and that depends on the tile. In the compiled
    [64, 64] tile a thread holds 32 consecutive keys: the even and the odd keys are each
    summed by an adjacent-pair tree, then even + odd, then the two halves of the tile.
    That order belongs to the Triton release, see ``DECODE_TILE_TRITON``.
    """
    x = tl.permute(tl.reshape(p, [ROWS, 2, 16, 2]), (0, 1, 3, 2))
    x = _pair_tree(tl.reshape(x, [ROWS * 4, 16]), ROWS * 4, 16)  # [row, half, parity]
    return _pair_tree(tl.reshape(x, [ROWS, 4]), ROWS, 4)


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
    KD,
    VD,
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
    RR,
    rr_off,
    PW,
    s_pw,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    MODE: tl.constexpr,
    PAGED: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_TMA: tl.constexpr = False,
    FUSED_REL: tl.constexpr = False,
    NCH: tl.constexpr = 16,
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
    HD: tl.constexpr = offs_d.shape[0]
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
            RR,
            rr_off,
            PW,
            s_pw,
            WINDOW,
            EXTENT,
            FUSED_REL,
            NCH,
        )
    elif MODE == 1:
        if USE_TMA and not PAGED:
            k = KD.load([(kv_loc + t * BLOCK_N).to(tl.int32), kvh * HD])
            v = VD.load([(kv_loc + t * BLOCK_N).to(tl.int32), kvh * HD])
        else:
            k = tl.load(K + rows[:, None] * s_kt + kvh * s_kh + offs_d[None, :])
            v = tl.load(V + rows[:, None] * s_vt + kvh * s_vh + offs_d[None, :])
        dist = offs_m[:, None] - offs_n[None, :]
        row_off = q_rows * s_rt + h * s_rh
        bias = _bias(
            REL, row_off, RR, rr_off, PW, s_pw, dist, row_ok[:, None], row_ok, FUSED_REL, NCH
        )
        s = tl.dot(q, tl.trans(k)) * sm_scale
        s2 = (s + bias) * 1.4426950408889634
    else:
        if USE_TMA and not PAGED:
            k = KD.load([(kv_loc + t * BLOCK_N).to(tl.int32), kvh * HD])
            v = VD.load([(kv_loc + t * BLOCK_N).to(tl.int32), kvh * HD])
        else:
            k = tl.load(K + rows[:, None] * s_kt + kvh * s_kh + offs_d[None, :])
            v = tl.load(V + rows[:, None] * s_vt + kvh * s_vh + offs_d[None, :])
        s2 = tl.dot(q, tl.trans(k)) * sm_scale * 1.4426950408889634
    m_new = tl.maximum(m_i, tl.max(s2, 1))
    m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.where(m_new == m_i, 1.0, tl.math.exp2(m_i - m_use))
    p = tl.math.exp2(s2 - m_use[:, None])
    ROWS: tl.constexpr = q.shape[0]
    if ROWS == 64:
        mass = tl.sum(p, 1)
    else:
        mass = _sum_keys(p, ROWS)
    l_i = l_i * alpha + mass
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
    KD,
    VD,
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
    GATE,
    SINK,
    Y,
    s_gt,
    s_gh,
    s_st,
    s_sh,
    s_yt,
    s_yh,
    RR,
    PW,
    s_rr_t,
    s_rr_h,
    s_pw,
    sm_scale,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    OUT_BF16: tl.constexpr,
    PAGED: tl.constexpr,
    STORE_CTX: tl.constexpr,
    GATED: tl.constexpr,
    USE_TMA: tl.constexpr,
    FUSED_REL: tl.constexpr,
    NCH: tl.constexpr,
    ROWS: tl.constexpr,
):
    # heaviest blocks first: later query blocks see more key tiles (full layers)
    bid = tl.num_programs(0) - 1 - tl.program_id(0)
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
    # The tile holds ROWS rows (BLOCK_M, or fewer for decode); the key tiles below always
    # come from the BLOCK_M-aligned position block, whatever ROWS is.
    tok_per_blk = ROWS // row_group
    blk_start = (q_pos // tok_per_blk + (bid - tl.load(CU_BLK + seq))) * tok_per_blk
    if blk_start >= kv_len:
        return
    m_start = (blk_start // BLOCK_M) * BLOCK_M
    r = tl.arange(0, ROWS)
    g = r % row_group
    offs_m = blk_start + r // row_group
    h = hb * heads_per_prog + tl.minimum(g, heads_per_prog - 1)
    kvh = (hb * heads_per_prog) // GROUP

    offs_d = tl.arange(0, HEAD_DIM)
    row_ok = (g < heads_per_prog) & (offs_m >= q_pos) & (offs_m < kv_len)
    q_rows = (q_loc + offs_m - q_pos).to(tl.int64)
    rr_off = q_rows * s_rr_t + h * s_rr_h  # row offsets into r (fused relative projection)
    q = tl.load(
        Q + q_rows[:, None] * s_qt + h[:, None] * s_qh + offs_d[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )

    m_i = tl.full([ROWS], float("-inf"), tl.float32)
    l_i = tl.zeros([ROWS], tl.float32)
    acc = tl.zeros([ROWS, HEAD_DIM], tl.float32)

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
        KD,
        VD,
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
        RR,
        rr_off,
        PW,
        s_pw,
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
                acc,
                l_i,
                m_i,
                q,
                t,
                pg,
                *args,
                WINDOW,
                EXTENT,
                0,
                PAGED,
                BLOCK_N,
                USE_TMA,
                FUSED_REL,
                NCH,
            )
        for t in range(w0, d0):
            acc, l_i, m_i, pg = _fwd_tile(
                acc,
                l_i,
                m_i,
                q,
                t,
                pg,
                *args,
                WINDOW,
                EXTENT,
                1,
                PAGED,
                BLOCK_N,
                USE_TMA,
                FUSED_REL,
                NCH,
            )
        for t in range(d0, end):
            acc, l_i, m_i, pg = _fwd_tile(
                acc,
                l_i,
                m_i,
                q,
                t,
                pg,
                *args,
                WINDOW,
                EXTENT,
                0,
                PAGED,
                BLOCK_N,
                USE_TMA,
                FUSED_REL,
                NCH,
            )
    else:
        # full layers: [lo, w0) window edge | [w0, a1) mask-free beyond the extent |
        # [a1, end) masked (extent edge, bias region, diagonal)
        if WINDOW >= 0:
            for t in range(lo, w0):
                acc, l_i, m_i, pg = _fwd_tile(
                    acc,
                    l_i,
                    m_i,
                    q,
                    t,
                    pg,
                    *args,
                    WINDOW,
                    EXTENT,
                    0,
                    PAGED,
                    BLOCK_N,
                    USE_TMA,
                    FUSED_REL,
                    NCH,
                )
        a1 = tl.minimum(tl.maximum(tl.maximum(m_start - EXTENT + 1, 0) // BLOCK_N, w0), d0)
        for t in range(w0, a1):
            acc, l_i, m_i, pg = _fwd_tile(
                acc,
                l_i,
                m_i,
                q,
                t,
                pg,
                *args,
                WINDOW,
                EXTENT,
                2,
                PAGED,
                BLOCK_N,
                USE_TMA,
                FUSED_REL,
                NCH,
            )
        for t in range(a1, end):
            acc, l_i, m_i, pg = _fwd_tile(
                acc,
                l_i,
                m_i,
                q,
                t,
                pg,
                *args,
                WINDOW,
                EXTENT,
                0,
                PAGED,
                BLOCK_N,
                USE_TMA,
                FUSED_REL,
                NCH,
            )

    has_mass = l_i > 0.0
    l_use = tl.where(has_mass, l_i, 1.0)
    # "+ 0.0" folds a possible -0.0 into +0.0 so the sign of an all-zero row is canonical.
    out = acc / l_use[:, None] + 0.0
    lse = tl.where(has_mass, (m_i + tl.math.log2(l_use)) * 0.6931471805599453, float("-inf"))
    if OUT_BF16:
        out_c = out.to(tl.bfloat16)
        ctx = out_c.to(tl.float32)  # the gate sees the context after the declared cast
    else:
        out_c = out
        ctx = out
    if STORE_CTX:
        tl.store(
            OUT + q_rows[:, None] * s_ot + h[:, None] * s_oh + offs_d[None, :],
            out_c,
            mask=row_ok[:, None],
        )
    tl.store(LSE + q_rows * s_lt + h * s_lh, lse, mask=row_ok)
    if GATED:
        # sink / output gate epilogue, same expression and order as the strict epilogue:
        # y = (ctx * sigmoid(gate)) * sigmoid(lse - sink), rounded once to bf16
        gate = tl.load(
            GATE + q_rows[:, None] * s_gt + h[:, None] * s_gh + offs_d[None, :],
            mask=row_ok[:, None],
            other=0.0,
        ).to(tl.float32)
        sink = tl.load(SINK + q_rows * s_st + h * s_sh, mask=row_ok, other=0.0).to(tl.float32)
        y = (ctx * _sigmoid_rn(gate)) * _sigmoid_rn(lse - sink)[:, None]
        tl.store(
            Y + q_rows[:, None] * s_yt + h[:, None] * s_yh + offs_d[None, :],
            y.to(tl.bfloat16),
            mask=row_ok[:, None],
        )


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
    RR,
    PW,
    s_rr_t,
    s_rr_h,
    s_pw,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FUSED_REL: tl.constexpr = False,
    NCH: tl.constexpr = 16,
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
            RR,
            rows_m * s_rr_t + h * s_rr_h,
            PW,
            s_pw,
            WINDOW,
            EXTENT,
            FUSED_REL,
            NCH,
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
    RR,
    PW,
    s_rr_t,
    s_rr_h,
    s_pw,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    FUSED_REL: tl.constexpr = False,
    NCH: tl.constexpr = 16,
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
        bias = _bias(
            REL,
            row_off,
            RR,
            rows_m * s_rr_t + h * s_rr_h,
            PW,
            s_pw,
            dist,
            kmask[None, :],
            offs_m >= 0,
            FUSED_REL,
            NCH,
        )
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
            RR,
            rows_m * s_rr_t + h * s_rr_h,
            PW,
            s_pw,
            WINDOW,
            EXTENT,
            FUSED_REL,
            NCH,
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
    RR,
    PW,
    s_rr_t,
    s_rr_h,
    s_pw,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FUSED_REL: tl.constexpr,
    NCH: tl.constexpr,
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
        RR,
        PW,
        s_rr_t,
        s_rr_h,
        s_pw,
    )
    if WINDOW >= 0 and WINDOW < EXTENT:
        # local layers: one masked loop (a mask-free interior path measured slower for dq)
        for t in range(lo, end):
            dq = _bwd_dq_tile(
                dq, q, do, lse2, delta, t, *args, WINDOW, EXTENT, 0, BLOCK_N, FUSED_REL, NCH
            )
    else:
        # same split as the forward: [lo, w0) masked | [w0, a1) plain | [a1, end) masked
        d0 = tl.maximum((m_start + 1) // BLOCK_N, lo)
        w0 = lo
        if WINDOW >= 0:
            w0 = tl.minimum(tl.maximum(_cdiv_pos(m_start + BLOCK_M - 1 - WINDOW, BLOCK_N), lo), d0)
            for t in range(lo, w0):
                dq = _bwd_dq_tile(
                    dq, q, do, lse2, delta, t, *args, WINDOW, EXTENT, 0, BLOCK_N, FUSED_REL, NCH
                )
        a1 = tl.minimum(tl.maximum(tl.maximum(m_start - EXTENT + 1, 0) // BLOCK_N, w0), d0)
        for t in range(w0, a1):
            dq = _bwd_dq_tile(
                dq, q, do, lse2, delta, t, *args, WINDOW, EXTENT, 2, BLOCK_N, FUSED_REL, NCH
            )
        for t in range(a1, end):
            dq = _bwd_dq_tile(
                dq, q, do, lse2, delta, t, *args, WINDOW, EXTENT, 0, BLOCK_N, FUSED_REL, NCH
            )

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
    RR,
    PW,
    s_rr_t,
    s_rr_h,
    s_pw,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FUSED_REL: tl.constexpr,
    NCH: tl.constexpr,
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
        tail = (h, offs_n, offs_d, kmask, s_qt, s_qh, s_rt, s_rh, s_dt, s_dh, sm_scale, RR, PW)
        tail2 = (s_rr_t, s_rr_h, s_pw)
        for mt in range(q_lo, p0):
            dk, dv = _bwd_dkv_tile(
                dk, dv, k, v, mt, *args, *tail, *tail2, WINDOW, EXTENT, 0, BLOCK_M, FUSED_REL, NCH
            )
        for mt in range(p0, p1):
            if WINDOW >= 0 and WINDOW < EXTENT:  # compile-time choice
                dk, dv = _bwd_dkv_tile(
                    dk,
                    dv,
                    k,
                    v,
                    mt,
                    *args,
                    *tail,
                    *tail2,
                    WINDOW,
                    EXTENT,
                    1,
                    BLOCK_M,
                    FUSED_REL,
                    NCH,
                )
            else:
                dk, dv = _bwd_dkv_tile(
                    dk,
                    dv,
                    k,
                    v,
                    mt,
                    *args,
                    *tail,
                    *tail2,
                    WINDOW,
                    EXTENT,
                    2,
                    BLOCK_M,
                    FUSED_REL,
                    NCH,
                )
        for mt in range(p1, q_hi + 1):
            dk, dv = _bwd_dkv_tile(
                dk, dv, k, v, mt, *args, *tail, *tail2, WINDOW, EXTENT, 0, BLOCK_M, FUSED_REL, NCH
            )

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


@triton.jit
def _ink2_attn_bwd_pre_kernel(
    DY,
    CTX,
    LSE,
    DLSE,
    GATE,
    SINK,
    DO,
    DELTA,
    LSE2,
    DGATE,
    DSINK,
    num_tokens,
    s_yt,
    s_yh,
    s_ct,
    s_ch,
    s_lt,
    s_lh,
    s_gt,
    s_gh,
    s_st,
    s_sh,
    HEAD_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    GATED: tl.constexpr,
    HAS_DLSE: tl.constexpr,
):
    """Backward preprocess, one (token block, head) per program, fixed reduction order.

    Without the gate: do = bf16(dy), delta = sum_d(do * ctx) - dlse.  With the gate
    (y = (ctx * sg) * sc, sg = sigmoid(gate), sc = sigmoid(lse - sink)) it also applies the
    epilogue's backward: do = bf16(dy * sc * sg), d_gate = dy * sc * ctx * sg * (1 - sg),
    d_lse += sum_d(dy * ctx * sg) * sc * (1 - sc), d_sink = -that.  lse2 = lse * log2(e).
    DO, DELTA, LSE2 share the [T, H(, D)] layout of CTX / LSE.
    """
    tb = tl.program_id(0)
    h = tl.program_id(1)
    rows = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    ok = rows < num_tokens
    r64 = rows.to(tl.int64)
    offs_d = tl.arange(0, HEAD_DIM)
    dy = tl.load(
        DY + r64[:, None] * s_yt + h * s_yh + offs_d[None, :], mask=ok[:, None], other=0.0
    ).to(tl.float32)
    ctx = tl.load(
        CTX + r64[:, None] * s_ct + h * s_ch + offs_d[None, :], mask=ok[:, None], other=0.0
    ).to(tl.float32)
    lse = tl.load(LSE + r64 * s_lt + h * s_lh, mask=ok, other=0.0)
    dlse = tl.zeros([BLOCK_T], tl.float32)
    if HAS_DLSE:
        dlse = tl.load(DLSE + r64 * s_lt + h * s_lh, mask=ok, other=0.0)
    if GATED:
        gate = tl.load(
            GATE + r64[:, None] * s_gt + h * s_gh + offs_d[None, :], mask=ok[:, None], other=0.0
        ).to(tl.float32)
        sink = tl.load(SINK + r64 * s_st + h * s_sh, mask=ok, other=0.0).to(tl.float32)
        sg = _sigmoid_rn(gate)
        sc = _sigmoid_rn(lse - sink)
        da = dy * sc[:, None]
        dctx = da * sg
        tl.store(
            DGATE + r64[:, None] * s_gt + h * s_gh + offs_d[None, :],
            (da * ctx * (1.0 - sg) * sg).to(DGATE.dtype.element_ty),
            mask=ok[:, None],
        )
        dz = tl.sum(dy * (ctx * sg), axis=1) * (1.0 - sc) * sc
        tl.store(DSINK + r64 * s_st + h * s_sh, (-dz).to(DSINK.dtype.element_ty), mask=ok)
        dlse = dlse + dz
    else:
        dctx = dy
    do = dctx.to(tl.bfloat16)
    tl.store(DO + r64[:, None] * s_ct + h * s_ch + offs_d[None, :], do, mask=ok[:, None])
    delta = tl.sum(do.to(tl.float32) * ctx, axis=1) - dlse
    tl.store(DELTA + r64 * s_lt + h * s_lh, delta, mask=ok)
    tl.store(LSE2 + r64 * s_lt + h * s_lh, lse * 1.4426950408889634, mask=ok)


@triton.jit
def _rel_proj_bwd_r_kernel(
    DREL,
    PW,
    DR,
    n_rows,
    s_pw,
    E: tl.constexpr,
    NCH: tl.constexpr,
    BR: tl.constexpr,
    BE: tl.constexpr,
):
    """d_r[row, c] = sum_d d_rel[row, d] * w[c, d]; one block of rows, d in fixed order."""
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    ok = rows < n_rows
    r64 = rows.to(tl.int64)
    cc = tl.arange(0, NCH)
    acc = tl.zeros([BR, NCH], tl.float32)
    for e0 in range(0, E, BE):
        ee = e0 + tl.arange(0, BE)
        g = tl.load(DREL + r64[:, None] * E + ee[None, :], mask=ok[:, None], other=0.0)
        w = tl.load(PW + cc[None, :] * s_pw + ee[:, None])  # [BE, NCH]
        acc = tl.dot(g, w.to(g.dtype), acc)
    tl.store(DR + r64[:, None] * NCH + cc[None, :], acc.to(DR.dtype.element_ty), mask=ok[:, None])


@triton.jit
def _rel_proj_bwd_w_kernel(
    DREL,
    RR,
    WS,
    n_rows,
    CHUNK: tl.constexpr,
    E: tl.constexpr,
    NCH: tl.constexpr,
    BR: tl.constexpr,
    BE: tl.constexpr,
):
    """WS[chunk, c, d] = sum over the chunk's rows of r[row, c] * d_rel[row, d] (fixed order)."""
    chunk = tl.program_id(0)
    eb = tl.program_id(1)
    ee = eb * BE + tl.arange(0, BE)
    cc = tl.arange(0, NCH)
    acc = tl.zeros([NCH, BE], tl.float32)
    for r0 in range(0, CHUNK, BR):
        rows = chunk * CHUNK + r0 + tl.arange(0, BR)
        ok = rows < n_rows
        r64 = rows.to(tl.int64)
        rr = tl.load(RR + r64[:, None] * NCH + cc[None, :], mask=ok[:, None], other=0.0)
        g = tl.load(DREL + r64[:, None] * E + ee[None, :], mask=ok[:, None], other=0.0)
        acc = tl.dot(tl.trans(rr.to(g.dtype)), g, acc)
    tl.store(WS + (chunk * NCH + cc[:, None]) * E + ee[None, :], acc)


@triton.jit
def _ordered_fold_kernel(WS, OUT, n_chunks, numel, BLOCK: tl.constexpr):
    """OUT[i] = sum over chunks of WS[chunk, i], chunks in increasing order."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < numel
    acc = tl.zeros([BLOCK], tl.float32)
    for c in range(0, n_chunks):
        acc = acc + tl.load(WS + c * numel + offs, mask=ok, other=0.0)  # < 2**31 elements
    tl.store(OUT + offs, acc.to(OUT.dtype.element_ty), mask=ok)


_REL_W_CHUNK = 2048  # rows per partial of the projection-weight gradient (fixed)


def _rel_proj_backward(
    drel: torch.Tensor, rel_r: torch.Tensor, w: torch.Tensor, proj_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gradients of r [T, H, NCH] and of the projection [NCH, E] from d_rel [T, H, E]."""
    nch, extent = w.shape
    rows = drel.shape[0] * drel.shape[1]
    dr = torch.empty_like(rel_r)
    dproj = torch.empty((nch, extent), dtype=proj_dtype, device=drel.device)
    if rows == 0:
        return dr, dproj.zero_()
    _rel_proj_bwd_r_kernel[(triton.cdiv(rows, 64),)](
        drel, w, dr, rows, w.stride(0), E=extent, NCH=nch, BR=64, BE=64, num_warps=4
    )
    n_chunks = triton.cdiv(rows, _REL_W_CHUNK)
    ws = torch.empty((n_chunks, nch, extent), dtype=torch.float32, device=drel.device)
    _rel_proj_bwd_w_kernel[(n_chunks, extent // 64)](
        drel, rel_r, ws, rows, CHUNK=_REL_W_CHUNK, E=extent, NCH=nch, BR=64, BE=64, num_warps=4
    )
    numel = nch * extent
    _ordered_fold_kernel[(triton.cdiv(numel, 1024),)](ws, dproj, n_chunks, numel, BLOCK=1024)
    return dr, dproj


# --------------------------------------------------------------------------------------
# host side
# --------------------------------------------------------------------------------------


def _check_common(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, rel: Optional[torch.Tensor]
) -> None:
    if q.ndim != 3 or k.ndim != 3 or v.shape != k.shape:
        raise ValueError("expected q [T, Hq, D] and matching k/v [Tk, Hkv, D]")
    if q.shape[-1] != k.shape[-1] or q.shape[-1] not in (16, 32, 64, 128, 256):
        raise ValueError("head_dim must match and be a power of two in [16, 256]")
    if q.shape[1] % k.shape[1]:
        raise ValueError("query heads must be a multiple of KV heads")
    if rel is not None and (rel.ndim != 3 or rel.shape[:2] != q.shape[:2]):
        raise ValueError("rel must be [T, Hq, extent]")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("q/k/v must be bfloat16")
    if rel is not None and rel.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("rel must be bfloat16 or float32")
    for t in (q, k, v) if rel is None else (q, k, v, rel):
        if t.stride(-1) != 1:
            raise ValueError("last dimension must be contiguous")
        if not t.is_cuda:
            raise RuntimeError("CUDA tensors required")


REL_DIM = 16  # channels of the relative-logit input r (Inkling 2 d_rel)


def _rel_weight(rel_r: torch.Tensor, rel_proj: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Validate the fused-projection inputs; returns the weight cast like Miles (to r.dtype)."""
    if rel_r.shape != (q.shape[0], q.shape[1], REL_DIM) or rel_r.stride(-1) != 1:
        raise ValueError(f"rel_r must be [T, Hq, {REL_DIM}] with a contiguous last dim")
    if rel_proj.ndim != 2 or rel_proj.shape[0] != REL_DIM or rel_proj.shape[1] % 64:
        raise ValueError(f"rel_proj must be [{REL_DIM}, extent] with extent a multiple of 64")
    if rel_r.dtype not in (torch.bfloat16, torch.float32) or rel_r.device != q.device:
        raise TypeError("rel_r must be bf16 or fp32 on the query device")
    return rel_proj.to(device=q.device, dtype=rel_r.dtype).contiguous()


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """Row strides and base pointer 16-element aligned, so every entry point hits the
    same Triton specialisation (Triton keys compiled kernels on divisibility by 16)."""
    ok = t.data_ptr() % 16 == 0 and all(st % 16 == 0 for st in t.stride()[:-1])
    return t if ok else t.contiguous()


@functools.lru_cache(maxsize=None)
def _cc_major(device: torch.device) -> int:
    return torch.cuda.get_device_capability(device)[0]


def _launch_opts(device: torch.device, kernel: str) -> dict:
    warps, stages = LAUNCH_CONFIGS.get(_cc_major(device), LAUNCH_CONFIGS[_DEFAULT_ARCH])[kernel]
    return {"num_warps": warps, "num_stages": stages}


def _has_tma(device: torch.device) -> bool:
    return _cc_major(device) >= 9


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
    rows // BLOCK_M + 2 * seqs, or rows if that is less (every block holds a query row);
    surplus programs see seq == num_seqs and exit.
    """
    num_seqs = q_lens.numel()
    first = torch.div(q_starts, block_m, rounding_mode="floor")
    last = torch.div(q_starts + q_lens - 1, block_m, rounding_mode="floor")
    counts = torch.where(q_lens > 0, last - first + 1, torch.zeros_like(q_lens))
    cu_blk = torch.zeros(num_seqs + 1, dtype=torch.int32, device=q_lens.device)
    cu_blk[1:] = torch.cumsum(counts, 0)
    grid = min(n_query_rows // block_m + 2 * num_seqs, n_query_rows)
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
    row_tile: int = BLOCK_M  # rows per program tile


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
    row_tile: Optional[int] = BLOCK_M,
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
    if row_tile is None:
        # at most one small tile of positions per sequence on average (shape-only, no sync)
        small = (
            pack_gqa
            and DECODE_ROW_TILE % row_group == 0
            and num_tokens <= min(DECODE_MAX_TOKENS, DECODE_ROW_TILE // row_group * num_seqs)
            and triton.__version__.startswith(DECODE_TILE_TRITON)
            and _cc_major(dev) == 10
        )
        row_tile = DECODE_ROW_TILE if small else BLOCK_M
    if row_tile not in (DECODE_ROW_TILE, BLOCK_M):
        raise ValueError(f"row_tile must be {DECODE_ROW_TILE} or {BLOCK_M}")
    if row_tile % row_group:
        raise ValueError("GQA group too large to pack into one tile")
    blk_seq, cu_blk, grid = _block_table(q_starts, q_lens, num_tokens, row_tile // row_group)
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
        row_tile=row_tile,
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
    row_tile: Optional[int] = None,
) -> AttentionMeta:
    """Metadata for :func:`inkling2_attention_paged`; ``row_tile=None`` picks the rows per tile."""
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
        row_tile=row_tile,
    )


def _launch_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel: Optional[torch.Tensor],
    meta: AttentionMeta,
    window: Optional[int],
    scale: float,
    out_dtype: torch.dtype,
    gate: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    store_ctx: bool = True,
    rel_r: Optional[torch.Tensor] = None,
    rel_w: Optional[torch.Tensor] = None,
) -> tuple[Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
    """Returns (context or None, lse, gated bf16 output or None).

    The relative bias comes from ``rel`` [T, Hq, E] or, fused, from ``rel_r`` [T, Hq, 16]
    and ``rel_w`` [16, E] (already cast to ``rel_r.dtype``, see :func:`_rel_weight`).
    """
    _check_common(q, k, v, rel)
    q, k, v = (_aligned(t) for t in (q, k, v))
    fused = rel is None
    if fused:
        if rel_r is None or rel_w is None:
            raise ValueError("pass rel, or rel_r and rel_proj")
        rel_r = _aligned(rel_r)
        extent = rel_w.shape[1]
    else:
        assert rel is not None
        rel = _aligned(rel)
        extent = rel.shape[-1]
    if out_dtype not in (torch.float32, torch.bfloat16):
        raise TypeError("out_dtype must be float32 or bfloat16")
    tokens, q_heads, head_dim = q.shape
    if meta.num_tokens != tokens or meta.group != q_heads // k.shape[1]:
        raise ValueError("attention meta was built for another token count or GQA group")
    out = torch.empty(
        (tokens, q_heads, head_dim) if store_ctx else (1, 1, 1), dtype=out_dtype, device=q.device
    )
    lse = torch.empty((tokens, q_heads), dtype=torch.float32, device=q.device)
    # gate, sinks and y are dummies (lse) when ungated
    gated = gate is not None
    g_t, s_t, y_t = lse, lse, lse
    y: Optional[torch.Tensor] = None
    if gate is not None:
        g_t, s_t = _gate_views(gate, sinks, q)
        y = y_t = torch.empty((tokens, q_heads, head_dim), dtype=torch.bfloat16, device=q.device)
    num_seqs = meta.q_lens.numel()
    ctx_out = out if store_ctx else None
    if tokens == 0 or num_seqs == 0:
        return ctx_out, lse, y
    pt = meta.page_table if meta.page_table is not None else meta.q_lens
    pt_stride = meta.page_table.stride(0) if meta.page_table is not None else 0
    # Contiguous K/V on Hopper / Blackwell: mask-free tiles load K/V with TMA (the values are
    # the same as pointer loads; masked tiles and the paged layout keep pointer loads).
    use_tma = meta.page_table is None and _has_tma(q.device)
    if fused:
        assert rel_r is not None and rel_w is not None
        rel_t, s_rt, s_rh = lse, 0, 0
        rr_t, pw_t = rel_r, rel_w
        s_rr_t, s_rr_h, s_pw = rel_r.stride(0), rel_r.stride(1), rel_w.stride(0)
    else:
        assert rel is not None
        rel_t, s_rt, s_rh = rel, rel.stride(0), rel.stride(1)
        rr_t, pw_t, s_rr_t, s_rr_h, s_pw = lse, lse, 0, 0, 0
    hd = k.shape[-1]
    kd = TensorDescriptor.from_tensor(k.view(k.shape[0], -1), [BLOCK_N, hd])  # unused if not
    vd = TensorDescriptor.from_tensor(v.view(v.shape[0], -1), [BLOCK_N, hd])  # use_tma
    _ink2_attn_fwd_kernel[(meta.grid, q_heads // meta.heads_per_prog)](
        q,
        k,
        v,
        kd,
        vd,
        rel_t,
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
        s_rt,
        s_rh,
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        lse.stride(1),
        g_t,
        s_t,
        y_t,
        g_t.stride(0),
        g_t.stride(1),
        s_t.stride(0),
        s_t.stride(1),
        y_t.stride(0),
        y_t.stride(1),
        rr_t,
        pw_t,
        s_rr_t,
        s_rr_h,
        s_pw,
        float(scale),
        WINDOW=_window_arg(window),
        EXTENT=extent,
        GROUP=q_heads // k.shape[1],
        HEAD_DIM=head_dim,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        OUT_BF16=out_dtype == torch.bfloat16,
        PAGED=meta.page_table is not None,
        STORE_CTX=store_ctx,
        GATED=gated,
        USE_TMA=use_tma,
        FUSED_REL=fused,
        NCH=REL_DIM,
        ROWS=meta.row_tile,
        **_launch_opts(q.device, "fwd" if meta.row_tile == BLOCK_M else "fwd_small"),
    )
    return ctx_out, lse, y


def _gate_views(
    gate: torch.Tensor, sinks: Optional[torch.Tensor], q: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """gate [T, Hq * D] or [T, Hq, D] -> [T, Hq, D] view; sinks [T, Hq]."""
    tokens, q_heads, head_dim = q.shape
    if sinks is None:
        raise ValueError("gate and sinks go together")
    if gate.shape not in ((tokens, q_heads * head_dim), (tokens, q_heads, head_dim)):
        raise ValueError("gate must be [T, Hq * D] or [T, Hq, D]")
    if sinks.shape != (tokens, q_heads):
        raise ValueError("sinks must be [T, Hq]")
    for t in (gate, sinks):
        if t.dtype not in (torch.bfloat16, torch.float32) or t.device != q.device:
            raise TypeError("gate / sinks must be bf16 or fp32 on the query device")
    gate3 = gate.contiguous().view(tokens, q_heads, head_dim)
    return _aligned(gate3), sinks.contiguous()


class _Inkling2VarlenAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, rel, gate, sinks, rel_r, rel_proj, meta, window, scale, out_dtype):
        q, k, v = (t.contiguous() for t in (q, k, v))
        if k.shape[0] != q.shape[0]:
            raise ValueError("varlen attention needs one K/V row per query row")
        if meta.cu_seqlens is None or meta.page_table is not None or meta.row_group != 1:
            raise ValueError("training attention needs varlen_attention_meta()")
        fused = rel is None
        if fused:
            rel_r = rel_r.contiguous()
            rel_w = _rel_weight(rel_r, rel_proj, q)
            src = [rel_r, rel_w]
            ctx.proj_dtype = rel_proj.dtype
        else:
            rel = rel.contiguous()
            rel_w = None
            src = [rel]
        out, lse, y = _launch_fwd(
            q, k, v, rel, meta, window, scale, out_dtype, gate, sinks, rel_r=rel_r, rel_w=rel_w
        )
        gated = y is not None
        extra = []
        if gated:
            extra = list(_gate_views(gate, sinks, q))
            ctx.gate_shape = gate.shape
        ctx.save_for_backward(q, k, v, out, lse, *src, *extra)
        ctx.fused = fused
        ctx.gated = gated
        ctx.meta = meta
        ctx.window = window
        ctx.scale = scale
        if gated:
            return y, lse
        return out, lse

    @staticmethod
    def backward(ctx, grad_out, grad_lse):
        saved = list(ctx.saved_tensors)
        q, k, v, out, lse = saved[:5]
        rest = saved[5:]
        if ctx.fused:
            rel_r, rel_w = rest[:2]
            rest = rest[2:]
            rel = None
        else:
            rel = rest[0]
            rest = rest[1:]
            rel_r = rel_w = None
        gate3, sinks = (rest[0], rest[1]) if ctx.gated else (None, None)
        meta = ctx.meta
        tokens, q_heads, head_dim = q.shape
        do = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        delta = torch.empty_like(lse)
        lse2 = torch.empty_like(lse)
        dgate = torch.empty_like(gate3) if ctx.gated else None
        dsinks = torch.empty_like(sinks) if ctx.gated else None
        if tokens:
            if grad_out is None:
                dy = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
            else:
                dy = grad_out.contiguous()
            dlse = grad_lse.contiguous() if grad_lse is not None else lse
            g_t, s_t = (gate3, sinks) if ctx.gated else (dy, lse)
            pre_block = 16
            _ink2_attn_bwd_pre_kernel[(triton.cdiv(tokens, pre_block), q_heads)](
                dy,
                out,
                lse,
                dlse,
                g_t,
                s_t,
                do,
                delta,
                lse2,
                dgate if ctx.gated else do,
                dsinks if ctx.gated else lse2,
                tokens,
                dy.stride(0),
                dy.stride(1),
                out.stride(0),
                out.stride(1),
                lse.stride(0),
                lse.stride(1),
                g_t.stride(0),
                g_t.stride(1),
                s_t.stride(0),
                s_t.stride(1),
                HEAD_DIM=head_dim,
                BLOCK_T=pre_block,
                GATED=ctx.gated,
                HAS_DLSE=grad_lse is not None,
                num_warps=4,
                num_stages=1,
            )
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        # d_rel: every element is written by the dq kernel.  Fused: a temporary in r's dtype
        # that the projection backward turns into d_r and d_proj.
        if ctx.fused:
            assert rel_r is not None and rel_w is not None
            extent = rel_w.shape[1]
            drel = torch.empty((tokens, q_heads, extent), dtype=rel_r.dtype, device=q.device)
            rel_t = drel  # not read: the kernels compute the bias from r and w
            rr_t, pw_t = rel_r, rel_w
            rr_strides = (rel_r.stride(0), rel_r.stride(1), rel_w.stride(0))
        else:
            assert rel is not None
            extent = rel.shape[-1]
            drel = torch.empty_like(rel)
            rel_t, rr_t, pw_t, rr_strides = rel, lse, lse, (0, 0, 0)
        # The backward reuses the forward's query-block table: blocks of 64 positions, which
        # are also the key blocks of the dk/dv grid.
        assert BWD_BLOCK_M == BWD_BLOCK_N == BLOCK_M
        common = dict(
            WINDOW=_window_arg(ctx.window),
            EXTENT=extent,
            GROUP=q_heads // k.shape[1],
            HEAD_DIM=head_dim,
            BLOCK_M=BWD_BLOCK_M,
            BLOCK_N=BWD_BLOCK_N,
            FUSED_REL=ctx.fused,
            NCH=REL_DIM,
        )
        strides = (
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            drel.stride(0),
            drel.stride(1),
            lse.stride(0),
            lse.stride(1),
            float(ctx.scale),
            rr_t,
            pw_t,
            *rr_strides,
        )
        num_seqs = meta.q_lens.numel()
        _ink2_attn_bwd_dq_kernel[(meta.grid, q_heads)](
            q,
            k,
            v,
            rel_t,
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
            **_launch_opts(q.device, "dq"),
        )
        _ink2_attn_bwd_dkv_kernel[(meta.grid, k.shape[1])](
            q,
            k,
            v,
            rel_t,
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
            **_launch_opts(q.device, "dkv"),
        )
        dgate_out = dgate.view(ctx.gate_shape) if ctx.gated else None
        if ctx.fused:
            assert rel_r is not None and rel_w is not None
            d_r, d_proj = _rel_proj_backward(drel, rel_r, rel_w, ctx.proj_dtype)
            return dq, dk, dv, None, dgate_out, dsinks, d_r, d_proj, None, None, None, None
        return dq, dk, dv, drel, dgate_out, dsinks, None, None, None, None, None, None


def _scale(head_dim: int, scale: Optional[float]) -> float:
    return float(scale) if scale is not None else 1.0 / math.sqrt(head_dim)


def _group(q: torch.Tensor, k: torch.Tensor) -> int:
    if q.ndim != 3 or k.ndim != 3 or q.shape[1] % k.shape[1]:
        raise ValueError("expected q [T, Hq, D] and k [Tk, Hkv, D] with Hq % Hkv == 0")
    return q.shape[1] // k.shape[1]


def _forward_only(q, k, v, rel, meta, window, scale, out_dtype, gate, sinks, rel_r, rel_proj):
    if (rel is None) == (rel_r is None or rel_proj is None):
        raise ValueError("pass either rel or (rel_r and rel_proj)")
    rel_w = None if rel is not None else _rel_weight(rel_r, rel_proj, q)
    out, lse, y = _launch_fwd(
        q,
        k,
        v,
        rel,
        meta,
        window,
        _scale(q.shape[-1], scale),
        out_dtype,
        gate,
        sinks,
        store_ctx=gate is None,
        rel_r=rel_r,
        rel_w=rel_w,
    )
    return (y, lse) if gate is not None else (out, lse)


_PACK_DOC = """
    ``pack_gqa``: put the query heads of one KV head in the same tile (fewer K/V reads,
    for decode / verify).  ``None`` picks it when sequences average at most
    ``PACK_GQA_MAX_TOKENS_PER_SEQ`` query tokens.  Results are bitwise the same either way.
    ``meta``: metadata from the matching ``*_attention_meta`` builder, to reuse across calls
    with the same layout (then the layout arguments and ``pack_gqa`` are ignored).
    ``gate`` / ``sinks``: apply the sink / output gate in the epilogue and return the bf16
    gated output instead of the context (see :func:`inkling2_attention_varlen`).
    ``rel_r`` / ``rel_proj``: pass ``rel=None`` and these instead to compute the relative
    bias inside the kernel (see :func:`inkling2_attention_varlen`).
"""


def inkling2_attention_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel: Optional[torch.Tensor],
    cu_seqlens: Optional[torch.Tensor],
    *,
    window: Optional[int],
    scale: Optional[float] = None,
    out_dtype: torch.dtype = torch.float32,
    meta: Optional[AttentionMeta] = None,
    gate: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    rel_r: Optional[torch.Tensor] = None,
    rel_proj: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed training layout (differentiable in q, k, v, rel and through lse).

    q [T, Hq, D], k/v [T, Hkv, D] (bf16), rel [T, Hq, extent]; documents are the
    ranges ``cu_seqlens[i]:cu_seqlens[i + 1]`` and positions restart at 0 in each.
    ``window`` is the largest allowed ``pos_q - pos_k`` (Miles ``sliding_window - 1``)
    or ``None`` for full causal attention.  Returns ``(out [T, Hq, D] out_dtype,
    lse [T, Hq] fp32 natural log)``.  ``meta``: :func:`varlen_attention_meta` result to
    reuse across the layers of one batch (``cu_seqlens`` is then ignored).

    With ``gate`` ([T, Hq * D] or [T, Hq, D]) and ``sinks`` ([T, Hq]) the sink / output gate
    is applied in the epilogue and the first output is ``bf16((ctx * sigmoid(gate)) *
    sigmoid(lse - sinks))`` [T, Hq, D] (ctx = the context after the ``out_dtype`` cast),
    bit-identical to ``apply_attention_sink_gate_strict`` followed by ``.bfloat16()``;
    gradients then also flow to ``gate`` and ``sinks``.

    Fused relative projection: pass ``rel=None``, ``rel_r`` [T, Hq, 16] (the clipped, tau
    scaled ``r``) and ``rel_proj`` [16, extent] (``RelLogitsProj.proj``).  The kernel computes
    each bias it needs exactly like ``project_relative_logits`` (bitwise), so the
    [T, Hq, extent] tensor is never stored; gradients flow to ``rel_r`` and ``rel_proj``
    (the weight gradient is reduced over fixed 2048-row chunks in a fixed order).
    """
    if meta is None:
        if cu_seqlens is None:
            raise ValueError("pass cu_seqlens or meta")
        meta = varlen_attention_meta(cu_seqlens, q.shape[0], _group(q, k))
    if (rel is None) == (rel_r is None or rel_proj is None):
        raise ValueError("pass either rel or (rel_r and rel_proj)")
    return _Inkling2VarlenAttention.apply(
        q,
        k,
        v,
        rel,
        gate,
        sinks,
        rel_r,
        rel_proj,
        meta,
        window,
        _scale(q.shape[-1], scale),
        out_dtype,
    )


def inkling2_attention_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel: Optional[torch.Tensor],
    cu_q: Optional[torch.Tensor],
    q_start_positions: Optional[torch.Tensor],
    kv_starts: Optional[torch.Tensor],
    *,
    window: Optional[int],
    scale: Optional[float] = None,
    out_dtype: torch.dtype = torch.float32,
    pack_gqa: Optional[bool] = None,
    meta: Optional[AttentionMeta] = None,
    gate: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    rel_r: Optional[torch.Tensor] = None,
    rel_proj: Optional[torch.Tensor] = None,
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
    return _forward_only(q, k, v, rel, meta, window, scale, out_dtype, gate, sinks, rel_r, rel_proj)


def inkling2_attention_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    rel: Optional[torch.Tensor],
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
    gate: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    rel_r: Optional[torch.Tensor] = None,
    rel_proj: Optional[torch.Tensor] = None,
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
    return _forward_only(
        q, k_cache, v_cache, rel, meta, window, scale, out_dtype, gate, sinks, rel_r, rel_proj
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
