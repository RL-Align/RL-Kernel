# SPDX-License-Identifier: Apache-2.0
"""INK-08 Block Attention Residual mix, batch-invariant Triton forward/backward.

Arithmetic per token row and query (Miles ``block_attn_res`` with the
RL-Kernel fixed reduction tree), all FP32:

    v_n   = source_n (+ partial_addend for the last source)
    inv_n = rsqrt(tree(v_n * v_n) * fp32(1 / H) + 1e-6)   (PyTorch's scalar division)
    l_n   = tree(v_n * q_eff) * inv_n          q_eff = query * H**-0.5
    p     = softmax(l)                         (max, exp, left-fold denominator)
    out   = left fold of p_n * (v_n * inv_n)

One program owns one token row, so the result never depends on the number
of rows. The forward is bit-identical to
``rl_engine.models.inkling2.attn_res_mix.block_attention_residual``.

Several queries over the same sources run in one pass (``Q`` up to 4): the
sources are read once per pass and ``inv_n`` is shared, while each query's
dot products, softmax and fold use exactly the single-query arithmetic, so
every query's output is bit-identical to a separate call.

Optionally the output is RMS-normalized in the same kernel with the fixed
pair tree (``rows * rsqrt(tree(rows^2) * fp32(1/H) + eps) [* weight]``, one
cast), bit-identical to ``inkling_rmsnorm_tree_reference`` of the FP32 mix.

Rows are processed as a power-of-two main part plus a power-of-two tail
(2304 = 2048 + 256 lanes instead of 4096). The pair tree of the zero-padded
row equals ``tree(main) + tree(tail)``; a final ``+ 0.0`` (only when there is
a tail) reproduces the reference's ``+0`` padding for an all ``-0`` row.

Sources are passed as separate pointers (no stacking copy), up to 16.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ._common import LAUNCH_OPTS, add_rn, det_colsum, mul_rn, require_cuda, tree_sum_rows

MAX_SOURCES = 16
MAX_QUERIES = 4
_EPS = tl.constexpr(1e-6)


def lane_split(hidden: int) -> tuple[int, int]:
    """(main, tail) lane counts: main = largest power of two <= H, tail pow2 or 0."""
    main = 1 << (hidden.bit_length() - 1)
    rest = hidden - main
    return main, (triton.next_power_of_2(rest) if rest else 0)


@functools.lru_cache(maxsize=None)
def inv_hidden(hidden: int) -> float:
    """PyTorch divides by a Python scalar as a multiply by its FP32 reciprocal."""
    return float(torch.tensor(1.0) / torch.tensor(float(hidden)))


@triton.jit
def row_tree(main, tail, BQ: tl.constexpr, M: tl.constexpr, TL: tl.constexpr):
    """Fixed pair tree of each row of ``[BQ, M]`` + ``[BQ, TL]`` (see module doc)."""
    s = tree_sum_rows(main, BQ, M)
    if TL > 0:
        s = (s + tree_sum_rows(tail, BQ, TL)) + 0.0
    return s


@triton.jit
def _pick(
    i: tl.constexpr,
    P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15,
):  # fmt: skip
    p = P0
    if i == 1:
        p = P1
    if i == 2:
        p = P2
    if i == 3:
        p = P3
    if i == 4:
        p = P4
    if i == 5:
        p = P5
    if i == 6:
        p = P6
    if i == 7:
        p = P7
    if i == 8:
        p = P8
    if i == 9:
        p = P9
    if i == 10:
        p = P10
    if i == 11:
        p = P11
    if i == 12:
        p = P12
    if i == 13:
        p = P13
    if i == 14:
        p = P14
    if i == 15:
        p = P15
    return p


@triton.jit
def _load_row(ptr, row_off, H, M: tl.constexpr, TL: tl.constexpr):
    cm = tl.arange(0, M)
    vm = tl.load(ptr + row_off + cm, mask=cm < H, other=0.0).to(tl.float32)
    if TL > 0:
        ct = M + tl.arange(0, TL)
        vt = tl.load(ptr + row_off + ct, mask=ct < H, other=0.0).to(tl.float32)
    else:
        vt = tl.zeros([1], dtype=tl.float32)  # placeholder, never used
    return vm, vt


@triton.jit
def _load_rows(ptr, qi, qmask, stride, row_off, H, M: tl.constexpr, TL: tl.constexpr):
    """``[QP, M]`` and ``[QP, TLS]`` FP32 tiles of ``ptr[q, row, :]`` (``stride`` per q)."""
    cm = tl.arange(0, M)
    base = ptr + qi[:, None].to(tl.int64) * stride + row_off
    xm = tl.load(base + cm[None, :], mask=qmask[:, None], other=0.0).to(tl.float32)
    if TL > 0:
        ct = M + tl.arange(0, TL)
        xt = tl.load(base + ct[None, :], mask=qmask[:, None] & (ct < H)[None, :], other=0.0).to(
            tl.float32
        )
    else:
        xt = (qi[:, None] * 0).to(tl.float32)  # [QP, 1] placeholder, never used
    return xm, xt


@triton.jit
def _store_rows(ptr, xm, xt, qi, qmask, stride, row_off, H, M: tl.constexpr, TL: tl.constexpr):
    cm = tl.arange(0, M)
    base = ptr + qi[:, None].to(tl.int64) * stride + row_off
    tl.store(base + cm[None, :], xm.to(ptr.dtype.element_ty), mask=qmask[:, None])
    if TL > 0:
        ct = M + tl.arange(0, TL)
        tl.store(
            base + ct[None, :],
            xt.to(ptr.dtype.element_ty),
            mask=qmask[:, None] & (ct < H)[None, :],
        )


@triton.jit
def _gather_rows(
    P, O1, O2, O3, SCALE, qi, NQ: tl.constexpr, H,
    QP: tl.constexpr, M: tl.constexpr, TL: tl.constexpr, TLS: tl.constexpr,
):  # fmt: skip
    """``[QP, M]`` / ``[QP, TLS]`` FP32 tiles of ``row_j.float() * SCALE`` for j < NQ.

    Row j starts ``O_j`` elements after ``P`` (``O_0 = 0``), so the tile is one
    2D load. With SCALE = fp32(H**-0.5) this is the reference's
    ``query.float() * scale`` (one FP32 multiply); with SCALE = 1.0 it is an
    exact ``weight.float()``.
    """
    off = tl.zeros([QP], dtype=tl.int64)
    off = tl.where(qi == 1, O1, off)
    off = tl.where(qi == 2, O2, off)
    off = tl.where(qi == 3, O3, off)
    qmask = qi < NQ
    cm = tl.arange(0, M)
    xm = tl.load(P + off[:, None] + cm[None, :], mask=qmask[:, None], other=0.0)
    xm = xm.to(tl.float32) * SCALE
    if TL > 0:
        ct = M + tl.arange(0, TL)
        m2 = qmask[:, None] & (ct < H)[None, :]
        xt = tl.load(P + off[:, None] + ct[None, :], mask=m2, other=0.0).to(tl.float32) * SCALE
    else:
        xt = tl.zeros([QP, TLS], dtype=tl.float32)
    return xm, xt


@triton.jit
def _source(
    i: tl.constexpr,
    N: tl.constexpr,
    HAS_ADD: tl.constexpr,
    ADD,
    row_off,
    H,
    M: tl.constexpr,
    TL: tl.constexpr,
    S0, S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15,
):  # fmt: skip
    src = _pick(i, S0, S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15)
    vm, vt = _load_row(src, row_off, H, M, TL)
    if HAS_ADD:
        if i == N - 1:
            am, at = _load_row(ADD, row_off, H, M, TL)
            vm = vm + am
            if TL > 0:
                vt = vt + at
    return vm, vt


@triton.jit
def _col(tile, idx, i: tl.constexpr):
    """Column i of ``[QP, NP]``, exactly.

    A max over the masked row (filler -inf) returns the value bit for bit in
    any reduction order. A masked *sum* would be exact too, but Triton 3.8
    merges a chain of such sums (the softmax denominator's left fold) into
    one reduction and re-associates the fold; a max chain cannot be merged.
    """
    return tl.max(tl.where(idx[None, :] == i, tile, float("-inf")), axis=1)


@triton.jit
def _scalar_at(vec, idx, i: tl.constexpr):
    """Element i of ``[NP]``, exactly (see ``_col``)."""
    return tl.max(tl.where(idx == i, vec, float("-inf")), axis=0)


@triton.jit
def _logits(
    QM, QT, row_off, H, INV_H,
    N: tl.constexpr, HAS_ADD: tl.constexpr, ADD,
    QP: tl.constexpr, NP: tl.constexpr, M: tl.constexpr, TL: tl.constexpr, TLS: tl.constexpr,
    S0, S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15,
):  # fmt: skip
    """Pass 1: per-source inv (``[NP]``), per-query logits and dots (``[QP, NP]``)."""
    idx = tl.arange(0, NP)
    invs = tl.zeros([NP], dtype=tl.float32)
    logits = tl.full([QP, NP], float("-inf"), dtype=tl.float32)
    dots = tl.zeros([QP, NP], dtype=tl.float32)
    for i in tl.static_range(N):
        vm, vt = _source(
            i,
            N,
            HAS_ADD,
            ADD,
            row_off,
            H,
            M,
            TL,
            S0,
            S1,
            S2,
            S3,
            S4,
            S5,
            S6,
            S7,
            S8,
            S9,
            S10,
            S11,
            S12,
            S13,
            S14,
            S15,
        )
        ss = row_tree(
            tl.reshape(mul_rn(vm, vm), [1, M]), tl.reshape(mul_rn(vt, vt), [1, TLS]), 1, M, TL
        )
        inv = libdevice.rsqrt(add_rn(mul_rn(ss, INV_H), _EPS))
        dot = row_tree(mul_rn(vm[None, :], QM), mul_rn(vt[None, :], QT), QP, M, TL)
        invs = tl.where(idx == i, inv, invs)
        dots = tl.where(idx[None, :] == i, dot[:, None], dots)
        logits = tl.where(idx[None, :] == i, (dot * inv)[:, None], logits)
    return invs, logits, dots


@triton.jit
def _softmax_parts(logits, idx, N: tl.constexpr):
    peak = tl.max(logits, axis=1)
    exps = libdevice.exp(logits - peak[:, None])
    denom = _col(exps, idx, 0)
    for i in tl.static_range(1, N):
        denom = add_rn(denom, _col(exps, idx, i))
    return exps, denom


@triton.jit
def _mix(
    Q0, Q1, Q2, Q3, QSCALE, NQ: tl.constexpr, row_off, H, INV_H, qi, qmask,
    N: tl.constexpr, HAS_ADD: tl.constexpr, ADD,
    QP: tl.constexpr, NP: tl.constexpr, M: tl.constexpr, TL: tl.constexpr, TLS: tl.constexpr,
    S0, S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15,
):  # fmt: skip
    """FP32 mix for every query: ``([QP, M], [QP, TLS])``."""
    if N == 1:
        vm, vt = _source(
            0,
            N,
            HAS_ADD,
            ADD,
            row_off,
            H,
            M,
            TL,
            S0,
            S1,
            S2,
            S3,
            S4,
            S5,
            S6,
            S7,
            S8,
            S9,
            S10,
            S11,
            S12,
            S13,
            S14,
            S15,
        )
        ss = row_tree(
            tl.reshape(mul_rn(vm, vm), [1, M]), tl.reshape(mul_rn(vt, vt), [1, TLS]), 1, M, TL
        )
        inv = libdevice.rsqrt(add_rn(mul_rn(ss, INV_H), _EPS))
        om = tl.broadcast_to(tl.reshape(mul_rn(vm, inv), [1, M]), [QP, M])
        ot = tl.broadcast_to(tl.reshape(mul_rn(vt, inv), [1, TLS]), [QP, TLS])
    else:
        QM, QT = _gather_rows(Q0, Q1, Q2, Q3, QSCALE, qi, NQ, H, QP, M, TL, TLS)
        idx = tl.arange(0, NP)
        invs, logits, dots = _logits(
            QM,
            QT,
            row_off,
            H,
            INV_H,
            N,
            HAS_ADD,
            ADD,
            QP,
            NP,
            M,
            TL,
            TLS,
            S0,
            S1,
            S2,
            S3,
            S4,
            S5,
            S6,
            S7,
            S8,
            S9,
            S10,
            S11,
            S12,
            S13,
            S14,
            S15,
        )
        exps, denom = _softmax_parts(logits, idx, N)
        om = tl.zeros([QP, M], dtype=tl.float32)
        ot = tl.zeros([QP, TLS], dtype=tl.float32)
        for i in tl.static_range(N):
            vm, vt = _source(
                i,
                N,
                HAS_ADD,
                ADD,
                row_off,
                H,
                M,
                TL,
                S0,
                S1,
                S2,
                S3,
                S4,
                S5,
                S6,
                S7,
                S8,
                S9,
                S10,
                S11,
                S12,
                S13,
                S14,
                S15,
            )
            inv = _scalar_at(invs, idx, i)
            p = tl.math.div_rn(_col(exps, idx, i), denom)
            tm = mul_rn(p[:, None], tl.reshape(mul_rn(vm, inv), [1, M]))
            tt = mul_rn(p[:, None], tl.reshape(mul_rn(vt, inv), [1, TLS]))
            if i == 0:
                om = tm
                ot = tt
            else:
                om = add_rn(om, tm)
                ot = add_rn(ot, tt)
    return om, ot


# Kernel argument groups ``Q0, Q1, Q2, Q3`` / ``W0, W1, W2, W3`` are
# (base pointer, element offset of row 1, of row 2, of row 3); see ``_row_args``.
@triton.jit
def _attn_res_fwd_kernel(
    S0, S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15,
    ADD, Q0, Q1, Q2, Q3, W0, W1, W2, W3, QSCALE, OUT, T, H, INV_H, NEPS,
    N: tl.constexpr, NQ: tl.constexpr, QP: tl.constexpr, NP: tl.constexpr,
    M: tl.constexpr, TL: tl.constexpr, TLS: tl.constexpr, HAS_ADD: tl.constexpr,
    NORM: tl.constexpr, HAS_W: tl.constexpr,
):  # fmt: skip
    row_off = tl.program_id(0).to(tl.int64) * H
    qi = tl.arange(0, QP)
    qmask = qi < NQ
    om, ot = _mix(
        Q0,
        Q1,
        Q2,
        Q3,
        QSCALE,
        NQ,
        row_off,
        H,
        INV_H,
        qi,
        qmask,
        N,
        HAS_ADD,
        ADD,
        QP,
        NP,
        M,
        TL,
        TLS,
        S0,
        S1,
        S2,
        S3,
        S4,
        S5,
        S6,
        S7,
        S8,
        S9,
        S10,
        S11,
        S12,
        S13,
        S14,
        S15,
    )
    if NORM:
        ss = row_tree(mul_rn(om, om), mul_rn(ot, ot), QP, M, TL)
        r = libdevice.rsqrt(add_rn(mul_rn(ss, INV_H), NEPS))
        om = mul_rn(om, r[:, None])
        ot = mul_rn(ot, r[:, None])
        if HAS_W:
            wm, wt = _gather_rows(W0, W1, W2, W3, 1.0, qi, NQ, H, QP, M, TL, TLS)
            om = mul_rn(om, wm)
            ot = mul_rn(ot, wt)
    _store_rows(OUT, om, ot, qi, qmask, tl.to_tensor(T).to(tl.int64) * H, row_off, H, M, TL)


@triton.jit
def _norm_bwd_kernel(
    S0, S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15,
    ADD, Q0, Q1, Q2, Q3, W0, W1, W2, W3, QSCALE, DY, DO, DWROWS, T, H, INV_H, NEPS,
    N: tl.constexpr, NQ: tl.constexpr, QP: tl.constexpr, NP: tl.constexpr,
    M: tl.constexpr, TL: tl.constexpr, TLS: tl.constexpr,
    HAS_ADD: tl.constexpr, HAS_W: tl.constexpr,
):  # fmt: skip
    """Recompute the mix, then the RMSNorm VJP: DO = dL/d(mix), DWROWS = dy * mix * r."""
    row_off = tl.program_id(0).to(tl.int64) * H
    qi = tl.arange(0, QP)
    qmask = qi < NQ
    om, ot = _mix(
        Q0,
        Q1,
        Q2,
        Q3,
        QSCALE,
        NQ,
        row_off,
        H,
        INV_H,
        qi,
        qmask,
        N,
        HAS_ADD,
        ADD,
        QP,
        NP,
        M,
        TL,
        TLS,
        S0,
        S1,
        S2,
        S3,
        S4,
        S5,
        S6,
        S7,
        S8,
        S9,
        S10,
        S11,
        S12,
        S13,
        S14,
        S15,
    )
    ss = row_tree(mul_rn(om, om), mul_rn(ot, ot), QP, M, TL)
    r = libdevice.rsqrt(add_rn(mul_rn(ss, INV_H), NEPS))
    dym, dyt = _load_rows(DY, qi, qmask, tl.to_tensor(T).to(tl.int64) * H, row_off, H, M, TL)
    gm = dym
    gt = dyt
    if HAS_W:
        wm, wt = _gather_rows(W0, W1, W2, W3, 1.0, qi, NQ, H, QP, M, TL, TLS)
        gm = dym * wm
        gt = dyt * wt
        _store_rows(
            DWROWS,
            dym * om * r[:, None],
            dyt * ot * r[:, None],
            qi,
            qmask,
            tl.to_tensor(T).to(tl.int64) * H,
            row_off,
            H,
            M,
            TL,
        )
    s = tl.sum(mul_rn(gm, om), axis=1)
    if TL > 0:
        s = s + tl.sum(mul_rn(gt, ot), axis=1)
    coef = r * r * r * s * INV_H
    _store_rows(
        DO,
        add_rn(mul_rn(r[:, None], gm), -mul_rn(om, coef[:, None])),
        add_rn(mul_rn(r[:, None], gt), -mul_rn(ot, coef[:, None])),
        qi,
        qmask,
        tl.to_tensor(T).to(tl.int64) * H,
        row_off,
        H,
        M,
        TL,
    )


@triton.jit
def _store_grad(
    i: tl.constexpr, N: tl.constexpr, HAS_ADD: tl.constexpr, GADD, row_off, H, dm, dt,
    M: tl.constexpr, TL: tl.constexpr,
    G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, G10, G11, G12, G13, G14, G15,
):  # fmt: skip
    g = _pick(i, G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, G10, G11, G12, G13, G14, G15)
    one = tl.arange(0, 1)
    _store_rows(g, dm[None, :], dt[None, :], one, one < 1, 0, row_off, H, M, TL)
    if HAS_ADD:
        if i == N - 1:
            _store_rows(GADD, dm[None, :], dt[None, :], one, one < 1, 0, row_off, H, M, TL)


@triton.jit
def _attn_res_bwd_kernel(
    S0, S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15,
    G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, G10, G11, G12, G13, G14, G15,
    ADD, GADD, Q0, Q1, Q2, Q3, QSCALE, DO, DQ_ROWS, T, H, INV_H,
    N: tl.constexpr, NQ: tl.constexpr, QP: tl.constexpr, NP: tl.constexpr,
    M: tl.constexpr, TL: tl.constexpr, TLS: tl.constexpr, HAS_ADD: tl.constexpr,
):  # fmt: skip
    """Source / addend gradients and per-row query-gradient rows, all queries at once."""
    row_off = tl.program_id(0).to(tl.int64) * H
    qi = tl.arange(0, QP)
    qmask = qi < NQ
    dom, dot_ = _load_rows(DO, qi, qmask, tl.to_tensor(T).to(tl.int64) * H, row_off, H, M, TL)
    if N == 1:
        vm, vt = _source(
            0,
            N,
            HAS_ADD,
            ADD,
            row_off,
            H,
            M,
            TL,
            S0,
            S1,
            S2,
            S3,
            S4,
            S5,
            S6,
            S7,
            S8,
            S9,
            S10,
            S11,
            S12,
            S13,
            S14,
            S15,
        )
        ss = row_tree(
            tl.reshape(mul_rn(vm, vm), [1, M]), tl.reshape(mul_rn(vt, vt), [1, TLS]), 1, M, TL
        )
        inv = libdevice.rsqrt(add_rn(mul_rn(ss, INV_H), _EPS))
        inv = tl.sum(inv, axis=0)
        gm = tl.sum(dom, axis=0)
        dyv = tl.sum(mul_rn(gm, vm), axis=0)
        if TL > 0:
            gt = tl.sum(dot_, axis=0)
            dyv = dyv + tl.sum(mul_rn(gt, vt), axis=0)
        else:
            gt = gm
        coef = inv * inv * inv * dyv * INV_H
        _store_grad(
            0,
            N,
            HAS_ADD,
            GADD,
            row_off,
            H,
            add_rn(mul_rn(inv, gm), -mul_rn(coef, vm)),
            add_rn(mul_rn(inv, gt), -mul_rn(coef, vt)),
            M,
            TL,
            G0,
            G1,
            G2,
            G3,
            G4,
            G5,
            G6,
            G7,
            G8,
            G9,
            G10,
            G11,
            G12,
            G13,
            G14,
            G15,
        )
    else:
        QM, QT = _gather_rows(Q0, Q1, Q2, Q3, QSCALE, qi, NQ, H, QP, M, TL, TLS)
        idx = tl.arange(0, NP)
        invs, logits, dots = _logits(
            QM,
            QT,
            row_off,
            H,
            INV_H,
            N,
            HAS_ADD,
            ADD,
            QP,
            NP,
            M,
            TL,
            TLS,
            S0,
            S1,
            S2,
            S3,
            S4,
            S5,
            S6,
            S7,
            S8,
            S9,
            S10,
            S11,
            S12,
            S13,
            S14,
            S15,
        )
        dyvs = tl.zeros([QP, NP], dtype=tl.float32)
        for i in tl.static_range(N):
            vm, vt = _source(
                i,
                N,
                HAS_ADD,
                ADD,
                row_off,
                H,
                M,
                TL,
                S0,
                S1,
                S2,
                S3,
                S4,
                S5,
                S6,
                S7,
                S8,
                S9,
                S10,
                S11,
                S12,
                S13,
                S14,
                S15,
            )
            dyv = tl.sum(mul_rn(dom, vm[None, :]), axis=1)
            if TL > 0:
                dyv = dyv + tl.sum(mul_rn(dot_, vt[None, :]), axis=1)
            dyvs = tl.where(idx[None, :] == i, dyv[:, None], dyvs)
        exps, denom = _softmax_parts(logits, idx, N)
        probs = tl.math.div_rn(exps, denom[:, None])
        dps = invs[None, :] * dyvs
        dls = probs * (dps - tl.sum(mul_rn(probs, dps), axis=1)[:, None])
        dinvs = tl.sum(add_rn(mul_rn(probs, dyvs), mul_rn(dls, dots)), axis=0)  # over queries
        dqm = tl.zeros([QP, M], dtype=tl.float32)
        dqt = tl.zeros([QP, TLS], dtype=tl.float32)
        for i in tl.static_range(N):
            vm, vt = _source(
                i,
                N,
                HAS_ADD,
                ADD,
                row_off,
                H,
                M,
                TL,
                S0,
                S1,
                S2,
                S3,
                S4,
                S5,
                S6,
                S7,
                S8,
                S9,
                S10,
                S11,
                S12,
                S13,
                S14,
                S15,
            )
            inv = _scalar_at(invs, idx, i)
            p = _col(probs, idx, i)
            dl = _col(dls, idx, i)
            coef = _scalar_at(dinvs, idx, i) * inv * inv * inv * INV_H
            # Scalar .rn ops (see _common.mul_rn): ptxas 13.0 changed tail-lane bits here.
            sm = tl.sum(add_rn(mul_rn(p[:, None], dom), mul_rn(dl[:, None], QM)), axis=0)
            st = tl.sum(add_rn(mul_rn(p[:, None], dot_), mul_rn(dl[:, None], QT)), axis=0)
            dm = add_rn(mul_rn(inv, sm), -mul_rn(coef, vm))
            dt = add_rn(mul_rn(inv, st), -mul_rn(coef, vt))
            _store_grad(
                i,
                N,
                HAS_ADD,
                GADD,
                row_off,
                H,
                dm,
                dt,
                M,
                TL,
                G0,
                G1,
                G2,
                G3,
                G4,
                G5,
                G6,
                G7,
                G8,
                G9,
                G10,
                G11,
                G12,
                G13,
                G14,
                G15,
            )
            dqm = add_rn(dqm, mul_rn((dl * inv)[:, None], vm[None, :]))
            dqt = add_rn(dqt, mul_rn((dl * inv)[:, None], vt[None, :]))
        _store_rows(
            DQ_ROWS, dqm, dqt, qi, qmask, tl.to_tensor(T).to(tl.int64) * H, row_off, H, M, TL
        )


@triton.jit
def _store_row(ptr, row_off, H, xm, xt, M: tl.constexpr, TL: tl.constexpr):
    cm = tl.arange(0, M)
    tl.store(ptr + row_off + cm, xm.to(ptr.dtype.element_ty), mask=cm < H)
    if TL > 0:
        ct = M + tl.arange(0, TL)
        tl.store(ptr + row_off + ct, xt.to(ptr.dtype.element_ty), mask=ct < H)


@triton.jit
def _attn_res_bwd1_kernel(
    S0, S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15,
    G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, G10, G11, G12, G13, G14, G15,
    ADD, GADD, Q, QSCALE, DO, DQ_ROWS, H, INV_H,
    N: tl.constexpr, NP: tl.constexpr, M: tl.constexpr, TL: tl.constexpr, TLS: tl.constexpr,
    HAS_ADD: tl.constexpr,
):  # fmt: skip
    """Single-query backward on 1D main/tail vectors.

    The general kernel's ``[QP, lanes]`` tiles with QP = 1 cost extra layout
    conversions and query-axis reductions. Logits use the forward's tree
    (``row_tree``) on the same products, so the probabilities are the
    forward's; the in-row gradient sums use ``tl.sum`` (fixed per build).
    """
    row_off = tl.program_id(0).to(tl.int64) * H
    dym, dyt = _load_row(DO, row_off, H, M, TL)
    if N == 1:
        vm, vt = _source(
            0,
            N,
            HAS_ADD,
            ADD,
            row_off,
            H,
            M,
            TL,
            S0,
            S1,
            S2,
            S3,
            S4,
            S5,
            S6,
            S7,
            S8,
            S9,
            S10,
            S11,
            S12,
            S13,
            S14,
            S15,
        )
        ss = row_tree(
            tl.reshape(mul_rn(vm, vm), [1, M]), tl.reshape(mul_rn(vt, vt), [1, TLS]), 1, M, TL
        )
        inv = tl.sum(libdevice.rsqrt(add_rn(mul_rn(ss, INV_H), _EPS)), axis=0)
        dyv = tl.sum(mul_rn(dym, vm), axis=0)
        if TL > 0:
            dyv = dyv + tl.sum(mul_rn(dyt, vt), axis=0)
        coef = inv * inv * inv * dyv * INV_H
        dm = add_rn(mul_rn(inv, dym), -mul_rn(coef, vm))
        dt = add_rn(mul_rn(inv, dyt), -mul_rn(coef, vt))
        g = _pick(0, G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, G10, G11, G12, G13, G14, G15)
        _store_row(g, row_off, H, dm, dt, M, TL)
        if HAS_ADD:
            _store_row(GADD, row_off, H, dm, dt, M, TL)
    else:
        qm, qt = _load_row(Q, 0, H, M, TL)
        qm = qm * QSCALE
        qt = qt * QSCALE
        idx = tl.arange(0, NP)
        invs = tl.zeros([NP], dtype=tl.float32)
        logits = tl.full([NP], float("-inf"), dtype=tl.float32)
        dots = tl.zeros([NP], dtype=tl.float32)
        dyvs = tl.zeros([NP], dtype=tl.float32)
        for i in tl.static_range(N):
            vm, vt = _source(
                i,
                N,
                HAS_ADD,
                ADD,
                row_off,
                H,
                M,
                TL,
                S0,
                S1,
                S2,
                S3,
                S4,
                S5,
                S6,
                S7,
                S8,
                S9,
                S10,
                S11,
                S12,
                S13,
                S14,
                S15,
            )
            ss = row_tree(
                tl.reshape(mul_rn(vm, vm), [1, M]), tl.reshape(mul_rn(vt, vt), [1, TLS]), 1, M, TL
            )
            inv = libdevice.rsqrt(add_rn(mul_rn(ss, INV_H), _EPS))
            dot = row_tree(
                tl.reshape(mul_rn(vm, qm), [1, M]), tl.reshape(mul_rn(vt, qt), [1, TLS]), 1, M, TL
            )
            dyv = tl.sum(mul_rn(dym, vm), axis=0)
            if TL > 0:
                dyv = dyv + tl.sum(mul_rn(dyt, vt), axis=0)
            invs = tl.where(idx == i, inv, invs)
            dots = tl.where(idx == i, dot, dots)
            logits = tl.where(idx == i, dot * inv, logits)
            dyvs = tl.where(idx == i, dyv, dyvs)
        peak = tl.max(logits, axis=0)
        exps = tl.where(idx < N, libdevice.exp(logits - peak), 0.0)
        denom = _scalar_at(exps, idx, 0)
        for i in tl.static_range(1, N):
            denom = denom + _scalar_at(exps, idx, i)
        probs = tl.math.div_rn(exps, denom)
        dps = invs * dyvs
        dls = probs * (dps - tl.sum(mul_rn(probs, dps), axis=0))
        dinvs = add_rn(mul_rn(probs, dyvs), mul_rn(dls, dots))
        dqm = tl.zeros([M], dtype=tl.float32)
        dqt = tl.zeros([TLS], dtype=tl.float32)
        for i in tl.static_range(N):
            vm, vt = _source(
                i,
                N,
                HAS_ADD,
                ADD,
                row_off,
                H,
                M,
                TL,
                S0,
                S1,
                S2,
                S3,
                S4,
                S5,
                S6,
                S7,
                S8,
                S9,
                S10,
                S11,
                S12,
                S13,
                S14,
                S15,
            )
            inv = _scalar_at(invs, idx, i)
            p = _scalar_at(probs, idx, i)
            dl = _scalar_at(dls, idx, i)
            coef = _scalar_at(dinvs, idx, i) * inv * inv * inv * INV_H
            dm = add_rn(mul_rn(inv, add_rn(mul_rn(p, dym), mul_rn(dl, qm))), -mul_rn(coef, vm))
            dt = add_rn(mul_rn(inv, add_rn(mul_rn(p, dyt), mul_rn(dl, qt))), -mul_rn(coef, vt))
            g = _pick(i, G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, G10, G11, G12, G13, G14, G15)
            _store_row(g, row_off, H, dm, dt, M, TL)
            if HAS_ADD:
                if i == N - 1:
                    _store_row(GADD, row_off, H, dm, dt, M, TL)
            dqm = add_rn(dqm, mul_rn(dl * inv, vm))
            dqt = add_rn(dqt, mul_rn(dl * inv, vt))
        _store_row(DQ_ROWS, row_off, H, dqm, dqt, M, TL)


@triton.jit
def _attn_res_fwd1_kernel(
    S0, S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15,
    ADD, Q, QSCALE, NW, OUT, H, INV_H, NEPS,
    N: tl.constexpr, NP: tl.constexpr, M: tl.constexpr, TL: tl.constexpr, TLS: tl.constexpr,
    HAS_ADD: tl.constexpr, NORM: tl.constexpr, HAS_W: tl.constexpr,
):  # fmt: skip
    """Single-query forward on 1D main/tail vectors.

    Same operations in the same order as the general kernel with one query
    (query scaled by a plain FP32 multiply, tree dots, max/exp, add_rn
    denominator fold, mul_rn/add_rn mix, optional tree norm), so the bits are
    identical; Triton 3.8 compiles the general kernel's [1, lanes] tiles
    poorly, this one does not.
    """
    row_off = tl.program_id(0).to(tl.int64) * H
    if N == 1:
        vm, vt = _source(
            0,
            N,
            HAS_ADD,
            ADD,
            row_off,
            H,
            M,
            TL,
            S0,
            S1,
            S2,
            S3,
            S4,
            S5,
            S6,
            S7,
            S8,
            S9,
            S10,
            S11,
            S12,
            S13,
            S14,
            S15,
        )
        ss = row_tree(
            tl.reshape(mul_rn(vm, vm), [1, M]), tl.reshape(mul_rn(vt, vt), [1, TLS]), 1, M, TL
        )
        inv = libdevice.rsqrt(add_rn(mul_rn(ss, INV_H), _EPS))
        om = mul_rn(vm, inv)
        ot = mul_rn(vt, inv)
    else:
        qm, qt = _load_row(Q, 0, H, M, TL)
        qm = qm * QSCALE
        qt = qt * QSCALE
        idx = tl.arange(0, NP)
        invs = tl.zeros([NP], dtype=tl.float32)
        logits = tl.full([NP], float("-inf"), dtype=tl.float32)
        for i in tl.static_range(N):
            vm, vt = _source(
                i,
                N,
                HAS_ADD,
                ADD,
                row_off,
                H,
                M,
                TL,
                S0,
                S1,
                S2,
                S3,
                S4,
                S5,
                S6,
                S7,
                S8,
                S9,
                S10,
                S11,
                S12,
                S13,
                S14,
                S15,
            )
            ss = row_tree(
                tl.reshape(mul_rn(vm, vm), [1, M]), tl.reshape(mul_rn(vt, vt), [1, TLS]), 1, M, TL
            )
            inv = libdevice.rsqrt(add_rn(mul_rn(ss, INV_H), _EPS))
            dot = row_tree(
                tl.reshape(mul_rn(vm, qm), [1, M]), tl.reshape(mul_rn(vt, qt), [1, TLS]), 1, M, TL
            )
            invs = tl.where(idx == i, inv, invs)
            logits = tl.where(idx == i, dot * inv, logits)
        peak = tl.max(logits, axis=0)
        exps = libdevice.exp(logits - peak)
        denom = _scalar_at(exps, idx, 0)
        for i in tl.static_range(1, N):
            denom = add_rn(denom, _scalar_at(exps, idx, i))
        om = tl.zeros([M], dtype=tl.float32)
        ot = tl.zeros([TLS], dtype=tl.float32)
        for i in tl.static_range(N):
            vm, vt = _source(
                i,
                N,
                HAS_ADD,
                ADD,
                row_off,
                H,
                M,
                TL,
                S0,
                S1,
                S2,
                S3,
                S4,
                S5,
                S6,
                S7,
                S8,
                S9,
                S10,
                S11,
                S12,
                S13,
                S14,
                S15,
            )
            inv = _scalar_at(invs, idx, i)
            p = tl.math.div_rn(_scalar_at(exps, idx, i), denom)
            tm = mul_rn(p, mul_rn(vm, inv))
            tt = mul_rn(p, mul_rn(vt, inv))
            if i == 0:
                om = tm
                ot = tt
            else:
                om = add_rn(om, tm)
                ot = add_rn(ot, tt)
    if NORM:
        ss = row_tree(
            tl.reshape(mul_rn(om, om), [1, M]), tl.reshape(mul_rn(ot, ot), [1, TLS]), 1, M, TL
        )
        r = tl.sum(libdevice.rsqrt(add_rn(mul_rn(ss, INV_H), NEPS)), axis=0)
        om = mul_rn(om, r)
        ot = mul_rn(ot, r)
        if HAS_W:
            wm, wt = _load_row(NW, 0, H, M, TL)
            om = mul_rn(om, wm)
            ot = mul_rn(ot, wt)
    _store_row(OUT, row_off, H, om, ot, M, TL)


def _pad(tensors: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    return list(tensors) + [tensors[0]] * (MAX_SOURCES - len(tensors))


def _cfg(hidden: int, n: int, nq: int) -> dict:
    main, tail = lane_split(hidden)
    qp = triton.next_power_of_2(nq)
    return {
        "N": n,
        "NQ": nq,
        "QP": qp,
        "NP": max(2, triton.next_power_of_2(n)),
        "M": main,
        "TL": tail,
        "TLS": max(tail, 1),
        # One row per program: 4 warps beat 8 and 16 for every AttnRes kernel and query
        # count on B200 under Triton 3.7.1 and 3.8.0 (up to 2x). Forward bits do not depend
        # on it (trees and elementwise ops); it fixes the backward's in-row tl.sum order.
        "num_warps": 4,
    }


@functools.lru_cache(maxsize=None)
def _qscale(hidden: int) -> float:
    """fp32(H**-0.5): the reference multiplies an FP32 query by this Python scalar."""
    return float(torch.tensor(hidden**-0.5, dtype=torch.float32))


def _row_args(tensors: Sequence[torch.Tensor]) -> list:
    """Kernel arguments for up to 4 ``[H]`` rows: base tensor + 3 element offsets.

    Rows of one dtype are addressed in place through their element distance
    from the first row (fixed per call, so CUDA graphs replay them). Rows of
    mixed dtype or misaligned storage are stacked as FP32 (exact) instead.
    """
    base = tensors[0]
    size = base.element_size()
    offsets = []
    for t in tensors:
        distance = t.data_ptr() - base.data_ptr()
        if t.dtype != base.dtype or distance % size:
            stacked = torch.stack([x.float() for x in tensors])
            hidden = stacked.shape[1]
            return [stacked, *[j * hidden for j in range(1, MAX_QUERIES)]]
        offsets.append(distance // size)
    offsets += [0] * (MAX_QUERIES - len(offsets))
    return [base, *offsets[1:]]


def attn_res_forward(
    sources: Sequence[torch.Tensor],
    queries: Sequence[torch.Tensor],
    addend: torch.Tensor | None,
    norm_weights: Sequence[torch.Tensor] | None = None,
    *,
    normalize: bool = False,
    norm_eps: float = 1e-6,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """``[Q, T, H]`` output for ``Q`` raw ``[H]`` queries (scaled in the kernel)."""
    first = sources[0]
    tokens, hidden = first.shape
    nq = len(queries)
    out = torch.empty((nq, tokens, hidden), device=first.device, dtype=out_dtype)
    if tokens:
        ws = norm_weights if norm_weights is not None else queries
        cfg = _cfg(hidden, len(sources), nq)
        if nq == 1:
            _attn_res_fwd1_kernel[(tokens,)](
                *_pad(sources),
                addend if addend is not None else first,
                queries[0],
                _qscale(hidden),
                ws[0],
                out,
                hidden,
                inv_hidden(hidden),
                float(norm_eps),
                N=len(sources),
                NP=cfg["NP"],
                M=cfg["M"],
                TL=cfg["TL"],
                TLS=cfg["TLS"],
                HAS_ADD=addend is not None,
                NORM=normalize,
                HAS_W=norm_weights is not None,
                num_warps=cfg["num_warps"],
                **LAUNCH_OPTS,
            )
        else:
            _attn_res_fwd_kernel[(tokens,)](
                *_pad(sources),
                addend if addend is not None else first,
                *_row_args(queries),
                *_row_args(ws),
                _qscale(hidden),
                out,
                tokens,
                hidden,
                inv_hidden(hidden),
                float(norm_eps),
                HAS_ADD=addend is not None,
                NORM=normalize,
                HAS_W=norm_weights is not None,
                **cfg,
                **LAUNCH_OPTS,
            )
    return out


def _colsum(rows: torch.Tensor, hidden: int) -> torch.Tensor:
    if rows.shape[0]:
        return det_colsum(rows)
    return rows.new_zeros((hidden,))


class _AttnResFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx, nq, has_w, addend, normalize, norm_eps, out_dtype, *tensors
    ):
        queries = tensors[:nq]
        weights = tensors[nq : 2 * nq] if has_w else None
        sources = tensors[2 * nq :] if has_w else tensors[nq:]
        out = attn_res_forward(
            sources,
            queries,
            addend,
            weights,
            normalize=normalize,
            norm_eps=norm_eps,
            out_dtype=out_dtype,
        )
        ctx.save_for_backward(addend, *tensors)
        ctx.nq = nq
        ctx.has_w = has_w
        ctx.has_addend = addend is not None
        ctx.normalize = normalize
        ctx.norm_eps = norm_eps
        return out

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]
        addend, *tensors = ctx.saved_tensors
        nq = ctx.nq
        queries = tensors[:nq]
        norm_weights = tensors[nq : 2 * nq] if ctx.has_w else None
        sources = tensors[2 * nq :] if ctx.has_w else tensors[nq:]
        if not ctx.has_addend:
            addend = None
        first = sources[0]
        tokens, hidden = first.shape
        n = len(sources)
        cfg = _cfg(hidden, n, nq)
        inv_h = inv_hidden(hidden)
        add = addend if addend is not None else first
        qs4 = _row_args(queries)
        ws4 = _row_args(norm_weights if norm_weights is not None else queries)
        grad_out = grad_out.contiguous()
        d_w: list[torch.Tensor | None] = [None] * nq
        if ctx.normalize:
            do = torch.empty((nq, tokens, hidden), device=first.device, dtype=torch.float32)
            dw_rows = torch.empty_like(do) if norm_weights is not None else do
            if tokens:
                _norm_bwd_kernel[(tokens,)](
                    *_pad(sources), add, *qs4, *ws4, _qscale(hidden),
                    grad_out, do, dw_rows, tokens, hidden, inv_h, float(ctx.norm_eps),
                    HAS_ADD=addend is not None, HAS_W=norm_weights is not None,
                    **cfg, **LAUNCH_OPTS,
                )  # fmt: skip
            if norm_weights is not None:
                w_off = 6 + nq  # needs_input_grad index of the first weight
                d_w = [
                    (
                        _colsum(dw_rows[j], hidden).to(norm_weights[j].dtype)
                        if ctx.needs_input_grad[w_off + j]
                        else None
                    )
                    for j in range(nq)
                ]
        else:
            do = grad_out.float()
        grads = [torch.empty_like(s) for s in sources]
        gadd = torch.empty_like(addend) if addend is not None else None
        dq_rows = (
            torch.empty((nq, tokens, hidden), device=first.device, dtype=torch.float32)
            if n > 1
            else do
        )
        if tokens:
            if nq == 1:
                _attn_res_bwd1_kernel[(tokens,)](
                    *_pad(sources), *_pad(grads), add,
                    gadd if gadd is not None else grads[0],
                    queries[0], _qscale(hidden), do, dq_rows, hidden, inv_h,
                    N=n, NP=cfg["NP"], M=cfg["M"], TL=cfg["TL"], TLS=cfg["TLS"],
                    HAS_ADD=addend is not None, num_warps=cfg["num_warps"], **LAUNCH_OPTS,
                )  # fmt: skip
            else:
                _attn_res_bwd_kernel[(tokens,)](
                    *_pad(sources), *_pad(grads), add,
                    gadd if gadd is not None else grads[0],
                    *qs4, _qscale(hidden), do, dq_rows, tokens, hidden, inv_h,
                    HAS_ADD=addend is not None, **cfg, **LAUNCH_OPTS,
                )  # fmt: skip
        d_q: list[torch.Tensor | None] = [None] * nq
        if n > 1:
            scale = _qscale(hidden)
            d_q = [
                (
                    (_colsum(dq_rows[j], hidden) * scale).to(queries[j].dtype)
                    if ctx.needs_input_grad[6 + j]
                    else None
                )
                for j in range(nq)
            ]
        d_w_part = d_w if ctx.has_w else []
        return (None, None, gadd, None, None, None, *d_q, *d_w_part, *grads)


def block_attention_residual_multi_triton(
    sources: Sequence[torch.Tensor],
    queries: Sequence[torch.Tensor],
    partial_addend: torch.Tensor | None = None,
    *,
    norm_weights: Sequence[torch.Tensor] | None = None,
    normalize: bool = False,
    norm_eps: float = 1e-6,
    out_dtype: torch.dtype = torch.float32,
) -> list[torch.Tensor]:
    """Differentiable Triton AttnRes for up to 4 queries over the same sources.

    Returns one ``[T, H]`` tensor per query. Without ``normalize`` each is the
    FP32 mix, bit-identical to a single-query call. With ``normalize`` the mix
    is RMS-normalized by the fixed pair tree (times ``norm_weights[j]`` when
    given) and cast once to ``out_dtype``. Queries and weights are read by the
    kernel directly (no stacking); the caller validates shapes.
    """
    if not 1 <= len(sources) <= MAX_SOURCES:
        raise ValueError(f"AttnRes Triton path supports 1..{MAX_SOURCES} sources")
    if not 1 <= len(queries) <= MAX_QUERIES:
        raise ValueError(f"AttnRes Triton path supports 1..{MAX_QUERIES} queries")
    if norm_weights is not None and (not normalize or len(norm_weights) != len(queries)):
        raise ValueError("norm_weights need normalize=True and one weight per query")
    require_cuda(*queries, *sources)
    srcs = [s.contiguous() for s in sources]
    add = partial_addend.contiguous() if partial_addend is not None else None
    qs = [q.contiguous() for q in queries]
    ws = [w.contiguous() for w in norm_weights] if norm_weights is not None else []
    out = _AttnResFunction.apply(
        len(qs), bool(ws), add, normalize, norm_eps, out_dtype, *qs, *ws, *srcs
    )
    if len(qs) == 1:
        # A view's backward is free; unbind's backward re-stacks the gradient.
        return [out.view(out.shape[1:])]
    return list(out.unbind(0))


def block_attention_residual_triton(
    sources: Sequence[torch.Tensor],
    query: torch.Tensor,
    partial_addend: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-query FP32 AttnRes (bit-identical to the reference)."""
    return block_attention_residual_multi_triton(sources, [query], partial_addend)[0]
