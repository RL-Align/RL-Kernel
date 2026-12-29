# SPDX-License-Identifier: Apache-2.0
"""INK-20 rank-64 cross-pass message gate, batch-invariant Triton kernels.

Miles ``MessageController``:

    n      = rms_normalize(stack(destination, message))       FP32, per half
    h      = bf16(bf16(n).flatten() @ down.T)                 [T, 64]
    gain   = float(bf16(h @ gain_w.T)); forget likewise       [T, H]
    out    = (1 - tanh(forget)) * destination + tanh(gain) * message   FP32

Forward, five launches, every one with a fixed configuration:

1. ``rstd``: per-row inverse RMS of each half with the fixed pair tree
   (2048 + 256 lanes), the same reduction as ``fixed_sum_last``.
2. ``skinny`` (one launch per half): the rank-64 down projection. Each
   H-wide half of K is cut into a FIXED number of chunks
   (``_K_SPLITS_PER_HALF``, never chosen from the row count); each program
   accumulates its chunk with ``tl.dot`` in FP32 and writes a partial.
3. ``fold``: partials are added in chunk order, then rounded once to BF16.
4. ``blend``: a 2D grid over (64 rows, 128 columns) runs the gain/forget
   GEMMs and the FP32 blend.
5. optional ``out_norm``: the blend RMS-normalized with the fixed pair tree
   (each aligned 128-column block's subtree from ``blend``, folded by a
   tree), times the norm weight, cast once (BF16). Bit-identical to
   ``inkling_rmsnorm_tree_reference`` of the FP32 blend.

Every row's arithmetic is the same whatever the number of rows, so the
output is batch invariant. cuBLAS ``F.linear`` in the reference may pick a
different algorithm per M (not batch invariant); the two agree to BF16 GEMM
rounding, not bit for bit.

Backward: the gate gradients ``dg``/``df`` (BF16), the same split-K
skinny GEMM for ``dh``, a per-column-block partial for the RMS-norm row sum
folded in fixed order, and token-chunked weight gradients. No atomics.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ._common import (
    LAUNCH_OPTS,
    TOKEN_CHUNK,
    add_rn,
    det_colsum,
    det_matmul,
    mul_rn,
    one_minus_rn,
    require_cuda,
    tree_sum_rows,
)
from .attn_res import inv_hidden, row_tree
from .rmsnorm_tree import load_row_tile, row_config

RANK = 64
_EPS = tl.constexpr(1e-6)
_BM = 64  # rows per tile, every kernel
_SMALL_BATCH = 512  # decode-sized batches: small row tiles (measured, see _tiles)


# The batched kernels inline one body per gate (six for the skinny GEMM), and each keeps its
# own shared memory. Only the small row tiles fit: with 64-row tiles the skinny GEMM needs
# more than the hardware limit (B200: 286800 > 232448 bytes).
X3_MAX_TOKENS = _SMALL_BATCH


def _tiles(tokens: int) -> tuple[int, int, int]:
    """Row tiles of the (skinny GEMM, blend, output norm) launches. Every row is independent,
    so the tile changes no bit; a decode batch of 64 rows is one 64-row block, i.e. 18 programs
    on a 148-SM part, and 16/8/8-row tiles spread it (B200: 28.4 -> 15.5 us per gate at 64 rows)."""
    if tokens <= _SMALL_BATCH:
        return 16, 8, 8
    return _BM, _BM, _BM


_BK = 64  # K step of the skinny GEMM
_BN = 128  # columns per blend / norm-backward tile
_K_SPLITS_PER_HALF = 4  # fixed split of each H-wide half of K


@triton.jit
def _rstd_kernel(
    D, M, RSTD, T, H, INV_H, BR: tl.constexpr, MM: tl.constexpr, TL: tl.constexpr
):  # fmt: skip
    """Per-row inverse RMS of each half with the fixed pair tree (main + tail lanes)."""
    rows = (tl.program_id(0) * BR + tl.arange(0, BR)).to(tl.int64)
    rmask = rows < T
    xm, xt = load_row_tile(D, rows, rmask, H, MM, TL)
    rd = libdevice.rsqrt(
        add_rn(mul_rn(row_tree(mul_rn(xm, xm), mul_rn(xt, xt), BR, MM, TL), INV_H), _EPS)
    )
    xm, xt = load_row_tile(M, rows, rmask, H, MM, TL)
    rm = libdevice.rsqrt(
        add_rn(mul_rn(row_tree(mul_rn(xm, xm), mul_rn(xt, xt), BR, MM, TL), INV_H), _EPS)
    )
    tl.store(RSTD + rows * 2, rd, mask=rmask)
    tl.store(RSTD + rows * 2 + 1, rm, mask=rmask)


@triton.jit
def _skinny_partial_body(
    A,
    B,
    RSTD,
    P,
    T,
    H,
    LDA,
    CHUNK,
    sbk,
    sbr,
    HALF,
    NORM: tl.constexpr,
    S_HALF: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    """P[HALF * S_HALF + s] = A[:, chunk s] @ B[chunk s, :] for one H-wide half.

    With NORM, A is ``bf16(x * rstd[row, HALF])`` computed on the fly.
    """
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    k_lo = pid_s * CHUNK
    k_hi = tl.minimum(k_lo + CHUNK, H)
    rows = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    rmask = rows < T
    rr = tl.arange(0, R)
    if NORM:
        rstd = tl.load(RSTD + rows * 2 + HALF, mask=rmask, other=0.0)
    acc = tl.zeros((BM, R), dtype=tl.float32)
    for k0 in range(k_lo, k_hi, BK):
        kk = k0 + tl.arange(0, BK)
        kmask = kk < k_hi
        a = tl.load(
            A + rows[:, None] * LDA + kk[None, :], mask=rmask[:, None] & kmask[None, :], other=0.0
        )
        if NORM:
            a = (a.to(tl.float32) * rstd[:, None]).to(tl.bfloat16)
        else:
            a = a.to(tl.bfloat16)
        b = tl.load(B + kk[:, None] * sbk + rr[None, :] * sbr, mask=kmask[:, None], other=0.0).to(
            tl.bfloat16
        )
        acc = tl.dot(a, b, acc)
    split = HALF * S_HALF + pid_s
    tl.store(
        P + split.to(tl.int64) * T * R + rows[:, None] * R + rr[None, :], acc, mask=rmask[:, None]
    )


@triton.jit
def _skinny_partial_kernel(
    A0,
    A1,
    B0,
    B1,
    RSTD,
    P,
    T,
    H,
    LDA,
    CHUNK,
    sbk0,
    sbr0,
    sbk1,
    sbr1,
    NORM: tl.constexpr,
    S_HALF: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    """Both halves in one launch: program_id(2) is the half, each runs the body of the
    single-half kernel unchanged (the halves were two launches of the same grid)."""
    if tl.program_id(2) == 0:
        _skinny_partial_body(
            A0, B0, RSTD, P, T, H, LDA, CHUNK, sbk0, sbr0, 0, NORM, S_HALF, R, BM, BK
        )
    else:
        _skinny_partial_body(
            A1, B1, RSTD, P, T, H, LDA, CHUNK, sbk1, sbr1, 1, NORM, S_HALF, R, BM, BK
        )


@triton.jit
def _fold_kernel(P, OUT, T, S: tl.constexpr, R: tl.constexpr, BM: tl.constexpr):
    rows = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    rmask = rows < T
    offs = rows[:, None] * R + tl.arange(0, R)[None, :]
    acc = tl.load(P + offs, mask=rmask[:, None], other=0.0)
    for s in tl.static_range(1, S):
        acc = acc + tl.load(P + s * T * R + offs, mask=rmask[:, None], other=0.0)
    tl.store(OUT + offs, acc.to(OUT.dtype.element_ty), mask=rmask[:, None])


@triton.jit
def _gain_forget(h, WG, WF, nn, nmask, R: tl.constexpr):
    rr = tl.arange(0, R)
    wg = tl.load(WG + nn[None, :] * R + rr[:, None], mask=nmask[None, :], other=0.0).to(tl.bfloat16)
    wf = tl.load(WF + nn[None, :] * R + rr[:, None], mask=nmask[None, :], other=0.0).to(tl.bfloat16)
    g = tl.dot(h, wg).to(tl.bfloat16).to(tl.float32)
    f = tl.dot(h, wf).to(tl.bfloat16).to(tl.float32)
    return g, f


@triton.jit
def _blend_kernel(
    D, M, WG, WF, HIN, OUT, SSP, T, H, NBP,
    R: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, NORM: tl.constexpr,
):  # fmt: skip
    rows = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    nn = tl.program_id(1) * BN + tl.arange(0, BN)
    rmask = rows < T
    nmask = nn < H
    rr = tl.arange(0, R)
    h = tl.load(HIN + rows[:, None] * R + rr[None, :], mask=rmask[:, None], other=0.0)
    g, f = _gain_forget(h, WG, WF, nn, nmask, R)
    m2 = rmask[:, None] & nmask[None, :]
    offs = rows[:, None] * H + nn[None, :]
    d = tl.load(D + offs, mask=m2, other=0.0).to(tl.float32)
    m = tl.load(M + offs, mask=m2, other=0.0).to(tl.float32)
    # Scalar .rn ops: the packed f32x2 form is contracted to FFMA2 by ptxas 13.0.
    out = add_rn(mul_rn(one_minus_rn(libdevice.tanh(f)), d), mul_rn(libdevice.tanh(g), m))
    tl.store(OUT + offs, out, mask=m2)
    if NORM:
        # Pair-tree sum of this aligned 128-column block: a subtree of the row tree.
        o = tl.where(m2, out, 0.0)
        tl.store(
            SSP + rows * NBP + tl.program_id(1), tree_sum_rows(mul_rn(o, o), BM, BN), mask=rmask
        )


@triton.jit
def _out_norm_kernel(
    OUT, SSP, W, Y, RO, T, H, NBP, INV_H, EPS,
    HAS_W: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, NBPC: tl.constexpr,
):  # fmt: skip
    """y = (out * rsqrt(tree(out^2) / H + eps)) [* w]; tree = fold of the block subtrees."""
    rows = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    nn = tl.program_id(1) * BN + tl.arange(0, BN)
    rmask = rows < T
    nmask = nn < H
    sp = tl.load(
        SSP + rows[:, None] * NBP + tl.arange(0, NBPC)[None, :], mask=rmask[:, None], other=0.0
    )
    r = libdevice.rsqrt(add_rn(mul_rn(tree_sum_rows(sp, BM, NBPC), INV_H), EPS))
    m2 = rmask[:, None] & nmask[None, :]
    offs = rows[:, None] * H + nn[None, :]
    y = mul_rn(tl.load(OUT + offs, mask=m2, other=0.0), r[:, None])
    if HAS_W:
        y = mul_rn(y, tl.load(W + nn, mask=nmask, other=0.0).to(tl.float32)[None, :])
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=m2)
    if tl.program_id(1) == 0:
        tl.store(RO + rows, r, mask=rmask)


@triton.jit
def _out_norm_bwd_partial_kernel(
    OUT, W, DY, RO, SP, DWROWS, T, H, NB,
    HAS_W: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    rows = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    nn = tl.program_id(1) * BN + tl.arange(0, BN)
    rmask = rows < T
    nmask = nn < H
    m2 = rmask[:, None] & nmask[None, :]
    offs = rows[:, None] * H + nn[None, :]
    o = tl.load(OUT + offs, mask=m2, other=0.0)
    dy = tl.load(DY + offs, mask=m2, other=0.0).to(tl.float32)
    g = dy
    if HAS_W:
        g = dy * tl.load(W + nn, mask=nmask, other=0.0).to(tl.float32)[None, :]
        r = tl.load(RO + rows, mask=rmask, other=0.0)
        tl.store(DWROWS + offs, dy * o * r[:, None], mask=m2)
    tl.store(SP + rows * NB + tl.program_id(1), tl.sum(mul_rn(g, o), axis=1), mask=rmask)


@triton.jit
def _out_norm_bwd_final_kernel(
    OUT, W, DY, RO, SP, DOUT, T, H, NB, INV_H,
    HAS_W: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    rows = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    nn = tl.program_id(1) * BN + tl.arange(0, BN)
    rmask = rows < T
    nmask = nn < H
    s = tl.load(SP + rows * NB, mask=rmask, other=0.0)
    for b in range(1, NB):
        s = s + tl.load(SP + rows * NB + b, mask=rmask, other=0.0)
    r = tl.load(RO + rows, mask=rmask, other=0.0)
    m2 = rmask[:, None] & nmask[None, :]
    offs = rows[:, None] * H + nn[None, :]
    o = tl.load(OUT + offs, mask=m2, other=0.0)
    g = tl.load(DY + offs, mask=m2, other=0.0).to(tl.float32)
    if HAS_W:
        g = g * tl.load(W + nn, mask=nmask, other=0.0).to(tl.float32)[None, :]
    coef = r * r * r * s * INV_H
    tl.store(DOUT + offs, add_rn(mul_rn(r[:, None], g), -mul_rn(o, coef[:, None])), mask=m2)


@triton.jit
def _gate_bwd_kernel(
    D,
    M,
    WG,
    WF,
    HIN,
    DOUT,
    DGF,
    DD,
    DM,
    T,
    H,
    R: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """dg/df (BF16, into DGF = [dg | df]) and the direct dest/message terms."""
    rows = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    nn = tl.program_id(1) * BN + tl.arange(0, BN)
    rmask = rows < T
    nmask = nn < H
    rr = tl.arange(0, R)
    h = tl.load(HIN + rows[:, None] * R + rr[None, :], mask=rmask[:, None], other=0.0)
    g, f = _gain_forget(h, WG, WF, nn, nmask, R)
    m2 = rmask[:, None] & nmask[None, :]
    offs = rows[:, None] * H + nn[None, :]
    d = tl.load(D + offs, mask=m2, other=0.0).to(tl.float32)
    m = tl.load(M + offs, mask=m2, other=0.0).to(tl.float32)
    dy = tl.load(DOUT + offs, mask=m2, other=0.0).to(tl.float32)
    tf = libdevice.tanh(f)
    tg = libdevice.tanh(g)
    tl.store(DD + offs, dy * (1.0 - tf), mask=m2)
    tl.store(DM + offs, dy * tg, mask=m2)
    goffs = rows[:, None] * (2 * H) + nn[None, :]
    tl.store(DGF + goffs, (dy * m * one_minus_rn(mul_rn(tg, tg))).to(tl.bfloat16), mask=m2)
    tl.store(DGF + goffs + H, (-(dy * d) * one_minus_rn(mul_rn(tf, tf))).to(tl.bfloat16), mask=m2)


@triton.jit
def _norm_tile(D, M, WD, DH, rows, rmask, j, H, NBH, R: tl.constexpr, BN: tl.constexpr):
    """Column block j of [half 0 | half 1]: (x, dn = bf16(dh @ down[:, cols]), mask, offs)."""
    half = j // NBH
    cols = (j % NBH) * BN + tl.arange(0, BN)
    cmask = cols < H
    m2 = rmask[:, None] & cmask[None, :]
    offs = rows[:, None] * H + cols[None, :]
    if half == 0:
        x = tl.load(D + offs, mask=m2, other=0.0).to(tl.float32)
    else:
        x = tl.load(M + offs, mask=m2, other=0.0).to(tl.float32)
    rr = tl.arange(0, R)
    dh = tl.load(DH + rows[:, None] * R + rr[None, :], mask=rmask[:, None], other=0.0)
    w = tl.load(
        WD + rr[:, None] * (2 * H) + (half * H + cols)[None, :], mask=cmask[None, :], other=0.0
    ).to(tl.bfloat16)
    dn = tl.dot(dh, w).to(tl.bfloat16).to(tl.float32)
    return x, dn, m2, offs, half, cols


@triton.jit
def _norm_bwd_partial_kernel(
    D, M, WD, DH, RSTD, SP, NB, T, H, NBH, R: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr
):
    rows = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    j = tl.program_id(1)
    rmask = rows < T
    x, dn, m2, offs, half, cols = _norm_tile(D, M, WD, DH, rows, rmask, j, H, NBH, R, BN)
    tl.store(SP + rows * (2 * NBH) + j, tl.sum(mul_rn(dn, x), axis=1), mask=rmask)
    rstd = tl.load(RSTD + rows * 2 + half, mask=rmask, other=0.0)
    tl.store(
        NB + rows[:, None] * (2 * H) + (half * H + cols)[None, :],
        (x * rstd[:, None]).to(tl.bfloat16),
        mask=m2,
    )


@triton.jit
def _norm_bwd_final_kernel(
    D,
    M,
    WD,
    DH,
    RSTD,
    SP,
    DD,
    DM,
    T,
    H,
    NBH,
    INV_H,
    R: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    rows = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    j = tl.program_id(1)
    rmask = rows < T
    x, dn, m2, offs, half, cols = _norm_tile(D, M, WD, DH, rows, rmask, j, H, NBH, R, BN)
    base = rows * (2 * NBH) + half * NBH
    s = tl.load(SP + base, mask=rmask, other=0.0)
    for b in range(1, NBH):
        s = s + tl.load(SP + base + b, mask=rmask, other=0.0)
    rstd = tl.load(RSTD + rows * 2 + half, mask=rmask, other=0.0)
    coef = rstd * rstd * rstd * s * INV_H
    gx = add_rn(mul_rn(rstd[:, None], dn), -mul_rn(x, coef[:, None]))
    if half == 0:
        tl.store(DD + offs, tl.load(DD + offs, mask=m2, other=0.0) + gx, mask=m2)
    else:
        tl.store(DM + offs, tl.load(DM + offs, mask=m2, other=0.0) + gx, mask=m2)


def _skinny(a0, a1, lda, b0, b1, b_strides, rstd, tokens, hidden, norm: bool) -> torch.Tensor:
    """Split-K rank-64 GEMM over [half 0 | half 1], folded to BF16 [T, 64]."""
    splits = 2 * _K_SPLITS_PER_HALF
    chunk = triton.cdiv(triton.cdiv(hidden, _K_SPLITS_PER_HALF), _BK) * _BK
    partial = torch.empty((splits, tokens, RANK), device=a0.device, dtype=torch.float32)
    bm_skinny = _tiles(tokens)[0]
    grid = (triton.cdiv(tokens, bm_skinny), _K_SPLITS_PER_HALF, 2)
    _skinny_partial_kernel[grid](
        a0, a1, b0, b1, rstd, partial, tokens, hidden, lda, chunk, *b_strides[:2], *b_strides[2:],
        NORM=norm, S_HALF=_K_SPLITS_PER_HALF, R=RANK, BM=bm_skinny, BK=_BK,
        num_warps=4, num_stages=3, **LAUNCH_OPTS,
    )  # fmt: skip
    out = torch.empty((tokens, RANK), device=a0.device, dtype=torch.bfloat16)
    _fold_kernel[(triton.cdiv(tokens, 32),)](
        partial, out, tokens, S=splits, R=RANK, BM=32, num_warps=4, **LAUNCH_OPTS
    )
    return out


def _blend(destination, message, gain, forget, h, out, ssp, nbp, norm: bool) -> None:
    tokens, hidden = destination.shape
    bm = _tiles(tokens)[1]
    _blend_kernel[(triton.cdiv(tokens, bm), triton.cdiv(hidden, _BN))](
        destination, message, gain, forget, h, out, ssp if ssp is not None else out,
        tokens, hidden, nbp, R=RANK, BM=bm, BN=_BN, NORM=norm, num_warps=4, **LAUNCH_OPTS,
    )  # fmt: skip


def message_gate_forward(
    destination: torch.Tensor,
    message: torch.Tensor,
    down: torch.Tensor,
    gain: torch.Tensor,
    forget: torch.Tensor,
    norm_weight: torch.Tensor | None = None,
    *,
    normalize: bool = False,
    norm_eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return (output, BF16 h [T, 64], FP32 rstd [T, 2], FP32 output rstd [T] or None).

    Without ``normalize`` the output is the FP32 blend. With it, the blend is
    RMS-normalized with the fixed pair tree (times ``norm_weight``) and cast
    once to ``out_dtype``.
    """
    tokens, hidden = destination.shape
    dev = destination.device
    out = torch.empty((tokens, hidden), device=dev, dtype=torch.float32)
    rstd = torch.empty((tokens, 2), device=dev, dtype=torch.float32)
    if not tokens:
        h0 = torch.empty((0, RANK), device=dev, dtype=torch.bfloat16)
        if normalize:
            return out.to(out_dtype), h0, rstd, out.new_empty((0,))
        return out, h0, rstd, None
    cfg = row_config(hidden)
    _rstd_kernel[(triton.cdiv(tokens, cfg["BR"]),)](
        destination, message, rstd, tokens, hidden, inv_hidden(hidden),
        BR=cfg["BR"], MM=cfg["M"], TL=cfg["TL"], num_warps=cfg["num_warps"], **LAUNCH_OPTS,
    )  # fmt: skip
    # down is [64, 2H]; its transpose element (k, r) sits at r * 2H + k.
    h = _skinny(
        destination,
        message,
        hidden,
        down,
        down[:, hidden:],
        (1, 2 * hidden, 1, 2 * hidden),
        rstd,
        tokens,
        hidden,
        norm=True,
    )
    if not normalize:
        _blend(destination, message, gain, forget, h, out, None, 1, norm=False)
        return out, h, rstd, None
    nb = triton.cdiv(hidden, _BN)
    nbp = triton.next_power_of_2(nb)
    ssp = torch.zeros((tokens, nbp), device=dev, dtype=torch.float32)
    _blend(destination, message, gain, forget, h, out, ssp, nbp, norm=True)
    y = torch.empty((tokens, hidden), device=dev, dtype=out_dtype)
    r_out = torch.empty((tokens,), device=dev, dtype=torch.float32)
    bm_norm = _tiles(tokens)[2]
    _out_norm_kernel[(triton.cdiv(tokens, bm_norm), nb)](
        out, ssp, norm_weight if norm_weight is not None else out, y, r_out, tokens, hidden,
        nbp, inv_hidden(hidden), float(norm_eps), HAS_W=norm_weight is not None, BM=bm_norm,
        BN=_BN, NBPC=nbp, num_warps=4, **LAUNCH_OPTS,
    )  # fmt: skip
    return y, h, rstd, r_out


# Three gates of one visit (attn, k, v) read different inputs and weights and do not
# depend on each other. These kernels add a gate axis to the grid and run the unchanged
# single-gate kernel or body for that gate, so the arithmetic is the same and three
# launches become one. Intermediates are stacked: [3, ...].


@triton.jit
def _rstd3_kernel(
    D0, D1, D2, M0, M1, M2, RSTD, T, H, INV_H, BR: tl.constexpr, MM: tl.constexpr, TL: tl.constexpr
):  # fmt: skip
    g = tl.program_id(1)
    out = RSTD + g * T * 2
    if g == 0:
        _rstd_kernel(D0, M0, out, T, H, INV_H, BR, MM, TL)
    elif g == 1:
        _rstd_kernel(D1, M1, out, T, H, INV_H, BR, MM, TL)
    else:
        _rstd_kernel(D2, M2, out, T, H, INV_H, BR, MM, TL)


@triton.jit
def _skinny3_gate(
    D, M, W, RSTD, P, T, H, CHUNK, HALF: tl.constexpr, S_HALF: tl.constexpr,
    R: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    # down is [64, 2H]; its transpose element (k, r) sits at r * 2H + k.
    if HALF == 0:
        _skinny_partial_body(D, W, RSTD, P, T, H, H, CHUNK, 1, 2 * H, 0, True, S_HALF, R, BM, BK)
    else:
        _skinny_partial_body(
            M, W + H, RSTD, P, T, H, H, CHUNK, 1, 2 * H, 1, True, S_HALF, R, BM, BK
        )


@triton.jit
def _skinny3_kernel(
    D0, D1, D2, M0, M1, M2, W0, W1, W2, RSTD, P, T, H, CHUNK,
    S_HALF: tl.constexpr, R: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    """program_id(2) is 2 * gate + half."""
    j = tl.program_id(2)
    g = j // 2
    rstd = RSTD + g * T * 2
    part = P + g.to(tl.int64) * (2 * S_HALF) * T * R
    if j == 0:
        _skinny3_gate(D0, M0, W0, rstd, part, T, H, CHUNK, 0, S_HALF, R, BM, BK)
    elif j == 1:
        _skinny3_gate(D0, M0, W0, rstd, part, T, H, CHUNK, 1, S_HALF, R, BM, BK)
    elif j == 2:
        _skinny3_gate(D1, M1, W1, rstd, part, T, H, CHUNK, 0, S_HALF, R, BM, BK)
    elif j == 3:
        _skinny3_gate(D1, M1, W1, rstd, part, T, H, CHUNK, 1, S_HALF, R, BM, BK)
    elif j == 4:
        _skinny3_gate(D2, M2, W2, rstd, part, T, H, CHUNK, 0, S_HALF, R, BM, BK)
    else:
        _skinny3_gate(D2, M2, W2, rstd, part, T, H, CHUNK, 1, S_HALF, R, BM, BK)


@triton.jit
def _fold3_kernel(P, OUT, T, S: tl.constexpr, R: tl.constexpr, BM: tl.constexpr):
    g = tl.program_id(1).to(tl.int64)
    _fold_kernel(P + g * S * T * R, OUT + g * T * R, T, S, R, BM)


@triton.jit
def _blend3_kernel(
    D0, D1, D2, M0, M1, M2, G0, G1, G2, F0, F1, F2, HIN, OUT, SSP, T, H, NBP,
    R: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    g = tl.program_id(2).to(tl.int64)
    h = HIN + g * T * R
    out = OUT + g * T * H
    ssp = SSP + g * T * NBP
    if g == 0:
        _blend_kernel(D0, M0, G0, F0, h, out, ssp, T, H, NBP, R, BM, BN, True)
    elif g == 1:
        _blend_kernel(D1, M1, G1, F1, h, out, ssp, T, H, NBP, R, BM, BN, True)
    else:
        _blend_kernel(D2, M2, G2, F2, h, out, ssp, T, H, NBP, R, BM, BN, True)


@triton.jit
def _out_norm3_kernel(
    OUT, SSP, W0, W1, W2, Y, RO, T, H, NBP, INV_H, EPS,
    BM: tl.constexpr, BN: tl.constexpr, NBPC: tl.constexpr,
):  # fmt: skip
    g = tl.program_id(2).to(tl.int64)
    out = OUT + g * T * H
    ssp = SSP + g * T * NBP
    y = Y + g * T * H
    ro = RO + g * T
    if g == 0:
        _out_norm_kernel(out, ssp, W0, y, ro, T, H, NBP, INV_H, EPS, True, BM, BN, NBPC)
    elif g == 1:
        _out_norm_kernel(out, ssp, W1, y, ro, T, H, NBP, INV_H, EPS, True, BM, BN, NBPC)
    else:
        _out_norm_kernel(out, ssp, W2, y, ro, T, H, NBP, INV_H, EPS, True, BM, BN, NBPC)


def message_gate_forward_x3(
    destinations, messages, downs, gains, forgets, norm_weights, *,
    norm_eps: float = 1e-6, out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, ...]:  # fmt: skip
    """Three normalized gates in one launch per stage; no autograd.

    Each output equals ``message_gate_forward(..., normalize=True)`` of its gate
    bit for bit. Shapes as there; ``tokens`` must be in 1..X3_MAX_TOKENS and equal for all.
    """
    require_cuda(*destinations, *messages, *downs, *gains, *forgets, *norm_weights)
    d = [x.contiguous() for x in destinations]
    m = [x.contiguous() for x in messages]
    w = [x.contiguous() for x in downs]
    gn = [x.contiguous() for x in gains]
    fg = [x.contiguous() for x in forgets]
    nw = [x.contiguous() for x in norm_weights]
    tokens, hidden = d[0].shape
    if not 0 < tokens <= X3_MAX_TOKENS:
        raise ValueError(f"batched gates take 1..{X3_MAX_TOKENS} tokens, got {tokens}")
    dev = d[0].device
    rstd = torch.empty((3, tokens, 2), device=dev, dtype=torch.float32)
    cfg = row_config(hidden)
    _rstd3_kernel[(triton.cdiv(tokens, cfg["BR"]), 3)](
        *d, *m, rstd, tokens, hidden, inv_hidden(hidden),
        BR=cfg["BR"], MM=cfg["M"], TL=cfg["TL"], num_warps=cfg["num_warps"], **LAUNCH_OPTS,
    )  # fmt: skip
    splits = 2 * _K_SPLITS_PER_HALF
    chunk = triton.cdiv(triton.cdiv(hidden, _K_SPLITS_PER_HALF), _BK) * _BK
    partial = torch.empty((3, splits, tokens, RANK), device=dev, dtype=torch.float32)
    bm_skinny, bm_blend, bm_norm = _tiles(tokens)
    _skinny3_kernel[(triton.cdiv(tokens, bm_skinny), _K_SPLITS_PER_HALF, 6)](
        *d, *m, *w, rstd, partial, tokens, hidden, chunk,
        S_HALF=_K_SPLITS_PER_HALF, R=RANK, BM=bm_skinny, BK=_BK,
        num_warps=4, num_stages=3, **LAUNCH_OPTS,
    )  # fmt: skip
    h = torch.empty((3, tokens, RANK), device=dev, dtype=torch.bfloat16)
    _fold3_kernel[(triton.cdiv(tokens, 32), 3)](
        partial, h, tokens, S=splits, R=RANK, BM=32, num_warps=4, **LAUNCH_OPTS
    )
    nb = triton.cdiv(hidden, _BN)
    nbp = triton.next_power_of_2(nb)
    out = torch.empty((3, tokens, hidden), device=dev, dtype=torch.float32)
    ssp = torch.zeros((3, tokens, nbp), device=dev, dtype=torch.float32)
    _blend3_kernel[(triton.cdiv(tokens, bm_blend), triton.cdiv(hidden, _BN), 3)](
        *d, *m, *gn, *fg, h, out, ssp, tokens, hidden, nbp,
        R=RANK, BM=bm_blend, BN=_BN, num_warps=4, **LAUNCH_OPTS,
    )  # fmt: skip
    y = torch.empty((3, tokens, hidden), device=dev, dtype=out_dtype)
    r_out = torch.empty((3, tokens), device=dev, dtype=torch.float32)
    _out_norm3_kernel[(triton.cdiv(tokens, bm_norm), nb, 3)](
        out, ssp, *nw, y, r_out, tokens, hidden, nbp, inv_hidden(hidden), float(norm_eps),
        BM=bm_norm, BN=_BN, NBPC=nbp, num_warps=4, **LAUNCH_OPTS,
    )  # fmt: skip
    return y.unbind(0)


class _MessageGateFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx, destination, message, down, gain, forget, norm_weight, normalize, norm_eps, out_dtype
    ):
        y, h, rstd, r_out = message_gate_forward(
            destination, message, down, gain, forget, norm_weight,
            normalize=normalize, norm_eps=norm_eps, out_dtype=out_dtype,
        )  # fmt: skip
        ctx.save_for_backward(destination, message, down, gain, forget, norm_weight, h, rstd, r_out)
        ctx.normalize = normalize
        ctx.has_w = norm_weight is not None
        return y

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]
        destination, message, down, gain, forget, norm_weight, h, rstd, r_out = ctx.saved_tensors
        tokens, hidden = destination.shape
        dev = destination.device
        grad_out = grad_out.contiguous()
        d_norm_w = None
        if ctx.normalize:
            if not ctx.has_w:
                norm_weight = None
            grad_out, d_norm_w = _out_norm_backward(
                destination, message, gain, forget, h, norm_weight, r_out, grad_out,
                need_dw=norm_weight is not None and ctx.needs_input_grad[5],
            )  # fmt: skip
        dgf = torch.empty((tokens, 2 * hidden), device=dev, dtype=torch.bfloat16)
        dd = torch.empty((tokens, hidden), device=dev, dtype=torch.float32)
        dm = torch.empty_like(dd)
        nb = torch.empty((tokens, 2 * hidden), device=dev, dtype=torch.bfloat16)
        if tokens:
            grid2 = (triton.cdiv(tokens, _BM), triton.cdiv(hidden, _BN))
            _gate_bwd_kernel[grid2](
                destination,
                message,
                gain,
                forget,
                h,
                grad_out,
                dgf,
                dd,
                dm,
                tokens,
                hidden,
                R=RANK,
                BM=_BM,
                BN=_BN,
                num_warps=4,
                **LAUNCH_OPTS,
            )
            # dh = dg @ gain + df @ forget; gain/forget are [H, 64] row-major.
            dh = _skinny(
                dgf,
                dgf[:, hidden:],
                2 * hidden,
                gain,
                forget,
                (RANK, 1, RANK, 1),
                rstd,
                tokens,
                hidden,
                norm=False,
            )
            nbh = triton.cdiv(hidden, _BN)
            sp = torch.empty((tokens, 2 * nbh), device=dev, dtype=torch.float32)
            grid_n = (triton.cdiv(tokens, _BM), 2 * nbh)
            _norm_bwd_partial_kernel[grid_n](
                destination,
                message,
                down,
                dh,
                rstd,
                sp,
                nb,
                tokens,
                hidden,
                nbh,
                R=RANK,
                BM=_BM,
                BN=_BN,
                num_warps=4,
                **LAUNCH_OPTS,
            )
            _norm_bwd_final_kernel[grid_n](
                destination,
                message,
                down,
                dh,
                rstd,
                sp,
                dd,
                dm,
                tokens,
                hidden,
                nbh,
                inv_hidden(hidden),
                R=RANK,
                BM=_BM,
                BN=_BN,
                num_warps=4,
                **LAUNCH_OPTS,
            )
        else:
            dh = torch.empty((0, RANK), device=dev, dtype=torch.bfloat16)
        d_gain = d_forget = d_down = None
        if ctx.needs_input_grad[3]:
            d_gain = det_matmul(dgf[:, :hidden].t(), h, k_chunk=TOKEN_CHUNK).to(gain.dtype)
        if ctx.needs_input_grad[4]:
            d_forget = det_matmul(dgf[:, hidden:].t(), h, k_chunk=TOKEN_CHUNK).to(forget.dtype)
        if ctx.needs_input_grad[2]:
            d_down = det_matmul(dh.t(), nb, k_chunk=TOKEN_CHUNK).to(down.dtype)
        return (
            dd.to(destination.dtype),
            dm.to(message.dtype),
            d_down,
            d_gain,
            d_forget,
            d_norm_w,
            None,
            None,
            None,
        )


def _out_norm_backward(destination, message, gain, forget, h, norm_weight, r_out, dy, need_dw):
    """Recompute the FP32 blend and return (dL/d blend, weight gradient or None)."""
    tokens, hidden = destination.shape
    dev = destination.device
    out = torch.empty((tokens, hidden), device=dev, dtype=torch.float32)
    d_out = torch.empty_like(out)
    dw_rows = torch.empty_like(out) if norm_weight is not None else out
    if tokens:
        _blend(destination, message, gain, forget, h, out, None, 1, norm=False)
        nb = triton.cdiv(hidden, _BN)
        sp = torch.empty((tokens, nb), device=dev, dtype=torch.float32)
        grid = (triton.cdiv(tokens, _BM), nb)
        w = norm_weight if norm_weight is not None else out
        _out_norm_bwd_partial_kernel[grid](
            out, w, dy, r_out, sp, dw_rows, tokens, hidden, nb,
            HAS_W=norm_weight is not None, BM=_BM, BN=_BN, num_warps=4, **LAUNCH_OPTS,
        )  # fmt: skip
        _out_norm_bwd_final_kernel[grid](
            out, w, dy, r_out, sp, d_out, tokens, hidden, nb, inv_hidden(hidden),
            HAS_W=norm_weight is not None, BM=_BM, BN=_BN, num_warps=4, **LAUNCH_OPTS,
        )  # fmt: skip
    d_w = None
    if need_dw:
        d_w = det_colsum(dw_rows) if tokens else out.new_zeros((hidden,))
        d_w = d_w.to(norm_weight.dtype)
    return d_out, d_w


def blend_cross_pass_message_triton(
    destination: torch.Tensor,
    message: torch.Tensor,
    down: torch.Tensor,
    gain: torch.Tensor,
    forget: torch.Tensor,
    *,
    norm_weight: torch.Tensor | None = None,
    normalize: bool = False,
    norm_eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Differentiable Triton message gate.

    Without ``normalize``: the FP32 ``[T, H]`` blend. With it: the blend
    RMS-normalized by the fixed pair tree (times ``norm_weight``), cast once
    to ``out_dtype``. Shapes are validated by the caller: destination/message
    ``[T, H]``, down ``[64, 2H]``, gain/forget ``[H, 64]``; BF16 or FP32 each.
    """
    require_cuda(destination, message, down, gain, forget)
    if norm_weight is not None and not normalize:
        raise ValueError("norm_weight needs normalize=True")
    return _MessageGateFunction.apply(
        destination.contiguous(),
        message.contiguous(),
        down.contiguous(),
        gain.contiguous(),
        forget.contiguous(),
        norm_weight.contiguous() if norm_weight is not None else None,
        bool(normalize),
        float(norm_eps),
        out_dtype,
    )
