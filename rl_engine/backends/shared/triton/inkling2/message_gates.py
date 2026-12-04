# SPDX-License-Identifier: Apache-2.0
"""INK-20 rank-64 cross-pass message gate, batch-invariant Triton kernels.

Miles ``MessageController``:

    n      = rms_normalize(stack(destination, message))       FP32, per half
    h      = bf16(bf16(n).flatten() @ down.T)                 [T, 64]
    gain   = float(bf16(h @ gain_w.T)); forget likewise       [T, H]
    out    = (1 - tanh(forget)) * destination + tanh(gain) * message   FP32

Forward, five launches, every one with a fixed configuration:

1. ``rstd``: per-row inverse RMS of each half (fixed in-row reduction).
2. ``skinny`` (one launch per half): the rank-64 down projection. Each
   H-wide half of K is cut into a FIXED number of chunks
   (``_K_SPLITS_PER_HALF``, never chosen from the row count); each program
   accumulates its chunk with ``tl.dot`` in FP32 and writes a partial.
3. ``fold``: partials are added in chunk order, then rounded once to BF16.
4. ``blend``: a 2D grid over (64 rows, 128 columns) runs the gain/forget
   GEMMs and the FP32 blend.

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

from ._common import LAUNCH_OPTS, TOKEN_CHUNK, det_matmul, require_cuda

RANK = 64
_EPS = tl.constexpr(1e-6)
_BM = 64  # rows per tile, every kernel
_BK = 64  # K step of the skinny GEMM
_BN = 128  # columns per blend / norm-backward tile
_K_SPLITS_PER_HALF = 4  # fixed split of each H-wide half of K
_RSTD_ROWS = 16


@triton.jit
def _rstd_kernel(D, M, RSTD, T, H, INV_H, BR: tl.constexpr, BK: tl.constexpr):
    rows = (tl.program_id(0) * BR + tl.arange(0, BR)).to(tl.int64)
    rmask = rows < T
    acc_d = tl.zeros((BR, BK), dtype=tl.float32)
    acc_m = tl.zeros((BR, BK), dtype=tl.float32)
    for k0 in range(0, H, BK):
        kk = k0 + tl.arange(0, BK)
        m2 = rmask[:, None] & (kk[None, :] < H)
        offs = rows[:, None] * H + kk[None, :]
        d = tl.load(D + offs, mask=m2, other=0.0).to(tl.float32)
        m = tl.load(M + offs, mask=m2, other=0.0).to(tl.float32)
        acc_d += d * d
        acc_m += m * m
    rd = libdevice.rsqrt(tl.sum(acc_d, axis=1) * INV_H + _EPS)
    rm = libdevice.rsqrt(tl.sum(acc_m, axis=1) * INV_H + _EPS)
    tl.store(RSTD + rows * 2, rd, mask=rmask)
    tl.store(RSTD + rows * 2 + 1, rm, mask=rmask)


@triton.jit
def _skinny_partial_kernel(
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
    HALF: tl.constexpr,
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
    D, M, WG, WF, HIN, OUT, T, H, R: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr
):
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
    out = (1.0 - libdevice.tanh(f)) * d + libdevice.tanh(g) * m
    tl.store(OUT + offs, out, mask=m2)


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
    tl.store(DGF + goffs, (dy * m * (1.0 - tg * tg)).to(tl.bfloat16), mask=m2)
    tl.store(DGF + goffs + H, (-(dy * d) * (1.0 - tf * tf)).to(tl.bfloat16), mask=m2)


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
    tl.store(SP + rows * (2 * NBH) + j, tl.sum(dn * x, axis=1), mask=rmask)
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
    gx = rstd[:, None] * dn - x * coef[:, None]
    if half == 0:
        tl.store(DD + offs, tl.load(DD + offs, mask=m2, other=0.0) + gx, mask=m2)
    else:
        tl.store(DM + offs, tl.load(DM + offs, mask=m2, other=0.0) + gx, mask=m2)


def _inv(hidden: int) -> float:
    return float(torch.tensor(1.0) / torch.tensor(float(hidden)))


def _skinny(a0, a1, lda, b0, b1, b_strides, rstd, tokens, hidden, norm: bool) -> torch.Tensor:
    """Split-K rank-64 GEMM over [half 0 | half 1], folded to BF16 [T, 64]."""
    splits = 2 * _K_SPLITS_PER_HALF
    chunk = triton.cdiv(triton.cdiv(hidden, _K_SPLITS_PER_HALF), _BK) * _BK
    partial = torch.empty((splits, tokens, RANK), device=a0.device, dtype=torch.float32)
    grid = (triton.cdiv(tokens, _BM), _K_SPLITS_PER_HALF)
    for half, (a, b, strides) in enumerate(((a0, b0, b_strides[:2]), (a1, b1, b_strides[2:]))):
        _skinny_partial_kernel[grid](
            a,
            b,
            rstd,
            partial,
            tokens,
            hidden,
            lda,
            chunk,
            *strides,
            HALF=half,
            NORM=norm,
            S_HALF=_K_SPLITS_PER_HALF,
            R=RANK,
            BM=_BM,
            BK=_BK,
            num_warps=4,
            num_stages=3,
            **LAUNCH_OPTS,
        )
    out = torch.empty((tokens, RANK), device=a0.device, dtype=torch.bfloat16)
    _fold_kernel[(triton.cdiv(tokens, 32),)](
        partial, out, tokens, S=splits, R=RANK, BM=32, num_warps=4, **LAUNCH_OPTS
    )
    return out


def message_gate_forward(
    destination: torch.Tensor,
    message: torch.Tensor,
    down: torch.Tensor,
    gain: torch.Tensor,
    forget: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (FP32 out [T, H], BF16 h [T, 64], FP32 rstd [T, 2])."""
    tokens, hidden = destination.shape
    dev = destination.device
    out = torch.empty((tokens, hidden), device=dev, dtype=torch.float32)
    rstd = torch.empty((tokens, 2), device=dev, dtype=torch.float32)
    if not tokens:
        return out, torch.empty((0, RANK), device=dev, dtype=torch.bfloat16), rstd
    _rstd_kernel[(triton.cdiv(tokens, _RSTD_ROWS),)](
        destination,
        message,
        rstd,
        tokens,
        hidden,
        _inv(hidden),
        BR=_RSTD_ROWS,
        BK=256,
        num_warps=4,
        **LAUNCH_OPTS,
    )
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
    _blend_kernel[(triton.cdiv(tokens, _BM), triton.cdiv(hidden, _BN))](
        destination,
        message,
        gain,
        forget,
        h,
        out,
        tokens,
        hidden,
        R=RANK,
        BM=_BM,
        BN=_BN,
        num_warps=4,
        **LAUNCH_OPTS,
    )
    return out, h, rstd


class _MessageGateFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, destination, message, down, gain, forget):  # type: ignore[override]
        out, h, rstd = message_gate_forward(destination, message, down, gain, forget)
        ctx.save_for_backward(destination, message, down, gain, forget, h, rstd)
        return out

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]
        destination, message, down, gain, forget, h, rstd = ctx.saved_tensors
        tokens, hidden = destination.shape
        dev = destination.device
        grad_out = grad_out.contiguous()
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
                _inv(hidden),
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
        return dd.to(destination.dtype), dm.to(message.dtype), d_down, d_gain, d_forget


def blend_cross_pass_message_triton(
    destination: torch.Tensor,
    message: torch.Tensor,
    down: torch.Tensor,
    gain: torch.Tensor,
    forget: torch.Tensor,
) -> torch.Tensor:
    """Differentiable Triton message gate; FP32 ``[T, H]`` output.

    Shapes are validated by the caller: destination/message ``[T, H]``,
    down ``[64, 2H]``, gain/forget ``[H, 64]``; BF16 or FP32 each.
    """
    require_cuda(destination, message, down, gain, forget)
    return _MessageGateFunction.apply(
        destination.contiguous(),
        message.contiguous(),
        down.contiguous(),
        gain.contiguous(),
        forget.contiguous(),
    )
