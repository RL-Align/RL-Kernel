# SPDX-License-Identifier: Apache-2.0
"""INK-08 Block Attention Residual mix, batch-invariant Triton forward/backward.

Arithmetic per token row (Miles ``block_attn_res`` with the RL-Kernel fixed
reduction tree), all FP32:

    v_n   = source_n (+ partial_addend for the last source)
    inv_n = rsqrt(tree(v_n * v_n) * fp32(1 / H) + 1e-6)   (PyTorch's scalar division)
    l_n   = tree(v_n * q_eff) * inv_n          q_eff = query * H**-0.5
    p     = softmax(l)                         (max, exp, left-fold denominator)
    out   = left fold of p_n * (v_n * inv_n)

One program owns one token row, so the result never depends on the number
of rows. The forward is bit-identical to
``rl_engine.models.inkling2.attn_res_mix.block_attention_residual``.
Sources are passed as separate pointers (no stacking copy), up to 16.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ._common import LAUNCH_OPTS, det_colsum, require_cuda, tree_sum_rows

MAX_SOURCES = 16
_EPS = tl.constexpr(1e-6)


@triton.jit
def _pick(
    i: tl.constexpr,
    P0,
    P1,
    P2,
    P3,
    P4,
    P5,
    P6,
    P7,
    P8,
    P9,
    P10,
    P11,
    P12,
    P13,
    P14,
    P15,
):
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
def _load_source(
    i: tl.constexpr,
    N: tl.constexpr,
    HAS_ADD: tl.constexpr,
    ADD,
    row_off,
    cols,
    mask,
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
):
    src = _pick(i, S0, S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15)
    v = tl.load(src + row_off + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_ADD:
        if i == N - 1:
            v = v + tl.load(ADD + row_off + cols, mask=mask, other=0.0).to(tl.float32)
    return v


@triton.jit
def _scalar_at(vec, idx, i: tl.constexpr):
    # Exact: every other lane contributes +0.
    return tl.sum(tl.where(idx == i, vec, 0.0), axis=0)


@triton.jit
def _attn_res_fwd_kernel(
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
    ADD,
    Q,
    OUT,
    H,
    INV_H,
    N: tl.constexpr,
    HAS_ADD: tl.constexpr,
    BH: tl.constexpr,
    NP: tl.constexpr,
):
    row = tl.program_id(0)
    row_off = row.to(tl.int64) * H
    cols = tl.arange(0, BH)
    mask = cols < H
    idx = tl.arange(0, NP)
    if N == 1:
        v = _load_source(
            0,
            N,
            HAS_ADD,
            ADD,
            row_off,
            cols,
            mask,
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
        ss = tree_sum_rows(tl.reshape(v * v, [1, BH]), 1, BH)
        inv = libdevice.rsqrt(ss * INV_H + _EPS)
        tl.store(OUT + row_off + cols, tl.reshape(v * inv, [BH]), mask=mask)
    else:
        q = tl.load(Q + cols, mask=mask, other=0.0)
        invs = tl.zeros([NP], dtype=tl.float32)
        logits = tl.full([NP], float("-inf"), dtype=tl.float32)
        for i in tl.static_range(N):
            v = _load_source(
                i,
                N,
                HAS_ADD,
                ADD,
                row_off,
                cols,
                mask,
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
            ss = tree_sum_rows(tl.reshape(v * v, [1, BH]), 1, BH)
            inv = libdevice.rsqrt(ss * INV_H + _EPS)
            dot = tree_sum_rows(tl.reshape(v * q, [1, BH]), 1, BH)
            invs = tl.where(idx == i, inv, invs)
            logits = tl.where(idx == i, dot * inv, logits)
        peak = tl.max(logits, axis=0)
        exps = libdevice.exp(logits - peak)
        denom = _scalar_at(exps, idx, 0)
        for i in tl.static_range(1, N):
            denom = denom + _scalar_at(exps, idx, i)
        acc = tl.zeros([BH], dtype=tl.float32)
        for i in tl.static_range(N):
            v = _load_source(
                i,
                N,
                HAS_ADD,
                ADD,
                row_off,
                cols,
                mask,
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
            p = tl.math.div_rn(_scalar_at(exps, idx, i), denom)
            term = p * (v * _scalar_at(invs, idx, i))
            if i == 0:
                acc = term
            else:
                acc = acc + term
        tl.store(OUT + row_off + cols, acc, mask=mask)


@triton.jit
def _attn_res_bwd_kernel(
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
    ADD,
    GADD,
    Q,
    DY,
    DQ_ROWS,
    H,
    INV_H,
    N: tl.constexpr,
    HAS_ADD: tl.constexpr,
    BH: tl.constexpr,
    NP: tl.constexpr,
):
    row = tl.program_id(0)
    row_off = row.to(tl.int64) * H
    cols = tl.arange(0, BH)
    mask = cols < H
    hf = H.to(tl.float32)
    idx = tl.arange(0, NP)
    dy = tl.load(DY + row_off + cols, mask=mask, other=0.0).to(tl.float32)
    if N == 1:
        v = _load_source(
            0,
            N,
            HAS_ADD,
            ADD,
            row_off,
            cols,
            mask,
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
        ss = tl.sum(v * v, axis=0)
        inv = libdevice.rsqrt(ss * INV_H + _EPS)
        dyv = tl.sum(dy * v, axis=0)
        dv = inv * dy - (inv * inv * inv * dyv / hf) * v
        g = _pick(0, G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, G10, G11, G12, G13, G14, G15)
        tl.store(g + row_off + cols, dv.to(g.dtype.element_ty), mask=mask)
        if HAS_ADD:
            tl.store(GADD + row_off + cols, dv.to(GADD.dtype.element_ty), mask=mask)
    else:
        q = tl.load(Q + cols, mask=mask, other=0.0)
        invs = tl.zeros([NP], dtype=tl.float32)
        logits = tl.full([NP], float("-inf"), dtype=tl.float32)
        dots = tl.zeros([NP], dtype=tl.float32)
        dyvs = tl.zeros([NP], dtype=tl.float32)
        for i in tl.static_range(N):
            v = _load_source(
                i,
                N,
                HAS_ADD,
                ADD,
                row_off,
                cols,
                mask,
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
            ss = tree_sum_rows(tl.reshape(v * v, [1, BH]), 1, BH)
            inv = libdevice.rsqrt(ss * INV_H + _EPS)
            dot = tree_sum_rows(tl.reshape(v * q, [1, BH]), 1, BH)
            invs = tl.where(idx == i, inv, invs)
            dots = tl.where(idx == i, dot, dots)
            logits = tl.where(idx == i, dot * inv, logits)
            dyvs = tl.where(idx == i, tl.sum(dy * v, axis=0), dyvs)
        peak = tl.max(logits, axis=0)
        exps = libdevice.exp(logits - peak)
        exps = tl.where(idx < N, exps, 0.0)
        probs = exps / tl.sum(exps, axis=0)
        dps = invs * dyvs
        dls = probs * (dps - tl.sum(probs * dps, axis=0))
        dinvs = probs * dyvs + dls * dots
        dq = tl.zeros([BH], dtype=tl.float32)
        for i in tl.static_range(N):
            v = _load_source(
                i,
                N,
                HAS_ADD,
                ADD,
                row_off,
                cols,
                mask,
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
            dinv = _scalar_at(dinvs, idx, i)
            dv = inv * (p * dy + dl * q) - (dinv * inv * inv * inv / hf) * v
            g = _pick(i, G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, G10, G11, G12, G13, G14, G15)
            tl.store(g + row_off + cols, dv.to(g.dtype.element_ty), mask=mask)
            if HAS_ADD:
                if i == N - 1:
                    tl.store(GADD + row_off + cols, dv.to(GADD.dtype.element_ty), mask=mask)
            dq += (dl * inv) * v
        tl.store(DQ_ROWS + row_off + cols, dq, mask=mask)


def _inv_hidden(hidden: int) -> float:
    # PyTorch divides by a Python scalar as a multiply by its FP32 reciprocal.
    return float(torch.tensor(1.0) / torch.tensor(float(hidden)))


def _pad(tensors: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    return list(tensors) + [tensors[0]] * (MAX_SOURCES - len(tensors))


def _launch_cfg(hidden: int, n: int) -> dict:
    return {
        "BH": triton.next_power_of_2(hidden),
        "NP": max(2, triton.next_power_of_2(n)),
        "N": n,
        "num_warps": 8 if hidden > 2048 else 4,
    }


def attn_res_forward(
    sources: Sequence[torch.Tensor],
    query_eff: torch.Tensor,
    addend: torch.Tensor | None,
) -> torch.Tensor:
    """FP32 ``[T, H]`` output. ``query_eff`` is the FP32 query times H**-0.5."""
    first = sources[0]
    tokens, hidden = first.shape
    out = torch.empty((tokens, hidden), device=first.device, dtype=torch.float32)
    if tokens:
        add = addend if addend is not None else first
        _attn_res_fwd_kernel[(tokens,)](
            *_pad(sources),
            add,
            query_eff,
            out,
            hidden,
            _inv_hidden(hidden),
            HAS_ADD=addend is not None,
            **_launch_cfg(hidden, len(sources)),
            **LAUNCH_OPTS,
        )
    return out


def attn_res_backward(
    sources: Sequence[torch.Tensor],
    query_eff: torch.Tensor,
    addend: torch.Tensor | None,
    grad_out: torch.Tensor,
) -> tuple[list[torch.Tensor], torch.Tensor | None, torch.Tensor | None]:
    """Return (source grads, FP32 grad of query_eff or None, addend grad)."""
    first = sources[0]
    tokens, hidden = first.shape
    grads = [torch.empty_like(s) for s in sources]
    gadd = torch.empty_like(addend) if addend is not None else None
    n = len(sources)
    dq_rows = (
        torch.empty((tokens, hidden), device=first.device, dtype=torch.float32)
        if n > 1
        else first.new_empty((0,), dtype=torch.float32)
    )
    if tokens:
        add = addend if addend is not None else first
        _attn_res_bwd_kernel[(tokens,)](
            *_pad(sources),
            *_pad(grads),
            add,
            gadd if gadd is not None else grads[0],
            query_eff,
            grad_out.contiguous(),
            dq_rows,
            hidden,
            _inv_hidden(hidden),
            HAS_ADD=addend is not None,
            **_launch_cfg(hidden, n),
            **LAUNCH_OPTS,
        )
    if n == 1:
        return grads, None, gadd
    if tokens:
        dq = det_colsum(dq_rows)
    else:
        dq = torch.zeros((hidden,), device=first.device, dtype=torch.float32)
    return grads, dq, gadd


class _AttnResFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, addend, *sources):  # type: ignore[override]
        scale = sources[0].shape[-1] ** -0.5
        query_eff = (query.float() * scale).contiguous()
        out = attn_res_forward(sources, query_eff, addend)
        ctx.save_for_backward(query_eff, addend, *sources)
        ctx.has_addend = addend is not None
        ctx.query_dtype = query.dtype
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]
        query_eff, addend, *sources = ctx.saved_tensors
        if not ctx.has_addend:
            addend = None
        grads, dq_eff, gadd = attn_res_backward(sources, query_eff, addend, grad_out)
        dquery = None
        if dq_eff is not None and ctx.needs_input_grad[0]:
            dquery = (dq_eff * ctx.scale).to(ctx.query_dtype)
        return (dquery, gadd, *grads)


def block_attention_residual_triton(
    sources: Sequence[torch.Tensor],
    query: torch.Tensor,
    partial_addend: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable Triton AttnRes over ``sources`` (blocks then partial).

    The caller validates shapes; every source and the addend must be
    contiguous ``[T, H]`` BF16/FP32 CUDA tensors.
    """
    if not 1 <= len(sources) <= MAX_SOURCES:
        raise ValueError(f"AttnRes Triton path supports 1..{MAX_SOURCES} sources")
    require_cuda(query, *sources)
    srcs = [s.contiguous() for s in sources]
    add = partial_addend.contiguous() if partial_addend is not None else None
    return _AttnResFunction.apply(query, add, *srcs)
