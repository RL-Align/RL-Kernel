# SPDX-License-Identifier: Apache-2.0
"""INK-10 / INK-16 causal short convolution on packed rows (Miles ``ShortConv``).

Per output element, in FP32 with no multiply-add contraction::

    acc = x[t]
    for lag in 0 .. K-1:                         # newest tap first
        src = x[t - lag] (or the carried state)  # zero where positions[t] < lag
        acc = acc + src * tap(lag, t)
    out[t] = (acc * scale).to(x.dtype)

Static taps are ``weight[c, K-1-lag]`` rounded to ``x.dtype``; dynamic taps are
``static_w[lag, c] + coef[t, head(c), lag]``. Each element reads only its own
row's history, so the result is the same for a whole packed buffer, a chunked
prefill with carried state, or a one-token decode step.

Packing: rows are grouped into chunks by ``cu_seqlens``; the ``lag`` rows
before a chunk's first row come from ``state[n, lag - 1]`` (slot 0 = newest).
Documents restart where ``positions`` restart (Miles masks ``positions >= lag``),
so a training buffer can pass one chunk with no state.

Backward is atomic-free: input, state and per-token coefficient gradients are
row-local folds in a fixed order; static-weight gradients are fixed token-block
partials left-folded in block order.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._common import ELEMENTWISE_OPTS, left_fold, require_cuda

KERNEL_ID = "rl_engine.triton.inkling2_ws1.short_conv[packed,state,no-fma]"
BLOCK_T = 32
BLOCK_C = 128


@triton.jit
def _token_meta(T, t, SEQ_IDS, CU, HAS_SEQ: tl.constexpr):
    if HAS_SEQ:
        n = tl.load(SEQ_IDS + t, mask=t < T, other=0).to(tl.int64)
        start = tl.load(CU + n, mask=t < T, other=0).to(tl.int64)
        end = tl.load(CU + n + 1, mask=t < T, other=0).to(tl.int64)
    else:
        n = tl.zeros_like(t)
        start = tl.zeros_like(t)
        end = tl.zeros_like(t) + T
    return n, start, end


@triton.jit
def _tap(
    W,
    SW,
    COEF,
    t2,
    c2,
    tmask2,
    cmask2,
    lag: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEADS: tl.constexpr,
    DYNAMIC: tl.constexpr,
):
    if DYNAMIC:
        static = tl.load(SW + lag * C + c2, mask=cmask2, other=0.0).to(tl.float32)
        coef = tl.load(
            COEF + t2 * (HEADS * K) + (c2 // HEAD_DIM) * K + lag,
            mask=tmask2 & cmask2,
            other=0.0,
        ).to(tl.float32)
        return static + coef
    else:
        weight = tl.load(W + c2 * K + (K - 1 - lag), mask=cmask2, other=0.0)
        return weight.to(COEF.dtype.element_ty).to(tl.float32)


@triton.jit
def _source(
    X,
    STATE,
    POS,
    t2,
    c2,
    n2,
    i2,
    tmask2,
    cmask2,
    pos2,
    lag: tl.constexpr,
    C: tl.constexpr,
    KM1: tl.constexpr,
    HAS_STATE: tl.constexpr,
):
    if lag == 0:
        value = tl.load(X + t2 * C + c2, mask=tmask2 & cmask2, other=0.0).to(tl.float32)
    else:
        inside = i2 >= lag
        value = tl.load(X + (t2 - lag) * C + c2, mask=tmask2 & cmask2 & inside, other=0.0).to(
            tl.float32
        )
        if HAS_STATE:
            carried = tl.load(
                STATE + n2 * (KM1 * C) + (lag - 1 - i2) * C + c2,
                mask=tmask2 & cmask2 & (i2 < lag),
                other=0.0,
            ).to(tl.float32)
            value = tl.where(inside, value, carried)
    return tl.where(pos2 >= lag, value, 0.0)


@triton.jit(do_not_specialize=["T"])
def _short_conv_fwd_kernel(
    X,
    OUT,
    POS,
    SEQ_IDS,
    CU,
    STATE,
    W,
    SW,
    COEF,
    scale,
    T,
    C: tl.constexpr,
    K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEADS: tl.constexpr,
    DYNAMIC: tl.constexpr,
    HAS_SEQ: tl.constexpr,
    HAS_STATE: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    t = (tl.program_id(0) * BT + tl.arange(0, BT)).to(tl.int64)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    n, start, _ = _token_meta(T, t, SEQ_IDS, CU, HAS_SEQ)
    pos = tl.load(POS + t, mask=t < T, other=0).to(tl.int64)
    t2 = t[:, None]
    c2 = c[None, :]
    tmask2 = t2 < T
    cmask2 = c2 < C
    n2 = n[:, None]
    i2 = (t - start)[:, None]
    pos2 = pos[:, None]
    acc = tl.load(X + t2 * C + c2, mask=tmask2 & cmask2, other=0.0).to(tl.float32)
    for lag in tl.static_range(K):
        src = _source(X, STATE, POS, t2, c2, n2, i2, tmask2, cmask2, pos2, lag, C, K - 1, HAS_STATE)
        tap = _tap(W, SW, COEF, t2, c2, tmask2, cmask2, lag, C, K, HEAD_DIM, HEADS, DYNAMIC)
        acc = acc + src * tap
    out = acc * scale
    tl.store(OUT + t2 * C + c2, out.to(OUT.dtype.element_ty), mask=tmask2 & cmask2)


@triton.jit(do_not_specialize=["T"])
def _next_state_kernel(
    X,
    CU,
    STATE,
    NEXT,
    T,
    C: tl.constexpr,
    KM1: tl.constexpr,
    HAS_SEQ: tl.constexpr,
    HAS_STATE: tl.constexpr,
    BC: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    cmask = c < C
    if HAS_SEQ:
        start = tl.load(CU + n).to(tl.int64)
        end = tl.load(CU + n + 1).to(tl.int64)
    else:
        start = 0
        end = T
    length = end - start
    for j in tl.static_range(KM1):
        idx = length - 1 - j
        value = tl.load(X + (start + idx) * C + c, mask=cmask & (idx >= 0), other=0.0)
        if HAS_STATE:
            carried = tl.load(
                STATE + n * (KM1 * C) + (j - length) * C + c,
                mask=cmask & (idx < 0),
                other=0.0,
            )
            value = tl.where(idx >= 0, value, carried)
        tl.store(NEXT + n * (KM1 * C) + j * C + c, value, mask=cmask)


@triton.jit(do_not_specialize=["T"])
def _short_conv_bwd_kernel(
    X,
    GOUT,
    GX,
    WS,
    GCOEF,
    GNEXT,
    POS,
    SEQ_IDS,
    CU,
    STATE,
    W,
    SW,
    COEF,
    scale,
    T,
    C: tl.constexpr,
    K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEADS: tl.constexpr,
    DYNAMIC: tl.constexpr,
    HAS_SEQ: tl.constexpr,
    HAS_STATE: tl.constexpr,
    HAS_GNEXT: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    block = tl.program_id(0)
    t = (block * BT + tl.arange(0, BT)).to(tl.int64)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    n, start, end = _token_meta(T, t, SEQ_IDS, CU, HAS_SEQ)
    pos = tl.load(POS + t, mask=t < T, other=0).to(tl.int64)
    t2 = t[:, None]
    c2 = c[None, :]
    tmask2 = t2 < T
    cmask2 = c2 < C
    n2 = n[:, None]
    i2 = (t - start)[:, None]
    pos2 = pos[:, None]
    gacc = tl.load(GOUT + t2 * C + c2, mask=tmask2 & cmask2, other=0.0).to(tl.float32) * scale

    # Parameter-side gradients of this row block: tap partials and coefficients.
    for lag in tl.static_range(K):
        src = _source(X, STATE, POS, t2, c2, n2, i2, tmask2, cmask2, pos2, lag, C, K - 1, HAS_STATE)
        prod = gacc * src
        tl.store(WS + (block * K + lag) * C + c, tl.sum(prod, axis=0), mask=c < C)
        if DYNAMIC:
            head = tl.program_id(1)
            tl.store(GCOEF + t * (HEADS * K) + head * K + lag, tl.sum(prod, axis=1), mask=t < T)

    # Input gradient: residual tap, then every later row that reads this one.
    gx = gacc
    for lag in tl.static_range(K):
        u2 = t2 + lag
        reader = tmask2 & (u2 < end[:, None])
        pos_u = tl.load(POS + u2, mask=reader, other=-1).to(tl.int64)
        ok = reader & (pos_u >= lag)
        g_u = tl.load(GOUT + u2 * C + c2, mask=ok & cmask2, other=0.0).to(tl.float32) * scale
        tap_u = _tap(W, SW, COEF, u2, c2, ok, cmask2, lag, C, K, HEAD_DIM, HEADS, DYNAMIC)
        gx = gx + tl.where(ok, g_u * tap_u, 0.0)
    if HAS_GNEXT:
        j2 = (end - 1 - t)[:, None]
        carried = tl.load(
            GNEXT + n2 * ((K - 1) * C) + j2 * C + c2,
            mask=tmask2 & cmask2 & (j2 < K - 1),
            other=0.0,
        ).to(tl.float32)
        gx = gx + carried
    tl.store(GX + t2 * C + c2, gx.to(GX.dtype.element_ty), mask=tmask2 & cmask2)


@triton.jit
def _state_grad_kernel(
    GOUT,
    GSTATE,
    GNEXT,
    POS,
    CU,
    W,
    SW,
    COEF,
    scale,
    C: tl.constexpr,
    K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEADS: tl.constexpr,
    DYNAMIC: tl.constexpr,
    HAS_GNEXT: tl.constexpr,
    BC: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    cmask = c < C
    start = tl.load(CU + n).to(tl.int64)
    end = tl.load(CU + n + 1).to(tl.int64)
    length = end - start
    for j in tl.static_range(K - 1):
        acc = tl.zeros([BC], dtype=tl.float32)
        for i in tl.static_range(K - 1 - j):
            t = start + i
            ok = i < length
            pos = tl.load(POS + t, mask=ok, other=-1).to(tl.int64)
            ok = ok & (pos >= i + j + 1)
            g = tl.load(GOUT + t * C + c, mask=ok & cmask, other=0.0).to(tl.float32) * scale
            tap = _tap(
                W,
                SW,
                COEF,
                t,
                c,
                ok,
                cmask,
                i + j + 1,
                C,
                K,
                HEAD_DIM,
                HEADS,
                DYNAMIC,
            )
            acc = acc + tl.where(ok & cmask, g * tap, 0.0)
        if HAS_GNEXT:
            jj = j + length
            carried = tl.load(
                GNEXT + n * ((K - 1) * C) + jj * C + c,
                mask=cmask & (jj < K - 1),
                other=0.0,
            ).to(tl.float32)
            acc = acc + carried
        tl.store(
            GSTATE + n * ((K - 1) * C) + j * C + c, acc.to(GSTATE.dtype.element_ty), mask=cmask
        )


def _seq_ids(cu_seqlens: torch.Tensor, tokens: int) -> torch.Tensor:
    rows = torch.arange(tokens, device=cu_seqlens.device, dtype=cu_seqlens.dtype)
    return torch.searchsorted(cu_seqlens[1:].contiguous(), rows, right=True)


class ConvSpec:
    """Static launch description shared by forward and backward."""

    def __init__(
        self,
        x: torch.Tensor,
        *,
        kernel_size: int,
        dynamic: bool,
        heads: int,
        cu_seqlens: torch.Tensor | None,
        state: torch.Tensor | None,
        scale: float,
    ) -> None:
        self.tokens, self.channels = x.shape
        self.kernel_size = kernel_size
        self.dynamic = dynamic
        self.heads = heads
        self.head_dim = self.channels // heads if dynamic else BLOCK_C
        self.has_seq = cu_seqlens is not None
        self.has_state = state is not None
        self.num_seqs = cu_seqlens.numel() - 1 if cu_seqlens is not None else 1
        self.scale = float(scale)
        if dynamic and self.head_dim != BLOCK_C:
            raise ValueError(f"dynamic convolution needs head_dim == {BLOCK_C}")

    def meta(self) -> dict:
        return dict(
            C=self.channels,
            K=self.kernel_size,
            HEAD_DIM=self.head_dim,
            HEADS=self.heads,
            DYNAMIC=self.dynamic,
            HAS_SEQ=self.has_seq,
        )


def short_conv_forward(
    spec: ConvSpec,
    x: torch.Tensor,
    positions: torch.Tensor,
    seq_ids: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    state: torch.Tensor | None,
    weight: torch.Tensor | None,
    static_w: torch.Tensor | None,
    coef: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(out [T, C], next_state [N, K-1, C])``."""
    require_cuda(x, positions)
    tokens, channels = x.shape
    km1 = spec.kernel_size - 1
    out = torch.empty_like(x)
    next_state = torch.empty((spec.num_seqs, km1, channels), device=x.device, dtype=x.dtype)
    dummy = x
    meta = spec.meta()
    if tokens:
        grid = (triton.cdiv(tokens, BLOCK_T), triton.cdiv(channels, BLOCK_C))
        _short_conv_fwd_kernel[grid](
            x,
            out,
            positions,
            seq_ids if seq_ids is not None else positions,
            cu_seqlens if cu_seqlens is not None else positions,
            state if state is not None else dummy,
            weight if weight is not None else dummy,
            static_w if static_w is not None else dummy,
            coef if coef is not None else dummy,
            spec.scale,
            tokens,
            HAS_STATE=spec.has_state,
            BT=BLOCK_T,
            BC=BLOCK_C,
            num_warps=4,
            **meta,
            **ELEMENTWISE_OPTS,
        )
    if spec.num_seqs:
        _next_state_kernel[(spec.num_seqs, triton.cdiv(channels, BLOCK_C))](
            x,
            cu_seqlens if cu_seqlens is not None else positions,
            state if state is not None else dummy,
            next_state,
            tokens,
            C=channels,
            KM1=km1,
            HAS_SEQ=spec.has_seq,
            HAS_STATE=spec.has_state,
            BC=BLOCK_C,
            num_warps=4,
        )
    return out, next_state


def short_conv_backward(
    spec: ConvSpec,
    grad_out: torch.Tensor,
    grad_next: torch.Tensor | None,
    x: torch.Tensor,
    positions: torch.Tensor,
    seq_ids: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    state: torch.Tensor | None,
    weight: torch.Tensor | None,
    static_w: torch.Tensor | None,
    coef: torch.Tensor | None,
    *,
    need_state_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    """Return ``(grad_x, grad_state, tap_grad_fp32 [K, C], grad_coef_fp32 [T, heads*K])``.

    ``tap_grad_fp32[lag]`` is the FP32 token sum of ``g * src_lag``; the caller
    maps it to the static weight layout.
    """
    tokens, channels = x.shape
    k = spec.kernel_size
    grad_out = grad_out.contiguous()
    if grad_next is not None:
        grad_next = grad_next.contiguous()
    blocks = max(1, triton.cdiv(tokens, BLOCK_T))
    workspace = torch.zeros((blocks, k, channels), device=x.device, dtype=torch.float32)
    grad_x = torch.empty_like(x)
    grad_coef = (
        torch.empty((tokens, spec.heads * k), device=x.device, dtype=torch.float32)
        if spec.dynamic
        else None
    )
    dummy = x
    meta = spec.meta()
    if tokens:
        _short_conv_bwd_kernel[(blocks, triton.cdiv(channels, BLOCK_C))](
            x,
            grad_out,
            grad_x,
            workspace,
            grad_coef if grad_coef is not None else workspace,
            grad_next if grad_next is not None else dummy,
            positions,
            seq_ids if seq_ids is not None else positions,
            cu_seqlens if cu_seqlens is not None else positions,
            state if state is not None else dummy,
            weight if weight is not None else dummy,
            static_w if static_w is not None else dummy,
            coef if coef is not None else dummy,
            spec.scale,
            tokens,
            HAS_STATE=spec.has_state,
            HAS_GNEXT=grad_next is not None,
            BT=BLOCK_T,
            BC=BLOCK_C,
            num_warps=4,
            **meta,
            **ELEMENTWISE_OPTS,
        )
    tap_grad = left_fold(workspace)
    grad_state = None
    if need_state_grad:
        if cu_seqlens is None or state is None:
            raise ValueError("state gradients need cu_seqlens and an input state")
        grad_state = torch.empty_like(state)
        if spec.num_seqs:
            _state_grad_kernel[(spec.num_seqs, triton.cdiv(channels, BLOCK_C))](
                grad_out,
                grad_state,
                grad_next if grad_next is not None else dummy,
                positions,
                cu_seqlens,
                weight if weight is not None else dummy,
                static_w if static_w is not None else dummy,
                coef if coef is not None else dummy,
                spec.scale,
                C=channels,
                K=k,
                HEAD_DIM=spec.head_dim,
                HEADS=spec.heads,
                DYNAMIC=spec.dynamic,
                HAS_GNEXT=grad_next is not None,
                BC=BLOCK_C,
                num_warps=4,
                **ELEMENTWISE_OPTS,
            )
    return grad_x, grad_state, tap_grad, grad_coef


__all__ = [
    "BLOCK_C",
    "BLOCK_T",
    "ConvSpec",
    "KERNEL_ID",
    "short_conv_backward",
    "short_conv_forward",
]
