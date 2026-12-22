# SPDX-License-Identifier: Apache-2.0
"""Inference-only short convolution that reads and writes the carried state in place.

The packed short convolution (``conv.py``) takes a dense ``state [N, K-1, C]`` and returns a
dense ``next_state``. A server keeps the state in a pool ``[slots, K-1, C]`` and addresses
request ``n`` through ``rows[n]``: gathering the rows before the call and scattering them
after it costs two launches per call. These kernels address the pool directly:

* the forward kernel reads ``pool[rows[n]]`` where ``keep[n]`` is non-zero (a request's first
  forward has ``keep == 0`` and reads zeros);
* the next-state kernel writes ``pool[rows[n]]`` (after the forward kernel, so every read of
  the old state has finished).

The arithmetic is the packed kernel's, expression for expression (FP32, no multiply-add
contraction, newest tap first, one rounding to ``x.dtype``): the carried values are the same
numbers, only their addresses differ. No gradients. Rows of ``rows`` must be distinct
except for padded rows whose state is never read.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._common import ELEMENTWISE_OPTS, require_cuda
from .conv import BLOCK_C, BLOCK_T, ConvSpec, _tap, _token_meta


@triton.jit
def _indexed_source(
    X,
    POOL,
    t2,
    c2,
    srow2,
    keep2,
    i2,
    tmask2,
    cmask2,
    pos2,
    SS,
    lag: tl.constexpr,
    C: tl.constexpr,
    KM1: tl.constexpr,
):
    if lag == 0:
        value = tl.load(X + t2 * C + c2, mask=tmask2 & cmask2, other=0.0).to(tl.float32)
    else:
        inside = i2 >= lag
        value = tl.load(X + (t2 - lag) * C + c2, mask=tmask2 & cmask2 & inside, other=0.0).to(
            tl.float32
        )
        carried = tl.load(
            POOL + srow2 * SS + (lag - 1 - i2) * C + c2,
            mask=tmask2 & cmask2 & (i2 < lag) & keep2,
            other=0.0,
        ).to(tl.float32)
        value = tl.where(inside, value, carried)
    return tl.where(pos2 >= lag, value, 0.0)


@triton.jit
def _fwd_body(
    X,
    OUT,
    POS,
    SEQ_IDS,
    CU,
    POOL,
    ROWS,
    KEEP,
    SS,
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
    HAS_KEEP: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    t = (tl.program_id(0) * BT + tl.arange(0, BT)).to(tl.int64)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    n, start, _ = _token_meta(T, t, SEQ_IDS, CU, HAS_SEQ)
    pos = tl.load(POS + t, mask=t < T, other=0).to(tl.int64)
    srow = tl.load(ROWS + n, mask=t < T, other=0).to(tl.int64)
    if HAS_KEEP:
        keep = tl.load(KEEP + n, mask=t < T, other=0) != 0
    else:
        keep = t < T
    t2 = t[:, None]
    c2 = c[None, :]
    tmask2 = t2 < T
    cmask2 = c2 < C
    srow2 = srow[:, None]
    keep2 = keep[:, None]
    i2 = (t - start)[:, None]
    pos2 = pos[:, None]
    acc = tl.load(X + t2 * C + c2, mask=tmask2 & cmask2, other=0.0).to(tl.float32)
    for lag in tl.static_range(K):
        src = _indexed_source(
            X, POOL, t2, c2, srow2, keep2, i2, tmask2, cmask2, pos2, SS, lag, C, K - 1
        )
        tap = _tap(W, SW, COEF, t2, c2, tmask2, cmask2, lag, C, K, HEAD_DIM, HEADS, DYNAMIC)
        acc = acc + src * tap
    out = acc * scale
    tl.store(OUT + t2 * C + c2, out.to(OUT.dtype.element_ty), mask=tmask2 & cmask2)


@triton.jit
def _next_body(
    X,
    CU,
    POOL,
    ROWS,
    KEEP,
    SS,
    T,
    C: tl.constexpr,
    KM1: tl.constexpr,
    HAS_SEQ: tl.constexpr,
    HAS_KEEP: tl.constexpr,
    BC: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    cmask = c < C
    srow = tl.load(ROWS + n).to(tl.int64)
    if HAS_KEEP:
        live = tl.load(KEEP + n) != 0
    else:
        live = c >= 0
    if HAS_SEQ:
        start = tl.load(CU + n).to(tl.int64)
        end = tl.load(CU + n + 1).to(tl.int64)
    else:
        start = 0
        end = T
    length = end - start
    # The new state overwrites the old one in place: slot j takes the old slot j - length (a
    # lower slot) when the chunk is shorter than the state, so write the highest slot first.
    for jj in tl.static_range(KM1):
        j = KM1 - 1 - jj
        idx = length - 1 - j
        value = tl.load(X + (start + idx) * C + c, mask=cmask & (idx >= 0), other=0.0)
        carried = tl.load(
            POOL + srow * SS + (j - length) * C + c,
            mask=cmask & (idx < 0) & live,
            other=0.0,
        )
        value = tl.where(idx >= 0, value, carried)
        tl.store(POOL + srow * SS + j * C + c, value, mask=cmask)
        tl.debug_barrier()  # the next (lower) slot's read must see this block's old state


@triton.jit(do_not_specialize=["T"])
def _indexed_fwd_kernel(
    X,
    OUT,
    POS,
    SEQ_IDS,
    CU,
    POOL,
    ROWS,
    KEEP,
    SS,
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
    HAS_KEEP: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    _fwd_body(
        X, OUT, POS, SEQ_IDS, CU, POOL, ROWS, KEEP, SS, W, SW, COEF, scale, T,
        C, K, HEAD_DIM, HEADS, DYNAMIC, HAS_SEQ, HAS_KEEP, BT, BC,
    )  # fmt: skip


@triton.jit(do_not_specialize=["T"])
def _indexed_fwd_pair_kernel(
    X0, X1, OUT0, OUT1, POS, SEQ_IDS, CU, POOL0, POOL1, ROWS, KEEP, SS0, SS1,
    W0, W1, SW0, SW1, COEF0, COEF1, scale, T,
    C: tl.constexpr,
    K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEADS: tl.constexpr,
    DYNAMIC: tl.constexpr,
    HAS_SEQ: tl.constexpr,
    HAS_KEEP: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):  # fmt: skip
    """Two streams of one visit (k and v) in one launch: program_id(2) picks the stream."""
    if tl.program_id(2) == 0:
        _fwd_body(
            X0, OUT0, POS, SEQ_IDS, CU, POOL0, ROWS, KEEP, SS0, W0, SW0, COEF0, scale, T,
            C, K, HEAD_DIM, HEADS, DYNAMIC, HAS_SEQ, HAS_KEEP, BT, BC,
        )  # fmt: skip
    else:
        _fwd_body(
            X1, OUT1, POS, SEQ_IDS, CU, POOL1, ROWS, KEEP, SS1, W1, SW1, COEF1, scale, T,
            C, K, HEAD_DIM, HEADS, DYNAMIC, HAS_SEQ, HAS_KEEP, BT, BC,
        )  # fmt: skip


@triton.jit(do_not_specialize=["T"])
def _indexed_next_state_kernel(
    X,
    CU,
    POOL,
    ROWS,
    KEEP,
    SS,
    T,
    C: tl.constexpr,
    KM1: tl.constexpr,
    HAS_SEQ: tl.constexpr,
    HAS_KEEP: tl.constexpr,
    BC: tl.constexpr,
):
    _next_body(X, CU, POOL, ROWS, KEEP, SS, T, C, KM1, HAS_SEQ, HAS_KEEP, BC)


@triton.jit(do_not_specialize=["T"])
def _indexed_next_state_pair_kernel(
    X0, X1, CU, POOL0, POOL1, ROWS, KEEP, SS0, SS1, T,
    C: tl.constexpr,
    KM1: tl.constexpr,
    HAS_SEQ: tl.constexpr,
    HAS_KEEP: tl.constexpr,
    BC: tl.constexpr,
):  # fmt: skip
    if tl.program_id(2) == 0:
        _next_body(X0, CU, POOL0, ROWS, KEEP, SS0, T, C, KM1, HAS_SEQ, HAS_KEEP, BC)
    else:
        _next_body(X1, CU, POOL1, ROWS, KEEP, SS1, T, C, KM1, HAS_SEQ, HAS_KEEP, BC)


def _launch_config(tokens: int) -> dict:
    """Decode batches are a few dozen rows: small token tiles spread them over more programs."""
    if tokens <= 512:
        return {"bt": 4, "warps": 2, "state_bc": BLOCK_C, "state_warps": 4}
    return {"bt": BLOCK_T, "warps": 4, "state_bc": BLOCK_C, "state_warps": 4}


def short_conv_forward_indexed(
    spec: ConvSpec,
    x: torch.Tensor,
    positions: torch.Tensor,
    seq_ids: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    pool: torch.Tensor,
    rows: torch.Tensor,
    keep: torch.Tensor | None,
    weight: torch.Tensor | None,
    static_w: torch.Tensor | None,
    coef: torch.Tensor | None,
    *,
    launch: dict | None = None,
) -> torch.Tensor:
    """Return ``out [T, C]``; ``pool[rows]`` is read as the state and rewritten as the next one.

    ``launch`` overrides the tile shape (``bt``, ``warps``, ``state_bc``, ``state_warps``): every
    output element is computed independently, so the tiling changes no bit."""
    cfg = {**_launch_config(x.shape[0]), **(launch or {})}
    require_cuda(x, positions, pool, rows)
    tokens, channels = x.shape
    km1 = spec.kernel_size - 1
    if (
        tuple(pool.shape[1:]) != (km1, channels)
        or pool.stride(1) != channels
        or pool.stride(2) != 1
    ):
        raise ValueError("the state pool must be [slots, K-1, C] with a contiguous [K-1, C] slot")
    if rows.dtype != torch.int64 or rows.numel() != spec.num_seqs:
        raise ValueError("rows must be int64 with one slot per sequence")
    out = torch.empty_like(x)
    dummy = x
    meta = spec.meta()
    meta.pop("HAS_SEQ")
    if tokens:
        grid = (triton.cdiv(tokens, cfg["bt"]), triton.cdiv(channels, BLOCK_C))
        _indexed_fwd_kernel[grid](
            x,
            out,
            positions,
            seq_ids if seq_ids is not None else positions,
            cu_seqlens if cu_seqlens is not None else positions,
            pool,
            rows,
            keep if keep is not None else rows,
            pool.stride(0),
            weight if weight is not None else dummy,
            static_w if static_w is not None else dummy,
            coef if coef is not None else dummy,
            spec.scale,
            tokens,
            HAS_SEQ=spec.has_seq,
            HAS_KEEP=keep is not None,
            BT=cfg["bt"],
            BC=BLOCK_C,
            num_warps=cfg["warps"],
            **meta,
            **ELEMENTWISE_OPTS,
        )
    if spec.num_seqs:
        _indexed_next_state_kernel[(spec.num_seqs, triton.cdiv(channels, cfg["state_bc"]))](
            x,
            cu_seqlens if cu_seqlens is not None else positions,
            pool,
            rows,
            keep if keep is not None else rows,
            pool.stride(0),
            tokens,
            C=channels,
            KM1=km1,
            HAS_SEQ=spec.has_seq,
            HAS_KEEP=keep is not None,
            BC=cfg["state_bc"],
            num_warps=cfg["state_warps"],
        )
    return out


def short_conv_forward_indexed_pair(
    spec: ConvSpec,
    xs: tuple[torch.Tensor, torch.Tensor],
    positions: torch.Tensor,
    seq_ids: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    pools: tuple[torch.Tensor, torch.Tensor],
    rows: torch.Tensor,
    keep: torch.Tensor | None,
    weights: tuple[torch.Tensor | None, torch.Tensor | None],
    static_ws: tuple[torch.Tensor | None, torch.Tensor | None],
    coefs: tuple[torch.Tensor | None, torch.Tensor | None],
    *,
    launch: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``short_conv_forward_indexed`` for two streams of equal shape in two launches (one
    forward, one next-state) instead of four. Each stream has its own input, pool, taps and
    coefficients; the rows, keep flags, positions and layout are shared."""
    x0, x1 = xs
    require_cuda(x0, x1, positions, pools[0], pools[1], rows)
    tokens, channels = x0.shape
    km1 = spec.kernel_size - 1
    if x1.shape != x0.shape or x1.dtype != x0.dtype:
        raise ValueError("the two streams must have the same shape and dtype")
    for pool in pools:
        if tuple(pool.shape[1:]) != (km1, channels) or pool.stride(1) != channels:
            raise ValueError("each state pool must be [slots, K-1, C] with contiguous slots")
        if pool.stride(2) != 1:
            raise ValueError("each state pool must be [slots, K-1, C] with contiguous slots")
    if rows.dtype != torch.int64 or rows.numel() != spec.num_seqs:
        raise ValueError("rows must be int64 with one slot per sequence")
    cfg = {**_launch_config(tokens), **(launch or {})}
    outs = (torch.empty_like(x0), torch.empty_like(x1))
    meta = spec.meta()
    meta.pop("HAS_SEQ")
    dummy = x0
    seq = seq_ids if seq_ids is not None else positions
    cu = cu_seqlens if cu_seqlens is not None else positions
    kp = keep if keep is not None else rows
    if tokens:
        grid = (triton.cdiv(tokens, cfg["bt"]), triton.cdiv(channels, BLOCK_C), 2)
        _indexed_fwd_pair_kernel[grid](
            x0, x1, outs[0], outs[1], positions, seq, cu, pools[0], pools[1], rows, kp,
            pools[0].stride(0), pools[1].stride(0),
            *(a if a is not None else dummy for a in (*weights, *static_ws, *coefs)),
            spec.scale, tokens,
            HAS_SEQ=spec.has_seq, HAS_KEEP=keep is not None, BT=cfg["bt"], BC=BLOCK_C,
            num_warps=cfg["warps"], **meta, **ELEMENTWISE_OPTS,
        )  # fmt: skip
    if spec.num_seqs:
        grid = (spec.num_seqs, triton.cdiv(channels, cfg["state_bc"]), 2)
        _indexed_next_state_pair_kernel[grid](
            x0, x1, cu, pools[0], pools[1], rows, kp, pools[0].stride(0), pools[1].stride(0),
            tokens, C=channels, KM1=km1, HAS_SEQ=spec.has_seq, HAS_KEEP=keep is not None,
            BC=cfg["state_bc"], num_warps=cfg["state_warps"],
        )  # fmt: skip
    return outs
