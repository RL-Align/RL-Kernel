# SPDX-License-Identifier: Apache-2.0
"""INK-28 expert-row merge and block-residual update, Triton.

``merge_expert_rows_triton`` gathers the eight grouped rows of each token
through ``source_to_grouped[t, s]`` and left-folds them in slot order in FP32
(``0 + v0 + v1 + ... + v7``, optionally ``v_s * w[t, s]`` first), then casts
once. That is bit-identical to ``merge_expert_rows``. Because the mapping is
a permutation, the backward writes every grouped-row gradient exactly once:
no atomics, no index_add.

``update_block_residual_triton`` is Miles' ``(partial + attention) + mlp``
(or ``attention + mlp`` on a block boundary) in FP32 with one cast.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._common import LAUNCH_OPTS, add_rn, mul_rn, require_cuda

TOP_K = 8
_BH = 512


@triton.jit
def _merge_fwd_kernel(G, MAP, W, OUT, HID, HAS_W: tl.constexpr, K: tl.constexpr, BH: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BH + tl.arange(0, BH)
    cmask = cols < HID
    acc = tl.zeros([BH], dtype=tl.float32)
    for s in tl.static_range(K):
        src = tl.load(MAP + t * K + s).to(tl.int64)
        v = tl.load(G + src * HID + cols, mask=cmask, other=0.0).to(tl.float32)
        if HAS_W:
            v = mul_rn(v, tl.load(W + t * K + s))
        acc = add_rn(acc, v)
    tl.store(OUT + t * HID + cols, acc.to(OUT.dtype.element_ty), mask=cmask)


@triton.jit
def _merge_bwd_kernel(
    G, MAP, W, DOUT, DG, DW, HID, HAS_W: tl.constexpr, K: tl.constexpr, BH: tl.constexpr
):
    t = tl.program_id(0).to(tl.int64)
    ss = tl.arange(0, K)
    src = tl.load(MAP + t * K + ss).to(tl.int64)
    if HAS_W:
        w = tl.load(W + t * K + ss).to(tl.float32)
    dw = tl.zeros([K, BH], dtype=tl.float32)
    for c0 in range(0, HID, BH):
        cols = c0 + tl.arange(0, BH)
        cmask = cols < HID
        dy = tl.load(DOUT + t * HID + cols, mask=cmask, other=0.0).to(tl.float32)
        g = dy[None, :] + tl.zeros([K, BH], dtype=tl.float32)
        if HAS_W:
            g = g * w[:, None]
            rows = tl.load(
                G + src[:, None] * HID + cols[None, :], mask=cmask[None, :], other=0.0
            ).to(tl.float32)
            dw = add_rn(dw, mul_rn(dy[None, :], rows))  # ptxas 13.0 made this an FFMA2
        tl.store(
            DG + src[:, None] * HID + cols[None, :], g.to(DG.dtype.element_ty), mask=cmask[None, :]
        )
    if HAS_W:
        tl.store(DW + t * K + ss, tl.sum(dw, axis=1).to(DW.dtype.element_ty))


class _MergeFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grouped, mapping, weights, out_dtype):  # type: ignore[override]
        tokens = mapping.shape[0]
        hidden = grouped.shape[1]
        out = torch.empty((tokens, hidden), device=grouped.device, dtype=out_dtype)
        if tokens:
            _merge_fwd_kernel[(tokens, triton.cdiv(hidden, _BH))](
                grouped,
                mapping,
                weights if weights is not None else grouped,
                out,
                hidden,
                HAS_W=weights is not None,
                K=TOP_K,
                BH=_BH,
                num_warps=4,
                **LAUNCH_OPTS,
            )
        ctx.save_for_backward(grouped, mapping, weights)
        return out

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]
        grouped, mapping, weights = ctx.saved_tensors
        tokens = mapping.shape[0]
        hidden = grouped.shape[1]
        dg = torch.empty_like(grouped)
        dw = torch.empty_like(weights) if weights is not None else None
        if tokens:
            _merge_bwd_kernel[(tokens,)](
                grouped,
                mapping,
                weights if weights is not None else grouped,
                grad_out.contiguous(),
                dg,
                dw if dw is not None else dg,
                hidden,
                HAS_W=weights is not None,
                K=TOP_K,
                BH=_BH,
                num_warps=4,
                **LAUNCH_OPTS,
            )
        return dg, None, dw, None


def merge_expert_rows_triton(
    grouped_rows: torch.Tensor,
    source_to_grouped: torch.Tensor,
    route_weights: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Differentiable ordered merge; the caller validates the permutation."""
    require_cuda(grouped_rows, source_to_grouped)
    return _MergeFunction.apply(
        grouped_rows.contiguous(),
        source_to_grouped.contiguous(),
        route_weights.contiguous() if route_weights is not None else None,
        out_dtype,
    )


@triton.jit
def _residual_kernel(P, A, M, OUT, NUMEL, BOUNDARY: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < NUMEL
    a = tl.load(A + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(M + offs, mask=mask, other=0.0).to(tl.float32)
    if BOUNDARY:
        y = add_rn(a, m)
    else:
        y = add_rn(add_rn(tl.load(P + offs, mask=mask, other=0.0), a), m)
    tl.store(OUT + offs, y.to(OUT.dtype.element_ty), mask=mask)


class _ResidualFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, partial, attention, mlp, boundary):  # type: ignore[override]
        out = torch.empty_like(partial)
        numel = out.numel()
        if numel:
            block = 1024
            _residual_kernel[(triton.cdiv(numel, block),)](
                partial,
                attention,
                mlp,
                out,
                numel,
                BOUNDARY=boundary,
                BLOCK=block,
                num_warps=4,
                **LAUNCH_OPTS,
            )
        ctx.dtypes = (partial.dtype, attention.dtype, mlp.dtype)
        ctx.boundary = boundary
        return out

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]
        dp_t, da_t, dm_t = ctx.dtypes
        g = grad_out.float()
        dp = None if ctx.boundary else g.to(dp_t)
        return dp, g.to(da_t), g.to(dm_t), None


def update_block_residual_triton(
    partial: torch.Tensor, attention: torch.Tensor, mlp: torch.Tensor, *, block_boundary: bool
) -> torch.Tensor:
    """Differentiable fused residual update; output in ``partial.dtype``."""
    require_cuda(partial, attention, mlp)
    return _ResidualFunction.apply(
        partial.contiguous(), attention.contiguous(), mlp.contiguous(), bool(block_boundary)
    )
