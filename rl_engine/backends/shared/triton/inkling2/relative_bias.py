# SPDX-License-Identifier: Apache-2.0
"""INK-11 relative-logit projection ``einsum("thd,de->the")``, Triton.

The default forward folds the 16 channels in channel order in FP32
(multiply, then add, never FMA) and rounds once to the input dtype, which is
bit-identical to ``project_relative_logits``. Tiles are ``[32 rows, 256
extent]``; a row is one (token, head) pair. ``exact=False`` selects a
tensor-core variant (fixed ``[128, 128]`` tiles, batch invariant, not
bit-identical to the reference).

Backward: the input gradient ``dout @ W^T`` uses fixed tiles (FP32
accumulation; BF16 operands stay BF16 because their products are exact in
FP32, FP32 operands use IEEE products); the weight gradient ``r^T @ dout``
reduces fixed token chunks in order.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._common import LAUNCH_OPTS, TOKEN_CHUNK, add_rn, det_matmul, mul_rn, require_cuda

REL_DIM = 16
_BR = 32
_BE = 256
_MMA_BR = 128
_MMA_BE = 128


@triton.jit
def _rel_proj_fwd_kernel(REL, W, OUT, ROWS, E, D: tl.constexpr, BR: tl.constexpr, BE: tl.constexpr):
    rows = (tl.program_id(0) * BR + tl.arange(0, BR)).to(tl.int64)
    cols = tl.program_id(1) * BE + tl.arange(0, BE)
    rmask = rows < ROWS
    cmask = cols < E
    ctype = REL.dtype.element_ty
    r = tl.load(REL + rows * D, mask=rmask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=cmask, other=0.0).to(ctype).to(tl.float32)
    acc = mul_rn(r[:, None], w[None, :])
    for c in tl.static_range(1, D):
        r = tl.load(REL + rows * D + c, mask=rmask, other=0.0).to(tl.float32)
        w = tl.load(W + c * E + cols, mask=cmask, other=0.0).to(ctype).to(tl.float32)
        acc = add_rn(acc, mul_rn(r[:, None], w[None, :]))
    tl.store(
        OUT + rows[:, None] * E + cols[None, :],
        acc.to(OUT.dtype.element_ty),
        mask=rmask[:, None] & cmask[None, :],
    )


@triton.jit
def _rel_proj_mma_kernel(REL, W, OUT, ROWS, E, D: tl.constexpr, BR: tl.constexpr, BE: tl.constexpr):
    """Tensor-core variant: one K=16 ``tl.dot`` per tile (FP32 accumulate)."""
    rows = (tl.program_id(0) * BR + tl.arange(0, BR)).to(tl.int64)
    cols = tl.program_id(1) * BE + tl.arange(0, BE)
    rmask = rows < ROWS
    cmask = cols < E
    dd = tl.arange(0, D)
    ctype = REL.dtype.element_ty
    r = tl.load(REL + rows[:, None] * D + dd[None, :], mask=rmask[:, None], other=0.0)
    w = tl.load(W + dd[:, None] * E + cols[None, :], mask=cmask[None, :], other=0.0).to(ctype)
    if ctype == tl.float32:
        acc = tl.dot(r, w, input_precision="ieee")
    else:
        acc = tl.dot(r, w)
    tl.store(
        OUT + rows[:, None] * E + cols[None, :],
        acc.to(OUT.dtype.element_ty),
        mask=rmask[:, None] & cmask[None, :],
    )


class _RelProjFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, relative, weight, exact):  # type: ignore[override]
        tokens, heads, dim = relative.shape
        extent = weight.shape[1]
        rows = tokens * heads
        out = torch.empty((tokens, heads, extent), device=relative.device, dtype=relative.dtype)
        if rows:
            if exact:
                kernel, br, be = _rel_proj_fwd_kernel, _BR, _BE
            else:
                kernel, br, be = _rel_proj_mma_kernel, _MMA_BR, _MMA_BE
            kernel[(triton.cdiv(rows, br), triton.cdiv(extent, be))](
                relative,
                weight,
                out,
                rows,
                extent,
                D=dim,
                BR=br,
                BE=be,
                num_warps=4,
                **LAUNCH_OPTS,
            )
        ctx.save_for_backward(relative, weight)
        return out

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]
        relative, weight = ctx.saved_tensors
        tokens, heads, dim = relative.shape
        extent = weight.shape[1]
        # BF16 x BF16 products are exact in FP32, so BF16 operands lose nothing.
        cdt = relative.dtype
        dout = grad_out.reshape(tokens * heads, extent).to(cdt)
        d_rel = d_w = None
        if ctx.needs_input_grad[0]:
            w_c = weight.to(cdt)
            d_rel = det_matmul(dout, w_c.t()).to(cdt).view(tokens, heads, dim)
        if ctx.needs_input_grad[1]:
            r = relative.reshape(tokens * heads, dim)
            d_w = det_matmul(r.t(), dout, k_chunk=TOKEN_CHUNK).to(weight.dtype)
        return d_rel, d_w, None


def project_relative_logits_triton(
    relative: torch.Tensor, weight: torch.Tensor, *, exact: bool = True
) -> torch.Tensor:
    """Differentiable ``[T, H, 16] x [16, E] -> [T, H, E]`` in the input dtype.

    ``exact=True`` folds the channels with separate FP32 multiplies and adds,
    bit-identical to the reference but bound by FP32 instruction throughput.
    ``exact=False`` uses one K=16 tensor-core dot per tile: still fixed tiles
    and batch invariant, several times faster on long sequences, but its
    rounding differs from the reference. Both sides of a strict pair must
    pick the same mode.
    """
    require_cuda(relative, weight)
    return _RelProjFunction.apply(relative.contiguous(), weight.contiguous(), bool(exact))
