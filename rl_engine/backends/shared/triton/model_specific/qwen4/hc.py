# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared CUDA/ROCm kernels for Qwen4 grouped RMSNorm."""

import torch
import triton
import triton.language as tl

from rl_engine.backends.shared.triton.norm.rmsnorm import _rmsnorm_row


def _pack(x):
    # Triton reads storage directly, including for contiguous lazy negation views.
    return x.contiguous().resolve_neg()


@triton.jit
def _hc_update_row(x, pending, alpha):
    return tl.fma(alpha, pending, x).to(tl.bfloat16, fp_downcast_rounding="rtne")


@triton.jit
def _hc_update_kernel(R, U, ALPHA, NEXT, H: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, H)
    offsets = row * H + cols
    x = tl.load(R + offsets).to(tl.float32)
    pending = tl.load(U + (row // 4) * H + cols).to(tl.float32)
    alpha = tl.load(ALPHA + row)
    tl.store(NEXT + offsets, _hc_update_row(x, pending, alpha))


@triton.jit
def _hc_combine_norm_kernel(
    R, U, ALPHA, W, NEXT, NORM, RSTD, H: tl.constexpr, EPS: tl.constexpr, INJECT: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    token, stream = row // 4, row % 4
    cols = tl.arange(0, H)
    offsets = row * H + cols
    x = tl.load(R + offsets).to(tl.float32)
    if INJECT:
        pending = tl.load(U + token * H + cols).to(tl.float32)
        alpha = tl.load(ALPHA + row)
        updated = _hc_update_row(x, pending, alpha)
        tl.store(NEXT + offsets, updated)
        x = updated.to(tl.float32)
    scale = 1.0 + tl.load(W + stream * H + cols).to(tl.float32)
    y, rstd = _rmsnorm_row(x, scale, H, EPS)
    tl.store(NORM + offsets, y)
    tl.store(RSTD + row, rstd)


@triton.jit
def _hc_sum_hidden_kernel(X, OUT, H: tl.constexpr, MEAN: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, H)
    total = tl.sum(tl.load(X + row * H + cols), axis=0)
    if MEAN:
        total = total / H
    tl.store(OUT + row, total)


def hc_reduce_hidden_triton(x, *, mean=False):
    """Reduce FP32 rows in a tree independent of the token count."""
    out = torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32)
    packed = _pack(x)
    with torch.cuda.device(x.device):
        _hc_sum_hidden_kernel[(out.numel(),)](packed, out, x.shape[-1], mean, num_warps=4)
    return out


def hc_update_triton(residual, pending, alpha):
    """Launch the standalone H2048 update on packed stream-major rows."""
    tokens, streams, hidden = residual.shape
    residual = _pack(residual)
    residual_next = torch.empty_like(residual)
    with torch.cuda.device(residual.device):
        _hc_update_kernel[(tokens * streams,)](
            residual,
            _pack(pending),
            _pack(alpha),
            residual_next,
            hidden,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return residual_next


def hc_combine_norm_triton(residual, pending, alpha, weight, eps):
    """Launch one program per (token, stream) with the H2048 row schedule."""
    tokens, streams, hidden = residual.shape
    residual_packed = _pack(residual)
    residual_next = residual
    if pending is not None:
        pending = _pack(pending)
        alpha = _pack(alpha)
        residual_next = torch.empty_like(residual_packed)
    normalized = torch.empty_like(residual_packed)
    rstd = torch.empty((tokens, streams, 1), device=residual.device, dtype=torch.float32)
    with torch.cuda.device(residual.device):
        _hc_combine_norm_kernel[(tokens * streams,)](
            residual_packed,
            pending,
            alpha,
            _pack(weight),
            residual_next,
            normalized,
            rstd,
            hidden,
            eps,
            pending is not None,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return residual_next, normalized, rstd
