# SPDX-License-Identifier: Apache-2.0
"""DSv4 rollout only: preserve the two DeepGEMMs and write BF16 projection slices."""

import torch
import triton
import triton.language as tl


@triton.jit
def _store(X, D, Y, scale, sx, sy, width: tl.constexpr, BLOCK: tl.constexpr):
    # Widen before multiplying by a row stride or the contiguous delta width.
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < width
    base = tl.load(X + row * sx + col, mask, 0).to(tl.float32)
    delta = tl.load(D + row * width + col, mask, 0)
    # The caller disables FMA contraction. The product must round before addition.
    scaled = delta * scale
    tl.store(Y + row * sy + col, (base + scaled).to(tl.bfloat16), mask)


def _check(base, delta, out):
    if (
        base.ndim != 2
        or base.shape != delta.shape
        or out.shape != base.shape
        or not base.is_cuda
        or base.device != delta.device
        or out.device != base.device
        or base.dtype != torch.bfloat16
        or delta.dtype != torch.float32
        or out.dtype != base.dtype
        or base.stride(1) != 1
        or out.stride(1) != 1
        or not delta.is_contiguous()
        or out.stride(0) < base.shape[1]
    ):
        raise ValueError("invalid DSv4 LoRA projection slice")


def store_delta(base, delta, scale, out):
    _check(base, delta, out)
    if not base.numel():
        return
    m, n = base.shape
    block = 256
    with torch.cuda.device(base.device):
        _store[(m, triton.cdiv(n, block))](
            base,
            delta,
            out,
            float(scale),
            base.stride(0),
            out.stride(0),
            n,
            block,
            enable_fp_fusion=False,
        )


@triton.jit
def _pair(
    X, D0, D1, Y, scale0, scale1, sx, sy, N0: tl.constexpr, N1: tl.constexpr, BLOCK: tl.constexpr
):
    # Widen before multiplying by a row stride or the contiguous delta width.
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    split: tl.constexpr = tl.cdiv(N0, BLOCK)
    if tile < split:
        col = tile * BLOCK + tl.arange(0, BLOCK)
        mask = col < N0
        base = tl.load(X + row * sx + col, mask, 0).to(tl.float32)
        delta = tl.load(D0 + row * N0 + col, mask, 0)
        tl.store(Y + row * sy + col, (base + delta * scale0).to(tl.bfloat16), mask)
    else:
        col = (tile - split) * BLOCK + tl.arange(0, BLOCK)
        mask = col < N1
        base = tl.load(X + row * sx + N0 + col, mask, 0).to(tl.float32)
        delta = tl.load(D1 + row * N1 + col, mask, 0)
        tl.store(Y + row * sy + N0 + col, (base + delta * scale1).to(tl.bfloat16), mask)


def store_pair(base, d0, scale0, d1, scale1, out):
    n0, n1 = d0.shape[1], d1.shape[1]
    if base.shape != out.shape or base.shape[1] != n0 + n1 or out.stride(0) < n0 + n1:
        raise ValueError("invalid paired LoRA projection")
    _check(base[:, :n0], d0, out[:, :n0])
    _check(base[:, n0:], d1, out[:, n0:])
    if not base.numel():
        return
    block = 256
    with torch.cuda.device(base.device):
        _pair[(base.shape[0], triton.cdiv(n0, block) + triton.cdiv(n1, block))](
            base,
            d0,
            d1,
            out,
            float(scale0),
            float(scale1),
            base.stride(0),
            out.stride(0),
            n0,
            n1,
            block,
            enable_fp_fusion=False,
        )
