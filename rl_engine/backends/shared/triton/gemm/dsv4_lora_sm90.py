# SPDX-License-Identifier: Apache-2.0
"""Hopper LoRA up projection with one owner per output tile and direct BF16 writeback."""

import torch
import triton
import triton.language as tl


@triton.jit
def _up(
    H,
    B,
    B1,
    Base,
    Out,
    s0,
    s1,
    M,
    N: tl.constexpr,
    SPLIT: tl.constexpr,
    SH: tl.constexpr,
    SB: tl.constexpr,
    sy,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # Adjacent programs reuse the same B tile across several groups of rows.
    pid = tl.program_id(0)
    cols: tl.constexpr = tl.cdiv(N, BN)
    group = pid // (8 * cols)
    first = group * 8
    # M is nonzero. Round up without adding BM - 1 to a potentially large M.
    rows = tl.minimum((M - 1) // BM + 1 - first, 8).to(tl.int32)
    lane = pid % (8 * cols)
    # Keep grid division in 32 bits, then widen before computing coordinates and
    # multiplying by row strides. Strided views can exceed 2**31 at small M.
    i = (first + lane % rows).to(tl.int64) * BM + tl.arange(0, BM)
    tile = (lane // rows).to(tl.int64) * BN
    j = tile + tl.arange(0, BN)
    if SPLIT:
        # Each B uses its own rank columns, weight pointer and alpha.
        if tile >= SPLIT:
            H = H + SH // 2
            B = B1
            col = j - SPLIT
            scale = s1
        else:
            col = j
            scale = s0
    else:
        col = j
        scale = s0
    mask = (i[:, None] < M) & (j[None, :] < N)
    base = tl.load(Base + i[:, None] * sy + j[None, :], mask, 0.0).to(tl.float32)
    k = tl.arange(0, K)
    h = tl.load(H + i[:, None] * SH + k[None, :], i[:, None] < M, 0.0).to(tl.bfloat16)
    w = tl.load(B + col[:, None] * SB + k[None, :], j[:, None] < N, 0.0)
    # A single dot traverses K in order. No split-K, cross-CTA sum, or atomics.
    acc = tl.dot(h, tl.trans(w), out_dtype=tl.float32)
    # Round the FP32 product before the add, including non-power-of-two scales.
    scaled = acc * scale
    tl.store(Out + i[:, None] * N + j[None, :], (base + scaled).to(tl.bfloat16), mask)


def up(base, h, b, scale, *, second=None):
    """Round DeepGEMM's FP32 h to BF16. Paired projections split on a 128-column boundary."""
    m, n = base.shape
    k = b.shape[1]
    split = 0
    b1, scale1 = b, scale
    if second is not None:
        b1, scale1 = second
        split = b.shape[0]
        if not split or not b1.shape[0]:
            raise ValueError("empty paired projection")
        # Align to the widest tile even for small batches and empty replays.
        if split % 128:
            raise ValueError("Paired projection split must be a multiple of 128")
    if not (
        k in (16, 32, 64)
        and base.dtype in (torch.bfloat16, torch.float32)
        and h.dtype in (torch.bfloat16, torch.float32)
        and h.shape[0] == m
        and (
            (not split and h.shape[1] == k)
            or (split and h.shape[1] == 128 and h.stride(0) == 128 and k == 16)
        )
        and b.shape[0] + (b1.shape[0] if split else 0) == n
        and b1.shape[1] == k
        and b.stride(0) == b1.stride(0)
        and b.dtype == b1.dtype == torch.bfloat16
        and base.is_cuda
        and all(
            t.ndim == 2 and t.device == base.device and t.stride(1) == 1 for t in (base, h, b, b1)
        )
    ):
        raise ValueError("Invalid DSv4 up-projection layout")
    out = torch.empty((m, n), device=base.device, dtype=torch.bfloat16)
    if not m or not n:
        return out
    with torch.cuda.device(base.device):
        # Fixed dispatch. Small decode tiles minimize inactive rows, wider tiles reuse B.
        if m <= 16 or (k == 16 and n <= 2048):
            bm, bn, warps = 16, 64, 1
        elif m <= 64 or k == 32:
            bm, bn, warps = 32, 64, 2
        elif m <= 256:
            bm, bn, warps = 64, 64, 4
        else:
            bm, bn, warps = 64, 128, 4
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        _up[grid](
            h,
            b,
            b1,
            base,
            out,
            float(scale),
            float(scale1),
            m,
            n,
            split,
            h.stride(0),
            b.stride(0),
            base.stride(0),
            k,
            bm,
            bn,
            num_warps=warps,
            enable_fp_fusion=False,
        )
        return out
