# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fixed-tile, FP32-accumulating Kimi-K3.1 indexer linear projections."""

import triton
import triton.language as tl
from torch import Tensor

_BLOCK_M = 16
_BLOCK_N = 32
_BLOCK_K = 32


@triton.jit(do_not_specialize=["rows"])
def _linear_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    rows,
    cols: tl.constexpr,
    depth: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    tiles_n: tl.constexpr = cols // block_n
    m = (tile // tiles_n) * block_m + tl.arange(0, block_m).to(tl.int64)
    n = (tile % tiles_n) * block_n + tl.arange(0, block_n).to(tl.int64)
    k = tl.arange(0, block_k).to(tl.int64)
    x_offsets = m[:, None] * depth + k[None, :]
    weight_offsets = n[:, None] * depth + k[None, :]
    acc = tl.full((block_m, block_n), 0, tl.float32)
    for _ in range(depth // block_k):
        x = tl.load(x_ptr + x_offsets, m[:, None] < rows, other=0)
        weight = tl.load(weight_ptr + weight_offsets)
        acc = tl.dot(x, tl.trans(weight), acc, out_dtype=tl.float32)
        x_offsets += block_k
        weight_offsets += block_k

    out_offsets = m[:, None] * cols + n[None, :]
    tl.store(out_ptr + out_offsets, acc.to(tl.bfloat16), m[:, None] < rows)


def linear_fp32_accum(x: Tensor, weight: Tensor) -> Tensor:
    """Apply contiguous BF16 [T, K] and [N, K] in one FP32 reduction per output tile."""
    rows, depth = x.shape
    cols = weight.size(0)
    if cols % _BLOCK_N or depth % _BLOCK_K:
        raise ValueError("DSA projection output width and reduction depth must be tile aligned")
    result = x.new_empty((rows, cols))
    grid = (triton.cdiv(rows, _BLOCK_M) * (cols // _BLOCK_N),)
    _linear_kernel[grid](
        x,
        weight,
        result,
        rows,
        cols,
        depth,
        _BLOCK_M,
        _BLOCK_N,
        _BLOCK_K,
        num_warps=4,
        num_stages=2,
    )
    return result
