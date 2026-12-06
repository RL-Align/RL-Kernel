# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""No-Split-K BF16 head projections for gated MLA on SM90."""

import torch
import triton
import triton.language as tl
from torch import Tensor

_BLOCK_M = 32
_BLOCK_N = 64
_BLOCK_K = 32


@triton.jit
def _head_matmul(
    a,
    b,
    c,
    m,
    n: tl.constexpr,
    k,
    a_head,
    a_row,
    a_k,
    b_head,
    b_k,
    b_col,
    c_head,
    c_row,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    n_tiles = tl.cdiv(n, BLOCK_N)
    row = tile // n_tiles * BLOCK_M + tl.arange(0, BLOCK_M)
    col = tile % n_tiles * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K)
    a_tile = a + head * a_head + row[:, None] * a_row + inner[None, :] * a_k
    b_tile = b + head * b_head + inner[:, None] * b_k + col[None, :] * b_col

    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for block in range(tl.cdiv(k, BLOCK_K)):
        valid_k = block * BLOCK_K + inner < k
        lhs = tl.load(a_tile, (row[:, None] < m) & valid_k[None, :], other=0)
        rhs = tl.load(b_tile, valid_k[:, None] & (col[None, :] < n), other=0)
        acc = tl.dot(lhs, rhs, acc)
        a_tile += BLOCK_K * a_k
        b_tile += BLOCK_K * b_k

    dest = c + head * c_head + row[:, None] * c_row + col[None, :]
    tl.store(dest, acc.to(tl.bfloat16), (row[:, None] < m) & (col[None, :] < n))


def head_matmul(a: Tensor, b: Tensor, *, token_major: bool = True) -> Tensor:
    """Multiply [heads, M, K] by [heads, K, N], using their actual strides.

    Every output tile runs the complete K loop in one CTA at a fixed tile size.
    Token count and layout changes cannot select a different reduction algorithm.
    """
    heads, m, k = a.shape
    n = b.shape[2]
    shape = (m, heads, n) if token_major else (heads, m, n)
    c = a.new_empty(shape)
    result = c.transpose(0, 1) if token_major else c
    if m == 0:
        return result
    with torch.cuda.device(a.device):
        _head_matmul[(triton.cdiv(m, _BLOCK_M) * triton.cdiv(n, _BLOCK_N), heads)](
            a,
            b,
            result,
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            *result.stride()[:2],
            _BLOCK_M,
            _BLOCK_N,
            _BLOCK_K,
            num_warps=4,
        )
    return result
