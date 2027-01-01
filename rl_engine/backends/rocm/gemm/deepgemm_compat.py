# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The DeepGEMM functions DSv4.1 calls, as RL-Kernel's own kernels for ROCm gfx950.

``require_deepgemm`` hands this module out on gfx950, so its callers are the same on both vendors.
The bytes are not DeepGEMM's. Contract: a result row is a pure function of its own input row and of
the weights. An output element is one FP32 accumulator that takes the K products 32 at a time in
ascending order and is rounded once; tiles and stages follow the shape for speed only.

The mHC partials split FP32 ``fn`` exactly into three BF16 parts (8 + 8 + 8 bits) with one
accumulator each: the BF16 matrix instruction takes 32 K steps where the FP32 one takes 4.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from rl_engine.backends.rocm.gemm.triton_gemm import DOT_OPTIONS, _gemm_a16_w16_kernel
from rl_engine.backends.rocm.mhc.triton_mhc import _check, _pairwise_sum_last

# N is specialized here, unlike in triton_gemm: Triton loads ``b`` [K, N] one element at a time
# unless it knows that N is a multiple of 16.
_bf16_gemm_kernel = triton.jit(_gemm_a16_w16_kernel.fn, do_not_specialize=["M"])


def bf16_gemm_nt(a: Tensor, b: Tensor, d: Tensor) -> None:
    """``d = a @ b.T``: BF16 ``a`` ``[M, K]``, ``b`` ``[N, K]``; ``d`` ``[M, N]`` BF16 or FP32."""
    bf16_gemm_nn(a, b.T, d)


def bf16_gemm_nn(a: Tensor, b: Tensor, d: Tensor) -> None:
    """``d = a @ b``: BF16 ``a`` ``[M, K]``, ``b`` ``[K, N]``; ``d`` ``[M, N]`` BF16 or FP32."""
    m, k = a.shape
    n = b.shape[1]
    _check("a", a, torch.bfloat16)
    _check("b", b, torch.bfloat16, (k, n))
    if d.dtype not in (torch.bfloat16, torch.float32) or d.shape != (m, n):
        raise ValueError(f"d must be BF16 or FP32 {(m, n)}, got {d.dtype} {tuple(d.shape)}")
    if m * a.stride(0) >= 2**31:
        raise ValueError(f"a {tuple(a.shape)} is too large for the kernel's int32 offsets")
    # Fastest is the largest tile that the rows fill and that keeps most of the 256 CUs busy.
    for tile in (128, 64, 32):
        tiles = triton.cdiv(m, tile) * triton.cdiv(n, tile)
        if tile <= max(m, 64) and tiles >= 160:
            break
    block_k = 256 if tile == 32 and k >= 256 else 64
    with torch.cuda.device(a.device):
        _bf16_gemm_kernel[(tiles,)](
            a, b, None, d, m, n, k, *a.stride(), *b.stride(), *d.stride(), 0,
            BLOCK_SIZE_M=tile, BLOCK_SIZE_N=tile, BLOCK_SIZE_K=block_k, GROUP_SIZE_M=8,
            EVEN_K=k % block_k == 0, cache_modifier=None, ADD_BIAS=False,
            num_warps=4, num_stages=2 if tile == 128 else 3, waves_per_eu=2, **DOT_OPTIONS,
        )  # fmt: skip


@triton.jit(do_not_specialize=["M", "stride_ds", "stride_ss"])
def _hc_partials_kernel(
    x_ptr,
    fn_ptr,
    d_ptr,
    sqr_ptr,
    M,
    N,
    SPAN,
    stride_xm,
    stride_fn,
    stride_ds,
    stride_dm,
    stride_ss,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    LOG2_BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    split = tl.program_id(1)
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + (rows % M).to(tl.int64)[:, None] * stride_xm + split * SPAN + ks[None, :]
    fn_ptrs = fn_ptr + (columns % N)[None, :] * stride_fn + split * SPAN + ks[:, None]
    high = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    middle = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    low = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    squares = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    for k in tl.range(0, SPAN, BLOCK_K):
        if EVEN_K:
            x = tl.load(x_ptrs)
            rest = tl.load(fn_ptrs)
        else:
            x = tl.load(x_ptrs, mask=ks[None, :] < SPAN - k, other=0.0)
            rest = tl.load(fn_ptrs, mask=ks[:, None] < SPAN - k, other=0.0)
        part = rest.to(tl.bfloat16)
        high = tl.dot(x, part, high)
        rest -= part.to(tl.float32)
        part = rest.to(tl.bfloat16)
        middle = tl.dot(x, part, middle)
        rest -= part.to(tl.float32)
        low = tl.dot(x, rest.to(tl.bfloat16), low)
        x = x.to(tl.float32)
        squares = tl.fma(x, x, squares)
        x_ptrs += BLOCK_K
        fn_ptrs += BLOCK_K
    tl.store(
        d_ptr + split * stride_ds + rows.to(tl.int64)[:, None] * stride_dm + columns[None, :],
        high + (middle + low),
        mask=(rows[:, None] < M) & (columns[None, :] < N),
    )
    tl.store(
        sqr_ptr + split * stride_ss + rows,
        _pairwise_sum_last(squares, BLOCK_M, BLOCK_K, LOG2_BLOCK_K),
        mask=rows < M,
    )


def tf32_hc_prenorm_gemm(a: Tensor, b: Tensor, d: Tensor, sqr_sum: Tensor, num_splits: int) -> None:
    """``d[s] = a[:, s] @ b[:, s].T`` and ``sqr_sum[s] = sum(a[:, s] ** 2)`` over ``num_splits``
    equal column ranges ``s``: ``a`` BF16 ``[T, K]``, ``b`` FP32 ``[N, K]``, ``d`` FP32
    ``[S, T, N]``, ``sqr_sum`` FP32 ``[S, T]``."""
    t, k = a.shape
    n = b.shape[0]
    span = k // num_splits
    _check("a", a, torch.bfloat16, (t, num_splits * span))
    _check("b", b, torch.float32, (n, k))
    _check("d", d, torch.float32, (num_splits, t, n))
    _check("sqr_sum", sqr_sum, torch.float32, (num_splits, t))
    block_m = 32 if t <= 1024 else 64
    with torch.cuda.device(a.device):
        _hc_partials_kernel[(triton.cdiv(t, block_m), num_splits)](
            a, b, d, sqr_sum, t, n, span,
            a.stride(0), b.stride(0), d.stride(0), d.stride(1), sqr_sum.stride(0),
            BLOCK_M=block_m, BLOCK_N=max(16, triton.next_power_of_2(n)), BLOCK_K=128,
            LOG2_BLOCK_K=7, EVEN_K=span % 128 == 0,
            num_warps=4, num_stages=2, waves_per_eu=2, matrix_instr_nonkdim=16,
        )  # fmt: skip
