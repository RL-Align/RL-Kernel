# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fixed-order GEMM adapted from @daii-0818's Wan linear (#1364, bcc2dde6).

The Wan kernel follows the ascending-K order of H3 projections. Each program
owns its output tile for the entire reduction, independent of the token count.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _row_start(pid, block):
    # The grid fits in int32 even when the first row of a tile does not.
    return pid.to(tl.int64) * block


@triton.jit
def _gemm(
    A,
    B,
    Bias,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    FULL_COLUMNS: tl.constexpr,
    NARROW: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    if NARROW:
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        offsets = tl.arange(0, BK)
    else:
        rows = _row_start(tl.program_id(0), BM) + tl.arange(0, BM)
        cols = (tl.program_id(1) * BN + tl.arange(0, BN)).to(tl.int64)
        offsets = tl.arange(0, BK).to(tl.int64)
    # For long, row-major input gradients every K and N tile is complete.
    # Load a valid row for the M tail and discard its output at the masked store.
    if FULL_COLUMNS:
        safe_rows = tl.where(rows < M, rows, 0)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, K, BK):
        k = offsets + start
        if FULL_COLUMNS:
            a = tl.load(A + safe_rows[:, None] * stride_am + k[None, :] * stride_ak)
            b = tl.load(B + k[:, None] * stride_bk + cols[None, :] * stride_bn)
        else:
            mask_a = rows[:, None] < M
            mask_b = cols[None, :] < N
            if not EVEN_K:
                mask_a = mask_a & (k[None, :] < K)
                mask_b = mask_b & (k[:, None] < K)
            a = tl.load(A + rows[:, None] * stride_am + k[None, :] * stride_ak, mask_a, other=0.0)
            b = tl.load(B + k[:, None] * stride_bk + cols[None, :] * stride_bn, mask_b, other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
    if Bias is not None:
        bias = tl.load(Bias + cols, cols < N, other=0.0).to(tl.float32)
        acc += bias[None, :]
    tl.store(C + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))


@lru_cache(maxsize=128)
def _launcher(kernel, device, grid, dtypes, params, warps, stages):
    """Cache device-specific code only. The launcher picks up the current stream on each call."""
    compiled = kernel.warmup(
        *dtypes, *params, grid=grid, num_warps=warps, num_stages=stages, enable_fp_fusion=False
    )
    return compiled[(*grid, 1)]


def _launch(kernel, grid, tensors, params, warps, stages=3):
    # Dtype-only warmup assumes 16-byte alignment. Otherwise use regular JIT dispatch.
    compiling = torch.compiler.is_compiling()
    dtypes = []
    for t in tensors:
        if compiling or (t is not None and t.data_ptr() % 16):
            kernel[grid](
                *tensors, *params, num_warps=warps, num_stages=stages, enable_fp_fusion=False
            )
            return
        dtypes.append(t.dtype if t is not None else None)
    launch = _launcher(kernel, tensors[0].get_device(), grid, tuple(dtypes), params, warps, stages)
    launch(*tensors, *params)


@lru_cache(maxsize=128)
def _gemm_config(device, m, n, k, a_stride, b_stride, dtype, fixed_tile=False):
    """Cache shape-dependent launch parameters, never the operands."""
    narrow = False
    if dtype == torch.float32:
        bm, bn, bk, warps, stages = 64, 64, 32, 4, 3
    elif fixed_tile:
        # One tile for every row count: the rows are M in the forward product and the
        # input gradient, and K in the weight gradient.
        # 8 warps: with 4, forward products with K not a multiple of 16 were slow on SM120.
        capability = torch.cuda.get_device_capability(device)
        bm, bn, bk, warps = 64, 128, 64, 8
        stages = 5 if capability == (9, 0) and k >= 5 * bk else 3
        # Bound both coordinates and strides. Even a masked lane in the last
        # tile has an element offset <= 2 * (2**15 - 1) * 2**15 < 2**31.
        # All three tile dimensions divide 2**15. Tensor strides are nonnegative.
        narrow = capability == (10, 0) and max(m, n, k, *a_stride, *b_stride) <= 2**15
        # The short action sequence gives dW a single K block. There is no
        # next load to pipeline. Keep the same tile and reduction order.
        if capability == (10, 0) and k <= bk:
            stages = 1
        # The long reduction in the prefix FFN benefits from another
        # outstanding load. Keep the same tile and ascending K order.
        elif capability == (10, 0) and k == 16384:
            # One warp group covers the prefix up projection dX tile.
            # Select by weight layout, independent of the number of tokens.
            if n == 2048 and b_stride == (2048, 1):
                warps = 4
            stages = 4
    else:
        sm90 = torch.cuda.get_device_capability(device) == (9, 0)
        if m * n <= 64 * 128 * 128:
            # Use a deeper pipeline only when there are enough K tiles to fill it.
            bm, bn, bk, warps = 64, 64, 64, 4
            stages = 5 if sm90 and k >= 5 * bk else 3
        elif sm90 and m * n >= 128 * 128 * 256 and k >= 1024:
            # A wider tile reuses A across more columns and needs 144 KiB of shared memory.
            bm, bn, bk, warps, stages = 128, 256, 64, 8, 3
        else:
            bm, bn, bk, warps, stages = 128, 128, 64, 8, 3
    grid = ((m + bm - 1) // bm, (n + bn - 1) // bn)
    full_columns = narrow and k == 16384 and n % bn == 0 and b_stride[1] == 1
    # A small grid cannot hide the long K loop behind other resident
    # programs. Prefetch deeper without changing the tile or dot order.
    if full_columns and grid[0] * grid[1] <= 128:
        stages = 7
    params = (m, n, k, *a_stride, *b_stride, full_columns, narrow, bm, bn, bk, k % bk == 0)
    return grid, params, warps, stages


def prepare_bf16(device, m, n, k, a_stride, b_stride, bias_dtype, fixed_tile=False):
    """Bind the launch arguments once for an aligned BF16 matrix product."""
    grid, params, warps, stages = _gemm_config(
        device, m, n, k, a_stride, b_stride, torch.bfloat16, fixed_tile
    )
    dtypes = (torch.bfloat16, torch.bfloat16, bias_dtype, torch.bfloat16)
    run = _launcher(_gemm, device, grid, dtypes, params, warps, stages)

    def launch(a, b, bias, out):
        run(a, b, bias, out, *params)

    return launch


def gemm(
    a: Tensor, b: Tensor, bias: Tensor | None, out_dtype: torch.dtype, fixed_tile: bool = False
) -> Tensor:
    """Compute a @ b, then add bias in FP32 before the final store."""
    m, k = a.shape
    n = b.shape[1]
    if a.dtype == torch.float32:
        # Widen before launch to keep mixed FP32/BF16 backward off TF32 on SM100.
        b = b.float()
    grid, params, warps, stages = _gemm_config(
        a.get_device(), m, n, k, a.stride(), b.stride(), a.dtype, fixed_tile
    )
    out = a.new_empty((m, n), dtype=out_dtype)
    _launch(_gemm, grid, (a, b, bias, out), params, warps, stages)
    return out


@triton.jit
def _sum_columns(X, Out, M, N, stride_m, stride_n, chunk, BN: tl.constexpr):
    group = tl.program_id(0)
    cols = (tl.program_id(1) * BN + tl.arange(0, BN)).to(tl.int64)
    start = _row_start(group, chunk)
    acc = tl.zeros((BN,), tl.float32)
    # Pipeline loads but do not unroll: Triton 3.8.0 adds unrolled BF16 rows in another order.
    for row in tl.range(start, tl.minimum(start + chunk, M), loop_unroll_factor=1, num_stages=3):
        offset = tl.cast(row, tl.int64) * stride_m + cols * stride_n
        acc += tl.load(X + offset, mask=cols < N, other=0.0).to(tl.float32)
    tl.store(Out + _row_start(group, N) + cols, acc, mask=cols < N)


def bias_gradient(dy: Tensor, dtype: torch.dtype) -> Tensor:
    """Match Wan: sum rows in order within groups of 256, then sum the FP32 partials."""
    n = dy.shape[1]
    blocks = (n + 31) // 32

    def reduce_rows(x, chunk, out_dtype):
        m = x.shape[0]
        groups = (m + chunk - 1) // chunk
        out = x.new_empty((groups, n), dtype=out_dtype)
        params = (m, n, *x.stride(), chunk, 32)
        _launch(_sum_columns, (groups, blocks), (x, out), params, 1)
        return out

    if dy.shape[0] > 256:
        dy = reduce_rows(dy, 256, torch.float32)
    return reduce_rows(dy, dy.shape[0], dtype)[0]
