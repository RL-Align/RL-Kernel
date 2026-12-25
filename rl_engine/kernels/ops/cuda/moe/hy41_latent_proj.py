# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA Hy4.1-flash latent MoE projections with the shared-expert merge.

Same contract as the golden ``rl_engine.kernels.ops.pytorch.moe.hy41_latent_proj``. One Triton
kernel serves both forwards and all gradients: BF16 operands on tensor cores, one FP32
accumulator per output tile that walks the whole ``K`` in ascending tiles (no split-K), the
optional accumulate input added last, one store. Large outputs use a wider tile for speed. Both
tiles share ``BLOCK_K`` and give the same bytes, which the tests check on the GPU in use, so a
row's bytes do not depend on the number of rows or on its position.

``det_gemm`` does not fit here: outside SM90 its BF16 path rounds every K leaf to BF16. DeepGEMM
is pinned to SM90. The bytes belong to one Triton version, ptxas and GPU architecture, so the
rollout and the trainer must share all three.
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.kernels.ops.pytorch.moe.hy41_latent_proj import (
    HIDDEN,
    LATENT,
    check_gemm,
    check_weight,
    require_merge,
)

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    triton = None  # type: ignore[assignment]

# Part of the contract: TILE and WIDE_TILE must give the same bytes. Another shape may not.
TILE = {
    "BLOCK_M": 128,
    "BLOCK_N": 128,
    "BLOCK_K": 64,
    "num_warps": 8,
    "num_stages": 3,
    "GROUP_M": 8,
}
WIDE_TILE = {**TILE, "BLOCK_N": 256, "num_stages": 4}
# Output elements from which WIDE_TILE is faster on B200: 4096 rows at 3072, 8192 at 1536.
WIDE_FROM = 4096 * HIDDEN

if triton is not None:

    @triton.jit(do_not_specialize=["m", "k"])
    def _gemm_kernel(
        a,
        b,
        r,
        c,
        m,
        n,
        k,
        a_m,
        a_k,
        b_k,
        b_n,
        r_m,
        r_n,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        RESIDUAL: tl.constexpr,
        FULL_M: tl.constexpr,
        FULL_N: tl.constexpr,
        FULL_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        # Up to GROUP_M row tiles share a column tile's weights before the next column tile.
        # This and the FULL_* flags change only which addresses are read when, never the sum.
        tile, cols = tl.program_id(0), tl.cdiv(n, BLOCK_N)
        first = tile // (GROUP_M * cols) * GROUP_M
        height = tl.minimum(tl.cdiv(m, BLOCK_M) - first, GROUP_M)
        in_group = tile % (GROUP_M * cols)
        row = (first + in_group % height) * BLOCK_M + tl.arange(0, BLOCK_M)
        col = in_group // height * BLOCK_N + tl.arange(0, BLOCK_N)
        inner = tl.arange(0, BLOCK_K)
        # int64 only where an index meets a row stride.
        row_l, inner_l = row.to(tl.int64), inner.to(tl.int64)
        col_l = col.to(tl.int64)
        a_ptr = a + row_l[:, None] * a_m + inner_l[None, :] * a_k
        b_ptr = b + inner_l[:, None] * b_k + col_l[None, :] * b_n
        in_m, in_n = row < m, col < n
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for start in range(0, k, BLOCK_K):
            # A mask along the contiguous dimension stops Triton from vectorizing the access.
            if FULL_K and FULL_M:
                lhs = tl.load(a_ptr)
            elif FULL_K:
                lhs = tl.load(a_ptr, mask=in_m[:, None], other=0.0)
            else:
                lhs = tl.load(a_ptr, mask=in_m[:, None] & (start + inner < k)[None, :], other=0.0)
            if FULL_K and FULL_N:
                rhs = tl.load(b_ptr)
            else:
                rhs = tl.load(b_ptr, mask=(start + inner < k)[:, None] & in_n[None, :], other=0.0)
            acc = tl.dot(lhs, rhs, acc)
            a_ptr += tl.cast(BLOCK_K, tl.int64) * a_k
            b_ptr += tl.cast(BLOCK_K, tl.int64) * b_k
        if FULL_N:
            inside = in_m[:, None]
        else:
            inside = in_m[:, None] & in_n[None, :]
        if RESIDUAL:
            r_ptr = r + row_l[:, None] * r_m + col_l[None, :] * r_n
            acc += tl.load(r_ptr, mask=inside, other=0.0).to(tl.float32)
        tl.store(c + row_l[:, None] * n + col_l[None, :], acc.to(c.dtype.element_ty), mask=inside)


def _require_backend(a: Tensor) -> None:
    if triton is None:
        raise RuntimeError("the Hy4.1 latent projections need Triton; there is no fallback")
    if a.device.type != "cuda" or torch.version.hip is not None:
        raise RuntimeError(f"the Hy4.1 latent projections need an NVIDIA GPU, got {a.device}")
    major = torch.cuda.get_device_capability(a.device)[0]
    if major not in (9, 10):
        raise RuntimeError(f"the Hy4.1 latent projections support SM90 and SM100, got SM{major}x")


def gemm_cuda(
    a: Tensor,
    b: Tensor,
    residual: Tensor | None,
    out_dtype: torch.dtype,
    tile: dict[str, int] | None = None,
) -> Tensor:
    """``out_dtype(FP32(a @ b) + residual)``. ``tile`` changes the speed, not the bytes."""
    check_gemm(a, b, residual, out_dtype)
    _require_backend(a)
    (m, k), n = a.shape, b.shape[1]
    tile = tile or (WIDE_TILE if m * n >= WIDE_FROM else TILE)
    # Triton reads raw storage, so a view that carries a lazy sign must be materialized.
    a, b = a.resolve_neg(), b.resolve_neg()
    out = torch.empty(m, n, dtype=out_dtype, device=a.device)
    if m == 0 or n == 0:
        return out
    # Without an accumulate input the pointer is never read.
    r = out if residual is None else residual.resolve_neg()
    grid = (triton.cdiv(m, tile["BLOCK_M"]) * triton.cdiv(n, tile["BLOCK_N"]),)
    with torch.cuda.device(a.device):
        _gemm_kernel[grid](
            a,
            b,
            r,
            out,
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            *r.stride(),
            RESIDUAL=residual is not None,
            # Only the weight gradient reads ``a`` along its rows, so only it needs a variant.
            FULL_M=a.stride(0) == 1 and m % tile["BLOCK_M"] == 0,
            FULL_N=n % tile["BLOCK_N"] == 0,
            FULL_K=k % tile["BLOCK_K"] == 0,
            **tile,
        )
    return out


def down_proj_cuda(x: Tensor, weight: Tensor) -> Tensor:
    check_weight(weight, LATENT, HIDDEN)
    return gemm_cuda(x, weight.t(), None, torch.bfloat16)


def up_proj_cuda(
    routed: Tensor, weight: Tensor, shared: Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> Tensor:
    check_weight(weight, HIDDEN, LATENT)
    return gemm_cuda(routed, weight.t(), require_merge(shared, "shared"), out_dtype)


def up_backward_cuda(dy: Tensor, weight: Tensor) -> Tensor:
    check_weight(weight, HIDDEN, LATENT)
    return gemm_cuda(dy, weight, None, torch.bfloat16)


def down_backward_cuda(
    dx_lat: Tensor, weight: Tensor, dx_shared: Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> Tensor:
    check_weight(weight, LATENT, HIDDEN)
    dx_shared = require_merge(dx_shared, "dx_shared")
    return gemm_cuda(dx_lat.to(torch.bfloat16), weight, dx_shared, out_dtype)


def weight_grad_cuda(x: Tensor, dy: Tensor, out_dtype: torch.dtype = torch.float32) -> Tensor:
    # The output size is fixed here and the work grows with the tokens; wide pays at any size.
    return gemm_cuda(dy.to(torch.bfloat16).t(), x, None, out_dtype, WIDE_TILE)
