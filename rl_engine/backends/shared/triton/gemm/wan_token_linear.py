# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fixed-order Triton backend for Wan 2.1/2.2 token linears (RFC #1352 row 07).

Contract ``wan-token-linear-triton-v1``:
- BF16 operands accumulate into FP32 registers along ``K`` in ascending ``BLOCK_K=64``
  steps (``enable_fp_fusion=False``). No split-K, no stream-K, no atomics, no autotuning.
  ``BLOCK_K`` is part of the contract. The ``M x N`` tile is not: ``_tile`` picks it from
  the shape for speed on SM100 and SM120, where every tile it can pick gave the same
  bytes. Other GPUs always use ``128 x 128``.
- Bias (BF16 or FP32) is loaded and added once in FP32 **before** the single cast
  to the output dtype on store.
- Because each program computes one independent ``(M_tile, N_tile)`` in fixed ``K``
  order, a fused QKV projection is bitwise identical to concatenating three separate
  Q, K, V projections, and each row is bitwise invariant to batch size ``M``.
- 64-bit element offsets are used throughout so ``M=32760, N=14336`` never overflows.
- ``triton_dbias`` provides a shared deterministic 2-stage FP32 reduction over ``M``
  (fixed ``DBIAS_CHUNK_M=256``) used by both the ``quack`` fast path and Triton path.
- Known limit: weight and bias gradients depend on how a batch is split into
  micro-batches (reduction order is fixed within one call).

Porting credit: the fixed-order ascending-K Triton GEMM design follows
``rl_engine/backends/shared/triton/gemm/h3_projection.py`` on ``test-h3``
(RL-Kernel Contributors).
"""

from __future__ import annotations

import functools

import torch

try:  # pragma: no cover - mirrors repo Triton import guard
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    HAS_TRITON = False

TRITON_CONTRACT = "wan-token-linear-triton-v1"
TRITON_GEMM_KERNEL_ID = "rl_engine.backends.shared.triton.gemm.wan_token_linear._wan_gemm_kernel"
TRITON_IEEE_KERNEL_ID = (
    "rl_engine.backends.shared.triton.gemm.wan_token_linear._wan_gemm_ieee_kernel"
)
TRITON_DBIAS_KERNEL_ID = "rl_engine.backends.shared.triton.gemm.wan_token_linear._dbias_reduce"

# Pinned contract parameters (changing them may change bytes), except the ``M x N`` tile of
# the BF16 kernel: on SM100 and SM120 the three tiles below give the same bytes. Keep
# ``BLOCK_M`` at 64 or more and ``num_warps`` at 4 or 8: with 32 x 32, or fewer warps, on SM90
# and SM100, and with 16 warps on SM100, Triton 3.7.1 emits another matrix instruction.
CONFIG_BF16 = dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, num_warps=8, num_stages=3)
_SMALL = dict(CONFIG_BF16, BLOCK_M=64, BLOCK_N=32, num_warps=4)
_MEDIUM = dict(CONFIG_BF16, BLOCK_N=64)
_MAX_BLOCKS = 128
# GPUs on which the tiles gave the same bytes. To add one, first run
# ``test_triton_tile_does_not_change_bytes`` there with it in this list.
_TILE_CAPABILITIES = ((10, 0), (12, 0))
CONFIG_IEEE = dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, num_warps=4, num_stages=2)
DBIAS_CHUNK_M = 256
DBIAS_BLOCK_N = 128

if HAS_TRITON:

    @triton.jit
    def _wan_gemm_kernel(
        a_ptr,
        b_ptr,
        bias_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        om = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        on = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        ok = tl.arange(0, BLOCK_K).to(tl.int64)
        m_mask = om < M
        n_mask = on < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + ok
            k_mask = offs_k < K
            a = tl.load(
                a_ptr + om[:, None] * stride_am + offs_k[None, :] * stride_ak,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                b_ptr + offs_k[:, None] * stride_bk + on[None, :] * stride_bn,
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b, acc)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + on, mask=n_mask, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]
        tl.store(
            c_ptr + om[:, None] * stride_cm + on[None, :] * stride_cn,
            acc.to(c_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _wan_gemm_ieee_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        om = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        on = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        ok = tl.arange(0, BLOCK_K).to(tl.int64)
        m_mask = om < M
        n_mask = on < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + ok
            k_mask = offs_k < K
            a = tl.load(
                a_ptr + om[:, None] * stride_am + offs_k[None, :] * stride_ak,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                b_ptr + offs_k[:, None] * stride_bk + on[None, :] * stride_bn,
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b, acc, input_precision="ieee")
        tl.store(
            c_ptr + om[:, None] * stride_cm + on[None, :] * stride_cn,
            acc.to(c_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _dbias_single_stage(
        dy_ptr,
        db_ptr,
        M,
        N,
        stride_m,
        stride_n,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        on = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        n_mask = on < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for m in range(0, M):
            row = tl.load(
                dy_ptr + m.to(tl.int64) * stride_m + on * stride_n,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)
            acc = acc + row
        tl.store(db_ptr + on, acc.to(db_ptr.dtype.element_ty), mask=n_mask)

    @triton.jit
    def _dbias_stage1(
        dy_ptr,
        part_ptr,
        M,
        N,
        stride_m,
        stride_n,
        CHUNK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_n = tl.program_id(1)
        on = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        n_mask = on < N
        m_start = pid_c * CHUNK_M
        m_end = tl.minimum(m_start + CHUNK_M, M)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for m in range(m_start, m_end):
            row = tl.load(
                dy_ptr + m.to(tl.int64) * stride_m + on * stride_n,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)
            acc = acc + row
        tl.store(
            part_ptr + pid_c.to(tl.int64) * N + on,
            acc,
            mask=n_mask,
        )

    @triton.jit
    def _dbias_stage2(
        part_ptr,
        db_ptr,
        num_chunks,
        N,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        on = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        n_mask = on < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for c in range(0, num_chunks):
            val = tl.load(
                part_ptr + c.to(tl.int64) * N + on,
                mask=n_mask,
                other=0.0,
            )
            acc = acc + val
        tl.store(db_ptr + on, acc.to(db_ptr.dtype.element_ty), mask=n_mask)


def available() -> bool:
    return bool(HAS_TRITON and torch.cuda.is_available())


@functools.lru_cache(maxsize=None)
def _capability(device: torch.device) -> tuple[int, int]:
    return torch.cuda.get_device_capability(device)


def _tile(m: int, n: int, capability: tuple[int, int]) -> tuple[dict[str, int], tuple[int, int]]:
    """Pick the tile and its grid for an ``M x N`` output by speed.

    On SM100 and SM120 the bytes do not depend on the choice. On an SM120 card with 188 SMs
    a smaller tile was not slower while it needed at most ``_MAX_BLOCKS`` blocks; with more
    blocks than SMs it was slower for some shapes.
    """
    small = (_SMALL, _MEDIUM) if capability in _TILE_CAPABILITIES else ()
    for tile in (*small, CONFIG_BF16):
        # Rounded up. ``triton.cdiv`` is a slow wrapper: about 0.6 us for each call.
        grid = (-(-m // tile["BLOCK_M"]), -(-n // tile["BLOCK_N"]))
        if grid[0] * grid[1] <= _MAX_BLOCKS:
            break
    return tile, grid


def triton_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    a_t: bool = False,
    b_t: bool = False,
) -> torch.Tensor:
    """Fixed-order BF16 Triton GEMM with optional FP32 bias addition before cast."""
    if not HAS_TRITON:
        raise RuntimeError("triton is required for wan_token_linear (no cuBLAS fallback)")
    a2 = a.t() if a_t else a
    b2 = b.t() if b_t else b
    m, k = a2.shape
    kb, n = b2.shape
    if k != kb:
        raise ValueError(f"reduction axes differ: {k} vs {kb}")
    resolved_out = torch.bfloat16 if out_dtype is None else out_dtype
    if m == 0 or n == 0:
        return torch.empty((m, n), device=a2.device, dtype=resolved_out)
    if k == 0:
        if bias is None:
            return torch.zeros((m, n), device=a2.device, dtype=resolved_out)
        return bias.to(resolved_out).unsqueeze(0).expand(m, n).contiguous()
    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()
    c = torch.empty((m, n), device=a2.device, dtype=resolved_out)
    tile, grid = _tile(m, n, _capability(a2.device))
    with torch.cuda.device(a2.device):
        _wan_gemm_kernel[grid](
            a2,
            b2,
            bias if bias is not None else c,
            c,
            m,
            n,
            k,
            a2.stride(0),
            a2.stride(1),
            b2.stride(0),
            b2.stride(1),
            c.stride(0),
            c.stride(1),
            HAS_BIAS=bias is not None,
            enable_fp_fusion=False,
            **tile,
        )
    return c


def triton_ieee_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
    a_t: bool = False,
    b_t: bool = False,
) -> torch.Tensor:
    """Fixed-order IEEE FP32 Triton GEMM (used for FP32 output backward paths).

    Inputs are widened to FP32 *before* launch so Triton on SM100 (e.g. Triton 3.7.1,
    see PR #1334) never lowers an in-kernel BF16->FP32 cast + ``tl.dot`` to TF32.
    """
    if not HAS_TRITON:
        raise RuntimeError("triton is required for wan_token_linear IEEE backward")
    a2 = (a.t() if a_t else a).to(torch.float32)
    b2 = (b.t() if b_t else b).to(torch.float32)
    m, k = a2.shape
    kb, n = b2.shape
    if k != kb:
        raise ValueError(f"reduction axes differ: {k} vs {kb}")
    if m == 0 or n == 0 or k == 0:
        return torch.zeros((m, n), device=a2.device, dtype=out_dtype)
    c = torch.empty((m, n), device=a2.device, dtype=out_dtype)
    grid = (triton.cdiv(m, CONFIG_IEEE["BLOCK_M"]), triton.cdiv(n, CONFIG_IEEE["BLOCK_N"]))
    with torch.cuda.device(a2.device):
        _wan_gemm_ieee_kernel[grid](
            a2,
            b2,
            c,
            m,
            n,
            k,
            a2.stride(0),
            a2.stride(1),
            b2.stride(0),
            b2.stride(1),
            c.stride(0),
            c.stride(1),
            BLOCK_M=CONFIG_IEEE["BLOCK_M"],
            BLOCK_N=CONFIG_IEEE["BLOCK_N"],
            BLOCK_K=CONFIG_IEEE["BLOCK_K"],
            num_warps=CONFIG_IEEE["num_warps"],
            num_stages=CONFIG_IEEE["num_stages"],
            enable_fp_fusion=False,
        )
    return c


def triton_dbias(dy: torch.Tensor, *, out_dtype: torch.dtype) -> torch.Tensor:
    """Deterministic ascending-order FP32 bias gradient reduction over dim 0."""
    if not HAS_TRITON:
        raise RuntimeError("triton is required for wan_token_linear d_bias")
    if dy.ndim != 2:
        raise ValueError(f"dy must be 2D (M, N), got shape {tuple(dy.shape)}")
    m, n = dy.shape
    if m == 0:
        return torch.zeros((n,), device=dy.device, dtype=out_dtype)
    if n == 0:
        return torch.empty((0,), device=dy.device, dtype=out_dtype)
    db = torch.empty((n,), device=dy.device, dtype=out_dtype)
    n_grid = triton.cdiv(n, DBIAS_BLOCK_N)
    with torch.cuda.device(dy.device):
        if m <= DBIAS_CHUNK_M:
            _dbias_single_stage[(n_grid,)](
                dy,
                db,
                m,
                n,
                dy.stride(0),
                dy.stride(1),
                BLOCK_N=DBIAS_BLOCK_N,
                enable_fp_fusion=False,
            )
        else:
            num_chunks = triton.cdiv(m, DBIAS_CHUNK_M)
            partials = torch.empty((num_chunks, n), device=dy.device, dtype=torch.float32)
            _dbias_stage1[(num_chunks, n_grid)](
                dy,
                partials,
                m,
                n,
                dy.stride(0),
                dy.stride(1),
                CHUNK_M=DBIAS_CHUNK_M,
                BLOCK_N=DBIAS_BLOCK_N,
                enable_fp_fusion=False,
            )
            _dbias_stage2[(n_grid,)](
                partials,
                db,
                num_chunks,
                n,
                BLOCK_N=DBIAS_BLOCK_N,
                enable_fp_fusion=False,
            )
    return db


__all__ = [
    "CONFIG_BF16",
    "CONFIG_IEEE",
    "DBIAS_BLOCK_N",
    "DBIAS_CHUNK_M",
    "HAS_TRITON",
    "TRITON_CONTRACT",
    "TRITON_DBIAS_KERNEL_ID",
    "TRITON_GEMM_KERNEL_ID",
    "TRITON_IEEE_KERNEL_ID",
    "available",
    "triton_dbias",
    "triton_gemm",
    "triton_ieee_gemm",
]
