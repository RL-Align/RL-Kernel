# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic SM90 Triton kernels for Hy4.1-flash TP/SP/vocab-parallel WS2 (RFC #1408 row 29).

Provides:
- ``hy41_ws2_bf16_gemm_triton``: fixed-schedule zero-copy SM90 Tensor Core
  BF16 GEMM with FP32 accumulation (``BM=64, BN=128, BK=64, GROUP_M=8, nw=4, ns=4``).
- ``hy41_ws2_fp32_gemm_triton``: fixed-schedule zero-copy IEEE FP32 GEMM
  (``BM=64, BN=256, BK=32, GROUP_M=8, nw=8, ns=3``).
- ``hy41_ws2_tiled_k_gemm_partials_triton``: single-launch ``[local_k_tiles, M, N]``
  FP32 partial GEMM (supporting BF16 Tensor Core FP32-accum and IEEE FP32)
  so row-parallel TP=1/2/4/8 and tiled ``d_hidden`` backward stay bitwise equal.
- ``hy41_ws2_canonical_tile_sum_triton``: single-launch canonical ascending global
  tile-order FP32 summation (``enable_fp_fusion=False``, zero atomics).
- ``hy41_ws2_merge_tile_lse_triton``: single-launch canonical ascending global
  vocab-tile IEEE FP32 LSE merge (``enable_fp_fusion=False``).
- ``hy41_ws2_ihc_collapse_fwd_triton``: autocast-off FP32 4-stream iHC weighted
  collapse helper for ``29b`` SP and ``29c`` end-to-end invariance.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU-only import fallback
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

KERNEL_WS2_BF16_GEMM_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.tp_sp_vocab" "._hy41_ws2_bf16_gemm_kernel"
)
KERNEL_WS2_FP32_GEMM_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.tp_sp_vocab" "._hy41_ws2_fp32_gemm_kernel"
)
KERNEL_WS2_TILED_K_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.tp_sp_vocab" "._hy41_ws2_tiled_k_partials_kernel"
)
KERNEL_WS2_TILE_SUM_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.tp_sp_vocab" "._hy41_ws2_canonical_tile_sum_kernel"
)
KERNEL_WS2_MERGE_LSE_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.tp_sp_vocab" "._hy41_ws2_merge_tile_lse_kernel"
)

# Pinned SM90 (NVIDIA H20) schedules. NEVER autotuned, zero split-K, zero atomics.
_BF16_BM, _BF16_BN, _BF16_BK, _GROUP_M = 64, 128, 64, 8
_BF16_NUM_WARPS, _BF16_NUM_STAGES = 4, 4

_FP32_BM, _FP32_BN, _FP32_BK = 64, 256, 32
_FP32_NUM_WARPS, _FP32_NUM_STAGES = 8, 3

_TILED_FP32_BM, _TILED_FP32_BN, _TILED_FP32_BK = 64, 128, 16
_TILED_FP32_WARPS, _TILED_FP32_STAGES = 4, 4

_SUM_BLOCK = 1024

if _TRITON_AVAILABLE:

    @triton.jit
    def _hy41_ws2_bf16_gemm_kernel(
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
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        offs_k = tl.arange(0, BK).to(tl.int64)

        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BK)):
            k_rem = K - k * BK
            a = tl.load(
                a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0
            ).to(tl.bfloat16)
            b = tl.load(
                b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0
            ).to(tl.bfloat16)
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)
            a_ptrs += BK * stride_ak
            b_ptrs += BK * stride_bk

        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            acc,
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )

    @triton.jit
    def _hy41_ws2_fp32_gemm_kernel(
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
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        offs_k = tl.arange(0, BK).to(tl.int64)

        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BK)):
            k_rem = K - k * BK
            a = tl.load(
                a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0
            ).to(tl.float32)
            b = tl.load(
                b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0
            ).to(tl.float32)
            acc = tl.dot(a, b, acc, input_precision="ieee")
            a_ptrs += BK * stride_ak
            b_ptrs += BK * stride_bk

        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            acc,
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )

    @triton.jit
    def _hy41_ws2_tiled_k_partials_kernel(
        a_ptr,  # [M, local_K]
        b_ptr,  # [local_K, N]
        partials_ptr,  # [local_k_tiles, M, N] fp32
        M,
        N,
        tile_k,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_pt,
        stride_pm,
        stride_pn,
        IS_BF16: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid_mn = tl.program_id(0)
        tile_id = tl.program_id(1).to(tl.int64)
        num_pid_n = tl.cdiv(N, BN)
        pid_m = pid_mn // num_pid_n
        pid_n = pid_mn % num_pid_n

        k_offset = tile_id * tile_k
        offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        offs_k = tl.arange(0, BK).to(tl.int64)

        a_ptrs = a_ptr + offs_m[:, None] * stride_am + (k_offset + offs_k[None, :]) * stride_ak
        b_ptrs = b_ptr + (k_offset + offs_k[:, None]) * stride_bk + offs_n[None, :] * stride_bn

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, tl.cdiv(tile_k, BK)):
            k_rem = tile_k - k * BK
            if IS_BF16:
                a = tl.load(
                    a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0
                ).to(tl.bfloat16)
                b = tl.load(
                    b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0
                ).to(tl.bfloat16)
                acc = tl.dot(a, b, acc, out_dtype=tl.float32)
            else:
                a = tl.load(
                    a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0
                ).to(tl.float32)
                b = tl.load(
                    b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0
                ).to(tl.float32)
                acc = tl.dot(a, b, acc, input_precision="ieee")
            a_ptrs += BK * stride_ak
            b_ptrs += BK * stride_bk

        p_ptrs = (
            partials_ptr
            + tile_id * stride_pt
            + offs_m[:, None] * stride_pm
            + offs_n[None, :] * stride_pn
        )
        tl.store(p_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

    @triton.jit
    def _hy41_ws2_canonical_tile_sum_kernel(
        partials_ptr,  # [num_tiles, total_elems] fp32
        out_ptr,  # [total_elems] fp32
        num_tiles,
        total_elems,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total_elems
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for t in range(0, num_tiles):
            v = tl.load(partials_ptr + t * total_elems + offs, mask=mask, other=0.0).to(tl.float32)
            acc = acc + v
        tl.store(out_ptr + offs, acc, mask=mask)

    @triton.jit
    def _hy41_ws2_merge_tile_lse_kernel(
        all_max_ptr,  # [rows, num_tiles] fp32
        all_sum_ptr,  # [rows, num_tiles] fp32
        lse_ptr,  # [rows] fp32
        num_tiles,
        stride_row,
    ):
        row = tl.program_id(0).to(tl.int64)
        base = row * stride_row
        row_max = tl.load(all_max_ptr + base).to(tl.float32)
        for t in range(1, num_tiles):
            tm = tl.load(all_max_ptr + base + t).to(tl.float32)
            row_max = tl.maximum(row_max, tm)
        acc = tl.zeros((), dtype=tl.float32)
        for t in range(0, num_tiles):
            tm = tl.load(all_max_ptr + base + t).to(tl.float32)
            ts = tl.load(all_sum_ptr + base + t).to(tl.float32)
            valid = tm != float("-inf")
            diff = tl.where(valid, tm - row_max, 0.0)
            scaled = tl.where(valid, ts * tl.exp(diff), 0.0)
            acc = acc + scaled
        tl.store(lse_ptr + row, row_max + tl.log(acc))

    @triton.jit
    def _hy41_ws2_ihc_collapse_fwd_kernel(
        streams_ptr,  # [T, HC, H]
        weights_ptr,  # [HC] fp32
        out_ptr,  # [T, H] fp32
        H,
        HC: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        base = tok * HC * H
        for s in range(0, HC):
            w = tl.load(weights_ptr + s).to(tl.float32)
            x = tl.load(streams_ptr + base + s * H + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            acc = acc + w * x
        tl.store(out_ptr + tok * H + offs_h, acc, mask=mask_h)


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is unavailable for Hy4.1-flash WS2 TP/SP/vocab kernels.")


def _ensure_nonneg_strides(t: Tensor) -> Tensor:
    if t.stride(0) < 0 or t.stride(1) < 0:
        return t.contiguous()
    return t


def hy41_ws2_bf16_gemm_triton(a: Tensor, b: Tensor) -> Tensor:
    """Fixed-schedule SM90 Tensor Core BF16 GEMM returning FP32."""
    _require_triton()
    a = _ensure_nonneg_strides(a)
    b = _ensure_nonneg_strides(b)
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.float32)
    if M == 0 or N == 0:
        return c
    grid = (triton.cdiv(M, _BF16_BM) * triton.cdiv(N, _BF16_BN),)
    _hy41_ws2_bf16_gemm_kernel[grid](
        a,
        b,
        c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        BM=_BF16_BM,
        BN=_BF16_BN,
        BK=_BF16_BK,
        GROUP_M=_GROUP_M,
        num_warps=_BF16_NUM_WARPS,
        num_stages=_BF16_NUM_STAGES,
    )
    return c


def hy41_ws2_fp32_gemm_triton(a: Tensor, b: Tensor) -> Tensor:
    """Fixed-schedule SM90 IEEE FP32 GEMM (no TF32, no split-K, no autotune)."""
    _require_triton()
    a = _ensure_nonneg_strides(a)
    b = _ensure_nonneg_strides(b)
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.float32)
    if M == 0 or N == 0:
        return c
    grid = (triton.cdiv(M, _FP32_BM) * triton.cdiv(N, _FP32_BN),)
    _hy41_ws2_fp32_gemm_kernel[grid](
        a,
        b,
        c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        BM=_FP32_BM,
        BN=_FP32_BN,
        BK=_FP32_BK,
        GROUP_M=_GROUP_M,
        num_warps=_FP32_NUM_WARPS,
        num_stages=_FP32_NUM_STAGES,
    )
    return c


def hy41_ws2_tiled_k_gemm_partials_triton(
    a: Tensor,
    b: Tensor,
    local_k_tiles: int,
    *,
    is_bf16: bool = False,
) -> Tensor:
    """Compute ``[local_k_tiles, M, N]`` FP32 partials in one launch."""
    _require_triton()
    a = _ensure_nonneg_strides(a)
    b = _ensure_nonneg_strides(b)
    M, local_k = a.shape
    _, N = b.shape
    if local_k_tiles <= 0 or local_k % local_k_tiles != 0:
        raise ValueError(
            f"local_k={local_k} must be divisible by positive local_k_tiles={local_k_tiles}."
        )
    tile_k = local_k // local_k_tiles
    partials = torch.empty((local_k_tiles, M, N), device=a.device, dtype=torch.float32)
    if M == 0 or N == 0:
        return partials
    if is_bf16:
        bm, bn, bk, nw, ns = _BF16_BM, _BF16_BN, _BF16_BK, _BF16_NUM_WARPS, _BF16_NUM_STAGES
    else:
        bm, bn, bk = _TILED_FP32_BM, _TILED_FP32_BN, _TILED_FP32_BK
        nw, ns = _TILED_FP32_WARPS, _TILED_FP32_STAGES
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn), local_k_tiles)
    _hy41_ws2_tiled_k_partials_kernel[grid](
        a,
        b,
        partials,
        M,
        N,
        tile_k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        partials.stride(0),
        partials.stride(1),
        partials.stride(2),
        IS_BF16=is_bf16,
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=nw,
        num_stages=ns,
    )
    return partials


def hy41_ws2_canonical_tile_sum_triton(partials: Tensor) -> Tensor:
    """Sum ``[num_tiles, ...]`` FP32 partials in canonical ascending global tile order."""
    _require_triton()
    p_c = partials.float().contiguous()
    num_tiles = p_c.shape[0]
    out_shape = p_c.shape[1:]
    total_elems = p_c.numel() // max(1, num_tiles)
    out = torch.empty(out_shape, device=p_c.device, dtype=torch.float32)
    if total_elems == 0:
        return out
    grid = (triton.cdiv(total_elems, _SUM_BLOCK),)
    _hy41_ws2_canonical_tile_sum_kernel[grid](
        p_c.view(num_tiles, total_elems),
        out.view(total_elems),
        num_tiles,
        total_elems,
        BLOCK=_SUM_BLOCK,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def hy41_ws2_merge_tile_lse_triton(all_max: Tensor, all_sum: Tensor) -> Tensor:
    """Single-launch canonical ascending global vocab-tile LSE merge in IEEE FP32."""
    _require_triton()
    max_c = all_max.contiguous().float()
    sum_c = all_sum.contiguous().float()
    rows, num_tiles = max_c.shape
    lse = torch.empty((rows,), device=max_c.device, dtype=torch.float32)
    if rows == 0:
        return lse
    _hy41_ws2_merge_tile_lse_kernel[(rows,)](
        max_c,
        sum_c,
        lse,
        num_tiles,
        max_c.stride(0),
        num_warps=1,
        enable_fp_fusion=False,
    )
    return lse


def hy41_ws2_ihc_collapse_fwd_triton(streams: Tensor, weights: Tensor) -> Tensor:
    """Autocast-off FP32 4-stream iHC collapse ``[T, HC, H] -> [T, H]``."""
    _require_triton()
    s_c = streams.float().contiguous()
    w_c = weights.float().contiguous()
    num_tokens, hc_mult, hidden_dim = s_c.shape
    out = torch.empty((num_tokens, hidden_dim), device=s_c.device, dtype=torch.float32)
    if num_tokens == 0 or hidden_dim == 0:
        return out
    block_h = 512 if hidden_dim >= 512 else max(32, triton.next_power_of_2(hidden_dim))
    grid = (num_tokens, triton.cdiv(hidden_dim, block_h))
    _hy41_ws2_ihc_collapse_fwd_kernel[grid](
        s_c,
        w_c,
        out,
        hidden_dim,
        HC=hc_mult,
        BLOCK_H=block_h,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


__all__ = [
    "KERNEL_WS2_BF16_GEMM_ID",
    "KERNEL_WS2_FP32_GEMM_ID",
    "KERNEL_WS2_MERGE_LSE_ID",
    "KERNEL_WS2_TILED_K_ID",
    "KERNEL_WS2_TILE_SUM_ID",
    "_TRITON_AVAILABLE",
    "hy41_ws2_bf16_gemm_triton",
    "hy41_ws2_canonical_tile_sum_triton",
    "hy41_ws2_fp32_gemm_triton",
    "hy41_ws2_ihc_collapse_fwd_triton",
    "hy41_ws2_merge_tile_lse_triton",
    "hy41_ws2_tiled_k_gemm_partials_triton",
]
