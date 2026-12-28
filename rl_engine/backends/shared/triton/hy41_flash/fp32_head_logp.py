# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic SOTA IEEE FP32 Triton kernels for Hy4.1-flash lm_head/logprob (RFC #1408 row 20).

Provides:
- ``hy41_fp32_lm_head_gemm_triton``: fixed-schedule zero-copy IEEE FP32 GEMM
  (``BM=64, BN=256, BK=32, GROUP_M=8, num_warps=8, num_stages=3``).
- ``merge_global_tile_stats_triton``: single-launch canonical ascending global
  tile-order LSE merge in IEEE FP32.
- ``tiled_fp32_dh_partials_triton``: single-launch tile-parallel IEEE FP32 GEMM
  computing all per-global-tile ``d_hidden`` partials directly from strided
  views (zero ``.contiguous()`` copies, 64x SM parallelism).
- ``canonical_tile_sum_dh_triton``: single-launch canonical ascending global
  tile-order FP32 summation of ``[num_vocab_tiles, M, N]`` partials so
  ``d_hidden`` and ``d_norm_weight`` stay bitwise identical across TP=1/2/4/8.
"""

from __future__ import annotations

from collections.abc import Sequence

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

KERNEL_FP32_LM_HEAD_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.fp32_head_logp" "._hy41_fp32_lm_head_gemm_kernel"
)
KERNEL_TILED_DH_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.fp32_head_logp" "._tiled_fp32_dh_partials_kernel"
)
KERNEL_CANONICAL_DH_SUM_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.fp32_head_logp" "._canonical_tile_sum_dh_kernel"
)
KERNEL_MERGE_TILES_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.fp32_head_logp" "._merge_global_tile_stats_kernel"
)

# Pinned SM90 (NVIDIA H20) IEEE FP32 schedules. NEVER autotuned.
_LM_BM, _LM_BN, _LM_BK, _LM_GROUP_M = 64, 256, 32, 8
_LM_NUM_WARPS, _LM_NUM_STAGES = 8, 3
_DH_BM, _DH_BN, _DH_BK = 64, 128, 16
_DH_NUM_WARPS, _DH_NUM_STAGES = 4, 4
_DH_SUM_BLOCK = 1024
_MAX_PARTIAL_BYTES = 256 * 1024 * 1024  # 256 MiB workspace cap

if _TRITON_AVAILABLE:

    @triton.jit
    def _hy41_fp32_lm_head_gemm_kernel(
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
    def _merge_global_tile_stats_kernel(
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
    def _tiled_fp32_dh_partials_kernel(
        g_logits_ptr,  # [M, local_V] fp32
        w_shard_ptr,  # [local_V, N] fp32
        partials_ptr,  # [local_tiles, M, N] fp32
        M,
        N,
        tile_v,
        stride_gm,
        stride_gv,
        stride_wv,
        stride_wn,
        stride_pt,
        stride_pm,
        stride_pn,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid_mn = tl.program_id(0)
        tile_id = tl.program_id(1).to(tl.int64)
        num_pid_n = tl.cdiv(N, BN)
        pid_m = pid_mn // num_pid_n
        pid_n = pid_mn % num_pid_n

        v_offset = tile_id * tile_v
        offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        offs_k = tl.arange(0, BK).to(tl.int64)

        g_ptrs = (
            g_logits_ptr + offs_m[:, None] * stride_gm + (v_offset + offs_k[None, :]) * stride_gv
        )
        w_ptrs = (
            w_shard_ptr + (v_offset + offs_k[:, None]) * stride_wv + offs_n[None, :] * stride_wn
        )

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, tl.cdiv(tile_v, BK)):
            k_rem = tile_v - k * BK
            g = tl.load(
                g_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0
            ).to(tl.float32)
            w = tl.load(
                w_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0
            ).to(tl.float32)
            acc = tl.dot(g, w, acc, input_precision="ieee")
            g_ptrs += BK * stride_gv
            w_ptrs += BK * stride_wv

        p_ptrs = (
            partials_ptr
            + tile_id * stride_pt
            + offs_m[:, None] * stride_pm
            + offs_n[None, :] * stride_pn
        )
        tl.store(p_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

    @triton.jit
    def _canonical_tile_sum_dh_kernel(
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


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is unavailable for Hy4.1-flash FP32 lm_head/logprob kernels.")


def hy41_fp32_lm_head_gemm_triton(a: Tensor, b: Tensor) -> Tensor:
    """Fixed-schedule zero-copy IEEE FP32 GEMM (no TF32, no split-K, no autotune)."""
    _require_triton()
    if a.stride(0) < 0 or a.stride(1) < 0:
        a = a.contiguous()
    if b.stride(0) < 0 or b.stride(1) < 0:
        b = b.contiguous()
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.float32)
    if M == 0 or N == 0:
        return c
    grid = (triton.cdiv(M, _LM_BM) * triton.cdiv(N, _LM_BN),)
    _hy41_fp32_lm_head_gemm_kernel[grid](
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
        BM=_LM_BM,
        BN=_LM_BN,
        BK=_LM_BK,
        GROUP_M=_LM_GROUP_M,
        num_warps=_LM_NUM_WARPS,
        num_stages=_LM_NUM_STAGES,
    )
    return c


def merge_global_tile_stats_triton(all_max: Tensor, all_sum: Tensor) -> Tensor:
    """Single-launch canonical ascending global tile-order LSE merge in IEEE FP32."""
    _require_triton()
    max_c = all_max.contiguous().float()
    sum_c = all_sum.contiguous().float()
    rows, num_tiles = max_c.shape
    lse = torch.empty((rows,), device=max_c.device, dtype=torch.float32)
    if rows == 0:
        return lse
    _merge_global_tile_stats_kernel[(rows,)](
        max_c,
        sum_c,
        lse,
        num_tiles,
        max_c.stride(0),
        num_warps=1,
        enable_fp_fusion=False,
    )
    return lse


def tiled_fp32_dh_partials_triton(g_logits: Tensor, w_shard: Tensor, local_tiles: int) -> Tensor:
    """Compute ``[local_tiles, M, N]`` IEEE FP32 ``d_hidden`` partials in one launch."""
    _require_triton()
    if g_logits.stride(0) < 0 or g_logits.stride(1) < 0:
        g_logits = g_logits.contiguous()
    if w_shard.stride(0) < 0 or w_shard.stride(1) < 0:
        w_shard = w_shard.contiguous()
    M, local_v = g_logits.shape
    N = w_shard.shape[1]
    tile_v = local_v // local_tiles
    partials = torch.empty((local_tiles, M, N), device=g_logits.device, dtype=torch.float32)
    if M == 0 or N == 0:
        return partials
    grid = (triton.cdiv(M, _DH_BM) * triton.cdiv(N, _DH_BN), local_tiles)
    _tiled_fp32_dh_partials_kernel[grid](
        g_logits,
        w_shard,
        partials,
        M,
        N,
        tile_v,
        g_logits.stride(0),
        g_logits.stride(1),
        w_shard.stride(0),
        w_shard.stride(1),
        partials.stride(0),
        partials.stride(1),
        partials.stride(2),
        BM=_DH_BM,
        BN=_DH_BN,
        BK=_DH_BK,
        num_warps=_DH_NUM_WARPS,
        num_stages=_DH_NUM_STAGES,
    )
    return partials


def canonical_tile_sum_dh_triton(partials_list: Sequence[Tensor]) -> Tensor:
    """Sum ``[num_tiles, M, N]`` partials in canonical ascending global tile order."""
    _require_triton()
    all_partials = (
        partials_list[0].contiguous()
        if len(partials_list) == 1
        else torch.cat(list(partials_list), dim=0).contiguous()
    )
    num_tiles, M, N = all_partials.shape
    total_elems = M * N
    out = torch.empty((M, N), device=all_partials.device, dtype=torch.float32)
    if total_elems == 0:
        return out
    grid = (triton.cdiv(total_elems, _DH_SUM_BLOCK),)
    _canonical_tile_sum_dh_kernel[grid](
        all_partials.view(num_tiles, total_elems),
        out.view(total_elems),
        num_tiles,
        total_elems,
        BLOCK=_DH_SUM_BLOCK,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


__all__ = [
    "KERNEL_CANONICAL_DH_SUM_ID",
    "KERNEL_FP32_LM_HEAD_ID",
    "KERNEL_MERGE_TILES_ID",
    "KERNEL_TILED_DH_ID",
    "_MAX_PARTIAL_BYTES",
    "_TRITON_AVAILABLE",
    "canonical_tile_sum_dh_triton",
    "hy41_fp32_lm_head_gemm_triton",
    "merge_global_tile_stats_triton",
    "tiled_fp32_dh_partials_triton",
]
