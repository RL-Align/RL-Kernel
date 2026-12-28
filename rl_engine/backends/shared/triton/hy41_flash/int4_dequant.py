# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic SM90 Triton dequantization kernels for Hy4.1-flash-INT4 (RFC #1408 row 39).

Provides:
- ``hy41_block_fp8_128x128_dequant_triton``: 128x128 block-scaled FP8
  (``float8_e4m3fn``) -> FP32 deterministic dequantization for ``linear_gate``,
  ``o_proj``, and ``q_b_proj`` on layers ``1..41``.
- ``hy41_group128_int4_unpack_dequant_triton``: ``compressed-tensors`` ``int32``
  8-nibble LSB-first (``(packed >> (4 * i)) & 0xF``) group-128 INT4 -> FP32
  dequantization supporting both symmetric (``val - 8``) and asymmetric
  zero-point modes.
- ``hy41_per_token_fp8_dequant_triton``: per-token FP8 activation/row -> FP32
  dequantization.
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

KERNEL_BLOCK_FP8_DEQUANT_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.int4_dequant"
    "._hy41_block_fp8_128x128_dequant_kernel"
)
KERNEL_GROUP128_INT4_DEQUANT_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.int4_dequant"
    "._hy41_group128_int4_unpack_dequant_kernel"
)
KERNEL_PER_TOKEN_FP8_DEQUANT_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.int4_dequant" "._hy41_per_token_fp8_dequant_kernel"
)

_FP8_BM, _FP8_BN = 32, 128
_INT4_BLOCK_K = 128
_TOK_BLOCK_K = 256

if _TRITON_AVAILABLE:

    @triton.jit
    def _hy41_block_fp8_128x128_dequant_kernel(
        q_ptr,  # [M, N] fp8_e4m3fn
        scale_ptr,  # [ceil(M/128), ceil(N/128)] fp32
        out_ptr,  # [M, N] fp32
        M,
        N,
        scale_cols,
        stride_qm,
        stride_qn,
        stride_sm,
        stride_sn,
        stride_om,
        stride_on,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
        offs_n = pid_n * BN + tl.arange(0, BN).to(tl.int64)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        sm = offs_m // BLOCK_SIZE
        sn = offs_n // BLOCK_SIZE
        q = tl.load(
            q_ptr + offs_m[:, None] * stride_qm + offs_n[None, :] * stride_qn,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        sc = tl.load(
            scale_ptr + sm[:, None] * stride_sm + sn[None, :] * stride_sn,
            mask=(sm[:, None] * BLOCK_SIZE < M) & (sn[None, :] < scale_cols),
            other=1.0,
        ).to(tl.float32)
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            q * sc,
            mask=mask,
        )

    @triton.jit
    def _hy41_group128_int4_unpack_dequant_kernel(
        packed_ptr,  # [rows, K // 8] int32 (8 nibbles LSB-first per word)
        scale_ptr,  # [rows, num_groups] fp32
        zp_ptr,  # [rows, num_groups] fp32 (ignored when HAS_ZP=False)
        out_ptr,  # [rows, K] fp32
        K,
        num_groups,
        stride_pr,
        stride_pk,
        stride_sr,
        stride_sg,
        stride_zr,
        stride_zg,
        stride_or,
        stride_ok,
        HAS_ZP: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        offs_k = blk * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        mask_k = offs_k < K
        word_idx = offs_k >> 3
        nibble_shift = ((offs_k & 7) << 2).to(tl.int32)
        grp_idx = offs_k // GROUP_SIZE

        packed = tl.load(
            packed_ptr + row * stride_pr + word_idx * stride_pk, mask=mask_k, other=0
        ).to(tl.int32)
        u4 = ((packed >> nibble_shift) & 0xF).to(tl.float32)
        sc = tl.load(
            scale_ptr + row * stride_sr + grp_idx * stride_sg,
            mask=(grp_idx < num_groups) & mask_k,
            other=1.0,
        ).to(tl.float32)
        if HAS_ZP:
            zp = tl.load(
                zp_ptr + row * stride_zr + grp_idx * stride_zg,
                mask=(grp_idx < num_groups) & mask_k,
                other=8.0,
            ).to(tl.float32)
        else:
            zp = 8.0
        tl.store(
            out_ptr + row * stride_or + offs_k * stride_ok,
            (u4 - zp) * sc,
            mask=mask_k,
        )

    @triton.jit
    def _hy41_per_token_fp8_dequant_kernel(
        q_ptr,  # [rows, K] fp8_e4m3fn
        scale_ptr,  # [rows] fp32
        out_ptr,  # [rows, K] fp32
        K,
        stride_qr,
        stride_qk,
        stride_or,
        stride_ok,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        offs_k = blk * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        mask_k = offs_k < K
        q = tl.load(q_ptr + row * stride_qr + offs_k * stride_qk, mask=mask_k, other=0.0).to(
            tl.float32
        )
        sc = tl.load(scale_ptr + row).to(tl.float32)
        tl.store(out_ptr + row * stride_or + offs_k * stride_ok, q * sc, mask=mask_k)


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is unavailable for Hy4.1-flash INT4/FP8 dequant kernels.")


def hy41_block_fp8_128x128_dequant_triton(
    q_weight: Tensor,
    block_scales: Tensor,
    *,
    block_size: int = 128,
) -> Tensor:
    """Dequantize 128x128 block-scaled FP8 weight tensor into IEEE FP32."""
    _require_triton()
    q_c = q_weight.contiguous()
    s_c = block_scales.float().contiguous()
    M, N = q_c.shape
    out = torch.empty((M, N), device=q_c.device, dtype=torch.float32)
    if M == 0 or N == 0:
        return out
    grid = (triton.cdiv(M, _FP8_BM), triton.cdiv(N, _FP8_BN))
    _hy41_block_fp8_128x128_dequant_kernel[grid](
        q_c,
        s_c,
        out,
        M,
        N,
        s_c.shape[1],
        q_c.stride(0),
        q_c.stride(1),
        s_c.stride(0),
        s_c.stride(1),
        out.stride(0),
        out.stride(1),
        BM=_FP8_BM,
        BN=_FP8_BN,
        BLOCK_SIZE=int(block_size),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def hy41_group128_int4_unpack_dequant_triton(
    packed_int32: Tensor,
    group_scales: Tensor,
    zero_points: Tensor | None = None,
    *,
    group_size: int = 128,
) -> Tensor:
    """Unpack LSB-first ``compressed-tensors`` INT4 words and dequantize to FP32."""
    _require_triton()
    p_c = packed_int32.contiguous()
    s_c = group_scales.float().contiguous()
    has_zp = zero_points is not None
    z_c = zero_points.float().contiguous() if has_zp else s_c
    rows, packed_k = p_c.shape
    K = packed_k * 8
    out = torch.empty((rows, K), device=p_c.device, dtype=torch.float32)
    if rows == 0 or K == 0:
        return out
    grid = (rows, triton.cdiv(K, _INT4_BLOCK_K))
    _hy41_group128_int4_unpack_dequant_kernel[grid](
        p_c,
        s_c,
        z_c,
        out,
        K,
        s_c.shape[1],
        p_c.stride(0),
        p_c.stride(1),
        s_c.stride(0),
        s_c.stride(1),
        z_c.stride(0),
        z_c.stride(1),
        out.stride(0),
        out.stride(1),
        HAS_ZP=has_zp,
        GROUP_SIZE=int(group_size),
        BLOCK_K=_INT4_BLOCK_K,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def hy41_per_token_fp8_dequant_triton(q_act: Tensor, row_scales: Tensor) -> Tensor:
    """Dequantize per-token FP8 activations/rows into IEEE FP32."""
    _require_triton()
    q_c = q_act.contiguous()
    s_c = row_scales.float().contiguous()
    rows, K = q_c.shape
    out = torch.empty((rows, K), device=q_c.device, dtype=torch.float32)
    if rows == 0 or K == 0:
        return out
    grid = (rows, triton.cdiv(K, _TOK_BLOCK_K))
    _hy41_per_token_fp8_dequant_kernel[grid](
        q_c,
        s_c,
        out,
        K,
        q_c.stride(0),
        q_c.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_K=_TOK_BLOCK_K,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


__all__ = [
    "KERNEL_BLOCK_FP8_DEQUANT_ID",
    "KERNEL_GROUP128_INT4_DEQUANT_ID",
    "KERNEL_PER_TOKEN_FP8_DEQUANT_ID",
    "_TRITON_AVAILABLE",
    "hy41_block_fp8_128x128_dequant_triton",
    "hy41_group128_int4_unpack_dequant_triton",
    "hy41_per_token_fp8_dequant_triton",
]
