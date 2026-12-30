# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic Triton kernels for MAGI-2 482B LoRA merge (RFC #1654 row 17).

Every output element is computed independently in pure IEEE FP32 (no TF32, no
atomics, no split-K, no global determinism flag):
- Forward: ``out[e, n, k] = cast_once(W[e, n, k] + scale * sum_{r=0..R-1} B[e, n, r] * A[e, r, k])``
  using tiled ``tl.dot(..., input_precision="ieee")``. Because each
  ``(e, n_tile, k_tile)`` is independent, merging experts one call at a time or
  across a full stack produces exact identical raw bytes.
- Backward: ``dB[e, n, r] = scale * sum_k dW[e, n, k] * A[e, r, k]`` and
  ``dA[e, r, k] = scale * sum_n B[e, n, r] * dW[e, n, k]`` computed with tiled
  ``tl.dot(..., input_precision="ieee")`` in fixed ascending tile order so each
  tile of ``dW`` is read once across all ranks, returning FP32 gradients.
- All expert/row/col/rank stride offsets use ``tl.int64`` arithmetic so large
  stacked expert tensors (``E * N * K > INT32_MAX``) never overflow int32.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_FWD_BN = 64
_FWD_BK = 64
_FWD_WARPS = 4

_BWD_DB_BN = 256
_BWD_DB_BK = 32
_BWD_DB_WARPS = 2

_BWD_DA_BN = 32
_BWD_DA_BK = 128
_BWD_DA_WARPS = 4


@triton.jit
def _lora_merge_fwd_kernel(
    w_ptr,
    a_ptr,
    b_ptr,
    out_ptr,
    n_dim,
    k_dim,
    stride_we,
    stride_wn,
    stride_wk,
    stride_ae,
    stride_ar,
    stride_ak,
    stride_be,
    stride_bn,
    stride_br,
    stride_oe,
    stride_on,
    stride_ok,
    scale,
    r_dim: tl.constexpr,
    r_pad: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    out_fp32: tl.constexpr,
):
    pid_e = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    pid_k = tl.program_id(2).to(tl.int64)

    offs_n = pid_n * block_n + tl.arange(0, block_n)
    offs_k = pid_k * block_k + tl.arange(0, block_k)
    offs_r = tl.arange(0, r_pad)
    mask_n = offs_n < n_dim
    mask_k = offs_k < k_dim
    mask_r = offs_r < r_dim
    mask_nk = mask_n[:, None] & mask_k[None, :]

    offs_n_i64 = offs_n.to(tl.int64)
    offs_k_i64 = offs_k.to(tl.int64)
    offs_r_i64 = offs_r.to(tl.int64)

    w_base = w_ptr + pid_e * stride_we
    a_base = a_ptr + pid_e * stride_ae
    b_base = b_ptr + pid_e * stride_be
    o_base = out_ptr + pid_e * stride_oe

    b_tile = tl.load(
        b_base + offs_n_i64[:, None] * stride_bn + offs_r_i64[None, :] * stride_br,
        mask=mask_n[:, None] & mask_r[None, :],
        other=0.0,
    ).to(tl.float32)
    a_tile = tl.load(
        a_base + offs_r_i64[:, None] * stride_ar + offs_k_i64[None, :] * stride_ak,
        mask=mask_r[:, None] & mask_k[None, :],
        other=0.0,
    ).to(tl.float32)
    acc = tl.dot(b_tile, a_tile, input_precision="ieee")

    w_tile = tl.load(
        w_base + offs_n_i64[:, None] * stride_wn + offs_k_i64[None, :] * stride_wk,
        mask=mask_nk,
        other=0.0,
    ).to(tl.float32)
    merged = w_tile + scale * acc

    out_ptrs = o_base + offs_n_i64[:, None] * stride_on + offs_k_i64[None, :] * stride_ok
    if out_fp32:
        tl.store(out_ptrs, merged, mask=mask_nk)
    else:
        tl.store(out_ptrs, merged.to(tl.bfloat16), mask=mask_nk)


@triton.jit
def _lora_merge_bwd_db_kernel(
    dw_ptr,
    a_ptr,
    db_ptr,
    n_dim,
    k_dim,
    stride_dwe,
    stride_dwn,
    stride_dwk,
    stride_ae,
    stride_ar,
    stride_ak,
    stride_dbe,
    stride_dbn,
    stride_dbr,
    scale,
    r_dim: tl.constexpr,
    r_pad: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    """Ascending-K tiled IEEE FP32 reduction: dB = s * dW @ A^T (reads dW once)."""
    pid_e = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)

    offs_n = pid_n * block_n + tl.arange(0, block_n)
    offs_r = tl.arange(0, r_pad)
    mask_n = offs_n < n_dim
    mask_r = offs_r < r_dim

    offs_n_i64 = offs_n.to(tl.int64)
    offs_r_i64 = offs_r.to(tl.int64)

    dw_base = dw_ptr + pid_e * stride_dwe
    a_base = a_ptr + pid_e * stride_ae
    db_base = db_ptr + pid_e * stride_dbe

    acc = tl.zeros((block_n, r_pad), dtype=tl.float32)
    k_start = 0
    while k_start < k_dim:
        offs_k = k_start + tl.arange(0, block_k)
        mask_k = offs_k < k_dim
        offs_k_i64 = offs_k.to(tl.int64)
        dw_tile = tl.load(
            dw_base + offs_n_i64[:, None] * stride_dwn + offs_k_i64[None, :] * stride_dwk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        a_tile = tl.load(
            a_base + offs_r_i64[:, None] * stride_ar + offs_k_i64[None, :] * stride_ak,
            mask=mask_r[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.dot(dw_tile, tl.trans(a_tile), acc=acc, input_precision="ieee")
        k_start += block_k

    tl.store(
        db_base + offs_n_i64[:, None] * stride_dbn + offs_r_i64[None, :] * stride_dbr,
        scale * acc,
        mask=mask_n[:, None] & mask_r[None, :],
    )


@triton.jit
def _lora_merge_bwd_da_kernel(
    dw_ptr,
    b_ptr,
    da_ptr,
    n_dim,
    k_dim,
    stride_dwe,
    stride_dwn,
    stride_dwk,
    stride_be,
    stride_bn,
    stride_br,
    stride_dae,
    stride_dar,
    stride_dak,
    scale,
    r_dim: tl.constexpr,
    r_pad: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    """Ascending-N tiled IEEE FP32 reduction: dA = s * B^T @ dW (reads dW once)."""
    pid_e = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)

    offs_r = tl.arange(0, r_pad)
    offs_k = pid_k * block_k + tl.arange(0, block_k)
    mask_r = offs_r < r_dim
    mask_k = offs_k < k_dim

    offs_r_i64 = offs_r.to(tl.int64)
    offs_k_i64 = offs_k.to(tl.int64)

    dw_base = dw_ptr + pid_e * stride_dwe
    b_base = b_ptr + pid_e * stride_be
    da_base = da_ptr + pid_e * stride_dae

    acc = tl.zeros((r_pad, block_k), dtype=tl.float32)
    n_start = 0
    while n_start < n_dim:
        offs_n = n_start + tl.arange(0, block_n)
        mask_n = offs_n < n_dim
        offs_n_i64 = offs_n.to(tl.int64)
        b_tile = tl.load(
            b_base + offs_n_i64[:, None] * stride_bn + offs_r_i64[None, :] * stride_br,
            mask=mask_n[:, None] & mask_r[None, :],
            other=0.0,
        ).to(tl.float32)
        dw_tile = tl.load(
            dw_base + offs_n_i64[:, None] * stride_dwn + offs_k_i64[None, :] * stride_dwk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.dot(tl.trans(b_tile), dw_tile, acc=acc, input_precision="ieee")
        n_start += block_n

    tl.store(
        da_base + offs_r_i64[:, None] * stride_dar + offs_k_i64[None, :] * stride_dak,
        scale * acc,
        mask=mask_r[:, None] & mask_k[None, :],
    )


def triton_magi2_lora_merge_fwd(
    weight_3d: torch.Tensor,
    lora_a_3d: torch.Tensor,
    lora_b_3d: torch.Tensor,
    scale: float,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Launch deterministic 3D LoRA merge forward kernel on ``(E, N, K)`` tensors."""
    e, n, k = int(weight_3d.shape[0]), int(weight_3d.shape[1]), int(weight_3d.shape[2])
    r = int(lora_a_3d.shape[1])
    r_pad = 16 if r < 16 else r
    out = torch.empty((e, n, k), device=weight_3d.device, dtype=out_dtype)
    grid = (e, triton.cdiv(n, _FWD_BN), triton.cdiv(k, _FWD_BK))
    _lora_merge_fwd_kernel[grid](
        weight_3d,
        lora_a_3d,
        lora_b_3d,
        out,
        n,
        k,
        weight_3d.stride(0),
        weight_3d.stride(1),
        weight_3d.stride(2),
        lora_a_3d.stride(0),
        lora_a_3d.stride(1),
        lora_a_3d.stride(2),
        lora_b_3d.stride(0),
        lora_b_3d.stride(1),
        lora_b_3d.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        float(scale),
        r_dim=r,
        r_pad=r_pad,
        block_n=_FWD_BN,
        block_k=_FWD_BK,
        out_fp32=(out_dtype == torch.float32),
        num_warps=_FWD_WARPS,
    )
    return out


def triton_magi2_lora_merge_bwd_db(
    dw_3d: torch.Tensor,
    lora_a_3d: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Compute ``dB`` strictly in FP32 with tiled ascending K-tile reduction."""
    e, n, k = int(dw_3d.shape[0]), int(dw_3d.shape[1]), int(dw_3d.shape[2])
    r = int(lora_a_3d.shape[1])
    r_pad = 16 if r < 16 else r
    db = torch.empty((e, n, r), device=dw_3d.device, dtype=torch.float32)
    grid = (e, triton.cdiv(n, _BWD_DB_BN))
    _lora_merge_bwd_db_kernel[grid](
        dw_3d,
        lora_a_3d,
        db,
        n,
        k,
        dw_3d.stride(0),
        dw_3d.stride(1),
        dw_3d.stride(2),
        lora_a_3d.stride(0),
        lora_a_3d.stride(1),
        lora_a_3d.stride(2),
        db.stride(0),
        db.stride(1),
        db.stride(2),
        float(scale),
        r_dim=r,
        r_pad=r_pad,
        block_n=_BWD_DB_BN,
        block_k=_BWD_DB_BK,
        num_warps=_BWD_DB_WARPS,
    )
    return db


def triton_magi2_lora_merge_bwd_da(
    dw_3d: torch.Tensor,
    lora_b_3d: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Compute ``dA`` strictly in FP32 with tiled ascending N-tile reduction."""
    e, n, k = int(dw_3d.shape[0]), int(dw_3d.shape[1]), int(dw_3d.shape[2])
    r = int(lora_b_3d.shape[2])
    r_pad = 16 if r < 16 else r
    da = torch.empty((e, r, k), device=dw_3d.device, dtype=torch.float32)
    grid = (e, triton.cdiv(k, _BWD_DA_BK))
    _lora_merge_bwd_da_kernel[grid](
        dw_3d,
        lora_b_3d,
        da,
        n,
        k,
        dw_3d.stride(0),
        dw_3d.stride(1),
        dw_3d.stride(2),
        lora_b_3d.stride(0),
        lora_b_3d.stride(1),
        lora_b_3d.stride(2),
        da.stride(0),
        da.stride(1),
        da.stride(2),
        float(scale),
        r_dim=r,
        r_pad=r_pad,
        block_n=_BWD_DA_BN,
        block_k=_BWD_DA_BK,
        num_warps=_BWD_DA_WARPS,
    )
    return da


__all__ = [
    "triton_magi2_lora_merge_bwd_da",
    "triton_magi2_lora_merge_bwd_db",
    "triton_magi2_lora_merge_fwd",
]
