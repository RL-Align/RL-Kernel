# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic Triton kernels for MAGI-2 482B LoRA merge (RFC #1654 row 17).

Every output element is computed independently in pure IEEE FP32 (no TF32, no
atomics, no split-K, no global determinism flag):
- Forward: ``out[e, n, k] = cast_once(W[e, n, k] + scale * sum_{r=0..R-1} B[e, n, r] * A[e, r, k])``.
  Because each ``(e, n_tile, k_tile)`` is independent, merging experts one call
  at a time or across a full stack produces exact identical raw bytes.
- Backward: ``dB[e, n, r] = scale * sum_k dW[e, n, k] * A[e, r, k]`` and
  ``dA[e, r, k] = scale * sum_n B[e, n, r] * dW[e, n, k]`` in fixed ascending
  tile order, returning FP32 gradients.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_FWD_BN = 32
_FWD_BK = 64
_BWD_BLOCK = 64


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
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    out_fp32: tl.constexpr,
):
    pid_e = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_n = pid_n * block_n + tl.arange(0, block_n)
    offs_k = pid_k * block_k + tl.arange(0, block_k)
    mask_n = offs_n < n_dim
    mask_k = offs_k < k_dim
    mask_nk = mask_n[:, None] & mask_k[None, :]

    w_base = w_ptr + pid_e * stride_we
    a_base = a_ptr + pid_e * stride_ae
    b_base = b_ptr + pid_e * stride_be
    o_base = out_ptr + pid_e * stride_oe

    acc = tl.zeros((block_n, block_k), dtype=tl.float32)
    for r in tl.static_range(0, r_dim):
        b_col = tl.load(b_base + offs_n * stride_bn + r * stride_br, mask=mask_n, other=0.0).to(
            tl.float32
        )
        a_row = tl.load(a_base + r * stride_ar + offs_k * stride_ak, mask=mask_k, other=0.0).to(
            tl.float32
        )
        acc = acc + b_col[:, None] * a_row[None, :]

    w_tile = tl.load(
        w_base + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
        mask=mask_nk,
        other=0.0,
    ).to(tl.float32)
    merged = w_tile + scale * acc

    out_ptrs = o_base + offs_n[:, None] * stride_on + offs_k[None, :] * stride_ok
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
    block_k: tl.constexpr,
):
    """Deterministic ascending-K FP32 reduction: dB[e, n, r] = s * sum_k dW[e, n, k] * A[e, r, k]."""
    pid_e = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_r = tl.program_id(2)
    if pid_n >= n_dim or pid_r >= r_dim:
        return

    dw_row_base = dw_ptr + pid_e * stride_dwe + pid_n * stride_dwn
    a_row_base = a_ptr + pid_e * stride_ae + pid_r * stride_ar

    acc = tl.zeros((block_k,), dtype=tl.float32)
    k_start = 0
    while k_start < k_dim:
        offs_k = k_start + tl.arange(0, block_k)
        mask_k = offs_k < k_dim
        dw_v = tl.load(dw_row_base + offs_k * stride_dwk, mask=mask_k, other=0.0).to(tl.float32)
        a_v = tl.load(a_row_base + offs_k * stride_ak, mask=mask_k, other=0.0).to(tl.float32)
        acc = acc + dw_v * a_v
        k_start += block_k

    total = tl.sum(acc, axis=0)
    tl.store(db_ptr + pid_e * stride_dbe + pid_n * stride_dbn + pid_r * stride_dbr, scale * total)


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
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    """Deterministic ascending-N FP32 reduction: dA[e, r, k] = s * sum_n B[e, n, r] * dW[e, n, k]."""
    pid_e = tl.program_id(0)
    pid_r = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_k = pid_k * block_k + tl.arange(0, block_k)
    mask_k = offs_k < k_dim

    dw_base = dw_ptr + pid_e * stride_dwe
    b_col_base = b_ptr + pid_e * stride_be + pid_r * stride_br

    acc = tl.zeros((block_k,), dtype=tl.float32)
    n_start = 0
    while n_start < n_dim:
        offs_n = n_start + tl.arange(0, block_n)
        mask_n = offs_n < n_dim
        mask_nk = mask_n[:, None] & mask_k[None, :]
        b_v = tl.load(b_col_base + offs_n * stride_bn, mask=mask_n, other=0.0).to(tl.float32)
        dw_v = tl.load(
            dw_base + offs_n[:, None] * stride_dwn + offs_k[None, :] * stride_dwk,
            mask=mask_nk,
            other=0.0,
        ).to(tl.float32)
        acc = acc + tl.sum(b_v[:, None] * dw_v, axis=0)
        n_start += block_n

    tl.store(
        da_ptr + pid_e * stride_dae + pid_r * stride_dar + offs_k * stride_dak,
        scale * acc,
        mask=mask_k,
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
        block_n=_FWD_BN,
        block_k=_FWD_BK,
        out_fp32=(out_dtype == torch.float32),
        num_warps=4,
    )
    return out


def triton_magi2_lora_merge_bwd_db(
    dw_3d: torch.Tensor,
    lora_a_3d: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Compute ``dB`` strictly in FP32 with ascending K-tile reduction."""
    e, n, k = int(dw_3d.shape[0]), int(dw_3d.shape[1]), int(dw_3d.shape[2])
    r = int(lora_a_3d.shape[1])
    db = torch.empty((e, n, r), device=dw_3d.device, dtype=torch.float32)
    grid = (e, n, r)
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
        block_k=_BWD_BLOCK,
        num_warps=4,
    )
    return db


def triton_magi2_lora_merge_bwd_da(
    dw_3d: torch.Tensor,
    lora_b_3d: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Compute ``dA`` strictly in FP32 with ascending N-tile reduction."""
    e, n, k = int(dw_3d.shape[0]), int(dw_3d.shape[1]), int(dw_3d.shape[2])
    r = int(lora_b_3d.shape[2])
    da = torch.empty((e, r, k), device=dw_3d.device, dtype=torch.float32)
    grid = (e, r, triton.cdiv(k, _BWD_BLOCK))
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
        block_n=16,
        block_k=_BWD_BLOCK,
        num_warps=4,
    )
    return da


__all__ = [
    "triton_magi2_lora_merge_bwd_da",
    "triton_magi2_lora_merge_bwd_db",
    "triton_magi2_lora_merge_fwd",
]
