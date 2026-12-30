# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic Triton kernels for Hy4.1-flash Unmerged LoRA (RFC #1408 item 19).

Uses pinned tile schedules (no autotuning, no split-K, no atomics,
``enable_fp_fusion=False``) and strict IEEE FP32 dot accumulation
(``input_precision="ieee"`` with operands widened to FP32 before launch so
Triton never lowers FP32 dot products to TF32 on SM100/SM120).

Every forward and input-gradient kernel is row-local over tokens ``T``, making
the unmerged LoRA delta and combined outputs batch- and permutation-invariant.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

CONTRACT = "hy41-unmerged-lora-triton-v1"
IEEE_MATMUL_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.unmerged_lora._hy41_lora_ieee_matmul_kernel"
)
EPILOGUE_ADD_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.unmerged_lora._hy41_lora_epilogue_add_kernel"
)


if _TRITON_AVAILABLE:

    @triton.jit
    def _hy41_lora_ieee_matmul_kernel(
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
        OUT_BF16: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        om = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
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
        out = acc.to(tl.bfloat16) if OUT_BF16 else acc
        tl.store(
            c_ptr + om[:, None] * stride_cm + on[None, :] * stride_cn,
            out,
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _hy41_lora_epilogue_add_kernel(
        base_ptr,
        delta_ptr,
        res_ptr,
        out_ptr,
        numel,
        scale,
        HAS_RESIDUAL: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        base_v = tl.load(base_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        delta_v = tl.load(delta_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        val = base_v + scale * delta_v
        if HAS_RESIDUAL:
            res_v = tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            val = val + res_v
        out = val.to(tl.bfloat16) if OUT_BF16 else val
        tl.store(out_ptr + offs, out, mask=mask)


_MAX_CUDA_GRID_Y = 65535


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is required for Hy4.1-flash unmerged LoRA kernels")


def lora_ieee_matmul(
    a: Tensor,
    b: Tensor,
    *,
    a_t: bool = False,
    b_t: bool = False,
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Deterministic pinned-tile IEEE FP32 matmul ``op(a) @ op(b)``."""
    _require_triton()
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"a and b must be 2-D, got {tuple(a.shape)} and {tuple(b.shape)}")
    if not (a.is_cuda and b.is_cuda):
        raise ValueError(f"a and b must be on CUDA, got {a.device} and {b.device}")
    if a.device != b.device:
        raise ValueError(f"a and b must be on the same CUDA device, got {a.device} vs {b.device}")
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"out_dtype must be bfloat16 or float32, got {out_dtype}")
    m_size, k_a = (a.shape[1], a.shape[0]) if a_t else (a.shape[0], a.shape[1])
    k_b, n_size = (b.shape[1], b.shape[0]) if b_t else (b.shape[0], b.shape[1])
    if k_a != k_b:
        raise ValueError(f"inner dim mismatch: {k_a} != {k_b}")
    block_m, block_n, block_k = 32, 64, 32
    grid_n = triton.cdiv(n_size, block_n)
    if grid_n > _MAX_CUDA_GRID_Y:
        raise ValueError(
            f"cdiv(n_size={n_size}, block_n={block_n})={grid_n} exceeds "
            f"CUDA gridDim.y limit ({_MAX_CUDA_GRID_Y})"
        )
    out = torch.empty((m_size, n_size), device=a.device, dtype=out_dtype)
    if m_size == 0 or n_size == 0:
        return out
    if k_a == 0:
        return out.zero_()
    a_f32 = a.to(torch.float32).contiguous()
    b_f32 = b.to(torch.float32).contiguous()
    if a_t:
        a_f32 = a_f32.t()
    if b_t:
        b_f32 = b_f32.t()
    grid = (triton.cdiv(m_size, block_m), grid_n)
    with torch.cuda.device(a.device):
        _hy41_lora_ieee_matmul_kernel[grid](
            a_f32,
            b_f32,
            out,
            m_size,
            n_size,
            k_a,
            a_f32.stride(0),
            a_f32.stride(1),
            b_f32.stride(0),
            b_f32.stride(1),
            out.stride(0),
            out.stride(1),
            OUT_BF16=(out_dtype == torch.bfloat16),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=2,
            enable_fp_fusion=False,
        )
    return out


def lora_epilogue_add(
    base_out: Tensor,
    delta_f32: Tensor,
    *,
    scale: float,
    residual: Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Single-cast FP32 epilogue ``out_dtype(FP32(base) + scale * delta [+ FP32(residual)])``."""
    _require_triton()
    if not (base_out.is_cuda and delta_f32.is_cuda):
        raise ValueError(
            f"base_out and delta_f32 must be on CUDA, got {base_out.device} and {delta_f32.device}"
        )
    if delta_f32.device != base_out.device:
        raise ValueError(f"delta_f32 must be on {base_out.device}, got {delta_f32.device}")
    if delta_f32.shape != base_out.shape:
        raise ValueError(
            f"delta_f32 shape {tuple(delta_f32.shape)} != base_out shape {tuple(base_out.shape)}"
        )
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"out_dtype must be bfloat16 or float32, got {out_dtype}")
    if residual is not None:
        if not residual.is_cuda or residual.device != base_out.device:
            raise ValueError(f"residual must be on {base_out.device}, got {residual.device}")
        if residual.shape != base_out.shape:
            raise ValueError(
                f"residual shape {tuple(residual.shape)} != base_out shape {tuple(base_out.shape)}"
            )
    base_c = base_out.contiguous()
    delta_c = delta_f32.to(torch.float32).contiguous()
    out = torch.empty(base_c.shape, device=base_c.device, dtype=out_dtype)
    numel = base_c.numel()
    if numel == 0:
        return out
    has_res = residual is not None
    res_c = residual.contiguous() if has_res else torch.empty(1, device=base_c.device)
    block = 1024
    with torch.cuda.device(base_c.device):
        _hy41_lora_epilogue_add_kernel[(triton.cdiv(numel, block),)](
            base_c,
            delta_c,
            res_c,
            out,
            numel,
            float(scale),
            HAS_RESIDUAL=has_res,
            OUT_BF16=(out_dtype == torch.bfloat16),
            BLOCK=block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


__all__ = [
    "CONTRACT",
    "EPILOGUE_ADD_KERNEL_ID",
    "IEEE_MATMUL_KERNEL_ID",
    "_TRITON_AVAILABLE",
    "lora_epilogue_add",
    "lora_ieee_matmul",
]
