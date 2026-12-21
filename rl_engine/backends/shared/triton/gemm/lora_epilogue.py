# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fused dense-LoRA forward epilogue: ``y = bf16(base + scale * h @ B^T)``.

The B-projection and the additive base are folded into one deterministic epilogue so the full
``[T, out]`` FP32 delta tensor and a separate add pass are never materialized. Only the forward
B-projection is fused; the A-projection ``h = x @ A^T`` and the backward path
(``dh @ A`` on the existing GEMM + add) are unchanged. A/B on the target GPU shows the fused
forward is 2-3.7x faster with ~8x less peak memory, while a naive fused ``dx`` epilogue loses to
the compute-bound cuBLAS ``dh @ A``; hence forward-only.

Determinism: each output element depends only on its own row and a fixed ascending ``R``-order
FP32 sum, so results are row/batch-invariant and run-to-run deterministic. Operands are upcast to
FP32 and use ``input_precision="ieee"`` (the SM12x-validated deterministic dot), so the
accumulation is true FP32, not TF32. The final epilogue uses separate round-to-nearest FP32
multiply and add (``mul.rn`` / ``add.rn`` via inline PTX) so it cannot contract into an FMA and
matches the documented two FP32 rounding steps.

This is CUDA-only Triton, and only on SM12x (the arch the FP32-``ieee`` dot is validated on).
Eligibility rejects HIP/CPU, non-SM12x devices, oversized grids, and non-importable Triton, so
imports succeed and unsupported calls return ``None`` (callers fall back).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - triton is present in supported installs
    _TRITON_AVAILABLE = False

_MAX_RANK = 256


if _TRITON_AVAILABLE:

    @triton.jit
    def _mul_rn_f32(a, b):
        # Explicit PTX rounding: LLVM may otherwise contract ``base + scale * acc`` into an FMA,
        # while this profile (like ``dsv4-lora-v1``) requires separately rounded FP32 mul then add.
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _add_rn_f32(a, b):
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _lora_apply_kernel(
        Y_ptr,
        base_ptr,
        h_ptr,
        b_ptr,
        M,
        N,
        R,
        scale,
        stride_bm,
        stride_bn,
        stride_hm,
        stride_hr,
        stride_bn_r,
        stride_br,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        # int64 row/column indices so address products do not overflow int32 for large T*N.
        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for r0 in range(0, tl.cdiv(R, BLOCK_R)):
            offs_r = r0 * BLOCK_R + tl.arange(0, BLOCK_R)
            mask_r = offs_r < R
            hh = tl.load(
                h_ptr + offs_m[:, None] * stride_hm + offs_r[None, :] * stride_hr,
                mask=mask_m[:, None] & mask_r[None, :],
                other=0.0,
            ).to(tl.float32)
            bb = tl.load(
                b_ptr + offs_n[:, None] * stride_bn_r + offs_r[None, :] * stride_br,
                mask=mask_n[:, None] & mask_r[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = tl.dot(hh, tl.trans(bb), acc, input_precision="ieee", out_dtype=tl.float32)

        base = tl.load(
            base_ptr + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        prod = _mul_rn_f32(acc, scale)
        out = _add_rn_f32(base, prod)
        tl.store(
            Y_ptr + offs_m[:, None] * N + offs_n[None, :],
            out.to(Y_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )


def _eligible(base, h, b) -> bool:
    if not (_TRITON_AVAILABLE and torch.cuda.is_available() and torch.version.hip is None):
        return False
    if base.dim() != 2 or h.dim() != 2 or b.dim() != 2:
        return False
    if not (base.is_cuda and h.is_cuda and b.is_cuda):
        return False
    if base.device != h.device or base.device != b.device:
        return False
    if base.dtype not in (torch.bfloat16, torch.float32):
        return False
    if h.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return False
    if not (h.is_contiguous() and b.is_contiguous()):
        return False
    t, n = base.shape
    if h.shape[0] != t or b.shape[0] != n or h.shape[1] != b.shape[1]:
        return False
    # The FP32 `input_precision="ieee"` dot is only validated on SM12x (the target arch); off
    # SM12x fall back rather than run an unvalidated determinism contract.
    if torch.cuda.get_device_capability(base.device)[0] != 12:
        return False
    # CUDA grid-y is limited to 65535 blocks; keep ordinary widths eligible.
    if triton.cdiv(n, 64) > 65535:
        return False
    r = h.shape[1]
    return 0 <= r <= _MAX_RANK


def fused_lora_apply(base, h, b, scale):
    """``y = bf16(base + scale * h @ B^T)``; returns ``None`` when not eligible.

    base ``[T, N]`` (bf16/fp32), h ``[T, R]`` bf16, b ``[N, R]`` bf16.
    """
    if not _eligible(base, h, b):
        return None
    t, n = base.shape
    y = torch.empty((t, n), dtype=torch.bfloat16, device=base.device)
    if t == 0 or n == 0:
        return y
    r = h.shape[1]
    grid = (triton.cdiv(t, 64), triton.cdiv(n, 64))
    # Scope the launch to the tensor's device: Triton launches on the current CUDA device/stream.
    with torch.cuda.device(base.device):
        _lora_apply_kernel[grid](
            y,
            base,
            h,
            b,
            t,
            n,
            r,
            float(scale),
            base.stride(0),
            base.stride(1),
            h.stride(0),
            h.stride(1),
            b.stride(0),
            b.stride(1),
            BLOCK_M=64,
            BLOCK_N=64,
            BLOCK_R=64,
            num_warps=4,
            num_stages=2,
        )
    return y
