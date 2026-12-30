# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Reference FP32 contracts and validation for Wan unmerged LoRA linear (RFC #1352 row 13).

Contract ``wan-lora-linear-v1`` summation order and rounding points (for rows 18/19):
- ``gemm="fast"`` linear and fused QKV:
  ``y = round((x W^T + scale * ((x A^T) B^T)) + bias)`` in FP32 with a single
  cast to ``out_dtype`` (BF16 default, or FP32). Both ``quack.gemm_add`` and
  misaligned / forced-Triton fallbacks use this order.
- FFN up and ``gemm="ieee"`` paths:
  ``(x W^T + bias) + delta`` in FP32 (before tanh-GELU for FFN up) with a
  single cast to ``out_dtype``.
- Two explicit BF16 rounding points:
  1. FP32 LoRA factors ``A`` / ``B`` are rounded once to BF16 before forward
     and backward (parameter grads remain unrounded in the caller's dtype).
  2. In ``gemm="fast"``, ``x @ A^T`` is rounded once to BF16 before multiplying
     by ``B^T`` (and in backward, ``scale * (d_pre @ B)`` is rounded once to
     BF16 before ``d_a`` and ``lora_dx``). ``gemm="ieee"`` skips both.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_ALLOWED_LORA_DTYPES = (torch.bfloat16, torch.float32)
_ALLOWED_OUT_DTYPES = (torch.bfloat16, torch.float32)


def validate_wan_lora_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float | int,
    bias: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[int, int, int, int, torch.dtype]:
    """Validate unmerged Wan LoRA linear inputs.

    Returns ``(M, K, N, rank, resolved_out_dtype)``.
    """
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise TypeError(f"scale must be a finite float, got {scale!r}")
    if not math.isfinite(float(scale)):
        raise ValueError(f"scale must be finite, got {scale!r}")
    if x.ndim not in (2, 3):
        raise ValueError(f"x must be 2-D or 3-D (..., K), got {tuple(x.shape)}")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2-D (N, K), got {tuple(weight.shape)}")
    if lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError(
            f"lora_a and lora_b must be 2-D, got {tuple(lora_a.shape)} and {tuple(lora_b.shape)}"
        )
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError(
            f"Wan LoRA linear requires bfloat16 x and weight, got {x.dtype} and {weight.dtype}"
        )
    if lora_a.dtype not in _ALLOWED_LORA_DTYPES or lora_b.dtype not in _ALLOWED_LORA_DTYPES:
        raise TypeError(
            "lora_a and lora_b must be bfloat16 or float32, "
            f"got {lora_a.dtype} and {lora_b.dtype}"
        )
    resolved_out = torch.bfloat16 if out_dtype is None else out_dtype
    if resolved_out not in _ALLOWED_OUT_DTYPES:
        raise TypeError(f"out_dtype must be bfloat16 or float32, got {resolved_out}")
    if x.device != weight.device or x.device != lora_a.device or x.device != lora_b.device:
        raise ValueError("x, weight, lora_a, and lora_b must share a device")

    k = int(x.shape[-1])
    m = int(x.numel() // k) if k > 0 else 0
    n, wk = int(weight.shape[0]), int(weight.shape[1])
    rank_a, ak = int(lora_a.shape[0]), int(lora_a.shape[1])
    bn, rank_b = int(lora_b.shape[0]), int(lora_b.shape[1])
    if wk != k:
        raise ValueError(f"weight input dim ({wk}) does not match x last dim ({k})")
    if ak != k:
        raise ValueError(f"lora_a input dim ({ak}) does not match x last dim ({k})")
    if bn != n:
        raise ValueError(f"lora_b output dim ({bn}) does not match weight output dim ({n})")
    if rank_a != rank_b or rank_a < 1:
        raise ValueError(f"lora_a/lora_b ranks must match and be >= 1, got {rank_a} and {rank_b}")

    if bias is not None:
        if bias.ndim != 1 or int(bias.shape[0]) != n:
            raise ValueError(f"bias must have shape ({n},), got {tuple(bias.shape)}")
        if bias.dtype not in _ALLOWED_LORA_DTYPES:
            raise TypeError(f"bias must be bfloat16 or float32, got {bias.dtype}")
        if bias.device != x.device:
            raise ValueError("bias must share device with x")

    return m, k, n, rank_a, resolved_out


def wan_lora_linear_reference_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float | int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure FP32 (no-TF32) reference for ``x @ W^T + bias + scale * ((x @ A^T) @ B^T)``."""
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        xf = x.float()
        wf = weight.float()
        bf = bias.float() if bias is not None else None
        base = F.linear(xf, wf, bf)
        z = F.linear(xf, lora_a.float())
        delta = F.linear(z, lora_b.float())
        return base + float(scale) * delta
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def wan_lora_ffn_up_gelu_reference_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float | int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure FP32 (no-TF32) reference for LoRA linear followed by tanh-approximate GELU."""
    pre = wan_lora_linear_reference_fp32(x, weight, lora_a, lora_b, scale, bias)
    return F.gelu(pre, approximate="tanh")


__all__ = [
    "validate_wan_lora_linear",
    "wan_lora_ffn_up_gelu_reference_fp32",
    "wan_lora_linear_reference_fp32",
]
