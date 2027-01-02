# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Reference FP64 contract and validation for MAGI-2 482B LoRA merge (RFC #1654 row 17).

Contract ``magi2-lora-merge-v1``:
- Single merge function ``W + s * (B @ A)`` computed in FP32 and rounded **once**
  to BF16 (or returned in FP32 for pre-rounding inspection per RFC #1654 §3).
- Supports both 2D linear weights ``(N, K)`` with ``A (R, K)``, ``B (N, R)`` and
  3D stacked expert weights ``(E, N, K)`` with ``A (E, R, K)``, ``B (E, N, R)``.
- Supported ranks: ``8``, ``16``, ``32``.
- ``lora_a`` and ``lora_b`` must share one explicitly declared ``factor_dtype``
  (``torch.float32`` or ``torch.bfloat16``), identical in forward and sync.
- Backward computes ``dA`` and ``dB`` from ``dW`` in FP32 (no BF16 intermediate
  rounding). Autograd returns factor gradients in each input factor's dtype
  (FP32 for FP32 factors, BF16 for BF16 factors), while
  ``magi2_lora_merge_backward_fp32`` returns unrounded FP32 gradients for both.
"""

from __future__ import annotations

import math

import torch

CONTRACT = "magi2-lora-merge-v1"
SUPPORTED_RANKS = (8, 16, 32)
ALLOWED_FACTOR_DTYPES = (torch.float32, torch.bfloat16)
ALLOWED_OUT_DTYPES = (torch.bfloat16, torch.float32)


def validate_magi2_lora_merge(
    weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float | int,
    *,
    factor_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[bool, int, int, int, int]:
    """Validate MAGI-2 482B LoRA merge inputs and return ``(is_batched, E, N, K, R)``."""
    mod = "magi2_lora_merge"
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale):
        raise ValueError(f"{mod}: scale must be a finite float/int, got {scale!r}")
    if factor_dtype not in ALLOWED_FACTOR_DTYPES:
        raise ValueError(
            f"{mod}: factor_dtype must be one of {ALLOWED_FACTOR_DTYPES}, got {factor_dtype}"
        )
    if out_dtype not in ALLOWED_OUT_DTYPES:
        raise ValueError(f"{mod}: out_dtype must be one of {ALLOWED_OUT_DTYPES}, got {out_dtype}")
    if weight.dtype != torch.bfloat16:
        raise ValueError(f"{mod}: base weight must have dtype bfloat16, got {weight.dtype}")
    if lora_a.dtype != factor_dtype:
        raise ValueError(
            f"{mod}: lora_a dtype {lora_a.dtype} does not match declared "
            f"factor_dtype {factor_dtype}"
        )
    if lora_b.dtype != factor_dtype:
        raise ValueError(
            f"{mod}: lora_b dtype {lora_b.dtype} does not match declared "
            f"factor_dtype {factor_dtype}"
        )
    if lora_a.device != weight.device or lora_b.device != weight.device:
        raise ValueError(
            f"{mod}: weight, lora_a, and lora_b must share device; got "
            f"{weight.device}, {lora_a.device}, {lora_b.device}"
        )
    if weight.ndim == 2:
        if lora_a.ndim != 2 or lora_b.ndim != 2:
            raise ValueError(
                f"{mod}: 2D linear weight requires 2D lora_a and lora_b; got "
                f"weight={tuple(weight.shape)}, lora_a={tuple(lora_a.shape)}, "
                f"lora_b={tuple(lora_b.shape)}"
            )
        n, k = int(weight.shape[0]), int(weight.shape[1])
        r_a, k_a = int(lora_a.shape[0]), int(lora_a.shape[1])
        n_b, r_b = int(lora_b.shape[0]), int(lora_b.shape[1])
        e = 1
        is_batched = False
    elif weight.ndim == 3:
        if lora_a.ndim != 3 or lora_b.ndim != 3:
            raise ValueError(
                f"{mod}: 3D expert weight requires 3D lora_a and lora_b; got "
                f"weight={tuple(weight.shape)}, lora_a={tuple(lora_a.shape)}, "
                f"lora_b={tuple(lora_b.shape)}"
            )
        e, n, k = int(weight.shape[0]), int(weight.shape[1]), int(weight.shape[2])
        e_a, r_a, k_a = int(lora_a.shape[0]), int(lora_a.shape[1]), int(lora_a.shape[2])
        e_b, n_b, r_b = int(lora_b.shape[0]), int(lora_b.shape[1]), int(lora_b.shape[2])
        if e_a != e or e_b != e:
            raise ValueError(
                f"{mod}: expert count mismatch: weight={e}, lora_a={e_a}, lora_b={e_b}"
            )
        is_batched = True
    else:
        raise ValueError(
            f"{mod}: weight must be 2D (N, K) or 3D (E, N, K), got shape {tuple(weight.shape)}"
        )

    if e <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"{mod}: dimensions must be positive, got (E={e}, N={n}, K={k})")
    if r_a != r_b:
        raise ValueError(f"{mod}: rank mismatch between lora_a ({r_a}) and lora_b ({r_b})")
    if r_a not in SUPPORTED_RANKS:
        raise ValueError(
            f"{mod}: unsupported LoRA rank {r_a}; supported ranks are {SUPPORTED_RANKS}"
        )
    if k_a != k:
        raise ValueError(f"{mod}: lora_a K dim ({k_a}) != weight K dim ({k})")
    if n_b != n:
        raise ValueError(f"{mod}: lora_b N dim ({n_b}) != weight N dim ({n})")
    return is_batched, e, n, k, r_a


def magi2_lora_merge_reference_fp64(
    weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float | int,
    *,
    factor_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """FP64 oracle for ``W + s * (B @ A)`` with single rounding to ``out_dtype``."""
    is_batched, _, _, _, _ = validate_magi2_lora_merge(
        weight, lora_a, lora_b, scale, factor_dtype=factor_dtype, out_dtype=out_dtype
    )
    w_d = weight.double()
    a_d = lora_a.to(factor_dtype).double()
    b_d = lora_b.to(factor_dtype).double()
    if is_batched:
        merged = w_d + float(scale) * torch.bmm(b_d, a_d)
    else:
        merged = w_d + float(scale) * torch.matmul(b_d, a_d)
    return merged.to(out_dtype)


__all__ = [
    "ALLOWED_FACTOR_DTYPES",
    "ALLOWED_OUT_DTYPES",
    "CONTRACT",
    "SUPPORTED_RANKS",
    "magi2_lora_merge_reference_fp64",
    "validate_magi2_lora_merge",
]
