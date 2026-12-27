# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Reference FP32 contract and validation for Wan 2.1/2.2 token linears (RFC #1352 row 07).

Per the WS1 numerical precision standard (§3.1), ``wan_token_linear_reference_fp32``
consumes the same BF16 operand values (and BF16 or FP32 bias) as the candidate,
upcasts them to FP32, disables TF32 and autocast explicitly, evaluates
``F.linear(x_f, w_f, b_f)`` in FP32, and keeps the output in FP32 without rounding
back to BF16.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn.functional as F

ALLOWED_OUT_DTYPES = (torch.bfloat16, torch.float32)
ALLOWED_BIAS_DTYPES = (torch.bfloat16, torch.float32)


@contextmanager
def _strict_fp32_context() -> Iterator[None]:
    """Disable TF32 and CUDA autocast for WS1 FP32 reference evaluation."""
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.amp.autocast("cuda", enabled=False):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def validate_wan_token_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.dtype:
    """Validate shapes, dtypes, and devices for strict Wan token linear projections."""
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("x and weight must be torch.Tensor instances")
    if x.ndim < 2:
        raise ValueError(f"x must have at least 2 dimensions (..., K), got shape {tuple(x.shape)}")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D (N, K), got shape {tuple(weight.shape)}")
    if x.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"reduction dimension mismatch: x.shape[-1]={x.shape[-1]} vs "
            f"weight.shape[1]={weight.shape[1]}"
        )
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError(
            f"strict Wan token linear requires bfloat16 x and weight, "
            f"got x={x.dtype}, weight={weight.dtype}"
        )
    if x.device != weight.device:
        raise ValueError(
            f"x and weight must share a device, got x={x.device}, weight={weight.device}"
        )
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise TypeError(f"bias must be a torch.Tensor or None, got {type(bias).__name__}")
        if bias.ndim != 1 or bias.shape[0] != weight.shape[0]:
            raise ValueError(f"bias must have shape ({weight.shape[0]},), got {tuple(bias.shape)}")
        if bias.dtype not in ALLOWED_BIAS_DTYPES:
            raise TypeError(f"bias must be float32 or bfloat16, got {bias.dtype}")
        if bias.device != x.device:
            raise ValueError(f"bias must share device with x ({x.device}), got {bias.device}")
    resolved_out = torch.bfloat16 if out_dtype is None else out_dtype
    if resolved_out not in ALLOWED_OUT_DTYPES:
        raise TypeError(f"out_dtype must be one of {ALLOWED_OUT_DTYPES}, got {resolved_out}")
    return resolved_out


def wan_token_linear_reference_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate ``x @ weight.T + bias`` strictly in FP32 with TF32/autocast disabled."""
    validate_wan_token_linear(x, weight, bias, out_dtype=torch.float32)
    with _strict_fp32_context():
        x_f = x.float()
        w_f = weight.float()
        b_f = bias.float() if bias is not None else None
        return F.linear(x_f, w_f, b_f)


__all__ = [
    "ALLOWED_BIAS_DTYPES",
    "ALLOWED_OUT_DTYPES",
    "validate_wan_token_linear",
    "wan_token_linear_reference_fp32",
]
