# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Reference contracts for Wan 2.1/2.2 FFN up + tanh GELU (RFC #1352 row 08).

Prior art:
- ``#541`` (``@luoyueyuguang``, commit ``4e51cd05``): fused ``mlp_up_gemm_gelu``.
- ``#1364`` (``@daii-0818``, commit ``ab2bd52f``): Wan token linear reference style.

Per the WS1 numerical precision standard (§3.1), references consume the same
BF16 operand values, upcast them to FP64 (with TF32 and CUDA autocast disabled),
evaluate ``F.linear(x, w, b)`` followed by tanh-approximate GELU, and keep the
result unrounded so both BF16 and pre-rounding FP32 candidate outputs can be
checked against the same golden.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn.functional as F

ALLOWED_INPUT_DTYPES = (torch.bfloat16, torch.float32)
ALLOWED_OUT_DTYPES = (torch.bfloat16, torch.float32)
ALLOWED_BIAS_DTYPES = (torch.bfloat16, torch.float32)

WAN_FFN_SHAPES = (
    (1536, 8960),   # Wan2.1-T2V-1.3B
    (3072, 14336),  # Wan2.2-TI2V-5B
)
WAN_TEXT_PROJ_SHAPES = (
    (512, 1536),   # Wan2.1-T2V-1.3B text projection
    (1024, 3072),  # Wan2.2-TI2V-5B text projection
)

GELU_TANH_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
GELU_TANH_COEFF = 0.044715


@contextmanager
def strict_fp32_context() -> Iterator[None]:
    """Disable TF32 and CUDA autocast for reference evaluation."""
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


def validate_wan_ffn_up_gelu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.dtype:
    """Validate shapes, dtypes, and devices for ``wan_ffn_up_gelu``."""
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("x and weight must be torch.Tensor instances")
    if x.ndim < 2:
        raise ValueError(f"x must have at least 2 dimensions (..., K), got {tuple(x.shape)}")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2-D (N, K), got {tuple(weight.shape)}")
    if x.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"reduction dimension mismatch: x.shape[-1]={x.shape[-1]} vs "
            f"weight.shape[1]={weight.shape[1]}"
        )
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError(
            f"strict Wan ffn_up_gelu requires bfloat16 x and weight, "
            f"got x={x.dtype}, weight={weight.dtype}"
        )
    if x.device != weight.device:
        raise ValueError(f"x is on {x.device}, weight is on {weight.device}")
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise TypeError("bias must be a torch.Tensor or None")
        if bias.ndim != 1 or bias.shape[0] != weight.shape[0]:
            raise ValueError(f"bias must be ({weight.shape[0]},), got {tuple(bias.shape)}")
        if bias.dtype not in ALLOWED_BIAS_DTYPES:
            raise TypeError(f"bias must be bfloat16 or float32, got {bias.dtype}")
        if bias.device != weight.device:
            raise ValueError(f"bias is on {bias.device}, weight is on {weight.device}")
    resolved_out = x.dtype if out_dtype is None else out_dtype
    if resolved_out not in ALLOWED_OUT_DTYPES:
        raise TypeError(f"out_dtype must be bfloat16 or float32, got {resolved_out}")
    return resolved_out


def validate_wan_gelu_tanh(
    x: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.dtype:
    """Validate input/output dtypes for standalone ``wan_gelu_tanh``."""
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.dtype not in ALLOWED_INPUT_DTYPES:
        raise TypeError(f"wan_gelu_tanh requires bfloat16 or float32, got {x.dtype}")
    resolved_out = x.dtype if out_dtype is None else out_dtype
    if resolved_out not in ALLOWED_OUT_DTYPES:
        raise TypeError(f"out_dtype must be bfloat16 or float32, got {resolved_out}")
    return resolved_out


def gelu_tanh_fp64(z: torch.Tensor) -> torch.Tensor:
    """Independent FP64 tanh-approximate GELU."""
    zd = z.double()
    inner = GELU_TANH_SQRT_2_OVER_PI * (zd + GELU_TANH_COEFF * zd * zd * zd)
    return 0.5 * zd * (1.0 + torch.tanh(inner))


def wan_gelu_tanh_reference_fp64(x: torch.Tensor) -> torch.Tensor:
    """Independent FP64 golden for standalone Wan tanh GELU."""
    with strict_fp32_context():
        return gelu_tanh_fp64(x)


def wan_ffn_up_gelu_reference_fp64(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Independent FP64 golden for ``gelu_tanh(F.linear(x, weight, bias))``."""
    with strict_fp32_context():
        b = None if bias is None else bias.double()
        pre = F.linear(x.double(), weight.double(), b)
        return gelu_tanh_fp64(pre)
