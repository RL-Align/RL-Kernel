# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA group-wise W8A8 linear of the Vidu S3 Mini backbones and refiners (RFC #1015 row 22).

Kernel: ``csrc/cuda/quant/int8_w8a8_linear.cu``, byte-equal to
:mod:`rl_engine.reference.vidu_s3.int8_linear`. Rows, columns and tiles are independent, so a
row's bytes do not change with the batch around it.

This is the ``released_int8`` performance profile. It is never a strict path and never a fallback
for one: nothing selects it automatically, and it is forward only (an input that needs a gradient
is refused). Anything the kernel does not support raises.
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.backends.extension import _C
from rl_engine.reference.vidu_s3.int8_linear import OUTPUT_DTYPES, check_weight

PROFILE = "released_int8"
IMPL_ID = "cuda:int8_w8a8_linear:v1(int32-group-dot,fp32-fma-group-order,one-cast)"


def _extension():
    if not hasattr(_C, "int8_w8a8_matmul"):
        raise RuntimeError("rl_engine._C has no int8_w8a8 kernels; rebuild the CUDA extension")
    return _C


def _forward_only(*tensors: Tensor) -> None:
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise RuntimeError("the INT8 linear is a forward-only performance path (no gradient)")


def quantize(x: Tensor, group_size: int) -> tuple[Tensor, Tensor]:
    """``x [..., K]`` -> INT8 rows ``[M, K]`` and FP32 scales ``[M, K / group_size]``."""
    _forward_only(x)
    if not x.is_cuda or x.dtype not in OUTPUT_DTYPES:
        raise ValueError("INT8 linear takes FP16, BF16 or FP32 CUDA activations")
    if x.dim() < 1 or x.shape[-1] < 1:
        raise ValueError("INT8 activations need a nonempty last dimension")
    rows = x.detach().reshape(-1, x.shape[-1]).contiguous()
    q, scales = _extension().int8_w8a8_quantize(rows, group_size)
    return q, scales


def linear_prequantized(
    q: Tensor,
    scales: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
    *,
    dtype: torch.dtype,
    tile_rows: int = 0,
) -> Tensor:
    """Project rows quantized elsewhere (for example before a context-parallel gather).

    ``tile_rows`` pins the kernel's tile (32 or 64 rows); 0 picks it from the row count.
    It cannot change a byte of the result, only the speed.
    """
    _forward_only(scales, weight_scale)
    check_weight(weight, weight_scale)
    if dtype not in OUTPUT_DTYPES:
        raise ValueError(f"INT8 linear returns FP16, BF16 or FP32, got {dtype}")
    if q.dim() != 2:
        raise ValueError("INT8 rows must be [M, K]")
    out = torch.empty((q.shape[0], weight.shape[0]), device=q.device, dtype=dtype)
    _extension().int8_w8a8_matmul(q, scales, weight, weight_scale, out, tile_rows)
    return out


def linear(x: Tensor, weight: Tensor, weight_scale: Tensor) -> Tensor:
    """``x [..., K]`` -> ``[..., N]`` in ``x``'s dtype."""
    group = check_weight(weight, weight_scale)
    if x.dim() < 1 or x.shape[-1] != weight.shape[1]:
        raise ValueError(f"input {tuple(x.shape)} does not match weight {tuple(weight.shape)}")
    q, scales = quantize(x, group)
    out = linear_prequantized(q, scales, weight, weight_scale, dtype=x.dtype)
    return out.reshape(*x.shape[:-1], weight.shape[0])
