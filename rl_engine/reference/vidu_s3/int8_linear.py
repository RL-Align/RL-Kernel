# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Reference for the released Vidu S3 INT8 linear (RFC #1015 row 22, ``int8_w8a8_linear``).

The Mini backbones and both refiners ship with symmetric group-wise W8A8 linears: weights
``int8 [N, K]`` with one FP32 scale per ``(output, K group)``, activations quantized per row and
per K group at run time, groups of 64 or 128 columns. This module states that arithmetic in plain
PyTorch, on any device:

* :func:`quantize`: ``a_s = max(amax, 1e-6) * fp32(1/127)`` per group,
  ``q = clamp(rint(x / a_s), -127, 127)`` with an FP32 division and round-half-even. The scale is
  one FP32 *product* with the rounded constant ``1/127``; dividing by 127 gives other bits for a
  part of the inputs. NaN goes through the maximum into the scale and quantizes to -127.
* :func:`matmul`: exact INT32 dot per group, then ``acc = fma(dot, a_s * w_s, acc)`` in FP32 over
  the groups in ascending order, one rounding to the output dtype at the end.

Each output element is a function of its own row and column, so the result cannot depend on
batching, row order or tiling. PyTorch has no FP32 fma, so :func:`fma32` computes it in FP64 with
round-to-odd, which makes the final rounding to FP32 the correctly rounded one.

INT8 is a performance profile: this is what the released rollout runs, not a stand-in for the BF16
model. :func:`dequantize` gives the weight the INT8 layer stands for, to measure that gap.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

GROUP_SIZES = (64, 128)
OUTPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
SCALE_FLOOR = 1.0e-6
QMAX = 127


class LayerShape(NamedTuple):
    """``weight`` is ``[out, width]`` and ``weight_scale`` is ``[out, width // group]``."""

    out: int
    width: int
    group: int


# Every INT8 layer of the released Mini and refiner exports. The audio (``a_``), caption (``c_``)
# and video (``x_``) streams share these shapes; ``c_qkv`` / ``c_proj`` are BF16 in the exports.
RELEASED_LAYERS = {
    "qkv": LayerShape(12288, 4096, 64),
    "proj": LayerShape(4096, 4096, 64),
    "linear_fc1": LayerShape(21760, 4096, 128),
    "linear_fc2": LayerShape(4096, 10880, 64),
}


def fma32(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    """Correctly rounded FP32 ``a * b + c`` for FP32 inputs with a 24-bit ``a`` and ``b``."""
    p = a.double() * b.double()  # exact: 24 + 24 bits
    c = c.double()
    s = p + c
    t = s - p
    err = (p - (s - t)) + (c - t)  # TwoSum: p + c = s + err exactly
    # Round to odd: when the FP64 sum is inexact and its last bit is even, step toward the error.
    fix = torch.isfinite(s) & (err != 0) & ((s.view(torch.int64) & 1) == 0)
    inf = torch.full_like(s, float("inf"))
    return torch.where(fix, torch.nextafter(s, torch.copysign(inf, err)), s).float()


def _groups(width: int, group_size: int) -> int:
    if group_size not in GROUP_SIZES:
        raise ValueError(f"INT8 group size must be one of {GROUP_SIZES}, got {group_size}")
    if width <= 0 or width % group_size:
        raise ValueError(f"INT8 width {width} is not a positive multiple of {group_size}")
    return width // group_size


def quantize(x: Tensor, group_size: int) -> tuple[Tensor, Tensor]:
    """``x [..., K]`` -> INT8 rows ``[M, K]`` and FP32 scales ``[M, K / group_size]``."""
    if x.dtype not in OUTPUT_DTYPES:
        raise ValueError(f"INT8 linear takes FP16, BF16 or FP32 activations, got {x.dtype}")
    groups = _groups(x.shape[-1], group_size)
    v = x.reshape(-1, groups, group_size).float()
    # torch.clamp keeps NaN, amax propagates it.
    amax = v.abs().amax(dim=-1).clamp(min=SCALE_FLOOR)
    scales = amax * torch.tensor(1.0 / QMAX, dtype=torch.float32, device=x.device)
    q = torch.round(v / scales[..., None]).clamp(-QMAX, QMAX)  # torch.round is half to even
    q = torch.where(torch.isnan(q), torch.full_like(q, -QMAX), q)
    return q.to(torch.int8).reshape(-1, x.shape[-1]), scales


def check_weight(weight: Tensor, weight_scale: Tensor) -> int:
    """Validate ``[N, K]`` INT8 weights with ``[N, K / G]`` FP32 scales; returns ``G``."""
    if weight.dtype != torch.int8 or weight_scale.dtype != torch.float32:
        raise ValueError("INT8 linear takes int8 weights and FP32 weight scales")
    if weight.dim() != 2 or weight_scale.dim() != 2 or weight.shape[0] != weight_scale.shape[0]:
        raise ValueError("INT8 weight must be [N, K] and its scales [N, K / group]")
    width, groups = weight.shape[1], weight_scale.shape[1]
    if min(weight.shape[0], width, groups) < 1 or width % groups:
        raise ValueError(f"{groups} scale groups do not divide the weight width {width}")
    _groups(width, width // groups)
    return width // groups


def matmul(
    q: Tensor, scales: Tensor, weight: Tensor, weight_scale: Tensor, dtype: torch.dtype
) -> Tensor:
    """Project quantized rows ``[M, K]`` (the pre-quantized-activation path) to ``[M, N]``."""
    group = check_weight(weight, weight_scale)
    if q.dtype != torch.int8 or q.dim() != 2 or q.shape[1] != weight.shape[1]:
        raise ValueError(f"INT8 rows must be int8 [M, {weight.shape[1]}]")
    if scales.dtype != torch.float32 or scales.shape != (q.shape[0], weight_scale.shape[1]):
        raise ValueError("INT8 activation scales must be FP32 [M, K / group]")
    if dtype not in OUTPUT_DTYPES:
        raise ValueError(f"INT8 linear returns FP16, BF16 or FP32, got {dtype}")
    acc = torch.zeros(q.shape[0], weight.shape[0], device=q.device, dtype=torch.float32)
    for g in range(weight_scale.shape[1]):
        k = slice(g * group, (g + 1) * group)
        # |dot| <= 2^21, so the FP64 product is the integer dot, whatever its summation order.
        dot = (q[:, k].double() @ weight[:, k].double().t()).float()
        acc = fma32(dot, scales[:, g, None] * weight_scale[None, :, g], acc)
    return acc.to(dtype)


def linear(x: Tensor, weight: Tensor, weight_scale: Tensor) -> Tensor:
    """``x [..., K]`` -> ``[..., N]`` in ``x``'s dtype."""
    group = check_weight(weight, weight_scale)
    if x.shape[-1] != weight.shape[1]:
        raise ValueError(f"input width {x.shape[-1]} does not match weight {tuple(weight.shape)}")
    q, scales = quantize(x, group)
    out = matmul(q, scales, weight, weight_scale, x.dtype)
    return out.reshape(*x.shape[:-1], weight.shape[0])


def dequantize(weight: Tensor, weight_scale: Tensor) -> Tensor:
    """The FP32 weight ``w * w_s`` that an INT8 layer stands for."""
    group = check_weight(weight, weight_scale)
    return weight.float() * weight_scale.repeat_interleave(group, dim=1)
