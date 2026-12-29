# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Rotation of channels ``i`` and ``i + D / 2`` with the three roundings of an eager BF16 model.

The table, both products and their sum are rounded to the dtype of the input. The backward uses the
rounded table, computes in FP32 and rounds once.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.autograd.function import once_differentiable


@triton.jit
def _split_half_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr, HALF: tl.constexpr, BACKWARD: tl.constexpr
):
    token = tl.program_id(0).to(tl.int64)
    row = token * tl.num_programs(1) + tl.program_id(1)
    pairs = tl.arange(0, HALF)

    cos = tl.load(cos_ptr + token * HALF + pairs)
    sin = tl.load(sin_ptr + token * HALF + pairs)
    first = tl.load(x_ptr + row * 2 * HALF + pairs)
    second = tl.load(x_ptr + row * 2 * HALF + HALF + pairs)

    # The forward rounds every operation to the dtype of its input, the backward to FP32.
    if BACKWARD:
        cos, sin = cos.to(tl.float32), -sin.to(tl.float32)
    tl.store(out_ptr + row * 2 * HALF + pairs, first * cos - second * sin)
    tl.store(out_ptr + row * 2 * HALF + HALF + pairs, second * cos + first * sin)


def _launch(x: Tensor, cos: Tensor, sin: Tensor, backward: bool) -> Tensor:
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    with torch.cuda.device(x.device):
        _split_half_kernel[x.shape[:2]](
            x.contiguous(),
            cos,
            sin,
            out,
            cos.shape[1],
            backward,
            num_warps=2,
            enable_fp_fusion=False,
        )
    return out


class _SplitHalf(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _launch(x, cos, sin, backward=False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return _launch(grad, *ctx.saved_tensors, backward=True), None, None


class SplitHalfOp:
    """Rotate ``[S, H, D]`` queries or keys by FP32 cosines and sines, ``[S, D / 2]``."""

    def __call__(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        for table in (cos, sin):
            if table.shape != (x.shape[0], x.shape[2] / 2):
                shapes = f"{tuple(table.shape)} does not fit {tuple(x.shape)}"
                raise ValueError(f"SplitHalfOp: table {shapes}")
        cos, sin = (table.to(x.dtype).contiguous() for table in (cos, sin))
        return _SplitHalf.apply(x, cos, sin)
