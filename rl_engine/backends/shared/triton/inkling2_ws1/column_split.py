# SPDX-License-Identifier: Apache-2.0
"""Copy the column ranges of one row-major matrix into dense matrices in one launch.

The strict model runs the four projections of one input as one GEMM and then took each part
with ``part.contiguous()``: four small copy launches per visit. This copies all four with one
kernel. It is a pure copy (no arithmetic), so every part holds the bytes ``contiguous()`` gives.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK = 1024
_PARTS = 4


@triton.jit
def _column_split_kernel(
    SRC, D0, D1, D2, D3, w0, w1, w2, w3, src_stride, BLOCK: tl.constexpr
):  # one program per (row, column block); a part narrower than the block is masked
    t = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row = SRC + t * src_stride
    m0 = cols < w0
    tl.store(D0 + t * w0 + cols, tl.load(row + cols, mask=m0), mask=m0)
    row = row + w0
    m1 = cols < w1
    tl.store(D1 + t * w1 + cols, tl.load(row + cols, mask=m1), mask=m1)
    row = row + w1
    m2 = cols < w2
    tl.store(D2 + t * w2 + cols, tl.load(row + cols, mask=m2), mask=m2)
    row = row + w2
    m3 = cols < w3
    tl.store(D3 + t * w3 + cols, tl.load(row + cols, mask=m3), mask=m3)


def can_split(src: torch.Tensor, widths: list[int]) -> bool:
    return (
        src.is_cuda
        and src.dim() == 2
        and len(widths) == _PARTS
        and min(widths) > 0
        and sum(widths) == src.shape[1]
        and src.stride(1) == 1
        and not src.requires_grad
    )


def column_split(src: torch.Tensor, widths: list[int]) -> list[torch.Tensor] | None:
    """The four dense column parts of ``src``, or None when the kernel does not apply."""
    if not can_split(src, widths):
        return None
    rows = src.shape[0]
    parts = [src.new_empty((rows, w)) for w in widths]
    if rows:
        grid = (rows, triton.cdiv(max(widths), _BLOCK))
        _column_split_kernel[grid](src, *parts, *widths, src.stride(0), BLOCK=_BLOCK)
    return parts
