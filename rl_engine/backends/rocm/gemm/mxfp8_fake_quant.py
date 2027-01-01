# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""``mxfp8_fake_quant`` as one kernel, with the same bytes as its torch ops."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit(do_not_specialize=["M", "K"])
def _fake_quant_kernel(x_ptr, y_ptr, M, K, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    offsets = rows.to(tl.int64)[:, None] * K + columns[None, :]
    mask = rows[:, None] < M
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    x = tl.reshape(x, (BLOCK_M, BLOCK_K // 32, 32))
    # On the bits, because tl.max drops a NaN; 0x38D1B717 is 1e-4.
    amax = tl.maximum(tl.max(x.to(tl.int32, bitcast=True) & 0x7FFFFFFF, axis=2), 0x38D1B717)
    s = amax.to(tl.float32, bitcast=True) * (1.0 / 448.0)
    e = ((s.to(tl.int32, bitcast=True) + 0x7FFFFF) >> 23) & 0xFF
    scale = (e << 23).to(tl.float32, bitcast=True)
    inverse = ((254 - e) << 23).to(tl.float32, bitcast=True)
    v = x * inverse[:, :, None]
    v = tl.where(v != v, v, tl.minimum(tl.maximum(v, -448.0), 448.0))
    # E4M3 has 3 mantissa bits and no step below 2^-9: adding 1.5 * 2^23 steps rounds to even.
    bits = v.to(tl.int32, bitcast=True)
    exponent = tl.maximum((bits >> 23) & 0xFF, 121)
    c = (((exponent + 20) << 23) | 0x400000).to(tl.float32, bitcast=True)
    q = ((v + c) - c).to(tl.int32, bitcast=True) | (bits & -0x80000000)  # keeps -0
    y = q.to(tl.float32, bitcast=True) * scale[:, :, None]
    tl.store(y_ptr + offsets, tl.reshape(y, (BLOCK_M, BLOCK_K)).to(tl.bfloat16), mask=mask)


def mxfp8_fake_quant_32(x: Tensor) -> Tensor:
    """``x`` ``[..., K]`` rounded per 32 values of its last dim, K a multiple of 32."""
    x = x.contiguous()
    y = torch.empty_like(x, dtype=torch.bfloat16)
    k = x.shape[-1]
    m = x.numel() // k
    block_k = 256 if k % 256 == 0 else 32
    grid = (triton.cdiv(m, 32), k // block_k)
    with torch.cuda.device(x.device):
        _fake_quant_kernel[grid](x, y, m, k, 32, block_k, num_warps=4, num_stages=1)
    return y
