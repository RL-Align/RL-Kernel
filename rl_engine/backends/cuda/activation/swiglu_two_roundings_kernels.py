# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pointwise BF16 SwiGLU kernels for separate gate and up projections."""

import triton
import triton.language as tl


@triton.jit
def _forward(gate, up, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    g = tl.load(gate + i, mask, other=0.0).to(tl.float32)
    u = tl.load(up + i, mask, other=0.0).to(tl.float32)
    act = tl.div_rn(g, 1.0 + tl.exp(-g)).to(tl.bfloat16)
    product = (act.to(tl.float32) * u).to(tl.bfloat16)
    tl.store(y + i, product, mask)


@triton.jit
def _backward(dy, gate, up, dgate, dup, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    g = tl.load(gate + i, mask, other=0.0).to(tl.float32)
    u = tl.load(up + i, mask, other=0.0).to(tl.float32)
    grad = tl.load(dy + i, mask, other=0.0).to(tl.float32)
    denominator = 1.0 + tl.exp(-g)
    act = tl.div_rn(g, denominator).to(tl.bfloat16)
    sig = tl.div_rn(1.0, denominator)
    # The gradient entering SiLU backward has the dtype of the saved SiLU output.
    dact = (grad * u).to(tl.bfloat16)
    tl.store(dgate + i, dact.to(tl.float32) * sig * (1.0 + g * (1.0 - sig)), mask)
    tl.store(dup + i, grad * act.to(tl.float32), mask)
