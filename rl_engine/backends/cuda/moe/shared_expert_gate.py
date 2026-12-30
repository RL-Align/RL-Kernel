# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen3.6 scalar gate, row reductions and final input gradient."""

import torch
import triton
import triton.language as tl
from torch import Tensor

from rl_engine.contracts.operators.shared_expert import HIDDEN_SIZE


@triton.jit
def _pair_sum(values, LEVELS: tl.constexpr):
    # Pin the order independently of Triton's warp layout. Each level halves
    # the number of entries, starting with (0,1), (2,3), ...
    for level in tl.static_range(LEVELS):
        even, odd = tl.split(tl.reshape(values, (1 << (LEVELS - level - 1), 2)))
        values = even + odd
    return tl.sum(values, axis=0)


@triton.jit
def _shared_gate_fwd(X, W, Branch, S, P, LEVELS: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, 1 << LEVELS)
    offsets = (row << LEVELS) + columns
    x = tl.load(X + offsets).to(tl.float32)
    w = tl.load(W + columns).to(tl.float32)
    p = tl.sigmoid(_pair_sum(x * w, LEVELS))
    tl.store(P + row, p)
    y = tl.load(Branch + offsets) * p
    tl.store(S + offsets, y.to(tl.bfloat16, fp_downcast_rounding="rtne"))


@triton.jit
def _shared_gate_bwd(D, Branch, P, DB, DZ, LEVELS: tl.constexpr):
    row = tl.program_id(0)
    offsets = (row << LEVELS) + tl.arange(0, 1 << LEVELS)
    d = tl.load(D + offsets).to(tl.float32)
    p = tl.load(P + row)
    if DB is not None:
        tl.store(DB + offsets, d * p)
    if DZ is not None:
        da = _pair_sum(d * tl.load(Branch + offsets), LEVELS)
        tl.store(DZ + row, (da * p) * (1.0 - p))


@triton.jit
def _shared_input_grad(DG, DU, DZ, W, DX, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offsets = row * H + columns
    mlp = tl.load(DG + offsets) + tl.load(DU + offsets)
    gate = tl.load(DZ + row) * tl.load(W + columns).to(tl.float32)
    tl.store(DX + offsets, (mlp + gate).to(tl.bfloat16, fp_downcast_rounding="rtne"))


def input_gradient(dx_gate, dx_up, dz, weight):
    """Add the scalar path last, preserving the separate FP32 multiply and add."""
    dx = torch.empty_like(dx_gate, dtype=torch.bfloat16)
    block = 512
    _shared_input_grad[(dx.size(0), HIDDEN_SIZE // block)](
        dx_gate, dx_up, dz, weight, dx, HIDDEN_SIZE, block, enable_fp_fusion=False
    )
    return dx


def gate_forward(x: Tensor, weight: Tensor, branch: Tensor) -> tuple[Tensor, Tensor]:
    """Return BF16 shared rows and their unrounded FP32 sigmoid probabilities."""
    output = torch.empty_like(x)
    probability = branch.new_empty((x.shape[0], 1))
    _shared_gate_fwd[(x.shape[0],)](
        x,
        weight,
        branch,
        output,
        probability,
        HIDDEN_SIZE.bit_length() - 1,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output, probability


def gate_backward(dy, branch, probability, *, need_branch, need_logit):
    """Skip the channel reduction when the scalar projection is frozen and dX is unused."""
    db = torch.empty_like(dy, dtype=torch.float32) if need_branch else None
    dz = torch.empty_like(probability) if need_logit else None
    _shared_gate_bwd[(dy.shape[0],)](
        dy,
        branch,
        probability,
        db,
        dz,
        HIDDEN_SIZE.bit_length() - 1,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return db, dz
