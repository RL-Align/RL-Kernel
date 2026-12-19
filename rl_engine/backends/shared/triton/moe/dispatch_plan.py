# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Build expert ranges and both directions of the route permutation on device."""

import torch
import triton
import triton.language as tl
from torch import Tensor
from typing_extensions import override

from rl_engine.ops.moe.dispatch_plan import MoEDispatchPlan, MoEDispatchPlanOp

_SUPPORTED_DEVICE_TYPES = ("cuda", "musa")
"""The PyTorch cuda device type covers both CUDA and ROCm."""

_BLOCK_SIZE = 128
"""Number of expert boundaries or packed rows handled by one program."""


@triton.jit
def _expert_offsets(sorted_ids, offsets, num_routes, num_experts, block_size: tl.constexpr):
    """Find the first row whose expert ID is at least e for every e in [0, E]."""
    expert = tl.program_id(0).to(tl.int64) * block_size + tl.arange(0, block_size)
    lower = tl.full((block_size,), 0, tl.int64)
    upper = lower + num_routes
    # Each lane searches its own [lower, upper) interval. The longest interval
    # halves each round, so the loop bound needs no cross-lane vote.
    remaining = num_routes
    while remaining > 0:
        active = (expert <= num_experts) & (lower < upper)
        middle = (lower + upper) // 2
        value = tl.load(sorted_ids + middle, mask=active, other=0)
        lower = tl.where(active & (value < expert), middle + 1, lower)
        upper = tl.where(active & (value >= expert), middle, upper)
        remaining = remaining // 2
    tl.store(offsets + expert, lower, mask=expert <= num_experts)


@triton.jit
def _dispatch_indices(
    flat_positions,
    offsets,
    counts,
    row_to_token,
    row_to_slot,
    slot_to_row,
    num_routes,
    num_experts,
    top_k: tl.constexpr,
    block_size: tl.constexpr,
):
    """Decode packed rows and invert a permutation with one writer per destination."""
    start = tl.program_id(0).to(tl.int64) * block_size
    index = start + tl.arange(0, block_size)
    if start < num_experts:
        valid_expert = index < num_experts
        first = tl.load(offsets + index, mask=valid_expert, other=0)
        end = tl.load(offsets + index + 1, mask=valid_expert, other=0)
        tl.store(counts + index, end - first, mask=valid_expert)

    if start < num_routes:
        valid_row = index < num_routes
        position = tl.load(flat_positions + index, mask=valid_row, other=0)
        tl.store(row_to_token + index, position // top_k, mask=valid_row)
        tl.store(row_to_slot + index, position % top_k, mask=valid_row)
        tl.store(slot_to_row + position, index, mask=valid_row)


class TritonMoEDispatchPlanOp(MoEDispatchPlanOp):
    """Build the integer metadata from the same stable sort as the PyTorch reference."""

    family = "triton"

    @override
    def _build_plan(
        self, sorted_ids: Tensor, flat_positions: Tensor, top_k: int, num_experts: int
    ) -> MoEDispatchPlan:
        """Launch the boundary search first so adjacent offsets give the exact counts."""
        device = sorted_ids.device
        if device.type not in _SUPPORTED_DEVICE_TYPES:
            raise ValueError(
                f"Triton dispatch requires device type in {_SUPPORTED_DEVICE_TYPES}, got {device}"
            )
        num_routes = flat_positions.numel()
        offsets = flat_positions.new_empty(num_experts + 1)
        counts = flat_positions.new_empty(num_experts)
        row_to_token = torch.empty_like(flat_positions)
        row_to_slot = torch.empty_like(flat_positions)
        inverse = torch.empty_like(flat_positions)

        boundary_grid = (triton.cdiv(num_experts + 1, _BLOCK_SIZE),)
        index_grid = (triton.cdiv(max(num_routes, num_experts), _BLOCK_SIZE),)
        with torch.get_device_module(device).device(device):
            _expert_offsets[boundary_grid](
                sorted_ids, offsets, num_routes, num_experts, block_size=_BLOCK_SIZE
            )
            _dispatch_indices[index_grid](
                flat_positions,
                offsets,
                counts,
                row_to_token,
                row_to_slot,
                inverse,
                num_routes,
                num_experts,
                top_k=top_k,
                block_size=_BLOCK_SIZE,
            )
        return MoEDispatchPlan(
            expert_counts=counts,
            expert_offsets=offsets,
            row_to_expert=sorted_ids,
            row_to_token=row_to_token,
            row_to_slot=row_to_slot,
            slot_to_row=inverse.view(-1, top_k),
        )
