# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fused slot restoration, gate multiplication and fixed-tree MoE combination."""

import torch
import triton
import triton.language as tl
from torch import Tensor
from typing_extensions import override

from rl_engine.backends.shared.triton.reduction import ordered
from rl_engine.ops.moe.fixed_slot_combine import TOP_K, FixedSlotCombineOp

_MAX_BLOCK_H = 256
"""Maximum number of hidden columns owned by one program."""


@triton.jit
def _fixed_slot_combine_fwd(
    expert_outputs,
    gate_weights,
    slot_to_row,
    output,
    num_rows,
    hidden,
    stride_row,
    stride_hidden,
    tiles_per_token,
    top_k: tl.constexpr,
    block_h: tl.constexpr,
):
    """Write one token's output columns from all eight logical slots.

    With hidden=2048 and block_h=256, programs 0..7 write token 0.
    Program 8 starts token 1 at column 0. Each output has a single writer.
    """
    program = tl.program_id(0).to(tl.int64)
    token = program // tiles_per_token
    tile = program % tiles_per_token
    columns = tile * block_h + tl.arange(0, block_h)
    valid_columns = columns < hidden

    # Look up physical rows in logical slot order, keeping each gate with its slot.
    slots = token * top_k + tl.arange(0, top_k)
    rows = tl.load(slot_to_row + slots)
    gates = tl.load(gate_weights + slots)
    # The forward check reports invalid rows asynchronously. Guard the load itself too.
    valid_rows = (rows >= 0) & (rows < num_rows)
    # Broadcast [8, 1] row bases against [1, block_h] column offsets in elements.
    offsets = rows[:, None] * stride_row + columns[None, :] * stride_hidden
    load_mask = valid_rows[:, None] & valid_columns[None, :]
    values = tl.load(expert_outputs + offsets, mask=load_mask, other=0.0)

    # [8, block_h] -> [block_h]. Even a partial tile has eight products per valid column.
    weighted = values.to(tl.float32) * gates[:, None]
    order: tl.constexpr = ordered.ReductionOrdering.INNER_TREE
    combined = ordered.sum(weighted, axis=0, reduction_ordering=order)
    tl.store(
        output + token * hidden + columns, combined.to(output.dtype.element_ty), mask=valid_columns
    )


class TritonFixedSlotCombineOp(FixedSlotCombineOp):
    """Combine a strided expert buffer directly on its owning device."""

    family = "triton"

    @override
    def supported_device_types(self) -> tuple[str, ...]:
        """PyTorch uses the cuda device type on both NVIDIA CUDA and AMD ROCm."""
        return ("cuda", "musa")

    @override
    @torch.no_grad()
    def combine(self, expert_outputs: Tensor, gate_weights: Tensor, slot_to_row: Tensor) -> Tensor:
        """Read the prepared contiguous int64 row map and preserve the expert matrix strides."""
        device = expert_outputs.device
        tokens = gate_weights.size(0)
        num_rows, hidden = expert_outputs.shape
        output = expert_outputs.new_empty((tokens, hidden))
        if tokens == 0:
            return output

        block_h = min(_MAX_BLOCK_H, triton.next_power_of_2(hidden))
        tiles_per_token = triton.cdiv(hidden, block_h)
        grid = (tokens * tiles_per_token,)
        with torch.get_device_module(device).device(device):
            _fixed_slot_combine_fwd[grid](
                expert_outputs,
                gate_weights.contiguous(),
                slot_to_row,
                output,
                num_rows,
                hidden,
                expert_outputs.stride(0),
                expert_outputs.stride(1),
                tiles_per_token,
                top_k=TOP_K,
                block_h=block_h,
                # Round each gate product to FP32 before the first pairwise addition.
                enable_fp_fusion=False,
            )
        return output
