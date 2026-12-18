# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fused slot restoration, gate multiplication and fixed-tree MoE combination."""

import torch
import triton
import triton.language as tl
from torch import Tensor
from typing_extensions import override

from rl_engine.ops.moe.fixed_slot_combine import TOP_K, FixedSlotCombineOp

_SUPPORTED_DEVICE_TYPES = ("cuda", "musa")
"""PyTorch uses the cuda device type on both NVIDIA CUDA and AMD ROCm."""

_MAX_BLOCK_H = 256
"""Maximum number of hidden columns owned by one program."""


@triton.jit
def _weighted_pair(
    expert_outputs,
    gates,
    rows,
    stride_row,
    offsets,
    valid,
    first: tl.constexpr,
):
    """Read two adjacent router slots, which may be far apart in arrival order."""
    left_row = tl.load(rows + first)
    right_row = tl.load(rows + first + 1)
    left_gate = tl.load(gates + first)
    right_gate = tl.load(gates + first + 1)
    left = tl.load(expert_outputs + left_row * stride_row + offsets, mask=valid, other=0.0)
    right = tl.load(expert_outputs + right_row * stride_row + offsets, mask=valid, other=0.0)
    weighted_left = left.to(tl.float32) * left_gate
    weighted_right = right.to(tl.float32) * right_gate
    return weighted_left + weighted_right


@triton.jit
def _fixed_slot_combine_fwd(
    expert_outputs,
    gate_weights,
    slot_to_row,
    output,
    hidden,
    stride_row,
    stride_hidden,
    tiles_per_token,
    top_k: tl.constexpr,
    block_h: tl.constexpr,
):
    """Own one output tile and combine all eight rows without atomics or a gather buffer."""
    program = tl.program_id(0).to(tl.int64)
    token = program // tiles_per_token
    tile = program % tiles_per_token
    columns = tile * block_h + tl.arange(0, block_h)
    valid = columns < hidden
    offsets = columns * stride_hidden
    gates = gate_weights + token * top_k
    rows = slot_to_row + token * top_k

    pair01 = _weighted_pair(expert_outputs, gates, rows, stride_row, offsets, valid, 0)
    pair23 = _weighted_pair(expert_outputs, gates, rows, stride_row, offsets, valid, 2)
    pair45 = _weighted_pair(expert_outputs, gates, rows, stride_row, offsets, valid, 4)
    pair67 = _weighted_pair(expert_outputs, gates, rows, stride_row, offsets, valid, 6)
    combined = (pair01 + pair23) + (pair45 + pair67)
    tl.store(output + token * hidden + columns, combined.to(output.dtype.element_ty), mask=valid)


class TritonFixedSlotCombineOp(FixedSlotCombineOp):
    """Combine a strided expert buffer directly on its owning device."""

    family = "triton"

    @override
    def _combine(self, expert_outputs: Tensor, gate_weights: Tensor, slot_to_row: Tensor) -> Tensor:
        """Keep the small lookup tables contiguous and preserve the expert matrix strides."""
        device = expert_outputs.device
        if device.type not in _SUPPORTED_DEVICE_TYPES:
            raise ValueError(
                f"Triton combine requires device type in {_SUPPORTED_DEVICE_TYPES}, got {device}"
            )
        tokens = gate_weights.size(0)
        hidden = expert_outputs.size(1)
        output = expert_outputs.new_empty((tokens, hidden))
        if tokens == 0:
            return output

        expert_outputs = expert_outputs.resolve_neg()
        block_h = min(_MAX_BLOCK_H, triton.next_power_of_2(hidden))
        tiles_per_token = triton.cdiv(hidden, block_h)
        grid = (tokens * tiles_per_token,)
        # A compiler option, separate from the kernel's tensor and shape arguments.
        # Keep the same FP32 product rounding as the eager reference.
        launch_options = {"enable_fp_fusion": False}
        with torch.get_device_module(device).device(device):
            _fixed_slot_combine_fwd[grid](
                expert_outputs,
                gate_weights.resolve_neg().contiguous(),
                slot_to_row,
                output,
                hidden,
                expert_outputs.stride(0),
                expert_outputs.stride(1),
                tiles_per_token,
                top_k=TOP_K,
                block_h=block_h,
                **launch_options,
            )
        return output
