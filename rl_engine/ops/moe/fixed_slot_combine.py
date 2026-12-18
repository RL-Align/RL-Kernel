# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Forward contract for combining eight routed experts per token."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor

TOP_K = 8
"""Number of logical router slots per token, independent of expert arrival order."""

_EXPERT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_GATE_DTYPE = torch.float32
_INDEX_DTYPES = (torch.int32, torch.int64)


def _validate_and_prepare_rows(
    expert_outputs: Tensor, gate_weights: Tensor, slot_to_row: Tensor
) -> Tensor:
    """Check the input contract and return a contiguous int64 map in logical slot order."""
    if gate_weights.ndim != 2 or gate_weights.size(1) != TOP_K:
        raise ValueError(
            f"gate_weights must have shape [tokens, {TOP_K}], got {gate_weights.shape}"
        )
    if slot_to_row.shape != gate_weights.shape:
        raise ValueError(
            f"slot_to_row must have shape {gate_weights.shape}, got {slot_to_row.shape}"
        )
    rows = gate_weights.numel()
    if expert_outputs.ndim != 2 or expert_outputs.size(0) != rows or expert_outputs.size(1) < 1:
        raise ValueError(
            f"expert_outputs must have shape [{rows}, hidden] with hidden > 0, "
            f"got {expert_outputs.shape}"
        )
    if expert_outputs.dtype not in _EXPERT_DTYPES:
        raise TypeError(
            f"expert_outputs must have dtype in {_EXPERT_DTYPES}, got {expert_outputs.dtype}"
        )
    if gate_weights.dtype != _GATE_DTYPE:
        raise TypeError(f"gate_weights must have dtype {_GATE_DTYPE}, got {gate_weights.dtype}")
    if slot_to_row.dtype not in _INDEX_DTYPES:
        raise TypeError(f"slot_to_row must have dtype in {_INDEX_DTYPES}, got {slot_to_row.dtype}")
    if gate_weights.device != expert_outputs.device or slot_to_row.device != expert_outputs.device:
        raise ValueError(
            f"all inputs must share a device, got expert_outputs={expert_outputs.device}, "
            f"gate_weights={gate_weights.device}, slot_to_row={slot_to_row.device}"
        )
    if torch.is_grad_enabled() and (expert_outputs.requires_grad or gate_weights.requires_grad):
        raise RuntimeError("fixed_slot_combine is forward-only. Use torch.no_grad() for inference.")

    # scatter_ checks bounds. There are exactly as many entries as rows, so
    # covering every row also rules out duplicates. Keep the check on device.
    row_indices = slot_to_row.resolve_neg().long().contiguous()
    seen = torch.zeros(rows, dtype=torch.bool, device=slot_to_row.device)
    seen.scatter_(0, row_indices.view(-1), True)
    torch._assert_async(seen.all(), "slot_to_row must be a permutation of all returned rows")
    return row_indices


class FixedSlotCombineOp(torch.nn.Module, ABC):
    """Restore logical slots, apply FP32 gates and combine with a fixed pairwise tree."""

    family: str
    """Backend selected by the registry, either `pytorch` or `triton`."""

    def forward(self, expert_outputs: Tensor, gate_weights: Tensor, slot_to_row: Tensor) -> Tensor:
        """Return [tokens, hidden] in the expert output dtype.

        expert_outputs contains [tokens * 8, hidden] unweighted rows in arrival order.
        gate_weights[t, s] is the FP32 router weight for token t and logical slot s.
        slot_to_row[t, s] indexes that slot's row in expert_outputs. For example,
        slot_to_row[0, 3] = 12 pairs expert_outputs[12] with gate_weights[0, 3].
        The caller retains the router's original slot order across dispatch.

        Apply each gate once. Shared experts and residuals are added outside this op.
        """
        rows = _validate_and_prepare_rows(expert_outputs, gate_weights, slot_to_row)
        return self._combine(expert_outputs, gate_weights, rows)

    @abstractmethod
    def _combine(self, expert_outputs: Tensor, gate_weights: Tensor, slot_to_row: Tensor) -> Tensor:
        """Multiply in FP32, add adjacent pairs in three levels, then cast once."""
