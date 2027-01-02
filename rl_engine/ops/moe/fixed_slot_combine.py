# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Forward contract for combining eight routed experts per token."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor

__all__ = ["TOP_K", "FixedSlotCombineOp", "prepare_rows", "validate_inputs", "validate_row_bounds"]

TOP_K = 8
"""Number of logical router slots per token, independent of expert arrival order."""

_EXPERT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_GATE_DTYPE = torch.float32
_INDEX_DTYPES = (torch.int32, torch.int64)


def validate_inputs(expert_outputs: Tensor, gate_weights: Tensor, slot_to_row: Tensor) -> None:
    """Check input shapes, dtypes and device agreement before preparing the row map."""
    if gate_weights.ndim != 2 or gate_weights.size(1) != TOP_K:
        raise ValueError(
            f"gate_weights must have shape [tokens, {TOP_K}], got {gate_weights.shape}"
        )
    if slot_to_row.shape != gate_weights.shape:
        raise ValueError(
            f"slot_to_row must have shape {gate_weights.shape}, got {slot_to_row.shape}"
        )
    expected_rows = gate_weights.numel()
    if (
        expert_outputs.ndim != 2
        or expert_outputs.size(0) != expected_rows
        or expert_outputs.size(1) < 1
    ):
        raise ValueError(
            f"expert_outputs must have shape [{expected_rows}, hidden] with hidden > 0, "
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


def prepare_rows(slot_to_row: Tensor) -> Tensor:
    """Keep router order in a contiguous int64 map of shape [tokens, 8].

    Widen before checking bounds or multiplying by a row stride. Both the
    exclusive upper bound and the element offset can exceed the int32 range.
    """
    return slot_to_row.to(torch.int64).contiguous()


def validate_row_bounds(rows: Tensor, num_rows: int) -> None:
    """Check the prepared row indices without copying a device predicate to the host.

    The dispatcher owns the one-to-one mapping. An in-range row can still
    belong to another token or slot, which the row indices alone cannot tell us.
    """
    if rows.numel() == 0:
        return

    valid_rows = (rows >= 0) & (rows < num_rows)
    torch._assert_async(valid_rows.all(), f"slot_to_row indices must be in [0, {num_rows})")


class FixedSlotCombineOp(torch.nn.Module, ABC):
    """Restore logical slots, apply FP32 gates and combine with a fixed pairwise tree."""

    family: str
    """Backend selected by the registry, either `pytorch` or `triton`."""

    @abstractmethod
    def supported_device_types(self) -> tuple[str, ...] | None:
        """Return the supported device types or None for no additional restriction."""

    def validate_device(self, device: torch.device) -> None:
        """Check the backend's device restriction after all inputs agree on one device."""
        supported = self.supported_device_types()
        if supported is not None and device.type not in supported:
            raise ValueError(
                f"{self.family} combine requires device type in {supported}, got {device}"
            )

    @torch.no_grad()
    def forward(self, expert_outputs: Tensor, gate_weights: Tensor, slot_to_row: Tensor) -> Tensor:
        """Return [tokens, hidden] in the expert output dtype without recording a backward graph.

        expert_outputs contains [tokens * 8, hidden] unweighted rows in arrival order.
        gate_weights[t, s] is the FP32 router weight for token t and logical slot s.
        slot_to_row[t, s] indexes that slot's row in expert_outputs. For example,
        slot_to_row[0, 3] = 12 pairs expert_outputs[12] with gate_weights[0, 3].
        The dispatcher must map each slot to its own row exactly once across the batch.
        The caller resolves lazy negative views and supplies a separate backward for training.

        Apply each gate once. Shared experts and residuals are added outside this op.
        """
        validate_inputs(expert_outputs, gate_weights, slot_to_row)
        self.validate_device(expert_outputs.device)
        rows = prepare_rows(slot_to_row)
        validate_row_bounds(rows, expert_outputs.size(0))
        return self.combine(expert_outputs, gate_weights, rows)

    @torch.no_grad()
    def forward_fp32(
        self, expert_outputs: Tensor, gate_weights: Tensor, slot_to_row: Tensor
    ) -> Tensor:
        """Return the FP32 sum before the final output cast for accuracy diagnostics.

        Validate the original expert dtype before widening. Each backend stores
        its sum in the dtype of the expert matrix passed to combine().
        """
        validate_inputs(expert_outputs, gate_weights, slot_to_row)
        self.validate_device(expert_outputs.device)
        rows = prepare_rows(slot_to_row)
        validate_row_bounds(rows, expert_outputs.size(0))
        return self.combine(expert_outputs.to(torch.float32), gate_weights, rows)

    @abstractmethod
    def combine(self, expert_outputs: Tensor, gate_weights: Tensor, slot_to_row: Tensor) -> Tensor:
        """Combine validated inputs on a supported device using the prepared int64 row map.

        Direct callers must check the prepared map with validate_row_bounds() first.
        Implementations run without recording a backward graph. Multiply in FP32, add
        adjacent pairs in three levels, then cast once to the dtype of expert_outputs.
        """
