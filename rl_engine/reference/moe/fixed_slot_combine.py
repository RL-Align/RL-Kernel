# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""PyTorch reference for the top-eight routed expert sum."""

from __future__ import annotations

from torch import Tensor
from typing_extensions import override

from rl_engine.ops.moe.fixed_slot_combine import (
    TOP_K,
    FixedSlotCombineOp,
    _validate_and_prepare_rows,
)
from rl_engine.reference.reduction import ordered


class PyTorchFixedSlotCombineOp(FixedSlotCombineOp):
    """Gather the returned rows into router order before weighting each logical slot."""

    family = "pytorch"

    def forward_fp32(
        self, expert_outputs: Tensor, gate_weights: Tensor, slot_to_row: Tensor
    ) -> Tensor:
        """Expose the sum before the output cast for the operator accuracy suite."""
        rows = _validate_and_prepare_rows(expert_outputs, gate_weights, slot_to_row)
        return self._combine(expert_outputs.float(), gate_weights, rows)

    @override
    def _combine(self, expert_outputs: Tensor, gate_weights: Tensor, slot_to_row: Tensor) -> Tensor:
        """Round each product and pairwise addition to FP32, including the last sum."""
        tokens = gate_weights.size(0)
        hidden = expert_outputs.size(1)
        rows = expert_outputs.index_select(0, slot_to_row.flatten())
        slots = rows.view(tokens, TOP_K, hidden)
        weighted = slots.float() * gate_weights.unsqueeze(-1)

        # Reduce the slot axis of [tokens, slots, hidden] independently for each column.
        combined = ordered.sum(
            weighted, axis=1, reduction_ordering=ordered.ReductionOrdering.INNER_TREE
        )
        return combined.to(expert_outputs.dtype)
