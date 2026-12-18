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

        # Keep the three levels explicit. A generic sum may pick a different
        # tree when the batch size, device or layout changes.
        pair01 = weighted[:, 0] + weighted[:, 1]
        pair23 = weighted[:, 2] + weighted[:, 3]
        pair45 = weighted[:, 4] + weighted[:, 5]
        pair67 = weighted[:, 6] + weighted[:, 7]
        combined = (pair01 + pair23) + (pair45 + pair67)
        return combined.to(expert_outputs.dtype)
