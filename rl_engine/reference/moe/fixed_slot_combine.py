# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""PyTorch reference for the top-eight routed expert sum."""

from __future__ import annotations

import torch
from torch import Tensor
from typing_extensions import override

from rl_engine.ops.moe.fixed_slot_combine import TOP_K, FixedSlotCombineOp
from rl_engine.reference.reduction import ordered


class PyTorchFixedSlotCombineOp(FixedSlotCombineOp):
    """Gather the returned rows into router order before weighting each logical slot."""

    family = "pytorch"

    @override
    def supported_device_types(self) -> tuple[str, ...] | None:
        """Accept any device supported by the underlying PyTorch operations."""
        return None

    @override
    @torch.no_grad()
    def combine(self, expert_outputs: Tensor, gate_weights: Tensor, slot_to_row: Tensor) -> Tensor:
        """Gather with the prepared row map and round each product and pairwise sum to FP32."""
        tokens = gate_weights.size(0)
        hidden = expert_outputs.size(1)
        # Each group of eight indices belongs to one token, in its original slot order.
        rows = expert_outputs.index_select(0, slot_to_row.flatten())
        slots = rows.view(tokens, TOP_K, hidden)
        # A slot has one FP32 weight shared by all hidden columns in its expert row.
        weighted = slots.to(torch.float32) * gate_weights.unsqueeze(-1)

        # Reduce the slot axis of [tokens, slots, hidden] independently for each column.
        combined = ordered.sum(
            weighted, axis=1, reduction_ordering=ordered.ReductionOrdering.INNER_TREE
        )
        return combined.to(expert_outputs.dtype)
