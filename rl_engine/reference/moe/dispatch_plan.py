# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""PyTorch reference for the integer MoE dispatch plan."""

from __future__ import annotations

import torch
from torch import Tensor
from typing_extensions import override

from rl_engine.ops.moe.dispatch_plan import MoEDispatchPlan, MoEDispatchPlanOp


class PyTorchMoEDispatchPlanOp(MoEDispatchPlanOp):
    """Locate each expert's first row and scatter the inverse permutation."""

    family = "pytorch"

    @override
    def _build_plan(
        self, sorted_ids: Tensor, flat_positions: Tensor, top_k: int, num_experts: int
    ) -> MoEDispatchPlan:
        """Use insertion points for the exclusive scan, including empty expert ranges."""
        device = sorted_ids.device
        boundaries = torch.arange(num_experts + 1, device=device, dtype=torch.int64)
        expert_offsets = torch.searchsorted(sorted_ids, boundaries)
        expert_counts = expert_offsets[1:] - expert_offsets[:-1]

        row_to_token = flat_positions // top_k
        row_to_slot = flat_positions % top_k
        packed_rows = torch.arange(flat_positions.numel(), device=device, dtype=torch.int64)
        # flat_positions is a permutation, so every destination is written exactly once.
        inverse = torch.empty_like(flat_positions)
        inverse.scatter_(0, flat_positions, packed_rows)
        return MoEDispatchPlan(
            expert_counts=expert_counts,
            expert_offsets=expert_offsets,
            row_to_expert=sorted_ids,
            row_to_token=row_to_token,
            row_to_slot=row_to_slot,
            slot_to_row=inverse.view(-1, top_k),
        )
