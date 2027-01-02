# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Stable, device-local routing metadata for a token-major MoE router."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import Tensor

_ID_DTYPES = (torch.int32, torch.int64)


@dataclass(frozen=True)
class MoEDispatchPlan:
    """One packed row per router slot. All indices are int64 on the input device.

    T tokens with K slots produce R = T * K rows, grouped by expert ID.
    Equal expert IDs retain the input order, first by token and then by slot.
    """

    expert_counts: Tensor
    """[E] Number of routes for each expert, including zeros for idle experts."""

    expert_offsets: Tensor
    """[E + 1] Rows for expert e span [offsets[e], offsets[e + 1]). The last entry is R."""

    row_to_expert: Tensor
    """[R] Selected expert ID for each packed row."""

    row_to_token: Tensor
    """[R] Source token index for each packed row, used to gather hidden states."""

    row_to_slot: Tensor
    """[R] Original router slot within the source token, in [0, K)."""

    slot_to_row: Tensor
    """[T, K] Inverse map from (token, slot) to the packed row before transport."""


def _validate_inputs(expert_ids: Tensor, num_experts: int) -> None:
    """Keep the expert count explicit so an empty batch still describes all experts."""
    if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts < 1:
        raise ValueError(f"num_experts must be a positive integer, got {num_experts!r}")
    if expert_ids.ndim != 2 or expert_ids.size(1) < 1:
        raise ValueError(
            "expert_ids must have shape [tokens, top_k] with top_k > 0, "
            f"got expert_ids.shape={expert_ids.shape}"
        )
    if expert_ids.dtype not in _ID_DTYPES:
        raise TypeError(f"expert_ids must have dtype in {_ID_DTYPES}, got {expert_ids.dtype}")


class MoEDispatchPlanOp(torch.nn.Module, ABC):
    """Prepare a stable local permutation before expert execution or EP communication."""

    family: str
    """Backend used to build the expert ranges and inverse permutation."""

    def forward(self, expert_ids: Tensor, num_experts: int) -> MoEDispatchPlan:
        """Group expert_ids[token, slot] without dropping or merging repeated routes.

        The router owns expert selection. A slot's identity is its position in the
        input, even when another slot of the same token names the same expert.
        """
        _validate_inputs(expert_ids, num_experts)
        top_k = expert_ids.size(1)
        flat_ids = expert_ids.resolve_neg().reshape(-1).long()
        # Flat position token * top_k + slot uniquely identifies a route.
        # The stable sort preserves this order within every expert's segment.
        ordered = flat_ids.sort(stable=True)
        sorted_ids = ordered.values
        if sorted_ids.numel():
            # Sorted endpoints suffice. Keep the bounds check on the device.
            valid = (sorted_ids[0] >= 0) & (sorted_ids[-1] < num_experts)
            torch._assert_async(valid, f"expert_ids must be in [0, {num_experts})")

        return self._build_plan(sorted_ids, ordered.indices, top_k, num_experts)

    @abstractmethod
    def _build_plan(
        self, sorted_ids: Tensor, flat_positions: Tensor, top_k: int, num_experts: int
    ) -> MoEDispatchPlan:
        """Find expert boundaries and decode the original position of every sorted row."""
