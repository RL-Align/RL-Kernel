# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Public entry point for the single-expert MoE baseline."""

from torch import Tensor

from rl_engine.runtime.registry import kernel_registry


def per_expert_mlp(x_e: Tensor, gate_up_weight: Tensor, down_weight: Tensor) -> Tensor:
    """Return unweighted [M,H] rows for one expert, in the supplied order.

    Pass BF16 hidden states [M,H], stacked gate then up weights [2I,H] and
    down weights [H,I] on one Hopper. Remove padding before calling. Route
    weights and the scatter back to token order belong to the caller.
    """
    if not isinstance(x_e, Tensor):
        raise TypeError("x_e must be a tensor")
    op = kernel_registry.get_op("per_expert_mlp", device=x_e.device)
    return op(x_e, gate_up_weight, down_weight)
