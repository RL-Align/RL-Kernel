# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Public entry point for the gated shared expert."""

from torch import Tensor

from rl_engine.runtime.registry import kernel_registry


def shared_expert(
    x: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    shared_gate_weight: Tensor,
) -> Tensor:
    """Return the gated shared contribution for the original, unexpanded token rows.

    Inputs are BF16 on one Hopper. Pass [T,2048] rows, [512,2048] gate and
    up weights, [2048,512] down weights and a separate [1,2048] gate vector.
    Gate/up use BF16 products with FP32 accumulation in both training and rollout.
    Add the returned [T,2048] tensor once to the restored routed result.
    """
    if not isinstance(x, Tensor):
        raise TypeError("x must be a tensor")
    op = kernel_registry.get_op("shared_expert", device=x.device)
    return op(x, gate_weight, up_weight, down_weight, shared_gate_weight)
