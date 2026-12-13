# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared input contract for one bias-free, unweighted SwiGLU expert."""

import torch
from torch import Tensor

BACKEND_ID = "rlkernel.moe.per_expert_mlp.cuda.fp32.v1"


def validate_per_expert_mlp(x_e: Tensor, gate_up_weight: Tensor, down_weight: Tensor) -> None:
    """Validate the logical slice before dispatch, including when M is zero."""
    for name, t in (("x_e", x_e), ("gate_up_weight", gate_up_weight), ("down_weight", down_weight)):
        if not isinstance(t, Tensor):
            raise TypeError(f"{name} must be a tensor")
        if t.layout != torch.strided or t.is_nested or t.ndim != 2:
            raise ValueError(f"{name} must be a strided rank-2 tensor")
        if t.device != x_e.device:
            raise ValueError(f"{name} must be on the same device as x_e")
        if t.dtype != x_e.dtype:
            raise TypeError(f"{name} must have the same dtype as x_e")

    hidden = x_e.size(1)
    intermediate = down_weight.size(1)
    if hidden == 0 or intermediate == 0:
        raise ValueError("hidden and intermediate widths must be positive")
    if down_weight.size(0) != hidden:
        raise ValueError(f"down_weight must have shape [{hidden}, I]")
    if gate_up_weight.shape != (2 * intermediate, hidden):
        raise ValueError(f"gate_up_weight must have shape [{2 * intermediate}, {hidden}]")
