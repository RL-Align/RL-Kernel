# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tensor contract for one shared SwiGLU expert and its learned scalar gate."""

import torch
from torch import Tensor

BACKEND_ID = "rlkernel.moe.shared_expert.cuda.bf16_gate_up.v1"
FP32_BACKEND_ID = "rlkernel.moe.shared_expert.cuda.fp32.v1"
HIDDEN_SIZE = 2048
INTERMEDIATE_SIZE = 512


def validate_shared_expert(
    x: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    shared_gate_weight: Tensor,
) -> None:
    """Check model layout before dispatch, including for an empty token group."""
    for name, value in (
        ("x", x),
        ("gate_weight", gate_weight),
        ("up_weight", up_weight),
        ("down_weight", down_weight),
        ("shared_gate_weight", shared_gate_weight),
    ):
        if not isinstance(value, Tensor):
            raise TypeError(f"{name} must be a tensor")
        if value.layout != torch.strided or value.is_nested or value.ndim != 2:
            raise ValueError(f"{name} must be a strided rank-2 tensor")
        if value.device != x.device:
            raise ValueError(f"{name} must be on the same device as x")
        if value.dtype != x.dtype:
            raise TypeError(f"{name} must have the same dtype as x")

    hidden = x.size(1)
    width = gate_weight.size(0)
    if hidden == 0 or width == 0:
        raise ValueError("hidden and intermediate widths must be positive")
    for name, weight, shape in (
        ("gate_weight", gate_weight, (width, hidden)),
        ("up_weight", up_weight, (width, hidden)),
        ("down_weight", down_weight, (hidden, width)),
        ("shared_gate_weight", shared_gate_weight, (1, hidden)),
    ):
        if weight.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {tuple(weight.shape)}")
