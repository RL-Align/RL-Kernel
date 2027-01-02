# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch oracle for a single expert. Autograd differentiates the split projections."""

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.contracts.operators.per_expert_mlp import validate_per_expert_mlp


def per_expert_mlp_reference(x_e: Tensor, gate_up_weight: Tensor, down_weight: Tensor) -> Tensor:
    """Pass FP32 or FP64 leaves to retain unrounded gradients on the original inputs."""
    validate_per_expert_mlp(x_e, gate_up_weight, down_weight)
    if x_e.dtype not in (torch.float32, torch.float64):
        raise TypeError("per_expert_mlp_reference requires FP32 or FP64 inputs")
    gate, up = gate_up_weight.chunk(2, dim=0)
    with torch.autocast(x_e.device.type, enabled=False):
        return F.linear(F.silu(F.linear(x_e, gate)) * F.linear(x_e, up), down_weight)
