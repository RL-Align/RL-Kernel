# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Independent PyTorch formula for the shared branch before routed addition."""

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.contracts.operators.shared_expert import validate_shared_expert


def shared_expert_reference(
    x: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    shared_gate_weight: Tensor,
) -> Tensor:
    """Differentiate with FP32 or FP64 leaves. Disable TF32 for CUDA reference runs."""
    validate_shared_expert(x, gate_weight, up_weight, down_weight, shared_gate_weight)
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError("shared_expert_reference requires FP32 or FP64 inputs")
    with torch.autocast(x.device.type, enabled=False):
        hidden = F.silu(F.linear(x, gate_weight)) * F.linear(x, up_weight)
        branch = F.linear(hidden, down_weight)
        probability = F.linear(x, shared_gate_weight).sigmoid()
        return branch * probability
