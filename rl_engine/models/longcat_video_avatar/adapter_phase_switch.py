# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Add frozen distillation deltas without mutating the projection or its adapters."""

import torch
from torch import nn

from .distill_adapter_loader import DistillFactors
from .schedule_phase_plan import PHASES


def adapter_linear(
    x: torch.Tensor,
    base: nn.Linear,
    dmd: DistillFactors,
    opsd: DistillFactors,
    *,
    step: int,
    mix_steps: int = PHASES.count("dmd"),
    mix_alpha: float = 1.0,
) -> torch.Tensor:
    """Apply active branches to the same input, with factors already on x.device."""
    if type(step) is not int or not 0 <= step < len(PHASES):
        raise IndexError("expected an AI2V step in [0, 7]")
    if type(mix_steps) is not int or not 0 <= mix_steps <= len(PHASES):
        raise ValueError("invalid number of mixed steps")
    if not 0 <= mix_alpha <= 1:
        raise ValueError("mix_alpha must be in [0, 1]")

    # Match the upstream eager graph. Moving base last changes mixed BF16 input gradients.
    # Call order alone does not guarantee the same accumulation in a different graph.
    plain = base(x)
    alpha = mix_alpha if step < mix_steps else 0.0
    if alpha == 0:
        delta = opsd.delta(x)
    elif alpha == 1:
        delta = dmd.delta(x)
    else:
        delta = dmd.delta(x, multiplier=alpha) + opsd.delta(x, multiplier=1 - alpha)
    return plain + delta
