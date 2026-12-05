# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tensor and routing contract for the BAGEL routed SwiGLU MLP."""

import torch
from torch import Tensor

BAGEL_HIDDEN_SIZE = 3584
BAGEL_INTERMEDIATE_SIZE = 18944


def validate_mot_swiglu_mlp_inputs(
    x: Tensor,
    und_gate_up_weight: Tensor,
    und_down_weight: Tensor,
    gen_gate_up_weight: Tensor,
    gen_down_weight: Tensor,
    und_indices: Tensor,
    gen_indices: Tensor,
    *,
    allowed_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16,),
) -> tuple[Tensor, Tensor]:
    """Validate operands and return the complete partition as int64 indices."""
    operands = {
        "x": x,
        "und_gate_up_weight": und_gate_up_weight,
        "und_down_weight": und_down_weight,
        "gen_gate_up_weight": gen_gate_up_weight,
        "gen_down_weight": gen_down_weight,
    }
    for name, tensor in operands.items():
        if tensor.ndim != 2:
            raise ValueError(f"{name} must be 2-D")
        if tensor.dtype not in allowed_dtypes:
            expected = (
                "torch.bfloat16"
                if allowed_dtypes == (torch.bfloat16,)
                else ", ".join(str(d) for d in allowed_dtypes)
            )
            raise TypeError(f"{name} must have dtype {expected}")
        if tensor.device != x.device:
            raise ValueError(f"{name} must be on {x.device}")

    tokens, hidden = x.shape
    packed_width, gate_up_hidden = und_gate_up_weight.shape
    intermediate = packed_width // 2
    if hidden == 0 or intermediate == 0 or packed_width % 2:
        raise ValueError("H and I must be positive and gate/up must have an even first dimension")
    if gen_gate_up_weight.shape != und_gate_up_weight.shape:
        raise ValueError("und and gen gate/up weights must have the same shape")
    if gen_down_weight.shape != und_down_weight.shape:
        raise ValueError("und and gen down weights must have the same shape")
    if gate_up_hidden != hidden or und_down_weight.shape != (hidden, intermediate):
        raise ValueError("gate/up and down weights must have shapes [2I, H] and [H, I]")

    for name, indices in (("und_indices", und_indices), ("gen_indices", gen_indices)):
        if indices.ndim != 1:
            raise ValueError(f"{name} must be 1-D")
        if indices.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"{name} must have dtype torch.int32 or torch.int64")
        if indices.device != x.device:
            raise ValueError(f"{name} must be on {x.device}")

    if und_indices.numel() + gen_indices.numel() != tokens:
        raise ValueError("und_indices and gen_indices must cover every token")
    sorted_indices = torch.cat((und_indices, gen_indices)).sort().values
    if not (sorted_indices == torch.arange(tokens, device=x.device)).all().item():
        raise ValueError("routing indices must be a disjoint partition of [0, T)")
    return und_indices.to(torch.int64), gen_indices.to(torch.int64)
