# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ideal FP64 and native PyTorch BF16 references for the routed SwiGLU MLP."""

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.contracts.operators.mot_routes import MotRoutes
from rl_engine.contracts.operators.mot_swiglu_mlp import validate_mot_swiglu_mlp_inputs


def _routed_mlp(
    x: Tensor,
    und_gate_up_weight: Tensor,
    und_down_weight: Tensor,
    gen_gate_up_weight: Tensor,
    gen_down_weight: Tensor,
    und_indices: Tensor,
    gen_indices: Tensor,
) -> Tensor:
    y = torch.empty_like(x)
    for indices, gate_up, down in (
        (und_indices, und_gate_up_weight, und_down_weight),
        (gen_indices, gen_gate_up_weight, gen_down_weight),
    ):
        gate, up = F.linear(x.index_select(0, indices), gate_up).chunk(2, dim=-1)
        y.index_copy_(0, indices, F.linear(F.silu(gate) * up, down))
    return y


def mot_swiglu_mlp_fp64(
    x: Tensor,
    und_gate_up_weight: Tensor,
    und_down_weight: Tensor,
    gen_gate_up_weight: Tensor,
    gen_down_weight: Tensor,
    und_indices: Tensor | None = None,
    gen_indices: Tensor | None = None,
    *,
    routes: MotRoutes | None = None,
) -> Tensor:
    """Evaluate the ideal MLP in FP64 and let PyTorch differentiate its formula.

    Pass FP64 leaves to obtain unrounded FP64 gradients. BF16 inputs also work
    and produce FP64 outputs, with gradients cast to the leaf dtype by autograd.
    """
    und_indices, gen_indices = validate_mot_swiglu_mlp_inputs(
        x,
        und_gate_up_weight,
        und_down_weight,
        gen_gate_up_weight,
        gen_down_weight,
        und_indices,
        gen_indices,
        routes=routes,
        allowed_dtypes=(torch.bfloat16, torch.float32, torch.float64),
    )
    return _routed_mlp(
        x.double(),
        und_gate_up_weight.double(),
        und_down_weight.double(),
        gen_gate_up_weight.double(),
        gen_down_weight.double(),
        und_indices,
        gen_indices,
    )


def native_mot_swiglu_mlp(
    x: Tensor,
    und_gate_up_weight: Tensor,
    und_down_weight: Tensor,
    gen_gate_up_weight: Tensor,
    gen_down_weight: Tensor,
    und_indices: Tensor | None = None,
    gen_indices: Tensor | None = None,
    *,
    routes: MotRoutes | None = None,
) -> Tensor:
    """Benchmark baseline using eager BF16 linear, SiLU and multiplication."""
    und_indices, gen_indices = validate_mot_swiglu_mlp_inputs(
        x,
        und_gate_up_weight,
        und_down_weight,
        gen_gate_up_weight,
        gen_down_weight,
        und_indices,
        gen_indices,
        routes=routes,
    )
    return _routed_mlp(
        x,
        und_gate_up_weight,
        und_down_weight,
        gen_gate_up_weight,
        gen_down_weight,
        und_indices,
        gen_indices,
    )


class NativeMotSwiGLUMLPOp:
    """Native BF16 baseline with an ideal FP64 validation method."""

    op_class = "reduction"
    __call__ = staticmethod(native_mot_swiglu_mlp)
    forward_fp64 = staticmethod(mot_swiglu_mlp_fp64)
