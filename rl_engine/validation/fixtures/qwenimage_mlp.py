# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Seeded MLP-boundary values at the Qwen-Image request layouts."""

import torch

from rl_engine.reference.model_specific.qwenimage.tp_mlp_gemm_gelu import HIDDEN, INTERMEDIATE
from rl_engine.validation.fixtures.qwenimage_attn_out import make_projection_workload
from rl_engine.validation.fixtures.qwenimage_qkv import QKV_LAYOUTS as MLP_LAYOUTS
from rl_engine.validation.fixtures.qwenimage_qkv import QKV_WORKLOADS as MLP_WORKLOADS
from rl_engine.validation.fixtures.qwenimage_qkv import (
    canonical_qkv_indices as canonical_mlp_indices,
)
from rl_engine.validation.fixtures.qwenimage_qkv import qkv_workload_rows as mlp_workload_rows


def make_mlp_workload(name, device, seed=386):
    """Reuse logical row identities and call cuts; each stream owns its parameters."""
    generator = torch.Generator().manual_seed(seed + 1)

    def rand(shape, scale):
        return (torch.randn(shape, generator=generator) * scale).to(
            device=device, dtype=torch.bfloat16
        )

    def parameters(_input_rand):
        return {
            "up_weight": rand((INTERMEDIATE, HIDDEN), HIDDEN**-0.5),
            "up_bias": rand((INTERMEDIATE,), 0.1),
            "down_weight": rand((HIDDEN, INTERMEDIATE), INTERMEDIATE**-0.5),
            "down_bias": rand((HIDDEN,), 0.1),
        }

    fixture = make_projection_workload(
        name,
        torch.bfloat16,
        device,
        seed,
        parameters,
        "mlp_input",
        "seeded MLP-boundary values at model-derived token layouts",
    )
    fixture["metadata"]["intermediate_width"] = INTERMEDIATE
    fixture["metadata"]["parameter_seed"] = seed + 1
    return fixture


__all__ = [
    "MLP_LAYOUTS",
    "MLP_WORKLOADS",
    "canonical_mlp_indices",
    "make_mlp_workload",
    "mlp_workload_rows",
]


def make_inputs(rows, seed=386, device="cuda"):
    generator = torch.Generator().manual_seed(seed)

    def rand(shape, scale=1):
        return (torch.randn(shape, generator=generator) * scale).to(
            device=device, dtype=torch.bfloat16
        )

    x = rand((rows, HIDDEN))
    parameters = (
        rand((INTERMEDIATE, HIDDEN), HIDDEN**-0.5),
        rand((INTERMEDIATE,), 0.1),
        rand((HIDDEN, INTERMEDIATE), INTERMEDIATE**-0.5),
        rand((HIDDEN,), 0.1),
    )
    grad = rand(x.shape, HIDDEN**-0.5)
    keys = torch.stack(
        (torch.zeros(rows, device=device, dtype=torch.int64), torch.arange(rows, device=device)), 1
    )
    return x, parameters, grad, keys
