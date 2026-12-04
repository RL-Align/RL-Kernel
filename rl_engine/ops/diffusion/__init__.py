# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Public BAGEL shifted schedule and SDE step."""

import math
from collections.abc import Sequence

import torch

from rl_engine.contracts.operators.bagel_flow_sde import BagelSDEStep
from rl_engine.reference.diffusion import bagel_flow_sde_reference
from rl_engine.runtime.registry import kernel_registry

__all__ = ["BagelSDEStep", "bagel_flow_sde_step_logp", "bagel_shifted_schedule"]


def bagel_shifted_schedule(num_timesteps: int, timestep_shift: float) -> torch.Tensor:
    """Build the N-point grid on CPU in FP64, and store it as FP32."""
    if type(num_timesteps) is not int or num_timesteps < 2:
        raise ValueError("num_timesteps must be an integer of at least two")
    if (
        isinstance(timestep_shift, bool)
        or not isinstance(timestep_shift, (int, float))
        or not math.isfinite(timestep_shift)
        or timestep_shift <= 0.0
    ):
        raise ValueError("timestep_shift must be positive and finite")
    grid = torch.linspace(1.0, 0.0, num_timesteps, dtype=torch.float64, device="cpu")
    weighted = timestep_shift * grid
    shifted = (weighted / ((1.0 - grid) + weighted)).float()
    if not bool((shifted[:-1] > shifted[1:]).all()):
        raise ValueError("the shifted schedule must be strictly decreasing in FP32")
    return shifted


def bagel_flow_sde_step_logp(
    sample: torch.Tensor,
    velocity: torch.Tensor,
    step: BagelSDEStep,
    *,
    noise: torch.Tensor | None = None,
    observed_next: torch.Tensor | None = None,
    valid_tokens: Sequence[int] | None = None,
    backend: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample with explicit noise or score a recorded action and return per-request logp."""
    if not isinstance(step, BagelSDEStep):
        raise TypeError("step must be a BagelSDEStep")
    if backend not in ("auto", "cuda", "pytorch"):
        raise ValueError(f"unsupported BAGEL SDE backend: {backend!r}")
    if sample.device.type not in ("cpu", "cuda") or (
        sample.is_cuda and torch.version.hip is not None
    ):
        raise ValueError("the BAGEL SDE operator supports CPU and NVIDIA CUDA tensors")
    if backend == "cuda" and not sample.is_cuda:
        raise ValueError("backend='cuda' requires an NVIDIA CUDA tensor")

    op = (
        bagel_flow_sde_reference
        if backend == "pytorch"
        else kernel_registry.get_op("bagel_flow_sde_step_logp", device=sample.device)
    )
    return op(
        sample, velocity, step, noise=noise, observed_next=observed_next, valid_tokens=valid_tokens
    )
