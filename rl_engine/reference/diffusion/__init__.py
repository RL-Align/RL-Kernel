# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Eager BAGEL transition and Gaussian log-density reference."""

import math
from collections.abc import Sequence

import torch

from rl_engine.contracts.operators.bagel_flow_sde import BagelSDEStep, validate_inputs


def bagel_flow_sde_reference(
    sample: torch.Tensor,
    velocity: torch.Tensor,
    step: BagelSDEStep,
    *,
    noise: torch.Tensor | None = None,
    observed_next: torch.Tensor | None = None,
    valid_tokens: Sequence[int] | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent eager formula, with FP64 available for mathematical comparisons."""
    data, lengths = validate_inputs(sample, velocity, noise, observed_next, valid_tokens)
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("the reference dtype must be FP32 or FP64")

    t, next_t, eta = torch.tensor(
        (step.timestep, step.next_timestep, step.noise_level), dtype=dtype, device="cpu"
    )
    dt = t - next_t
    denominator = 1.0 - (next_t if step.timestep == 1.0 else t)
    scaled_variance = eta.square() * (dt / denominator)
    std = (scaled_variance * t).sqrt()
    std_value = std.item()
    if not 0.0 < std_value < math.inf:
        raise ValueError("SDE variance must be positive and finite")
    correction = 0.5 * scaled_variance
    sample_scale = (1.0 - correction).item()
    velocity_scale = (-(dt + correction * (1.0 - t))).item()
    normalizer = (std.log() + 0.5 * math.log(2.0 * math.pi)).item()

    mean = sample.to(dtype) * sample_scale + velocity.to(dtype) * velocity_scale
    data = data.to(dtype, copy=observed_next is not None and lengths is None)
    padding = None
    if lengths is not None:
        token_ids = torch.arange(sample.size(1), device=sample.device)
        counts = torch.tensor(lengths, device=sample.device)
        padding = (token_ids >= counts[:, None]).unsqueeze(-1)
        mean = mean.masked_fill(padding, 0)
        data = data.masked_fill(padding, 0)

    action = (mean + data * std_value).detach() if observed_next is None else data
    standardized = (action - mean) / std_value
    log_density = -0.5 * standardized.square() - normalizer
    if padding is not None:
        log_density = log_density.masked_fill(padding, 0)
    return action, log_density.sum(dim=(1, 2))


class BagelFlowSDEReference:
    """Eager FP32 operator and independent FP64 accuracy target."""

    backend_id = "rlkernel.pytorch.bagel_flow_sde_step_logp"
    op_class = "reduction"

    __call__ = staticmethod(bagel_flow_sde_reference)

    @staticmethod
    def forward_fp64(*args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        return bagel_flow_sde_reference(*args, **kwargs, dtype=torch.float64)
