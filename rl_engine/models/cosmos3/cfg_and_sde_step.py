# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""PyTorch reference for guiding and scoring recorded Cosmos3 transitions."""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor

from rl_engine.models.cosmos3.trajectory import Cosmos3Trajectory
from rl_engine.ops.sampling.sde_step import RecordedStep, score_tensor_step


def _velocity_fp32(name: str, value: Tensor, reference: Tensor) -> Tensor:
    if (
        value.shape != reference.shape
        or value.device != reference.device
        or value.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError(f"{name} must match recorded velocity shape and device in BF16 or FP32")
    return value.float()


def cfg_velocity(
    record: Cosmos3Trajectory,
    step: int,
    conditional: Tensor,
    unconditional: Tensor | None = None,
) -> Tensor:
    """Combine the supplied branch predictions at the recorded timestep in FP32."""
    if type(step) is not int or not 0 <= step < record.all_timesteps.shape[1]:
        raise ValueError("step must be a recorded denoising index")
    reference = record.velocity[:, step]
    cond = _velocity_fp32("conditional", conditional, reference)
    if record.guidance_scale <= 1.0:
        return cond
    interval = record.guidance_interval
    timestep = record.all_timesteps[:, step]
    if interval is None:
        active = torch.ones_like(timestep, dtype=torch.bool)
    else:
        low, high = interval
        # Match the native Python-float bounds without rounding them to FP32.
        timestep = timestep.double()
        active = (timestep >= low) & (timestep <= high)
    if not active.any():
        return cond
    if unconditional is None:
        raise ValueError("active guidance requires unconditional predictions")
    uncond = _velocity_fp32("unconditional", unconditional, reference)
    guided = uncond + record.guidance_scale * (cond - uncond)
    return torch.where(active.reshape(-1, *([1] * (cond.ndim - 1))), guided, cond)


def score_recorded_step(
    record: Cosmos3Trajectory,
    step: int,
    *,
    sigmas: Tensor,
    noise_level: float,
    sde_type: Literal["sde", "cps"],
    include_logprob_normalizer: bool = True,
) -> RecordedStep:
    """Score the observed next latent with the full shared scheduler grid."""
    if type(step) is not int or step not in record.sde_steps:
        raise ValueError("step must be one of the recorded stochastic steps")
    sample = record.all_latents[:, step]
    steps = record.all_timesteps.shape[1]
    if (
        sigmas.shape != (steps + 1,)
        or sigmas.dtype != torch.float32
        or sigmas.device != sample.device
        or not torch.isfinite(sigmas).all()
        or sigmas[0] > 1
        or sigmas[-1] < 0
        or not (sigmas[:-1] > sigmas[1:]).all()
    ):
        raise ValueError("sigmas must be the complete descending FP32 grid in [0, 1]")
    if not torch.equal(record.sigma, sigmas[:-1].expand_as(record.sigma)) or not torch.equal(
        record.sigma_next, sigmas[1:].expand_as(record.sigma_next)
    ):
        raise ValueError("sigmas must match the recorded sigma pairs")
    if sde_type == "cps" and step == steps - 1:
        raise ValueError("the final CPS denoising step is outside the stochastic window")

    return score_tensor_step(
        sample,
        record.velocity[:, step],
        record.all_next_latents[:, step],
        sigma=sigmas[step],
        sigma_next=sigmas[step + 1],
        sigma_max=sigmas[1],
        noise_level=noise_level,
        sde_type=sde_type,
        include_logprob_normalizer=include_logprob_normalizer,
    )
