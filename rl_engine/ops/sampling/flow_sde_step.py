# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The Flow-SDE step of RLinf 926e01daf04e (Apache-2.0), RFC #1538 row 15.

Same operations in the same order as ``openpi/sampling/rl_sampler.py`` there, so the bits are equal.
"""

import math
from typing import NamedTuple

import torch


class FlowStep(NamedTuple):
    """Next state, mean and log-probability in the shape of the state, ``std`` for each sample."""

    x_next: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor
    log_prob: torch.Tensor


def get_timesteps(num_steps: int, device: torch.device | str) -> torch.Tensor:
    """The N + 1 times 1, (N - 1) / N to 1 / N, and 0 in FP32."""
    times = torch.linspace(1, 1 / num_steps, num_steps, dtype=torch.float32, device=device)
    return torch.cat([times, times.new_zeros(1)])


def flow_sde_step(
    x_t: torch.Tensor,
    v_t: torch.Tensor,
    timesteps: torch.Tensor,
    index: torch.Tensor,
    *,
    noise_level: float,
    noise: torch.Tensor | None = None,
    x_next: torch.Tensor | None = None,
) -> FlowStep:
    """One denoising step, in FP32, for the sampler with ``noise`` or the scorer with ``x_next``.

    ``x_t`` and ``v_t`` have the shape [B, H, D], and ``index`` is the step of each sample.
    ``noise_level`` 0 gives the deterministic step, whose log-probability is 0. The
    log-probability always comes from the next state, never from the noise.
    """
    # At t = 1 the noise scale would divide by zero, and the second time takes its place there.
    guarded = torch.where(timesteps == 1, timesteps[1], timesteps)
    sigmas = noise_level * torch.sqrt(timesteps / (1 - guarded))
    time, time_next, sigma = (
        x[:, None, None] for x in (timesteps[index], timesteps[index + 1], sigmas[index])
    )
    delta = time - time_next
    x0_weight = 1 - (time - delta)
    x1_weight = (time - delta) - sigma * sigma * delta / (2 * time)
    mean = (x_t - v_t * time) * x0_weight + (x_t + v_t * (1 - time)) * x1_weight
    std = torch.sqrt(delta) * sigma
    if x_next is None:
        assert noise is not None
        x_next = mean + noise * std
    scale = torch.where(std == 0, 1, std)
    residual = (x_next - mean) / scale
    log_prob = -torch.log(scale) - 0.5 * math.log(2 * math.pi) - 0.5 * residual**2
    return FlowStep(x_next, mean, std[:, 0, 0], torch.where(std == 0, 0, log_prob))
