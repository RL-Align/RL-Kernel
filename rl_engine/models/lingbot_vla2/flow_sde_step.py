# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The Flow-SDE step of RLinf 926e01daf04e (Apache-2.0), RFC #1539 row 19.

Same operations in the same order as ``lingbotvlav2/utils.py`` there, so the bits are equal.
"""

from typing import NamedTuple

import torch

ACTION_DIM = 14


class FlowStep(NamedTuple):
    """Next state and mean [B, 50, 55], ``std`` [B], log-probability [B, 50, 14]."""

    x_next: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor
    log_prob: torch.Tensor


def get_timesteps(num_steps: int, device: torch.device | str) -> torch.Tensor:
    """The N + 1 times from 1 to 0 in FP32."""
    return torch.linspace(1, 0, num_steps + 1, dtype=torch.float32, device=device)


def flow_sde_step(
    x_t: torch.Tensor,
    v_t: torch.Tensor,
    timesteps: torch.Tensor,
    indices: torch.Tensor,
    action_joint_mask: torch.Tensor,
    *,
    noise_level: float,
    noise: torch.Tensor | None = None,
    x_next: torch.Tensor | None = None,
) -> FlowStep:
    """One denoising step, in FP32, for the sampler with ``noise`` or the scorer with ``x_next``.

    ``indices`` has the step of each sample, and ``action_joint_mask`` [55] marks the dimensions
    that the robot decodes. ``noise_level`` 0 gives the deterministic step, whose log-probability
    is 0. The log-probability always comes from the next state, never from the noise.
    """
    if int(action_joint_mask.sum()) != ACTION_DIM:
        raise ValueError(f"the log-probability covers the {ACTION_DIM} decoded dimensions only")
    time, time_next = (timesteps[i][:, None, None] for i in (indices, indices + 1))
    delta = time - time_next
    # At t = 1 the noise scale would divide by zero, and the second time takes its place there.
    sigma_squared = noise_level**2 * time / torch.where(time == 1, delta, 1 - time)
    mean = x_t - delta * v_t
    if noise_level:
        mean = mean - sigma_squared * delta / (2 * time) * (x_t + (1 - time) * v_t)
    std = torch.sqrt(delta * sigma_squared)
    if x_next is None:
        assert noise is not None
        x_next = mean if noise_level == 0 else mean + std * noise
    normal = torch.distributions.Normal(mean, torch.where(std == 0, 1, std), validate_args=False)
    log_prob = torch.where(std == 0, 0, normal.log_prob(x_next))[..., action_joint_mask]
    return FlowStep(x_next, mean, std[:, 0, 0], log_prob)
