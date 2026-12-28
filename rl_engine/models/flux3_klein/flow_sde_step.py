# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The Flow-GRPO steps of FLUX.3 Klein, RFC #1477 row 14.

``flow_sde_step`` has the operations of Miles 300da2ae78bf and ``flow_ode_step`` those of SGLang
9ac3a64545c4, both Apache-2.0, in the same order, so one sample gets equal bits.
"""

import math
from typing import NamedTuple

import torch


class SdeStep(NamedTuple):
    """Next latent and its mean, then log-probability and ``noise_std`` for each sample."""

    prev_sample: torch.Tensor
    log_prob: torch.Tensor
    prev_mean: torch.Tensor
    noise_std: torch.Tensor


def flow_sde_step(
    model_output: torch.Tensor,
    sample: torch.Tensor,
    sigmas: torch.Tensor,
    next_sigmas: torch.Tensor,
    sigma_max: torch.Tensor,
    *,
    noise_level: float,
    noise: torch.Tensor | None = None,
    prev_sample: torch.Tensor | None = None,
) -> SdeStep:
    """One FP32 step, for the engine with ``noise`` or the trainer with a recorded ``prev_sample``.

    The sigmas have the shape [B], and ``sigma_max`` is the second one of the schedule. The
    log-probability always comes from the next latent, never from the noise.
    """
    model_output, sample = model_output.float(), sample.float()
    view = (-1, *[1] * (sample.ndim - 1))
    sigma, next_sigma, sigma_max = (x.view(view) for x in (sigmas, next_sigmas, sigma_max))
    dt = next_sigma - sigma
    # At sigma = 1 the noise scale would divide by zero, and sigma_max takes its place there.
    guarded = torch.where(torch.isclose(sigma, sigma.new_tensor(1.0)), sigma_max, sigma)
    std_dev_t = torch.sqrt(sigma / (1 - guarded)) * noise_level
    prev_mean = (
        sample * (1 + std_dev_t**2 / (2 * sigma) * dt)
        + model_output * (1 + std_dev_t**2 * (1 - sigma) / (2 * sigma)) * dt
    )
    noise_std = std_dev_t * torch.sqrt(-dt)
    if not (noise_std > 0).all():
        raise ValueError("a step without added noise has no log-probability")
    if prev_sample is None:
        assert noise is not None
        prev_sample = prev_mean + noise * noise_std
    log_prob = (
        -((prev_sample - prev_mean) ** 2) / (2 * noise_std**2)
        - torch.log(noise_std)
        - math.log(math.sqrt(2 * math.pi))
    )
    # A mean over all samples at once can give a sample other bits than the sample has alone.
    log_prob = torch.stack([x.mean() for x in log_prob])
    return SdeStep(prev_sample, log_prob, prev_mean, noise_std.view(-1))


def flow_ode_step(
    model_output: torch.Tensor,
    sample: torch.Tensor,
    sigma: torch.Tensor,
    next_sigma: torch.Tensor,
) -> torch.Tensor:
    """Next latent in FP32 without noise. All samples share the two scalar sigmas.

    A scalar does not promote the BF16 ``model_output``. ``dt`` and its product round to BF16.
    """
    return sample + (next_sigma - sigma) * model_output
