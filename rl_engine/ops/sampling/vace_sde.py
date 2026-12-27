# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The Gaussian step of Identity-GRPO for Wan VACE (RFC #1353 row 07).

Follows ``sde_step_with_logprob`` of alibaba/identity-grpo at c46b2c09dd4d (MIT, Copyright (c) 2025
Alibaba), file ``flow_grpo/diffusers_patch/wan_vace_pipeline_with_logprob.py``.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor

from rl_engine.reference.wan.timestep_condition import tree_sum_lastdim_fp32


class VaceSDEResult(NamedTuple):
    """FP32 results. ``std_dev_t`` is the standard deviation of the step, ``s * sqrt(-delta)``.

    The recipe has the same name for ``s`` alone where it computes the KL term. Its denominator
    ``2 * (s * sqrt(-delta))**2`` is ``2 * std_dev_t**2`` here.
    """

    prev_sample: Tensor  # [B, C, F, H, W]
    log_prob: Tensor  # [B]
    prev_sample_mean: Tensor  # [B, C, F, H, W]
    std_dev_t: Tensor  # [B, 1, 1, 1, 1], without gradient


def _fp32_scalar(value: float) -> Tensor:
    scalar = torch.tensor(value, dtype=torch.float32)
    if scalar.item() != value and not math.isnan(value):
        raise ValueError("a sigma given as a float must be an FP32 value of the table")
    return scalar


def _host_sigma(sigma: float | Tensor, batch: int) -> Tensor:
    if isinstance(sigma, float):
        sigma = _fp32_scalar(sigma)
    if not isinstance(sigma, Tensor) or sigma.dtype != torch.float32:
        raise TypeError("sigma and sigma_next must be Python floats or FP32 tensors")
    if sigma.ndim > 1 or sigma.numel() not in (1, batch):
        raise ValueError("sigma and sigma_next need one entry, or one for each sample")
    return sigma.cpu().reshape(-1).expand(batch)


@torch.no_grad()
def _step_coefficients(
    sigma: float | Tensor,
    sigma_next: float | Tensor,
    sigma_max: float,
    sigma_min: float,
    batch: int,
) -> Tensor:
    """Check one step per sample and return its coefficients, FP32 ``[6, B]`` on the host."""
    if not isinstance(sigma_max, float) or not isinstance(sigma_min, float):
        raise TypeError("sigma_max and sigma_min must be Python floats")
    sigma_max, sigma_min = _fp32_scalar(sigma_max).item(), _fp32_scalar(sigma_min).item()
    sigma, sigma_next = _host_sigma(sigma, batch), _host_sigma(sigma_next, batch)

    # Written so that NaN fails. Python floats are exact, FP32 comparisons would round the ends.
    start, end = sigma.double(), sigma_next.double()
    valid = (sigma_min >= 0) & (sigma_max < 1) & (end >= sigma_min) & (end < start) & (start <= 1)
    # Only the first step starts above the second entry of the table, and it ends there.
    valid &= (start <= sigma_max) | (end == sigma_max)
    if not valid.all():
        raise ValueError(
            "expected one step of a decreasing sigma table: sigma_min <= sigma_next < sigma <= 1, "
            "with sigma_max its second entry and sigma_min its last"
        )

    # The order of the operations is the recipe's: another one changes the bits of the mean.
    delta = sigma_next - sigma
    scale = sigma_min + (sigma_max - sigma_min) * sigma
    std = scale * torch.sqrt(-delta)
    twice_variance = 2 * std**2
    if not (twice_variance >= torch.finfo(torch.float32).tiny).all():
        raise ValueError("the step has no density: its variance is zero or subnormal")
    sample_weight = 1 + scale**2 / (2 * sigma) * delta
    velocity_weight = 1 + scale**2 * (1 - sigma) / (2 * sigma)
    # FP32 log differs between hosts and GPUs, so round the FP64 value once.
    log_std = std.double().log().float()
    return torch.stack((sample_weight, velocity_weight, delta, std, twice_variance, log_std))


def vace_sde_step(
    sample: Tensor,
    model_output: Tensor,
    sigma: float | Tensor,
    sigma_next: float | Tensor,
    *,
    sigma_max: float,
    sigma_min: float,
    noise: Tensor | None = None,
    prev_sample: Tensor | None = None,
) -> VaceSDEResult:
    """Sample the next latent from ``noise``, or score the fixed action ``prev_sample``.

    With ``delta = sigma_next - sigma`` and ``s = sigma_min + (sigma_max - sigma_min) * sigma``:

    - mean: ``x * (1 + s**2 * delta / (2 * sigma))
      + v * (1 + s**2 * (1 - sigma) / (2 * sigma)) * delta``
    - standard deviation: ``s * sqrt(-delta)``
    - log-probability: the average over channels, all latent frames, height and width, one value
      per sample. The sum has a fixed order, so the other samples of the batch do not change it.

    Args:
        sample: Latent ``x`` that enters the step, FP32 ``[B, C, F, H, W]``, with the reference
            frames.
        model_output: Velocity ``v`` after CFG, BF16 or FP32, same shape.
        sigma, sigma_next: The step, two neighbouring entries of the sigma table: a float, or an
            FP32 tensor with one entry or one per sample. They are checked on the host, so CUDA
            tensors synchronize.
        sigma_max: **Second** entry of the full sigma table, ``sigmas[1].item()``.
        sigma_min: Last entry of the full sigma table, ``sigmas[-1].item()``.
        noise: Standard normal noise, FP32, same shape.
        prev_sample: Action to score, FP32, same shape. It gets no gradient.

    Not checked here:

    - Whether the four sigmas are the right entries of one table. Values that fit together pass:
      ``sigmas[0]`` as ``sigma_max`` passes at every step if it is below 1. A caller with a record
      takes both ends from the record's table, not from its steps, which can be a part of it.
    - Whether ``prev_sample`` is the latent that left this step. Another latent, such as the one
      that entered it, gives a finite but wrong log-probability.
    - Reference frames that are missing in all tensors. Compare the frame count with the record.
    - NaN and Inf in the latents, which go into the result, and the scale and dtype of CFG.

    The gradient divides the FP32 rounding of the mean by the standard deviation, so its relative
    error grows when the noise gets small.
    """
    if sample.dtype != torch.float32:
        raise TypeError("sample must be FP32")
    if sample.ndim != 5 or not sample.numel():
        raise ValueError("sample must be a nonempty tensor of shape [B, C, F, H, W]")
    if model_output.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("model_output must be BF16 or FP32")
    noise_or_target = prev_sample if noise is None else noise
    if noise_or_target is None or (noise is not None and prev_sample is not None):
        raise ValueError("provide exactly one of noise and prev_sample")
    if noise_or_target.dtype != torch.float32:
        raise TypeError("noise and prev_sample must be FP32")
    for value in (model_output, noise_or_target):
        if value.shape != sample.shape or value.device != sample.device:
            raise ValueError("all tensors must have the shape and device of sample")

    batch = sample.shape[0]
    coefficients = _step_coefficients(sigma, sigma_next, sigma_max, sigma_min, batch)
    coefficients = coefficients.to(sample.device).view(-1, batch, 1, 1, 1, 1)
    sample_weight, velocity_weight, delta, std, twice_variance, log_std = coefficients.unbind()

    mean = sample * sample_weight + model_output.float() * velocity_weight * delta
    if prev_sample is None:
        prev_sample = mean + std * noise
    log_prob = -((prev_sample.detach() - mean) ** 2) / twice_variance
    log_prob = (log_prob - log_std - math.log(math.sqrt(2 * math.pi))).flatten(1)
    log_prob = tree_sum_lastdim_fp32(log_prob) / log_prob.shape[1]
    return VaceSDEResult(prev_sample, log_prob, mean, std)
