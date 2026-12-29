# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""FP32 scoring for observed diffusion transitions."""

from __future__ import annotations

import math
from typing import Literal, NamedTuple

import torch
from torch import Tensor


class RecordedStep(NamedTuple):
    """FP32 mean with latent shape and native scale, noise scale, and scores per sample."""

    mean: Tensor
    std_dev_t: Tensor
    noise_scale: Tensor
    log_prob: Tensor


def _broadcast_sigma(name: str, value: Tensor, sample: Tensor) -> Tensor:
    if (
        value.shape not in ((), (sample.shape[0],))
        or value.dtype != torch.float32
        or value.device != sample.device
    ):
        raise ValueError(f"{name} must be a scalar or [B] FP32 tensor on the sample device")
    if value.ndim == 0:
        return value
    return value.reshape(-1, *([1] * (sample.ndim - 1)))


def score_tensor_step(
    sample: Tensor,
    velocity: Tensor,
    observed: Tensor,
    *,
    sigma: Tensor,
    sigma_next: Tensor,
    noise_level: float,
    sde_type: Literal["sde", "cps"],
    sigma_max: Tensor | None = None,
    include_logprob_normalizer: bool = True,
) -> RecordedStep:
    """Score an observed next latent given FP32 tensors and a descending sigma pair.

    Latent tensors share shape [B, ...]. Each sigma is scalar or [B].
    For SDE values close to one, pass the scheduler's second entry as scalar sigma_max.
    CPS accepts a noise level in [0, 1] and requires positive sigma_next.
    At zero noise, or when the noise scale rounds to zero in FP32, CPS still
    scores the squared residual against the deterministic transition mean.
    """
    if sde_type not in ("sde", "cps"):
        raise ValueError("sde_type must be sde or cps")
    if sde_type == "cps":
        if not 0 <= noise_level <= 1:
            raise ValueError("CPS noise_level must be finite and in [0, 1]")
    elif not math.isfinite(noise_level) or noise_level <= 0:
        raise ValueError("noise_level must be finite and nonnegative, and positive for sde")
    if sample.ndim < 2 or not all(sample.shape):
        raise ValueError("sample must have a nonempty batch and latent dimensions")
    for name, value in (("sample", sample), ("velocity", velocity), ("observed", observed)):
        if (
            value.shape != sample.shape
            or value.dtype != torch.float32
            or value.device != sample.device
        ):
            raise ValueError(f"{name} must match the sample shape and device in FP32")

    sigma = _broadcast_sigma("sigma", sigma, sample)
    sigma_next = _broadcast_sigma("sigma_next", sigma_next, sample)
    if not ((sigma <= 1) & (sigma_next >= 0) & (sigma_next < sigma)).all():
        raise ValueError("sigma and sigma_next must be finite and descending in [0, 1]")

    observed = observed.detach()
    if sde_type == "sde":
        at_one = torch.isclose(sigma, sigma.new_tensor(1.0))
        guarded_sigma = sigma
        if sigma_max is None:
            if at_one.any():
                raise ValueError("SDE at or near unit sigma requires the scheduler's sigma_max")
        else:
            if sigma_max.ndim != 0 or not ((sigma_max >= 0) & (sigma_max < 1)):
                raise ValueError("sigma_max must be a scalar in [0, 1)")
            sigma_max = _broadcast_sigma("sigma_max", sigma_max, sample)
            guarded_sigma = torch.where(at_one, sigma_max, sigma)
        dt = sigma_next - sigma
        std_dev_t = torch.sqrt(sigma / (1 - guarded_sigma)) * noise_level
        mean = (
            sample * (1 + std_dev_t**2 / (2 * sigma) * dt)
            + velocity * (1 + std_dev_t**2 * (1 - sigma) / (2 * sigma)) * dt
        )
        noise_scale = std_dev_t * torch.sqrt(-dt)
        log_prob = -((observed - mean) ** 2) / (2 * noise_scale**2)
        if include_logprob_normalizer:
            pi = torch.as_tensor(math.pi, dtype=torch.float32, device=sample.device)
            log_prob = log_prob - torch.log(noise_scale) - torch.log(torch.sqrt(2 * pi))
    else:
        if (sigma_next == 0).any():
            raise ValueError("CPS requires a positive sigma_next in the stochastic window")
        std_dev_t = sigma_next * math.sin(noise_level * math.pi / 2)
        noise_scale = std_dev_t
        original = sample - sigma * velocity
        noise_estimate = sample + velocity * (1 - sigma)
        remainder = torch.sqrt(sigma_next**2 - std_dev_t**2)
        mean = original * (1 - sigma_next) + noise_estimate * remainder
        log_prob = -((observed - mean) ** 2)

    batch = sample.shape[0]
    # Use the same per-sample reduction order across batch sizes and input strides.
    reduce_dims = tuple(range(1, log_prob.ndim))
    log_prob = torch.cat([row.contiguous().mean(dim=reduce_dims) for row in log_prob.split(1)])
    return RecordedStep(
        mean, std_dev_t.reshape(-1).expand(batch), noise_scale.reshape(-1).expand(batch), log_prob
    )
