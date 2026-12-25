# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan Dance-GRPO transition, following VeRL-Omni c5e99261b882 (dance_sde)."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor

from rl_engine.reference.wan.timestep_condition import tree_sum_lastdim_fp32


class DanceSDEResult(NamedTuple):
    prev_sample: Tensor
    log_prob: Tensor | None
    prev_sample_mean: Tensor
    std_dev_t: Tensor
    velocity: Tensor


class DanceSDETransition:
    """Prepare one fixed schedule interval before rollout, replay or graph capture.

    Sigmas are fixed scalar or per-sample metadata. Passing CUDA sigmas
    synchronizes once here, outside the repeated forward and backward passes.
    FP64 agreement was checked on the ten-step Wan schedule (shift 5, noise
    levels 0.7 and 1.2). Very small sigmas or noise can amplify FP32 rounding.
    """

    @torch.no_grad()
    def __init__(
        self,
        sigma: float | Tensor,
        sigma_next: float | Tensor,
        *,
        noise_level: float,
        device: torch.device | str,
    ) -> None:
        if not 0 <= noise_level <= math.sqrt(torch.finfo(torch.float32).max):
            raise ValueError("noise_level must be nonnegative with a finite FP32 square")

        # Validate host schedules before transferring the coefficients to the GPU.
        pair = (sigma, sigma_next)
        source = device if any(isinstance(s, Tensor) and s.is_cuda for s in pair) else "cpu"
        start, end = (torch.as_tensor(s, dtype=torch.float32, device=source) for s in pair)
        if start.ndim > 1 or end.ndim > 1:
            raise ValueError("sigmas must be scalars or vectors")
        start, end = torch.broadcast_tensors(start.reshape(-1), end.reshape(-1))
        delta = end - start
        std = noise_level * torch.sqrt(-delta)
        sigma_sq, twice_variance = start.square(), 2 * std.square()
        valid = (end >= 0) & (delta < 0) & (start <= 1)
        if noise_level > 0:
            # Subnormal divisors can overflow the reciprocal in backward at zero residual.
            tiny = torch.finfo(torch.float32).tiny
            valid &= (sigma_sq >= tiny) & (twice_variance >= tiny) & torch.isfinite(twice_variance)
        if not valid.all():
            raise ValueError(
                "expected 0 <= sigma_next < sigma <= 1 and, for SDE steps, "
                "normal FP32 values for sigma**2 and 2 * variance"
            )

        self._noise_level = noise_level
        coeffs = torch.stack((start, delta, std, sigma_sq, twice_variance))
        self._coeffs = coeffs.to(device, non_blocking=True)

    def __call__(
        self,
        sample: Tensor,
        model_output: Tensor,
        *,
        negative_model_output: Tensor | None = None,
        cfg_scale: float = 1.0,
        noise: Tensor | None = None,
        prev_sample: Tensor | None = None,
        return_logprobs: bool = True,
    ) -> DanceSDEResult:
        """Sample with explicit noise or score a fixed action, returning LogP per sample.

        Latents, noise and replay targets are FP32 [B, ...]. CFG runs in the model
        dtype. Deterministic steps take neither noise nor target and have no LogP.
        """
        if sample.ndim < 2 or not sample.numel() or sample.dtype != torch.float32:
            raise ValueError("sample must be a nonempty FP32 tensor of shape [B, ...]")
        batch = sample.shape[0]
        if self._coeffs.device != sample.device or self._coeffs.shape[1] not in (1, batch):
            raise ValueError("schedule must match the sample device and batch size")
        if model_output.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError("model_output must be BF16 or FP32")
        if not math.isfinite(cfg_scale):
            raise ValueError("cfg_scale must be finite")

        noise_or_target = noise if noise is not None else prev_sample
        for value in (model_output, negative_model_output, noise_or_target):
            if value is not None and (value.shape != sample.shape or value.device != sample.device):
                raise ValueError("all inputs must match the sample shape and device")
        if negative_model_output is not None and negative_model_output.dtype != model_output.dtype:
            raise TypeError("CFG predictions must have the same dtype")

        velocity = model_output
        if cfg_scale > 1:
            if negative_model_output is None:
                raise ValueError("CFG requires negative_model_output when cfg_scale > 1")
            velocity = negative_model_output + cfg_scale * (model_output - negative_model_output)

        # Isolate the returned std and let autograd save coefficients prepared in inference mode.
        coeffs = self._coeffs.expand(-1, batch).clone()
        shape = (batch,) + (1,) * (sample.ndim - 1)
        sigma, delta, std, sigma_sq, twice_variance = coeffs.view(-1, *shape).unbind()
        prediction = velocity.float()
        mean = sample + delta * prediction
        if self._noise_level == 0:
            if return_logprobs:
                raise ValueError("no log-probability exists outside the SDE window")
            if noise_or_target is not None:
                raise ValueError("a deterministic step takes neither noise nor prev_sample")
            return DanceSDEResult(mean, None, mean, std, velocity)

        if noise_or_target is None or (noise is not None and prev_sample is not None):
            raise ValueError("provide exactly one of noise or prev_sample")
        if noise_or_target.dtype != torch.float32:
            raise TypeError("noise and prev_sample must be FP32")

        # Keep the scheduler's FP32 rounding points, including the separate score correction.
        x0 = sample - sigma * prediction
        score = -(sample - x0 * (1 - sigma)) / sigma_sq
        mean = mean + (-0.5 * self._noise_level**2 * score) * delta
        if prev_sample is None:
            prev_sample = mean + std * noise_or_target

        log_prob = None
        if return_logprobs:
            # The sampled action is fixed when taking the policy gradient.
            logp = -(prev_sample.detach() - mean).square() / twice_variance
            logp = logp - std.log() - math.log(math.sqrt(2 * math.pi))
            rows = logp.flatten(1)
            log_prob = tree_sum_lastdim_fp32(rows) / rows.shape[1]
        return DanceSDEResult(prev_sample, log_prob, mean, std, velocity)


def dance_sde_step(
    sample: Tensor,
    model_output: Tensor,
    sigma: float | Tensor,
    sigma_next: float | Tensor,
    *,
    noise_level: float,
    negative_model_output: Tensor | None = None,
    cfg_scale: float = 1.0,
    noise: Tensor | None = None,
    prev_sample: Tensor | None = None,
    return_logprobs: bool = True,
) -> DanceSDEResult:
    """One-off step. Prepare a DanceSDETransition once for repeated calls."""
    step = DanceSDETransition(sigma, sigma_next, noise_level=noise_level, device=sample.device)
    return step(
        sample,
        model_output,
        negative_model_output=negative_model_output,
        cfg_scale=cfg_scale,
        noise=noise,
        prev_sample=prev_sample,
        return_logprobs=return_logprobs,
    )
