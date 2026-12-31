# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict Streaming Wan re-noising step and log-probability (RFC #1354 row 08).

Prior art:
- Vidu-S3 ``#1055`` (flow step and sealed noise record)
- Vidu-S3 ``#1165`` (fail-closed rejection of undefined transition densities)

All arithmetic runs in FP32 on CPU or CUDA with a fixed, batch-invariant
pairwise-tree per-sample reduction so evaluating a sample alone (``B=1``) or
inside any micro-batch yields bitwise-identical ``x0``, ``x_next``,
``log_prob``, and ``d(log_prob)/dv``.

Contract guarantees (Probe A07):
- Log-probability is undefined on step 4 (``sigma_next == 0``) and raises
  ``ValueError``.
- ``wan_renoise_logprob`` verifies that the supplied ``(sigma, sigma_next)``
  matches the recorded :class:`RecordedSigmaPair` in every FP32 bit, catching
  even the 1-ULP difference between ``sigmas[63]`` and ``timesteps[63] / 1000``
  at nominal step 937.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from rl_engine.reference.wan.renoise_step import (
    LOG_SQRT_2PI,
    RecordedSigmaPair,
    validate_step_tensors,
)


def _pairwise_tree_sum_rows_fp32(x: torch.Tensor) -> torch.Tensor:
    """Fixed pairwise-tree sum over dim 1 of a 2-D FP32 tensor (batch-invariant)."""
    x = x.float()
    width = x.shape[1]
    if width == 0:
        return x.new_zeros((x.shape[0],))
    padded = 1 << (width - 1).bit_length()
    if padded != width:
        x = F.pad(x, (0, padded - width))
    while x.shape[1] > 1:
        half = x.shape[1] // 2
        x = x[:, :half] + x[:, half:]
    return x[:, 0]


class _WanRenoiseLogProbFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        latents: torch.Tensor,
        velocity: torch.Tensor,
        next_latents: torch.Tensor,
        sigma: float,
        sigma_next: float,
    ) -> torch.Tensor:
        x = latents.detach().float()
        v = velocity.detach().float()
        x_next = next_latents.detach().float()

        x0 = x - sigma * v
        mean = (1.0 - sigma_next) * x0
        residual = x_next - mean
        z = residual / sigma_next
        const = -math.log(sigma_next) - LOG_SQRT_2PI
        lp_elem = -0.5 * (z * z) + const
        flat = lp_elem.flatten(1)
        num_elem = flat.shape[1]
        log_prob = _pairwise_tree_sum_rows_fp32(flat) / float(num_elem)

        ctx.save_for_backward(residual)
        ctx.sigma = float(sigma)
        ctx.sigma_next = float(sigma_next)
        ctx.num_elem = int(num_elem)
        ctx.v_dtype = velocity.dtype
        ctx.v_shape = velocity.shape
        return log_prob

    @staticmethod
    def backward(ctx, grad_lp: torch.Tensor):
        (residual,) = ctx.saved_tensors
        if not ctx.needs_input_grad[1]:
            return None, None, None, None, None
        sigma = ctx.sigma
        sigma_next = ctx.sigma_next
        inv_var = 1.0 / (sigma_next * sigma_next)
        dmean_dv = -(1.0 - sigma_next) * sigma
        scale = (grad_lp.float() / float(ctx.num_elem)).view(
            (grad_lp.shape[0],) + (1,) * (residual.ndim - 1)
        )
        grad_v = (scale * (residual * inv_var) * dmean_dv).to(ctx.v_dtype)
        return None, grad_v, None, None, None


def wan_renoise_step(
    latents: torch.Tensor,
    velocity: torch.Tensor,
    recorded_sigmas: RecordedSigmaPair,
    *,
    sigma: float | None = None,
    sigma_next: float | None = None,
    noise: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 ``(x0, x_next)`` using the sealed ``recorded_sigmas`` pair."""
    validate_step_tensors(latents, velocity, noise=noise)
    if not isinstance(recorded_sigmas, RecordedSigmaPair):
        raise TypeError("recorded_sigmas must be a RecordedSigmaPair")
    s_in = recorded_sigmas.sigma if sigma is None else sigma
    sn_in = recorded_sigmas.sigma_next if sigma_next is None else sigma_next
    recorded_sigmas.verify_exact(s_in, sn_in)

    s = recorded_sigmas.sigma
    sn = recorded_sigmas.sigma_next
    x0 = latents.float() - s * velocity.float()
    if recorded_sigmas.is_terminal:
        if noise is not None:
            raise ValueError("terminal step (sigma_next == 0) must not receive noise")
        return x0, x0
    if noise is None:
        raise ValueError("non-terminal re-noising step requires noise tensor")
    x_next = (1.0 - sn) * x0 + sn * noise.float()
    return x0, x_next


def wan_renoise_logprob(
    latents: torch.Tensor,
    velocity: torch.Tensor,
    next_latents: torch.Tensor,
    recorded_sigmas: RecordedSigmaPair,
    *,
    sigma: float | None = None,
    sigma_next: float | None = None,
) -> torch.Tensor:
    """Compute batch-invariant FP32 per-sample Gaussian log-prob (shape ``(B,)``).

    Rejects terminal step 4 (``sigma_next == 0``) and any 1-ULP mismatch against
    ``recorded_sigmas`` (Probe A07).
    """
    validate_step_tensors(latents, velocity, next_latents=next_latents)
    if not isinstance(recorded_sigmas, RecordedSigmaPair):
        raise TypeError("recorded_sigmas must be a RecordedSigmaPair")
    if latents.requires_grad or next_latents.requires_grad:
        raise ValueError(
            "wan_renoise_logprob only differentiates with respect to velocity; "
            "latents and next_latents must not require grad"
        )
    if recorded_sigmas.is_terminal:
        raise ValueError("log-probability is undefined on the terminal step (sigma_next == 0)")
    s_in = recorded_sigmas.sigma if sigma is None else sigma
    sn_in = recorded_sigmas.sigma_next if sigma_next is None else sigma_next
    recorded_sigmas.verify_exact(s_in, sn_in)
    return _WanRenoiseLogProbFn.apply(
        latents, velocity, next_latents, recorded_sigmas.sigma, recorded_sigmas.sigma_next
    )
