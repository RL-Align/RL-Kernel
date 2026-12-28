# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The Flow-GRPO steps of the engine, RFC #1477 row 14.

The next latents have the bits of SGLang 9ac3a64545c4 (Apache-2.0). The trainer scores the recorded
latent with ``score_tensor_step``.
"""

from torch import Tensor

from rl_engine.ops.sampling.sde_step import RecordedStep, score_tensor_step


def flow_sde_step(
    velocity: Tensor,
    sample: Tensor,
    noise: Tensor,
    *,
    sigma: Tensor,
    sigma_next: Tensor,
    sigma_max: Tensor,
    noise_level: float,
) -> tuple[Tensor, RecordedStep]:
    """The next latent, and its score as the trainer computes it. Not from the noise, whose score
    can have other bits."""

    def score(observed: Tensor) -> RecordedStep:
        return score_tensor_step(
            sample,
            velocity.float(),
            observed,
            sigma=sigma,
            sigma_next=sigma_next,
            sigma_max=sigma_max,
            noise_level=noise_level,
            sde_type="sde",
        )

    step = score(sample)  # Mean and noise scale do not depend on the observed latent.
    next_sample = step.mean + noise * step.noise_scale.view(-1, *[1] * (sample.ndim - 1))
    return next_sample, score(next_sample)


def flow_ode_step(velocity: Tensor, sample: Tensor, sigma: Tensor, sigma_next: Tensor) -> Tensor:
    """The next latent in FP32 without noise. All samples share the two scalar sigmas.

    A scalar on the device of the BF16 ``velocity`` does not promote it, so ``dt`` and its product
    round to BF16. With a CUDA ``velocity``, a scalar on the CPU would stay in FP32.
    """
    dt = (sigma_next - sigma).to(sample.device)
    return sample + dt * velocity
