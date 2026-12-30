# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""MAGI-2 Base rollout and replay, following SGLang 9fb295044974 _StreamEuler."""

import torch
from torch import Tensor


@torch.compiler.disable
def euler_step(
    sample: Tensor,
    velocity: Tensor,
    sigmas: Tensor,
    step: int,
    *,
    static: Tensor | None = None,
) -> Tensor:
    """Advance one stream on its recorded FP32 grid, including its terminal sigma.

    Pass video [48, T, H, W] or token rows [N, 48] / [N, 64]. A true
    static entry preserves all channels of the corresponding token.
    Keep the product and subtraction eager so a compiled caller cannot
    contract them into one FMA.
    """
    if not (
        (sample.ndim == 4 and sample.shape[0] == 48)
        or (sample.ndim == 2 and sample.shape[1] in (48, 64))
    ):
        raise ValueError("MAGI-2 Euler expects video or audio latents")
    if velocity.shape != sample.shape or velocity.device != sample.device:
        raise ValueError("MAGI-2 Euler velocity must match the latent shape and device")
    if any(t.dtype != torch.float32 for t in (sample, velocity, sigmas)):
        raise TypeError("MAGI-2 Euler requires FP32 latents, velocities and sigmas")
    if sigmas.ndim != 1 or type(step) is not int or not 0 <= step < sigmas.numel() - 1:
        raise ValueError("MAGI-2 Euler needs two consecutive sigmas for this step")
    if static is not None:
        shape = sample.shape[1:] if sample.ndim == 4 else sample.shape[:1]
        if static.shape != shape or static.dtype != torch.bool or static.device != sample.device:
            raise ValueError("MAGI-2 Euler expects one boolean per token on the latent device")
    dt = (sigmas[step] - sigmas[step + 1]).to(sample.device)
    updated = sample - velocity * dt
    if static is None:
        return updated
    return torch.where(static.unsqueeze(0 if sample.ndim == 4 else 1), sample, updated)
