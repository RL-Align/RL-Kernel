# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Supervised flow matching on generated Avatar latents."""

import torch


class MaskedFlowObjective:
    """Score the raw DiT output with a shared sigma or one sigma per sample."""

    def __init__(
        self,
        clean: torch.Tensor,
        noise: torch.Tensor,
        sigma: torch.Tensor,
        fixed: torch.Tensor,
    ):
        if clean.ndim != 5 or not clean.numel() or noise.shape != clean.shape:
            raise ValueError("expected nonempty matching BCTHW latents and noise")
        batch, _, frames, _, _ = clean.shape
        if fixed.shape != (batch, frames) or fixed.dtype != torch.bool:
            raise ValueError("expected a boolean [batch, frames] fixed mask")
        if clean.dtype != torch.float32 or noise.dtype != torch.float32:
            raise ValueError("expected FP32 latents and noise")

        if not ((sigma >= 0) & (sigma <= 1)).all():
            raise ValueError("sigma must be in [0, 1]")

        generated = ~fixed.to(device=clean.device)
        generated[:, 0] = False
        self.generated = generated[:, None, :, None, None]
        self.count = generated.sum(dim=1).clamp_min(1)
        sigma = sigma.to(clean).expand(batch)
        mixed = torch.lerp(clean, noise, sigma.view(batch, 1, 1, 1, 1))
        self.noisy = torch.where(self.generated, mixed, clean)
        # The scheduler sees -prediction, so the raw DiT learns the opposite velocity.
        self.target = torch.where(self.generated, clean - noise, 0.0)

    def loss(self, prediction: torch.Tensor) -> torch.Tensor:
        """Pass raw_prediction.float() to keep the BF16 DiT connected to the FP32 loss.

        A fully fixed sample contributes zero and retains its weight in the batch.
        """
        if prediction.shape != self.target.shape or prediction.dtype != torch.float32:
            raise ValueError("expected an FP32 prediction matching the latents")
        error = torch.where(self.generated, prediction - self.target, 0.0)
        per_frame = error.square().mean(dim=(1, 3, 4))
        return (per_frame.sum(dim=1) / self.count).mean()
