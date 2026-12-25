# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Wan latents and 1x2x2 patches for LongCat-Video-Avatar 1.6."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class VideoLatentLayout:
    """Video dimensions in frames and pixels at 25 fps."""

    frames: int = 93
    height: int = 480
    width: int = 832

    def __post_init__(self) -> None:
        if any(type(n) is not int for n in (self.frames, self.height, self.width)):
            raise ValueError("expected integer frame count and pixel dimensions")
        if self.frames < 1 or (self.frames - 1) % 4:
            raise ValueError("Wan requires 4k + 1 video frames")
        if min(self.height, self.width) < 16 or self.height % 16 or self.width % 16:
            raise ValueError("video dimensions must be positive multiples of 16")

    @property
    def latent_shape(self) -> tuple[int, int, int, int]:
        return 16, 1 + (self.frames - 1) // 4, self.height // 8, self.width // 8

    def first_frame_mask(self, batch: int, *, device=None) -> torch.Tensor:
        """Return [B, T] with True only at the conditioning latent."""
        return (torch.arange(self.latent_shape[1], device=device) == 0).expand(batch, -1)

    def pack(self, latents: torch.Tensor) -> torch.Tensor:
        """Flatten (time, patch row, patch column) and (row, column, channel)."""
        if latents.shape[1:] != self.latent_shape:
            raise ValueError("expected Wan latents in BCTHW order")
        x = latents.unflatten(3, (-1, 2)).unflatten(5, (-1, 2))
        return x.permute(0, 2, 3, 5, 4, 6, 1).reshape(x.shape[0], -1, 64)

    def unpack(self, patches: torch.Tensor) -> torch.Tensor:
        """Restore the DiT output tokens to [B, C, T, H, W]."""
        c, t, h, w = self.latent_shape
        if patches.shape[1:] != (t * h * w // 4, 4 * c):
            raise ValueError("expected one 64-value token per 1x2x2 patch")
        x = patches.unflatten(1, (t, h // 2, w // 2)).unflatten(-1, (2, 2, c))
        return x.permute(0, 6, 1, 2, 4, 3, 5).reshape(x.shape[0], c, t, h, w)
