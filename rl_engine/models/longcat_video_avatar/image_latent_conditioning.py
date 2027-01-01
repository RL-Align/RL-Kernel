# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Single-image conditioning for the 832 x 480 Avatar AI2V bucket."""

from pathlib import Path

import torch
from torch import nn

from .base_weight_loader import load_base_weights
from .video_latent_layout import VideoLatentLayout


def frame_timesteps(timestep: torch.Tensor, layout: VideoLatentLayout, *, dtype=torch.bfloat16):
    """Return [B, T] DiT timesteps from a scalar (B=1) or [B] at a single scheduler step."""
    if timestep.ndim > 1:
        raise ValueError("expected a scalar or one timestep per sample")
    steps = timestep.to(dtype).reshape(-1, 1).repeat(1, layout.latent_shape[1])
    steps[:, 0] = 0
    return steps


class ImageLatentConditioner(nn.Module):
    """Condition one FP32 noise tensor [1, C, T, H, W] on one PIL image per call.

    Only latent slot zero is replaced. For a batch, concatenate the individual results
    and pass one timestep per sample to frame_timesteps.
    """

    def __init__(self, video_root: Path):
        super().__init__()
        from diffusers import AutoencoderKLWan
        from diffusers.video_processor import VideoProcessor

        weights = load_base_weights(video_root, "vae")
        config = AutoencoderKLWan.load_config(video_root / "vae")
        with torch.device("meta"):
            vae = AutoencoderKLWan.from_config(config)
        vae.load_state_dict({k.removeprefix("vae."): w for k, w in weights.items()}, assign=True)
        self.encoder = vae.encoder
        self.quant_conv = vae.quant_conv
        self.eval().requires_grad_(False)
        self.processor = VideoProcessor(vae_scale_factor=vae.config.scale_factor_spatial)
        self.mean = vae.config.latents_mean
        self.std = vae.config.latents_std

    @torch.no_grad()
    def forward(self, image, noise: torch.Tensor, layout: VideoLatentLayout) -> torch.Tensor:
        # Only the two adjacent 480p buckets can change the nearest-ratio decision.
        ratio = image.height / image.width
        bucket = min((0.52, 0.58, 0.67), key=lambda r: abs(r - ratio))
        if bucket != 0.58 or (layout.height, layout.width) != (480, 832):
            raise ValueError("expected the 832 x 480 image bucket")
        if noise.shape != (1, *layout.latent_shape) or noise.dtype != torch.float32:
            raise ValueError("expected FP32 noise matching the video layout")

        pixels = self.processor.preprocess(
            image, height=layout.height, width=layout.width, resize_mode="crop"
        )
        # Match the pipeline's per-image view. The batch stride affects BF16 convolutions.
        x = pixels.to(self.quant_conv.weight)[0].unsqueeze(0).unsqueeze(2)
        # A single frame has no temporal history. The first half of the posterior is its mode.
        mode = self.quant_conv(self.encoder(x)).chunk(2, dim=1)[0].float()
        mean = mode.new_tensor(self.mean).view(1, -1, 1, 1, 1)
        inv_std = 1.0 / mode.new_tensor(self.std).view(1, -1, 1, 1, 1)
        first = (mode - mean) * inv_std
        return torch.cat((first, noise[:, :, 1:]), dim=2)
