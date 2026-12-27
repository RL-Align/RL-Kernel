# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Avatar patch projection and adjacent-pair 3D RoPE for single-GPU AI2V."""

import torch
from torch import nn

from .video_latent_layout import VideoLatentLayout


class PatchEmbed3D(nn.Module):
    """Keep x_embedder.proj checkpoint shapes. Use layout.unpack after the final layer."""

    def __init__(self, hidden_size: int = 4096):
        super().__init__()
        self.proj = nn.Conv3d(16, hidden_size, kernel_size=(1, 2, 2), stride=(1, 2, 2))

    def forward(self, latents: torch.Tensor, layout: VideoLatentLayout) -> torch.Tensor:
        if latents.shape[1:] != layout.latent_shape:
            raise ValueError("expected Wan latents in BCTHW order")
        x = self.proj(latents.to(self.proj.weight.dtype))
        return x.flatten(2).transpose(1, 2)


def rotary_angles(layout: VideoLatentLayout, head_dim: int = 128) -> torch.Tensor:
    """FP32 angles per token and adjacent pair, including the fixed latent at time zero."""
    if head_dim <= 0 or head_dim % 8:
        raise ValueError("3D RoPE requires a positive multiple of eight")
    _, t, h, w = layout.latent_shape
    grid = (t, h // 2, w // 2)
    spatial = head_dim // 6

    def axis(size, pairs):
        exponent = torch.arange(pairs, device="cpu", dtype=torch.float32) / pairs
        positions = torch.arange(size, device="cpu", dtype=torch.float32)
        return torch.outer(positions, 1.0 / (10000**exponent))

    time = axis(t, head_dim // 2 - 2 * spatial)[:, None, None]
    row = axis(grid[1], spatial)[None, :, None]
    col = axis(grid[2], spatial)[None, None, :]
    tables = [x.expand(*grid, -1) for x in (time, row, col)]
    return torch.cat(tables, dim=-1).flatten(0, 2)


class Rotary3D:
    """Share one FP32 table across the attention blocks on a device."""

    def __init__(self, layout: VideoLatentLayout, head_dim: int = 128, *, device="cpu"):
        self.layout = layout
        phase = rotary_angles(layout, head_dim).to(device)
        self.cos, self.sin = phase.cos(), phase.sin()

    def __call__(self, q: torch.Tensor, k: torch.Tensor, *, token_offset: int = 0):
        """Rotate B,H,N,D tensors. A generated-only slice starts after the fixed frame."""
        if q.shape != k.shape or q.size(-1) != 2 * self.cos.size(-1):
            raise ValueError("incompatible Q/K and rotary dimensions")
        end = token_offset + q.size(-2)
        if token_offset < 0 or end > len(self.cos):
            raise ValueError("token range outside rotary grid")
        cos, sin = self.cos[token_offset:end], self.sin[token_offset:end]

        def rotate(x):
            a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
            pairs = torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1)
            return pairs.flatten(-2).to(x.dtype)

        return rotate(q), rotate(k)
