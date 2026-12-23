# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Project the five Whisper layer groups into 32 context tokens per Wan latent."""

import torch
from torch import nn


class AudioFeatureProjection(nn.Module):
    """Use the DiT audio_proj parameter names from the Avatar 1.6 checkpoint."""

    def __init__(self, channels: int = 1280, intermediate_dim: int = 512, output_dim: int = 768):
        super().__init__()
        self.proj1 = nn.Linear(5 * 5 * channels, intermediate_dim)
        self.proj1_vf = nn.Linear(8 * 5 * channels, intermediate_dim)
        self.proj2 = nn.Linear(intermediate_dim, intermediate_dim)
        self.proj3 = nn.Linear(intermediate_dim, 32 * output_dim)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        """Map [B, 1 + 4k, 5 positions, 5 groups, C] to [B, 1 + k, 32, D]."""
        audio = windows.to(self.proj1.weight.dtype)
        batch = audio.shape[0]
        first = self.proj1(audio[:, 0].flatten(1).contiguous())
        # Four consecutive windows cover eight positions: 3 left, 2 centers, 3 right.
        frames = audio[:, 1:].unflatten(1, (-1, 4))
        later = torch.cat((frames[:, :, 0, :3], frames[:, :, 1:3, 2], frames[:, :, 3, 2:]), dim=2)
        rest = self.proj1_vf(later.flatten(2).flatten(0, 1))
        hidden = torch.cat((first[:, None], rest.unflatten(0, (batch, -1))), dim=1)
        hidden = hidden.flatten(0, 1).relu()
        tokens = self.proj3(self.proj2(hidden).relu())
        return self.norm(tokens.unflatten(-1, (32, -1))).unflatten(0, (batch, -1))
