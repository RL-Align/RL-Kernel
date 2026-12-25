# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Timestep embedder, caption MLP and final layer of LongCat-Video-Avatar 1.6.

Ported from LongCat-Video at 58eb336edc5c: ``TimestepEmbedder``, ``CaptionEmbedder`` and
``FinalLayer_FP32`` in ``modules/blocks.py``, with the casts and the padding step of
``LongCatVideoAvatarTransformer3DModel.forward``. The parameter names are those of the checkpoint.
"""

import math

import torch
from torch import nn

from .modulation import FP32Linear


def timestep_angles(timesteps: torch.Tensor, count: int) -> torch.Tensor:
    """Multiply FP32 timesteps by ``count`` frequencies, which go from 1 towards 1 / 10000."""
    # The pinned code computes them on the CPU. `exp` has other bits on CUDA.
    steps = torch.arange(count, dtype=torch.float32, device="cpu")
    frequencies = torch.exp(-math.log(10000) * steps / count)
    return timesteps[..., None] * frequencies.to(timesteps.device)


class TimestepEmbedder(nn.Module):
    """Cosine, sine and an FP32 MLP with the checkpoint names ``mlp.0`` and ``mlp.2``."""

    def __init__(self, width: int = 512, frequencies: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            FP32Linear(frequencies, width), nn.SiLU(), FP32Linear(width, width)
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Map ``[B, T]`` timesteps between 0 and 1000 to an FP32 ``[B, T, width]`` embedding."""
        # The pinned model would give one timestep per sample to the fixed first frame as well.
        if timesteps.ndim != 2 or not timesteps.is_floating_point():
            raise ValueError(
                "expected floating-point [B, T] timesteps, "
                f"got {timesteps.dtype} {tuple(timesteps.shape)}"
            )
        # The pinned model rounds the timesteps to the dtype of its weights before the FP32 MLP.
        rounded = timesteps.to(torch.bfloat16).float().flatten()
        angles = timestep_angles(rounded, self.mlp[0].in_features // 2)
        waves = torch.cat((angles.cos(), angles.sin()), dim=-1)
        return self.mlp(waves).unflatten(0, timesteps.shape)


class CaptionEmbedder(nn.Module):
    """MLP over the UMT5 states with the checkpoint names ``y_proj.0`` and ``y_proj.2``."""

    def __init__(self, channels: int = 4096, width: int = 4096) -> None:
        super().__init__()
        self.y_proj = nn.Sequential(
            nn.Linear(channels, width), nn.GELU(approximate="tanh"), nn.Linear(width, width)
        )

    def forward(
        self, tokens: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map ``[B, 1, N, C]`` text states to ``[B, N, width]`` and zero the padding.

        ``mask`` is ``[B, N]`` with 1 for a word and 0 for padding. The blocks attend to the zeroed
        padding too, so the second result is their mask: all ones.
        """
        dtype = self.y_proj[0].weight.dtype
        if tokens.dtype != dtype:
            raise ValueError(
                f"expected text states in {dtype} like the weights, got {tokens.dtype}"
            )
        if mask.ndim != 2 or tokens.shape[:-1] != (mask.shape[0], 1, mask.shape[1]):
            raise ValueError(
                "expected [B, 1, N, C] text states and a [B, N] mask, "
                f"got {tuple(tokens.shape)} and {tuple(mask.shape)}"
            )
        if mask.dtype != torch.int64 or not ((mask == 0) | (mask == 1)).all():
            raise ValueError(f"expected an int64 mask of zeros and ones, got {mask.dtype}")
        with torch.autocast(tokens.device.type, enabled=False):
            # The padding does not become zero in the MLP, because the linears have a bias.
            return self.y_proj(tokens)[:, 0] * mask[..., None], torch.ones_like(mask)
