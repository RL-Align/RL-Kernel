# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Positions and angle table of the 3-axis RoPE in Cosmos3 (RFC #1476 row 07)."""

import math

import torch
from torch import Tensor

# The same in Edge and Nano. Of the 64 channel pairs, 24 turn with time and 20 each with height
# and width.
AXES = [0, 1, 2] * 20 + [0] * 4
BASE_FPS, MODALITY_MARGIN = 24, 15000


def mrope_positions(num_text: int, grid: tuple[int, int, int], fps: float = 24.0) -> Tensor:
    """FP32 (time, height, width) of the text tokens, then of the latent patches, ``[3, S]``."""
    if not 0 < fps < math.inf:
        raise ValueError(f"fps: {fps}, expected a positive finite number")
    text = torch.arange(num_text, dtype=torch.float32).expand(3, -1)
    time, height, width = (torch.arange(size, dtype=torch.float32) for size in grid)
    # Divide first, as Diffusers does. At 29.97 fps the other order changes bits.
    time = time / fps * BASE_FPS + (num_text + MODALITY_MARGIN)
    patches = torch.stack(torch.meshgrid(time, height, width, indexing="ij")).flatten(1)
    return torch.cat((text, patches), dim=1)


def mrope_table(positions: Tensor, theta: float) -> tuple[Tensor, Tensor]:
    """FP32 cosine and sine, ``[S, 64]``, on the device of the positions."""
    # The CPU computes the frequencies, as in Diffusers. A GPU gives other bits.
    exponents = torch.arange(64, dtype=torch.float32, device="cpu") / 64
    inv_freq = 1.0 / theta**exponents
    freqs = positions.float().T[:, AXES] * inv_freq.to(positions.device)
    return freqs.cos(), freqs.sin()
