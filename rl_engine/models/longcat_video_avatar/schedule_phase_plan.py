# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Eight-step distilled Euler schedule for the first AI2V segment."""

import torch

PHASES = ("dmd",) * 4 + ("opsd",) * 4


class SchedulePhasePlan:
    """Avatar 1.6 uses the 1.5 timestep selection with mix_steps=4 and mix_alpha=1."""

    phases = PHASES

    def __init__(self, *, device=None):
        # Select indices 999, 874, ..., 124 on the pipeline's inclusive CPU grid.
        grid = torch.linspace(0, 1, 1000, dtype=torch.float32, device="cpu")
        raw = grid[124::125].flip(0)
        shifted = 7 * raw / (1 + 6 * raw)
        self.sigmas = torch.cat((shifted, shifted.new_zeros(1))).to(device=device)
        self.timesteps = self.sigmas[:-1] * 1000

    def step(self, index: int, latents: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
        """Advance the generated frames using the raw DiT prediction in BCTHW order."""
        if type(index) is not int or not 0 <= index < len(self.phases):
            raise IndexError("expected an AI2V step in [0, 7]")
        if latents.shape != prediction.shape or latents.ndim != 5:
            raise ValueError("expected matching BCTHW tensors")
        if latents.dtype != torch.float32 or prediction.dtype != torch.float32:
            raise ValueError("expected FP32 latents and prediction")
        dt = self.sigmas[index + 1] - self.sigmas[index]
        # The scheduler velocity is the negative of the native prediction.
        generated = latents[:, :, 1:] - dt * prediction[:, :, 1:]
        return torch.cat((latents[:, :, :1], generated), dim=2)
