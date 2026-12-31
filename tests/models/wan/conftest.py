# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.models.wan.trajectory import WanTrajectory


@pytest.fixture
def trajectory():
    # Two samples, three transitions, only the last two stochastic.
    sigma = torch.tensor([1.0, 0.8125, 0.375, 0.0]).expand(2, -1)
    timesteps = sigma[:, :-1] * 1000
    latents = torch.zeros(2, 4, 2, 1, 2, 3)
    prompt = torch.arange(24, dtype=torch.bfloat16).reshape(2, 3, 4)
    return WanTrajectory(
        profile_id="wan13-short",
        adapter_version="lora-3",
        cfg_branches=("positive", "negative"),
        cfg_scale=5.0,
        prompt_embeds=prompt,
        negative_prompt_embeds=-prompt,
        all_latents=latents,
        all_timesteps=timesteps,
        model_timesteps=timesteps.clone(),
        sigma=sigma[:, :-1],
        sigma_next=sigma[:, 1:],
        velocity=torch.ones_like(latents[:, :-1], dtype=torch.bfloat16),
        noise=torch.full_like(latents[:, 1:3], 0.25),
        all_log_probs=torch.tensor([[-1.0, -2.0], [-3.0, -4.0]]),
        sde_start=1,
    )
