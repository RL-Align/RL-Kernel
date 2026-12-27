# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from dataclasses import replace

import numpy as np
import pytest
import torch

from rl_engine.models.wan.trajectory import TrajectoryMismatch, WanTrajectory, compare_trajectories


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


def test_trajectory_round_trip(trajectory, tmp_path):
    path = tmp_path / "trajectory.pt"
    trajectory = replace(trajectory, cfg_scale=np.float64(5), profile_id=torch.__version__)
    trajectory.save(path)
    loaded = WanTrajectory.load(path)
    assert compare_trajectories(trajectory, loaded) is None
    assert loaded.model_timesteps[0, 1].item() == 812.5
    assert loaded.prompt_embeds.dtype == torch.bfloat16

    payload = torch.load(path, weights_only=True)
    payload["prompt_embeds"][0, 0, 0] = 1
    torch.save(payload, path)
    with pytest.raises(ValueError, match="digest"):
        WanTrajectory.load(path)


def test_snapshot_does_not_share_input_storage(trajectory, tmp_path):
    prompt = trajectory.prompt_embeds.clone()
    buffer = torch.zeros(32, *trajectory.all_latents.shape[1:])
    captured = replace(trajectory, prompt_embeds=prompt, all_latents=buffer[:2])
    prompt.zero_()
    buffer.fill_(1)
    assert compare_trajectories(trajectory, captured) is None

    path = tmp_path / "slice.pt"
    captured.save(path)
    stored = torch.load(path, weights_only=True)["all_latents"]
    assert stored.untyped_storage().nbytes() == stored.nbytes


def test_identity_and_cfg_branch_mismatches(trajectory):
    stale = replace(trajectory, adapter_version="lora-2")
    assert compare_trajectories(trajectory, stale) == TrajectoryMismatch("adapter_version")
    reversed_cfg = replace(trajectory, cfg_branches=("negative", "positive"))
    assert compare_trajectories(trajectory, reversed_cfg) == TrajectoryMismatch("cfg_branches")
    swapped = replace(
        trajectory,
        prompt_embeds=trajectory.negative_prompt_embeds,
        negative_prompt_embeds=trajectory.prompt_embeds,
    )
    assert compare_trajectories(trajectory, swapped) == TrajectoryMismatch("prompt_embeds")
    single = replace(
        trajectory, cfg_branches=("positive",), negative_prompt_embeds=None, cfg_scale=1.0
    )
    with pytest.raises(ValueError, match="negative"):
        replace(single, cfg_scale=5.0)


def test_first_difference_follows_execution_order(trajectory):
    actual = replace(trajectory)
    actual.all_latents[0, -1] = -0.0
    assert compare_trajectories(trajectory, actual) == TrajectoryMismatch("all_latents", 2, 0)
    actual.all_log_probs[1, 0] += 1
    assert compare_trajectories(trajectory, actual) == TrajectoryMismatch("all_log_probs", 1, 1)
    actual.model_timesteps[1, 1] = 812
    assert compare_trajectories(trajectory, actual) == TrajectoryMismatch("model_timesteps", 1, 1)
    actual.all_latents[1, 1] = 1
    assert compare_trajectories(trajectory, actual) == TrajectoryMismatch("all_latents", 0, 1)
    actual.all_latents[1, 0] = 1
    assert compare_trajectories(trajectory, actual) == TrajectoryMismatch("all_latents", None, 1)


def test_rejects_lossy_or_truncated_trajectory(trajectory):
    with pytest.raises(ValueError, match="FP32"):
        replace(trajectory, all_latents=trajectory.all_latents.bfloat16())
    with pytest.raises(ValueError, match="final latent"):
        replace(trajectory, all_latents=trajectory.all_latents[:, :-1])
    with pytest.raises(ValueError, match="SDE window"):
        replace(trajectory, sde_start=2)
    with pytest.raises(ValueError, match="finite"):
        replace(trajectory, all_log_probs=torch.full_like(trajectory.all_log_probs, torch.nan))
    with pytest.raises(ValueError, match="velocity"):
        replace(trajectory, velocity=torch.full_like(trajectory.velocity, torch.inf))
