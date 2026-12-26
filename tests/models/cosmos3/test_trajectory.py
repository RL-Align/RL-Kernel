# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import subprocess
import sys
from dataclasses import replace

import pytest
import torch

from rl_engine.models.cosmos3.trajectory import (
    Cosmos3Trajectory,
    TrajectoryMismatch,
    compare_trajectories,
)


@pytest.fixture
def record():
    # Edge T2I uses 48 channels and a single frame. Keep the spatial extent small.
    latent = torch.arange(2 * 3 * 48 * 2 * 2, dtype=torch.float32).view(2, 3, 48, 1, 2, 2)
    return Cosmos3Trajectory(
        profile_id="edge-t2i",
        adapter_version="step-7",
        text_cache_digest="left-and-right-kv",
        guidance_scale=5.0,
        guidance_interval=(100.0, 400.0),
        cond_input_ids=torch.tensor([[11, 12, 0], [21, 22, 23]]),
        cond_attention_mask=torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool),
        uncond_input_ids=torch.tensor([[13, 14, 0], [31, 32, 0]]),
        uncond_attention_mask=torch.tensor([[1, 1, 0], [1, 1, 0]], dtype=torch.bool),
        all_latents=latent,
        all_next_latents=latent + 1,
        all_timesteps=torch.tensor([[500.0, 399.75, 100.0], [500.0, 399.75, 100.0]]),
        sigma=torch.tensor([[0.5, 0.4, 0.1], [0.5, 0.4, 0.1]]),
        sigma_next=torch.tensor([[0.4, 0.1, 0.0], [0.4, 0.1, 0.0]]),
        velocity=latent * 0.5,
        noise=latent[:, (0, 2)] * 0.125,
        rollout_log_probs=torch.tensor([[-1.0, -1.5], [-2.0, -2.5]]),
        sde_steps=(0, 2),
    )


def test_round_trips_across_processes(record, tmp_path):
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    record.save(first)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from rl_engine.models.cosmos3.trajectory import Cosmos3Trajectory; "
            "Cosmos3Trajectory.load(sys.argv[1]).save(sys.argv[2])",
            str(first),
            str(second),
        ],
        check=True,
    )
    assert compare_trajectories(record, Cosmos3Trajectory.load(second)) is None


def test_reports_earliest_step_and_sample(record):
    late = record.all_timesteps.clone()
    late[0, 2] += 0.25
    latents = record.all_next_latents.clone()
    latents[1, 0, 0, 0, 0, 0] += 0.5
    changed = replace(record, all_timesteps=late, all_next_latents=latents)
    assert compare_trajectories(record, changed) == TrajectoryMismatch("all_next_latents", 0, 1)


def test_exact_timestep_is_not_rounded(record):
    changed = record.all_timesteps.clone()
    changed[1, 1] = 400
    assert compare_trajectories(record, replace(record, all_timesteps=changed)) == (
        TrajectoryMismatch("all_timesteps", 1, 1)
    )


def test_log_prob_difference_maps_into_denoising_order(record):
    log_probs = record.rollout_log_probs.clone()
    log_probs[1, 1] = -3.0
    assert compare_trajectories(record, replace(record, rollout_log_probs=log_probs)) == (
        TrajectoryMismatch("rollout_log_probs", 2, 1)
    )


def test_stochastic_coverage_reports_first_affected_step(record):
    missing = replace(
        record,
        sde_steps=(0,),
        noise=record.noise[:, :1],
        rollout_log_probs=record.rollout_log_probs[:, :1],
    )
    assert compare_trajectories(record, missing) == TrajectoryMismatch("sde_steps", 2)
    altered = missing.all_next_latents.clone()
    altered[1, 1, 0, 0, 0, 0] += 0.5
    assert compare_trajectories(record, replace(missing, all_next_latents=altered)) == (
        TrajectoryMismatch("all_next_latents", 1, 1)
    )


def test_edge_t2i_recipe_shapes_and_sparse_indices(record, tmp_path):
    latents = record.all_latents.repeat(1, 4, 1, 1, 16, 16)
    timesteps = torch.linspace(1000, 50, 12).expand(2, -1)
    sigmas = timesteps / 1000
    selected = (2, 5, 8)
    shaped = replace(
        record,
        all_latents=latents,
        all_next_latents=latents + 1,
        all_timesteps=timesteps,
        sigma=sigmas,
        sigma_next=torch.cat((sigmas[:, 1:], torch.zeros(2, 1)), dim=1),
        velocity=latents / 2,
        sde_steps=selected,
        noise=latents[:, selected] / 8,
        rollout_log_probs=torch.zeros(2, 3),
    )
    path = tmp_path / "edge-12-steps.pt"
    shaped.save(path)
    assert compare_trajectories(shaped, Cosmos3Trajectory.load(path)) is None
    noise = shaped.noise.clone()
    noise[1, 1, 0, 0, 0, 0] += 0.25
    assert compare_trajectories(shaped, replace(shaped, noise=noise)) == (
        TrajectoryMismatch("noise", 5, 1)
    )


def test_swapped_inputs_and_stale_version(record):
    swapped = replace(
        record,
        cond_input_ids=record.uncond_input_ids,
        uncond_input_ids=record.cond_input_ids,
        cond_attention_mask=record.uncond_attention_mask,
        uncond_attention_mask=record.cond_attention_mask,
    )
    assert compare_trajectories(record, swapped) == TrajectoryMismatch("cond_input_ids", None, 0)
    stale = replace(swapped, adapter_version="step-6")
    assert compare_trajectories(record, stale) == TrajectoryMismatch("adapter_version")


def test_preserves_signed_zero_and_copies_input_storage(record):
    sample = record.all_latents.clone()
    owned = replace(record, all_latents=sample)
    sample[0, 0, 0, 0, 0, 0] = -0.0
    assert compare_trajectories(record, owned) is None
    assert compare_trajectories(record, replace(record, all_latents=sample)) == (
        TrajectoryMismatch("all_latents", 0, 0)
    )


def test_ode_steps_do_not_require_noise_or_log_probs(record):
    deterministic = replace(
        record,
        sde_steps=(),
        noise=record.noise[:, :0],
        rollout_log_probs=record.rollout_log_probs[:, :0],
    )
    assert compare_trajectories(deterministic, deterministic) is None


@pytest.mark.parametrize("steps", [(0, 3), (2, 0), (0, 0), (True, 2)])
def test_rejects_ambiguous_stochastic_steps(record, steps):
    with pytest.raises(ValueError, match="sde_steps"):
        replace(record, sde_steps=steps)


def test_rejects_lossy_and_malformed_records(record, tmp_path):
    with pytest.raises(ValueError, match="all_timesteps"):
        replace(record, all_timesteps=record.all_timesteps.bfloat16())
    with pytest.raises(ValueError, match="cond_attention_mask must be binary"):
        replace(record, cond_attention_mask=record.cond_attention_mask.to(torch.int64) + 1)
    broken = tmp_path / "broken.pt"
    torch.save({"schema": "cosmos3-edge-t2i-trajectory-v1"}, broken)
    with pytest.raises(ValueError, match="unexpected Cosmos3 trajectory fields"):
        Cosmos3Trajectory.load(broken)


def test_rejects_nonportable_tensor_subclasses(record):
    class CustomTensor(torch.Tensor):
        pass

    with pytest.raises(ValueError, match="velocity must be a plain dense CPU tensor"):
        replace(record, velocity=record.velocity.as_subclass(CustomTensor))
