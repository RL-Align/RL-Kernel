# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import subprocess
import sys
from dataclasses import replace

import pytest
import torch

from rl_engine.models.qwen_image21.trajectory import (
    QwenImage21Trajectory,
    TrajectoryMismatch,
    compare_trajectories,
    digest_text_embeddings,
)


def _text_digest(length):
    embeddings = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    return digest_text_embeddings(embeddings, torch.arange(4) < length, text_length=length)


@pytest.fixture
def record():
    sigmas = torch.linspace(1.0, 0.02, 11)
    timesteps = sigmas * 1000
    latents = torch.arange(11 * 2 * 4, dtype=torch.bfloat16).reshape(11, 2, 4)
    return QwenImage21Trajectory(
        profile_id="qi21-recipe",
        adapter_version="step-7",
        text_length=2,
        text_embedding_digest=_text_digest(2),
        prefix_digest="observed-prefix",
        latents=latents,
        timesteps=timesteps,
        model_timesteps=(timesteps[:-1] / 1000).to(torch.bfloat16),
        sigmas=sigmas,
        rollout_model_outputs=latents[:-1].float() * 0.125,
        sde_step_indices=(3, 4),
        rollout_variance_noises=torch.ones(2, 2, 4, dtype=torch.float32),
        rollout_log_probs=torch.tensor([-1.0, -2.0]),
    )


def test_round_trips_in_a_fresh_process(record, tmp_path):
    original = tmp_path / "record.pt"
    replayed = tmp_path / "replayed.pt"
    record.save(original)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from rl_engine.models.qwen_image21.trajectory import "
            "QwenImage21Trajectory; QwenImage21Trajectory.load(sys.argv[1]).save(sys.argv[2])",
            str(original),
            str(replayed),
        ],
        check=True,
    )
    loaded = QwenImage21Trajectory.load(replayed)
    assert loaded.latents.shape == (11, 2, 4)
    assert loaded.latents.dtype == torch.float32
    assert loaded.timesteps.dtype == torch.float32
    assert loaded.model_timesteps.dtype == torch.bfloat16
    assert loaded.sde_step_indices == (3, 4)
    assert compare_trajectories([record], [loaded]) is None


@pytest.mark.parametrize(
    ("field", "index", "step"),
    [("model_timesteps", 2, 2), ("rollout_variance_noises", 0, 3), ("rollout_log_probs", 1, 4)],
)
def test_first_mismatch_uses_original_step(record, field, index, step):
    other = replace(record, text_length=3, text_embedding_digest=_text_digest(3))
    changed = getattr(other, field).clone()
    changed[index] += 1
    late = record.rollout_model_outputs.clone()
    late[-1] += 1
    actual = [replace(record, rollout_model_outputs=late), replace(other, **{field: changed})]
    assert compare_trajectories([record, other], actual) == TrajectoryMismatch(field, step, 1)


@pytest.mark.parametrize(
    ("field", "value"),
    [("adapter_version", "step-6"), ("profile_id", "other-profile")],
)
def test_identity_mismatch_is_incompatible(record, field, value):
    actual = replace(record, **{field: value})
    assert compare_trajectories([record], [actual]) == TrajectoryMismatch(
        field, sample=0, kind="incompatible"
    )


@pytest.mark.parametrize("text_length", [2, 3])
def test_text_digest_uses_valid_rows_and_rejects_padded_length(text_length):
    embeds = torch.arange(text_length * 4, dtype=torch.bfloat16).reshape(text_length, 4)
    padded = torch.cat((embeds, torch.full((2, 4), 42, dtype=embeds.dtype)))
    unpadded_mask = torch.ones(text_length, dtype=torch.bool)
    padded_mask = torch.arange(padded.shape[0]) < text_length
    expected = digest_text_embeddings(embeds, unpadded_mask, text_length=text_length)
    assert digest_text_embeddings(padded, padded_mask, text_length=text_length) == expected
    with pytest.raises(ValueError, match="text_length"):
        digest_text_embeddings(padded, padded_mask, text_length=padded.shape[0])


@pytest.mark.parametrize("from_archive", [False, True], ids=["construct", "load"])
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("timesteps", torch.bfloat16, "timesteps.*float32"),
        ("timesteps", torch.int64, "timesteps.*float32"),
        ("text_length", 4, "text_length.*valid row count"),
        ("text_embedding_digest", "0" * 64, "text_embedding_digest"),
    ],
    ids=["bf16-timestep", "integer-timestep", "padded-length", "unbound-digest"],
)
def test_rejects_invalid_record_metadata(record, tmp_path, from_archive, field, value, message):
    if field == "timesteps":
        value = record.timesteps.to(value)
    if from_archive:
        path = tmp_path / "invalid.pt"
        record.save(path)
        payload = torch.load(path, weights_only=True)
        payload[field] = value
        torch.save(payload, path)
        with pytest.raises(ValueError, match=message):
            QwenImage21Trajectory.load(path)
    else:
        with pytest.raises(ValueError, match=message):
            replace(record, **{field: value})


def test_reports_fp32_scheduler_difference_hidden_in_bf16(record):
    left = record.timesteps.clone()
    right = record.timesteps.clone()
    left[3], right[3] = 766.625, 766.75
    assert torch.equal(left.to(torch.bfloat16), right.to(torch.bfloat16))
    expected = replace(record, timesteps=left)
    actual = replace(record, timesteps=right)
    assert compare_trajectories([expected], [actual]) == TrajectoryMismatch("timesteps", 3, 0)


def test_full_miles_sde_tensors_ignore_ode_placeholders(record):
    noise = torch.full((10, 2, 4), 123.0)
    log_probs = torch.full((10,), 123.0)
    noise[3:5] = record.rollout_variance_noises
    log_probs[3:5] = record.rollout_log_probs
    full = replace(record, rollout_variance_noises=noise, rollout_log_probs=log_probs)
    assert compare_trajectories([record], [full]) is None


def test_sparse_latents_keep_original_endpoints(record, tmp_path):
    indices = torch.tensor([3, 4, 5])
    sparse = replace(record, latents=record.latents[indices], latent_step_indices=indices)
    path = tmp_path / "sparse.pt"
    sparse.save(path)
    loaded = QwenImage21Trajectory.load(path)
    assert torch.equal(loaded.latent_step_indices, indices)
    assert compare_trajectories([sparse], [loaded]) is None
    assert compare_trajectories([record], [loaded]) == TrajectoryMismatch(
        "latents", 0, 0, "missing"
    )
    changed = loaded.latents.clone()
    changed[1] += 1
    actual = replace(loaded, latents=changed)
    assert compare_trajectories([sparse], [actual]) == TrajectoryMismatch("next_latent", 3, 0)


def test_native_terminal_timestep_is_preserved(record):
    timesteps = record.timesteps.clone()
    timesteps[-1] += 1
    altered = replace(record, timesteps=timesteps)
    shortened = replace(record, timesteps=timesteps[:-1])
    assert compare_trajectories([record], [altered]) == TrajectoryMismatch(
        "terminal_timestep", 10, 0
    )
    assert compare_trajectories([record], [shortened]) == TrajectoryMismatch(
        "terminal_timestep", 10, 0, "missing"
    )


def test_archive_rejects_missing_required_field(record, tmp_path):
    path = tmp_path / "record.pt"
    record.save(path)
    payload = torch.load(path, weights_only=True)
    del payload["prefix_digest"]
    torch.save(payload, path)
    with pytest.raises(ValueError, match="missing.*prefix_digest"):
        QwenImage21Trajectory.load(path)


@pytest.mark.parametrize("indices", [(3, 3), (4, 3), (3, 10)])
def test_rejects_invalid_sde_indices(record, indices):
    with pytest.raises(ValueError, match="sde_step_indices"):
        replace(record, sde_step_indices=indices)


def test_rejects_shifted_latent_coverage(record):
    indices = torch.tensor([4, 5, 6])
    with pytest.raises(ValueError, match="both endpoints"):
        replace(record, latents=record.latents[indices], latent_step_indices=indices)


@pytest.mark.parametrize("field", ["rollout_variance_noises", "rollout_log_probs"])
def test_rejects_mismatched_sde_tensor_length(record, field):
    wrong = getattr(record, field)[:1]
    with pytest.raises(ValueError, match=field):
        replace(record, **{field: wrong})


def test_rejects_fp32_latent_not_representable_in_bf16(record):
    latents = record.latents.clone()
    latents[0, 0, 0] = 1.0001
    with pytest.raises(ValueError, match="BF16"):
        replace(record, latents=latents)


def test_bitwise_comparison_detects_signed_zero(record):
    latents = record.latents.clone()
    latents[0, 0, 0] = -0.0
    assert compare_trajectories([record], [replace(record, latents=latents)]) == (
        TrajectoryMismatch("latents", 0, 0)
    )
