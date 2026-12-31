"""CPU evidence for the FLUX.3 Klein row 02 capture contract."""

import hashlib
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from rl_engine.models.flux3_klein.trajectory import (
    Flux3Trajectory,
    PromptRecord,
    TrajectoryMismatch,
    compare_trajectories,
)

pytestmark = pytest.mark.unit


def _capture(*, side=2, sparse=False, sde_steps=(2,)):
    steps = 10
    image_tokens = side * side
    generator = torch.Generator().manual_seed(45)
    coords = torch.arange(side)
    rows, columns = torch.meshgrid(coords, coords, indexing="ij")
    zeros = torch.zeros_like(rows)
    image_ids = torch.stack((zeros, rows, columns, zeros), dim=-1).reshape(image_tokens, 4)

    def branch(length):
        text_ids = torch.zeros((length, 4), dtype=torch.long)
        text_ids[:, 3] = torch.arange(length)
        return SimpleNamespace(
            encoder_hidden_states=[torch.randn(length, 8, generator=generator).bfloat16()],
            flux3_txt_4d_rope_pos_ids=text_ids,
            flux3_img_4d_rope_pos_ids=image_ids.clone(),
        )

    latents = torch.randn(steps + 1, image_tokens, 128, generator=generator)
    selected_endpoints = sorted({index for step in sde_steps for index in (step, step + 1)})
    endpoints = torch.tensor(selected_endpoints) if sparse else None
    sigmas = torch.linspace(1, 0, steps + 1)
    # The pinned source appends the terminal timestep even for sparse captures.
    trajectory = SimpleNamespace(
        latents=latents if endpoints is None else latents[endpoints],
        timesteps=sigmas * 1000,
        sigmas=sigmas,
        latent_step_indices=endpoints,
    )
    env = SimpleNamespace(pos_cond_kwargs=branch(5), neg_cond_kwargs=branch(3))
    noises = torch.zeros(steps, image_tokens, 128)
    log_probs = torch.zeros(steps)
    if sde_steps:
        noises[list(sde_steps)] = torch.randn(
            len(sde_steps), image_tokens, 128, generator=generator
        )
        log_probs[list(sde_steps)] = -torch.arange(1, len(sde_steps) + 1, dtype=torch.float32)
    else:
        noises = noises.bfloat16()
    velocity = torch.randn(steps, image_tokens, 128, generator=generator).bfloat16()
    # Native debug velocity stacks BF16 ODE rows and FP32 SDE rows.
    debug = SimpleNamespace(
        rollout_variance_noises=noises,
        rollout_model_outputs=velocity.float() if sde_steps else velocity,
    )
    kwargs = dict(
        model_sigmas=sigmas[:-1].bfloat16(),
        weight_version=7,
        guidance_path="packed",
        text_stream_cached=True,
        sde_step_indices=torch.tensor(sde_steps, dtype=torch.long),
        profile_id="synthetic-strict",
    )
    return (trajectory, env, debug, log_probs), kwargs


@pytest.fixture
def record():
    capture, kwargs = _capture()
    return Flux3Trajectory.from_miles(*capture, **kwargs)


@pytest.mark.parametrize(("side", "step", "sparse"), [(24, 1, False), (64, 2, True)])
def test_miles_layout_round_trip(side, step, sparse, tmp_path):
    capture, kwargs = _capture(side=side, sde_steps=(step,), sparse=sparse)
    if not sparse:
        capture[0].latent_step_indices = torch.arange(11)
    record = Flux3Trajectory.from_miles(*capture, **kwargs)
    assert record.latents.shape == (2 if sparse else 11, side * side, 128)
    assert record.timesteps.shape == (11,)
    assert record.model_sigmas.dtype == torch.bfloat16
    assert record.rollout_log_probs[step] == -1.0
    assert torch.equal(record.rollout_log_probs, capture[3])
    assert torch.equal(record.rollout_variance_noises, capture[2].rollout_variance_noises)
    assert record.pos_prompt.length == 5
    assert record.neg_prompt.length == 3
    assert torch.equal(record.sigmas, capture[0].sigmas)
    assert torch.equal(record.timesteps, capture[0].timesteps)
    assert torch.equal(record.latents, capture[0].latents)

    archive = tmp_path / "capture.pt"
    record.save(archive)
    result = Flux3Trajectory.load(archive)
    assert compare_trajectories(record, result) is None
    assert result.latent_step_indices.tolist() == ([step, step + 1] if sparse else list(range(11)))


def test_reloads_in_fresh_process(record, tmp_path):
    original, copy = tmp_path / "original.pt", tmp_path / "copy.pt"
    record.save(original)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from rl_engine.models.flux3_klein.trajectory import Flux3Trajectory; "
            "Flux3Trajectory.load(sys.argv[1]).save(sys.argv[2])",
            str(original),
            str(copy),
        ],
        check=True,
    )
    assert compare_trajectories(record, Flux3Trajectory.load(copy)) is None


def test_swapped_prompts(record):
    swapped = replace(record, pos_prompt=record.neg_prompt, neg_prompt=record.pos_prompt)
    assert compare_trajectories(record, swapped) == TrajectoryMismatch("pos_prompt.length")


def test_prompt_swap_with_same_length_uses_digest(record):
    same_length = PromptRecord.from_embedding(
        torch.ones(record.pos_prompt.length, 8, dtype=torch.bfloat16),
        record.pos_prompt.flux3_txt_4d_rope_pos_ids,
    )
    assert compare_trajectories(record, replace(record, pos_prompt=same_length)) == (
        TrajectoryMismatch("pos_prompt.embedding_digest")
    )


def test_prompt_position_mismatch(record):
    prompt = record.neg_prompt
    ids = prompt.flux3_txt_4d_rope_pos_ids.clone()
    ids[0, 3] += 1
    changed = replace(record, neg_prompt=replace(prompt, flux3_txt_4d_rope_pos_ids=ids))
    assert compare_trajectories(record, changed) == (
        TrajectoryMismatch("neg_prompt.flux3_txt_4d_rope_pos_ids")
    )


def test_stale_version_fails_even_when_execution_differs(record):
    stale = replace(record, weight_version=6, guidance_path="two_forwards")
    assert compare_trajectories(record, stale, compare_execution=False) == TrajectoryMismatch(
        "weight_version"
    )


def test_execution_variant_only_ignores_guidance_and_cache(record):
    other = replace(record, guidance_path="two_forwards", text_stream_cached=False)
    assert compare_trajectories(record, other) == TrajectoryMismatch("guidance_path")
    assert compare_trajectories(record, other, compare_execution=False) is None
    other = replace(other, profile_id="other-profile")
    assert compare_trajectories(record, other, compare_execution=False) == TrajectoryMismatch(
        "profile_id"
    )


def test_first_denoising_mismatch_keeps_original_step(record):
    model_sigmas = record.model_sigmas.clone()
    model_sigmas.view(torch.int16)[4] ^= 1
    later_latents = record.latents.clone()
    later_latents[5, 0, 0] += 1
    other = replace(record, model_sigmas=model_sigmas, latents=later_latents)
    assert compare_trajectories(record, other) == TrajectoryMismatch("model_sigmas", 4)


@pytest.mark.parametrize(
    ("field", "index", "step"),
    [
        pytest.param("sigmas", (4,), 4, id="sigma"),
        pytest.param("timesteps", (4,), 4, id="timestep"),
        pytest.param("latents", (4, 0, 0), 4, id="latent"),
        pytest.param("rollout_variance_noises", (2, 0, 0), 2, id="sde-noise"),
        pytest.param("flux3_img_4d_rope_pos_ids", (0, 0), None, id="image-position"),
    ],
)
def test_single_bit_mismatch_reports_field_and_step(record, field, index, step):
    values = getattr(record, field).clone()
    bits = values.view(torch.int32) if values.dtype == torch.float32 else values
    bits[index] ^= 1

    assert compare_trajectories(record, replace(record, **{field: values})) == (
        TrajectoryMismatch(field, step)
    )


def test_sde_membership_mismatch_precedes_noise_comparison(record):
    capture, kwargs = _capture(sde_steps=(3,))
    changed = Flux3Trajectory.from_miles(*capture, **kwargs)

    assert compare_trajectories(record, changed) == TrajectoryMismatch("sde_step_indices", 2)


def test_shorter_schedule_is_reported_before_step_comparison(record):
    shorter = replace(
        record,
        sigmas=record.sigmas[:-1],
        timesteps=record.timesteps[:-1],
        latents=record.latents[:-1],
        model_sigmas=record.model_sigmas[:-1],
        rollout_model_outputs=record.rollout_model_outputs[:-1],
        rollout_variance_noises=record.rollout_variance_noises[:-1],
        rollout_log_probs=record.rollout_log_probs[:-1],
    )

    assert compare_trajectories(record, shorter) == TrajectoryMismatch("sigmas")


def test_rejects_nonfinite_latent(record):
    latents = record.latents.clone()
    latents[0, 0, 0] = float("nan")

    with pytest.raises(ValueError, match="latents must be finite"):
        replace(record, latents=latents)


@pytest.mark.parametrize(
    ("field", "dtype"),
    [
        pytest.param("latents", torch.bfloat16, id="latents-require-fp32"),
        pytest.param("model_sigmas", torch.float32, id="model-sigmas-require-bf16"),
    ],
)
def test_rejects_wrong_record_dtype(record, field, dtype):
    values = getattr(record, field).to(dtype)

    with pytest.raises(ValueError, match=f"{field} must have shape"):
        replace(record, **{field: values})


@pytest.mark.parametrize("indices", [(3, 2), (10,)], ids=("unsorted", "outside-schedule"))
def test_rejects_invalid_sde_step_indices(record, indices):
    with pytest.raises(ValueError, match="sde_step_indices must contain increasing indices"):
        replace(record, sde_step_indices=torch.tensor(indices))


@pytest.mark.parametrize(
    ("dtype", "shape", "header", "byte_count"),
    [
        pytest.param(torch.bfloat16, (2, 4), b"torch.bfloat16:(2, 4):", 16, id="bf16"),
        pytest.param(torch.float32, (4, 1), b"torch.float32:(4, 1):", 16, id="fp32"),
    ],
)
def test_embedding_digest_binds_dtype_and_shape(dtype, shape, header, byte_count):
    embedding = torch.zeros(shape, dtype=dtype)
    positions = torch.zeros((shape[0], 4), dtype=torch.long)

    record = PromptRecord.from_embedding(embedding, positions)
    assert record.embedding_digest == hashlib.sha256(header + bytes(byte_count)).hexdigest()


def test_observed_model_sigma_is_copied_without_reconstruction():
    capture, kwargs = _capture()
    kwargs["model_sigmas"].view(torch.int16)[4] ^= 1
    result = Flux3Trajectory.from_miles(*capture, **kwargs)
    assert torch.equal(result.model_sigmas, kwargs["model_sigmas"])
    assert not torch.equal(result.model_sigmas, result.sigmas[:-1].bfloat16())
    kwargs["model_sigmas"].zero_()
    assert not torch.equal(result.model_sigmas, kwargs["model_sigmas"])


def test_sparse_log_probability_reports_schedule_index():
    capture, kwargs = _capture(sparse=True, sde_steps=(2, 6))
    record = Flux3Trajectory.from_miles(*capture, **kwargs)
    modified = record.rollout_log_probs.clone()
    modified[6] += 1
    changed = replace(record, rollout_log_probs=modified)
    assert compare_trajectories(record, changed) == TrajectoryMismatch("rollout_log_probs", 6)


def test_sparse_coverage_mismatch_points_to_first_missing_endpoint():
    capture, kwargs = _capture(sparse=True)
    sparse = Flux3Trajectory.from_miles(*capture, **kwargs)
    capture, kwargs = _capture()
    full = Flux3Trajectory.from_miles(*capture, **kwargs)
    assert compare_trajectories(full, sparse) == TrajectoryMismatch("latent_step_indices", 0)


def test_signed_zero_is_a_bitwise_difference(record):
    velocity = record.rollout_model_outputs.clone()
    velocity[0, 0, 0] = 0.0
    reference = replace(record, rollout_model_outputs=velocity)
    changed = velocity.clone()
    changed[0, 0, 0] = -0.0
    actual = replace(
        record,
        rollout_model_outputs=changed,
        guidance_path="two_forwards",
        text_stream_cached=False,
    )
    assert compare_trajectories(reference, actual, compare_execution=False) == TrajectoryMismatch(
        "rollout_model_outputs", 0
    )


def test_ode_only_has_no_noise_or_log_probability():
    capture, kwargs = _capture(sde_steps=())
    record = Flux3Trajectory.from_miles(*capture, **kwargs)
    assert record.sde_step_indices.numel() == 0
    assert record.rollout_variance_noises.shape == (10, 4, 128)
    assert record.rollout_variance_noises.dtype == torch.bfloat16
    assert not record.rollout_log_probs.any()


@pytest.mark.parametrize("key", ["rollout_log_probs", "rollout_variance_noises"])
def test_ode_placeholder_must_be_zero(key):
    capture, kwargs = _capture()
    values = capture[3] if key == "rollout_log_probs" else capture[2].rollout_variance_noises
    values[0] = 1
    with pytest.raises(ValueError, match="ODE steps"):
        Flux3Trajectory.from_miles(*capture, **kwargs)


def test_rejects_missing_sde_endpoint():
    capture, kwargs = _capture(sparse=True)
    capture[0].latent_step_indices = torch.tensor([2, 4])
    with pytest.raises(ValueError, match="both endpoints"):
        Flux3Trajectory.from_miles(*capture, **kwargs)


def test_rejects_inconsistent_image_positions():
    capture, kwargs = _capture()
    capture[1].neg_cond_kwargs.flux3_img_4d_rope_pos_ids[0, 0] += 1
    with pytest.raises(ValueError, match="agree on image position IDs"):
        Flux3Trajectory.from_miles(*capture, **kwargs)


def test_rejects_different_archive_version(record, tmp_path):
    path = tmp_path / "wrong_version.pt"
    record.save(path)
    payload = torch.load(path, weights_only=True)
    payload["version"] = 99
    torch.save(payload, path)
    with pytest.raises(ValueError, match="unsupported .* version"):
        Flux3Trajectory.load(path)
