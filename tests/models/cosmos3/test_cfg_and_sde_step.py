# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import math
from dataclasses import fields, replace

import pytest
import torch

from rl_engine.models.cosmos3.cfg_and_sde_step import cfg_velocity, score_recorded_step
from rl_engine.models.cosmos3.trajectory import Cosmos3Trajectory

# FP32 elementwise and logprob tiers from the pinned WS1 contract.
ELEMENTWISE = {"atol": 1e-5, "rtol": 1e-5}
LOGPROB = {"atol": 1e-5, "rtol": 0.0}


def make_trajectory():
    sigmas = torch.linspace(1, 0, 13, dtype=torch.float32)
    shape = (2, 12, 48, 1, 2, 2)
    latents = torch.linspace(-0.3, 0.35, math.prod(shape), dtype=torch.float32).reshape(shape)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    selected = (0, 3, 8)
    record = Cosmos3Trajectory(
        profile_id="edge-t2i",
        adapter_version="step-7",
        text_cache_digest="fixture-cache",
        guidance_scale=5.25,
        guidance_interval=(400.0, 1000.0),
        cond_input_ids=torch.tensor([[11, 12, 0], [21, 22, 23]]),
        cond_attention_mask=mask,
        uncond_input_ids=torch.tensor([[13, 14, 0], [31, 32, 33]]),
        uncond_attention_mask=mask,
        all_latents=latents,
        all_next_latents=latents + 0.08,
        all_timesteps=(sigmas[:-1] * 1000).expand(2, -1),
        sigma=sigmas[:-1].expand(2, -1),
        sigma_next=sigmas[1:].expand(2, -1),
        velocity=latents * 0.3,
        noise=1 + latents[:, selected],
        rollout_log_probs=torch.zeros(2, len(selected), dtype=torch.float32),
        sde_steps=selected,
    )
    return record, sigmas


@pytest.fixture
def trajectory():
    return make_trajectory()


@pytest.mark.parametrize(
    ("timestep", "scale", "interval", "active"),
    [
        (399.99, 5.25, (400.0, 1000.0), False),
        (400.0, 5.25, (400.0, 1000.0), True),
        (400.0, 5.25, (400.000001, 1000.0), False),
        (400.01, 5.25, (400.0, 1000.0), True),
        (1000.0, 5.25, (400.0, 1000.0), True),
        (1000.0, 5.25, (400.0, 999.999999), False),
        (1000.01, 5.25, (400.0, 1000.0), False),
        (400.0, 1.0, (400.0, 1000.0), False),
        (399.99, 5.25, None, True),
    ],
)
def test_fp32_guidance_interval(trajectory, timestep, scale, interval, active):
    record, _ = trajectory
    times = record.all_timesteps.clone()
    times[:, 3] = timestep
    record = replace(record, all_timesteps=times, guidance_scale=scale, guidance_interval=interval)
    cond = torch.full_like(record.velocity[:, 3], 1.25, dtype=torch.bfloat16)
    uncond = torch.full_like(cond, -0.375)
    actual = cfg_velocity(record, 3, cond, uncond if active else None)
    assert actual.dtype == torch.float32
    if active:
        expected = uncond.float() + scale * (cond.float() - uncond.float())
        wrong_bf16 = (uncond + scale * (cond - uncond)).float()
        assert not torch.equal(wrong_bf16, expected)
    else:
        expected = cond.float()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_guidance_mixed_batch(trajectory):
    record, _ = trajectory
    times = record.all_timesteps.clone()
    times[:, 3] = torch.tensor([399.99, 400.0])
    record = replace(record, all_timesteps=times)
    cond = torch.full_like(record.velocity[:, 3], 1.25, dtype=torch.bfloat16)
    uncond = torch.full_like(cond, -0.375)
    c, u = cond.float(), uncond.float()
    expected = torch.stack((c[0], u[1] + record.guidance_scale * (c[1] - u[1])))
    torch.testing.assert_close(cfg_velocity(record, 3, cond, uncond), expected, atol=0, rtol=0)
    with pytest.raises(ValueError, match="requires unconditional"):
        cfg_velocity(record, 3, cond)


def test_ignoring_interval_first_diverges_below_lower_bound(trajectory):
    record, _ = trajectory
    times = record.all_timesteps[0].tolist()
    without_interval = replace(record, guidance_interval=None)
    cond = torch.full_like(record.velocity[:, 0], 1.25, dtype=torch.bfloat16)
    uncond = torch.full_like(cond, -0.375)
    guided = uncond.float() + record.guidance_scale * (cond.float() - uncond.float())
    differing_steps = []
    for step, timestep in enumerate(times):
        actual = cfg_velocity(record, step, cond, uncond)
        control = cfg_velocity(without_interval, step, cond, uncond)
        expected = guided if 400.0 <= timestep <= 1000.0 else cond.float()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(control, guided, atol=0, rtol=0)
        if not torch.equal(actual, control):
            differing_steps.append(step)
    assert differing_steps
    assert differing_steps[0] == next(step for step, timestep in enumerate(times) if timestep < 400)


def _fp64_reference(record, sigmas, step, method, noise, normalized):
    x = record.all_latents[:, step].double()
    y = record.all_next_latents[:, step].double()
    v = record.velocity[:, step].double()
    s, next_s = sigmas[step : step + 2].tolist()
    if method == "sde":
        denominator = 1 - (float(sigmas[1]) if s == 1 else s)
        variance = noise**2 * s / denominator
        std = math.sqrt(variance)
        scale = math.sqrt(variance * (s - next_s))
        correction = (next_s - s) * variance / (2 * s)
        mean = x + correction * x + ((next_s - s) + (1 - s) * correction) * v
        score = -0.5 * ((y - mean) / scale) ** 2
        if normalized:
            score -= math.log(scale * math.sqrt(2 * math.pi))
    else:
        std = scale = next_s * math.sin(noise * math.pi / 2)
        remainder = math.sqrt(next_s**2 - scale**2)
        mean = x * (1 - next_s + remainder) + v * ((1 - s) * remainder - s * (1 - next_s))
        score = -(y - mean).square()
    score = [math.fsum(row.tolist()) / row.numel() for row in score.flatten(1)]
    return mean.float(), std, scale, torch.tensor(score, dtype=torch.float32)


@pytest.mark.parametrize(
    ("method", "step", "normalized"),
    [("sde", 0, True), ("sde", 3, True), ("sde", 8, False), ("cps", 3, True), ("cps", 8, False)],
)
def test_matches_fp64(trajectory, method, step, normalized):
    record, sigmas = trajectory
    actual = score_recorded_step(
        record,
        step,
        sigmas=sigmas,
        noise_level=0.7,
        sde_type=method,
        include_logprob_normalizer=normalized,
    )
    mean, std, scale, logprob = _fp64_reference(record, sigmas, step, method, 0.7, normalized)
    assert all(value.dtype == torch.float32 for value in actual)
    torch.testing.assert_close(actual.mean, mean, **ELEMENTWISE)
    torch.testing.assert_close(actual.std_dev_t, torch.full((2,), std), **ELEMENTWISE)
    torch.testing.assert_close(actual.noise_scale, torch.full((2,), scale), **ELEMENTWISE)
    torch.testing.assert_close(actual.log_prob, logprob, **LOGPROB)
    if method == "sde":
        assert not torch.equal(actual.std_dev_t, actual.noise_scale)
    else:
        torch.testing.assert_close(actual.std_dev_t, actual.noise_scale, atol=0, rtol=0)


def _select_samples(record, indices):
    tensors = {}
    for field in fields(record):
        value = getattr(record, field.name)
        if isinstance(value, torch.Tensor):
            tensors[field.name] = value[indices]
    return replace(record, **tensors)


@pytest.mark.parametrize("method", ["sde", "cps"])
def test_per_sample_scores_do_not_depend_on_batch(trajectory, method):
    record, sigmas = trajectory
    kwargs = dict(sigmas=sigmas, noise_level=0.7, sde_type=method)
    scores = score_recorded_step(record, 3, **kwargs).log_prob
    reordered = score_recorded_step(_select_samples(record, [1, 0]), 3, **kwargs).log_prob
    assert scores.shape == (2,) and scores[0] != scores[1]
    torch.testing.assert_close(scores, reordered.flip(0), atol=0, rtol=0)
    for index in (0, 1):
        single = score_recorded_step(_select_samples(record, [index]), 3, **kwargs).log_prob
        torch.testing.assert_close(scores[index : index + 1], single, atol=0, rtol=0)


@pytest.mark.parametrize("method", ["sde", "cps"])
def test_scores_observed_next_latent_at_sparse_step(trajectory, method):
    record, sigmas = trajectory
    kwargs = dict(sigmas=sigmas, noise_level=0.7, sde_type=method)
    step = 8
    original = score_recorded_step(record, step, **kwargs)
    other_draws = score_recorded_step(replace(record, noise=record.noise + 1), step, **kwargs)
    torch.testing.assert_close(original.log_prob, other_draws.log_prob, atol=0, rtol=0)
    observed = record.all_next_latents.clone()
    observed[0, step] += 0.12
    changed = score_recorded_step(replace(record, all_next_latents=observed), step, **kwargs)
    assert original.log_prob[0] != changed.log_prob[0]
    torch.testing.assert_close(original.log_prob[1], changed.log_prob[1], atol=0, rtol=0)
    torch.testing.assert_close(original.mean, changed.mean, atol=0, rtol=0)


def test_fp32_guidance_drives_recorded_score(trajectory):
    record, sigmas = trajectory
    step = 3
    cond = torch.full_like(record.velocity[:, step], 1.25, dtype=torch.bfloat16)
    uncond = torch.full_like(cond, -0.375)
    velocity = record.velocity.clone()
    velocity[:, step] = cfg_velocity(record, step, cond, uncond)
    guided = replace(record, velocity=velocity)
    actual = score_recorded_step(guided, step, sigmas=sigmas, noise_level=0.7, sde_type="sde")
    mean, _, _, log_prob = _fp64_reference(guided, sigmas, step, "sde", 0.7, True)
    torch.testing.assert_close(actual.mean, mean, **ELEMENTWISE)
    torch.testing.assert_close(actual.log_prob, log_prob, **LOGPROB)


def test_rejects_unselected_step_and_wrong_schedule(trajectory):
    record, sigmas = trajectory
    with pytest.raises(ValueError, match="recorded stochastic steps"):
        score_recorded_step(record, 1, sigmas=sigmas, noise_level=0.7, sde_type="sde")
    with pytest.raises(ValueError, match="complete"):
        score_recorded_step(record, 3, sigmas=sigmas[3:5], noise_level=0.7, sde_type="sde")
    different = sigmas.clone()
    different[1] -= 0.01
    with pytest.raises(ValueError, match="recorded sigma pairs"):
        score_recorded_step(record, 0, sigmas=different, noise_level=0.7, sde_type="sde")


def test_rejects_final_cps_step(trajectory):
    record, sigmas = trajectory
    tail = replace(
        record,
        sde_steps=(11,),
        noise=record.noise[:, :1],
        rollout_log_probs=record.rollout_log_probs[:, :1],
    )
    with pytest.raises(ValueError, match="final CPS"):
        score_recorded_step(tail, 11, sigmas=sigmas, noise_level=0.7, sde_type="cps")
