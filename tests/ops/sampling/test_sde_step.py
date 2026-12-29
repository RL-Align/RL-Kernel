# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import math

import pytest
import torch

from rl_engine.ops.sampling.sde_step import score_tensor_step


@pytest.fixture
def latents():
    sample = torch.linspace(-0.3, 0.35, 24, dtype=torch.float32).reshape(3, 2, 4)
    velocity = sample * 0.3
    observed = sample + torch.linspace(0.02, 0.2, 24, dtype=torch.float32).reshape_as(sample)
    return sample, velocity, observed


def _assert_fp32_bits(actual, expected):
    assert actual.dtype == expected.dtype == torch.float32
    assert actual.shape == expected.shape
    assert torch.equal(
        actual.contiguous().view(torch.int32), expected.contiguous().view(torch.int32)
    )


@pytest.mark.parametrize(
    ("method", "sigma", "sigma_next", "normalized"),
    [
        ("sde", 1.0, 0.92, True),
        ("sde", 0.75, 0.67, True),
        ("sde", 0.50, 0.41, False),
        ("cps", 0.75, 0.67, True),
        ("cps", 0.50, 0.41, False),
    ],
)
def test_scalar_sigma_matches_batched_bits(latents, method, sigma, sigma_next, normalized):
    current = torch.tensor(sigma, dtype=torch.float32)
    following = torch.tensor(sigma_next, dtype=torch.float32)
    options = {
        "noise_level": 0.7,
        "sde_type": method,
        "sigma_max": torch.tensor(0.92, dtype=torch.float32),
        "include_logprob_normalizer": normalized,
    }
    scalar = score_tensor_step(*latents, sigma=current, sigma_next=following, **options)
    batch = latents[0].shape[0]
    batched = score_tensor_step(
        *latents,
        sigma=current.expand(batch).clone(),
        sigma_next=following.expand(batch).clone(),
        **options,
    )
    for actual, expected in zip(batched, scalar, strict=True):
        _assert_fp32_bits(actual, expected)
    assert (batched.log_prob[1:] != batched.log_prob[:-1]).all()


@pytest.mark.parametrize("method", ["sde", "cps"])
def test_distinct_sigmas_follow_each_sample(latents, method):
    current = torch.tensor([1.0, 0.75, 0.50], dtype=torch.float32)
    following = torch.tensor([0.92, 0.67, 0.41], dtype=torch.float32)
    options = {
        "noise_level": 0.7,
        "sde_type": method,
        "sigma_max": torch.tensor(0.92, dtype=torch.float32),
    }
    batched = score_tensor_step(*latents, sigma=current, sigma_next=following, **options)
    for index in range(current.numel()):
        one_sample = [value[index : index + 1] for value in latents]
        scalar = score_tensor_step(
            *one_sample, sigma=current[index], sigma_next=following[index], **options
        )
        for actual, expected in zip(batched, scalar, strict=True):
            _assert_fp32_bits(actual[index : index + 1], expected)
    assert (batched.noise_scale[1:] != batched.noise_scale[:-1]).all()


@pytest.mark.parametrize(
    ("method", "sigma", "sigma_next", "error"),
    [
        ("sde", [[0.5], [0.5], [0.5]], 0.4, "scalar or"),
        ("sde", 1.0, 0.9, "requires the scheduler"),
        ("sde", 0.999999, 0.9, "requires the scheduler"),
        ("cps", 0.5, 0.0, "positive sigma_next"),
    ],
)
def test_invalid_tensor_step_inputs(latents, method, sigma, sigma_next, error):
    with pytest.raises(ValueError, match=error):
        score_tensor_step(
            *latents,
            sigma=torch.tensor(sigma, dtype=torch.float32),
            sigma_next=torch.tensor(sigma_next, dtype=torch.float32),
            noise_level=0.7,
            sde_type=method,
        )


def test_sde_near_unit_sigma_uses_the_scheduler_guard(latents):
    current = torch.tensor([1.0, 0.999999, 0.9999], dtype=torch.float32)
    following = torch.full_like(current, 0.5)
    sigma_max = torch.tensor(0.75, dtype=torch.float32)
    noise_level = 0.7
    result = score_tensor_step(
        *latents,
        sigma=current,
        sigma_next=following,
        sigma_max=sigma_max,
        noise_level=noise_level,
        sde_type="sde",
    )
    guarded = torch.tensor([0.75, 0.75, 0.9999], dtype=torch.float32)
    expected = torch.sqrt(current / (1 - guarded)) * noise_level
    _assert_fp32_bits(result.std_dev_t, expected)
    _assert_fp32_bits(result.noise_scale, expected * torch.sqrt(current - following))


@pytest.mark.parametrize("noise_level", [-0.1, 1.000001, 3.0, float("inf"), float("nan")])
def test_cps_rejects_noise_outside_unit_interval(latents, noise_level):
    with pytest.raises(ValueError, match=r"CPS noise_level must be finite and in \[0, 1\]"):
        score_tensor_step(
            *latents,
            sigma=torch.tensor(0.75, dtype=torch.float32),
            sigma_next=torch.tensor(0.5, dtype=torch.float32),
            noise_level=noise_level,
            sde_type="cps",
        )


@pytest.mark.parametrize(
    ("noise_level", "zero_scale"), [(0.0, True), (1e-50, True), (1e-8, False), (1.0, False)]
)
@pytest.mark.parametrize("adjacent_sigmas", [False, True])
def test_cps_noise_boundaries_with_positive_step(latents, noise_level, zero_scale, adjacent_sigmas):
    sigma_next = torch.tensor(0.5, dtype=torch.float32)
    sigma = torch.tensor(0.75, dtype=torch.float32)
    if adjacent_sigmas:
        sigma = torch.nextafter(sigma_next, sigma)
    sample, velocity, observed = latents
    result = score_tensor_step(
        *latents,
        sigma=sigma,
        sigma_next=sigma_next,
        noise_level=noise_level,
        sde_type="cps",
    )

    theta = noise_level * math.pi / 2
    current, following = sigma.item(), sigma_next.item()
    reference_scale = torch.full_like(result.noise_scale, following * math.sin(theta))
    _assert_fp32_bits(result.noise_scale, result.std_dev_t)
    torch.testing.assert_close(result.noise_scale, reference_scale, rtol=1e-6, atol=0)
    assert bool((result.noise_scale == 0).all()) == zero_scale
    if not zero_scale:
        assert (result.noise_scale > 0).all()
    reference_mean = (sample.double() - current * velocity.double()) * (1 - following)
    reference_mean += (sample.double() + (1 - current) * velocity.double()) * (
        following * math.cos(theta)
    )
    reference_score = -(observed.double() - reference_mean).square().flatten(1).mean(1)
    torch.testing.assert_close(result.mean.double(), reference_mean, rtol=0, atol=1e-6)
    torch.testing.assert_close(result.log_prob.double(), reference_score, rtol=0, atol=1e-6)


def test_cps_rejects_zero_step(latents):
    sigma = torch.tensor(0.5, dtype=torch.float32)
    with pytest.raises(ValueError, match="finite and descending"):
        score_tensor_step(*latents, sigma=sigma, sigma_next=sigma, noise_level=0, sde_type="cps")


def test_sde_still_accepts_noise_above_one(latents):
    result = score_tensor_step(
        *latents,
        sigma=torch.tensor(0.75, dtype=torch.float32),
        sigma_next=torch.tensor(0.5, dtype=torch.float32),
        noise_level=3.0,
        sde_type="sde",
    )
    assert (result.noise_scale > 0).all()
    assert torch.isfinite(result.log_prob).all()


@pytest.mark.parametrize("method", ["sde", "cps"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
        ),
    ],
)
@pytest.mark.parametrize("transpose", [False, True])
def test_edge_t2i_log_prob_bits_do_not_depend_on_batch_size(method, device, transpose):
    generator = torch.Generator(device="cpu").manual_seed(0)
    shape = (8, 48, 1, 32, 32)
    sample, velocity, noise = (
        torch.randn(shape, generator=generator, dtype=torch.float32).to(device) for _ in range(3)
    )
    observed = sample + 0.1 * noise
    inputs = sample, velocity, observed
    if transpose:
        inputs = tuple(tensor.transpose(-1, -2) for tensor in inputs)
    options = {
        "sigma": torch.tensor(0.75, dtype=torch.float32, device=device),
        "sigma_next": torch.tensor(0.67, dtype=torch.float32, device=device),
        "noise_level": 0.9,
        "sde_type": method,
    }
    contiguous = tuple(tensor.contiguous() for tensor in inputs)
    single = [
        score_tensor_step(*(tensor[i : i + 1] for tensor in contiguous), **options).log_prob
        for i in range(shape[0])
    ]
    expected = torch.cat(single)
    for batch_size in (8, 2, 3, 4, 5):
        groups = zip(*(tensor.split(batch_size) for tensor in inputs), strict=True)
        batched = torch.cat([score_tensor_step(*group, **options).log_prob for group in groups])
        _assert_fp32_bits(batched, expected)
