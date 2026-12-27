# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 15 tests. Set ``RLINF`` to a checkout of RLinf 926e01daf04e to run its step as well."""

import os
import runpy
from pathlib import Path

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.sampling.flow_sde_step import flow_sde_step, make_timesteps

pytestmark = pytest.mark.unit
NOISE_LEVEL = 0.5
STEPS = [(count, index) for count in (3, 4, 5, 10) for index in range(count)]
DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    ),
]


def make_step(count, index, device):
    """State, velocity, noise, times and index for four samples of ``pi05-spatial``."""
    generator = torch.Generator().manual_seed(100 * count + index)
    x_t, v_t, noise = torch.randn(3, 4, 10, 32, generator=generator).to(device)
    return x_t, v_t, noise, make_timesteps(count, device), torch.full((4,), index, device=device)


def make_reference(x_t, v_t, x_next, timesteps, index, noise_level=NOISE_LEVEL):
    """Mean, standard deviation and log-probability in FP64, from the formula."""
    x_t, v_t, x_next, timesteps = (x.double() for x in (x_t, v_t, x_next, timesteps))
    time, time_next = timesteps[index[0]], timesteps[index[0] + 1]
    guarded = timesteps[1] if index[0] == 0 else time
    sigma = noise_level * (time / (1 - guarded)).sqrt()
    clean, noisy = x_t - time * v_t, x_t + (1 - time) * v_t
    mean = (1 - time_next) * clean + (
        time_next - sigma**2 * (time - time_next) / (2 * time)
    ) * noisy
    std = sigma * (time - time_next).sqrt()
    log_prob = torch.distributions.Normal(mean, std).log_prob(x_next) if noise_level else None
    return mean, std, log_prob


def assert_tier(actual, expected, tier, scale=1.0):
    limit = resolve_tolerance(
        load_contract(), judgment="forward_accuracy", op_class=tier, dtype="float32"
    )
    assert actual.dtype == torch.float32
    torch.testing.assert_close(
        actual.double(), expected, rtol=limit.rtol * scale, atol=limit.atol * scale
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("count, index", STEPS)
def test_reference(count, index, device):
    """Sampler and scorer against FP64 under the FP32 tiers of the RFC, and with equal bits."""
    x_t, v_t, noise, timesteps, indices = make_step(count, index, device)
    step = flow_sde_step(x_t, v_t, timesteps, indices, noise_level=NOISE_LEVEL, noise=noise)
    mean, std, log_prob = make_reference(x_t, v_t, step.x_next, timesteps, indices)
    assert_tier(step.mean, mean, "elementwise")
    assert_tier(step.std, std.expand(4), "elementwise")
    assert_tier(step.x_next, mean + std * noise, "elementwise")
    assert_tier(step.log_prob, log_prob, "logprob", max(1, 0.2 / std.item()))
    score = flow_sde_step(x_t, v_t, timesteps, indices, noise_level=NOISE_LEVEL, x_next=step.x_next)
    for sampled, scored in zip(step, score):
        torch.testing.assert_close(scored, sampled, rtol=0, atol=0)


@pytest.mark.parametrize("count, index", STEPS)
def test_changed_state(count, index):
    """The score follows the recorded state. One from the drawn noise would stay the same."""
    x_t, v_t, noise, timesteps, indices = make_step(count, index, "cpu")
    arguments = x_t, v_t, timesteps, indices
    step = flow_sde_step(*arguments, noise_level=NOISE_LEVEL, noise=noise)
    changed = step.x_next + 0.5 * step.std[:, None, None]
    score = flow_sde_step(*arguments, noise_level=NOISE_LEVEL, x_next=changed)
    _, std, log_prob = make_reference(x_t, v_t, changed, timesteps, indices)
    assert_tier(score.log_prob, log_prob, "logprob", max(1, 0.2 / std.item()))


@pytest.mark.parametrize("count, index", STEPS)
def test_deterministic_step(count, index):
    x_t, v_t, noise, timesteps, indices = make_step(count, index, "cpu")
    step = flow_sde_step(x_t, v_t, timesteps, indices, noise_level=0, noise=noise)
    mean, _, _ = make_reference(x_t, v_t, step.x_next, timesteps, indices, 0)
    assert_tier(step.x_next, mean, "elementwise")
    assert not step.std.any() and not step.log_prob.any()


@pytest.mark.parametrize("count, index", STEPS)
def test_velocity_gradient(count, index):
    x_t, v_t, noise, timesteps, indices = make_step(count, index, "cpu")
    v_t.requires_grad_()
    x_next = x_t + noise
    score = flow_sde_step(x_t, v_t, timesteps, indices, noise_level=NOISE_LEVEL, x_next=x_next)
    wide = v_t.detach().double().requires_grad_()
    _, std, log_prob = make_reference(x_t, wide, x_next, timesteps, indices)
    (actual,) = torch.autograd.grad(score.log_prob.sum(), v_t)
    (expected,) = torch.autograd.grad(log_prob.sum(), wide)
    rms = expected.square().mean().sqrt()
    assert_tier(
        (actual.double() / rms).float(), expected / rms, "elementwise", max(1, 0.2 / std.item())
    )


@pytest.mark.parametrize("device", DEVICES)
def test_sample_steps(device):
    """Samples with different steps give the bits that each gives alone."""
    x_t, v_t, noise, timesteps, _ = make_step(4, 0, device)
    indices = torch.arange(4, device=device)
    step = flow_sde_step(x_t, v_t, timesteps, indices, noise_level=NOISE_LEVEL, noise=noise)
    for row in torch.arange(4)[:, None]:
        alone = flow_sde_step(
            x_t[row], v_t[row], timesteps, indices[row], noise_level=NOISE_LEVEL, noise=noise[row]
        )
        for batched, single in zip(step, alone):
            torch.testing.assert_close(batched[row], single, rtol=0, atol=0)


def test_timesteps():
    assert make_timesteps(4, "cpu").tolist() == [1, 0.75, 0.5, 0.25, 0]
    for count in (3, 5, 10):
        expected = torch.arange(count, -1, -1, dtype=torch.float64) / count
        assert_tier(make_timesteps(count, "cpu"), expected, "elementwise")


@pytest.mark.skipif("RLINF" not in os.environ, reason="RLINF is not set")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("count, index", STEPS)
def test_rlinf_step(count, index, device):
    """Every bit of RLinf's step, log-probability and gradient, for both kinds of step."""
    path = Path(os.environ["RLINF"], "rlinf/models/embodiment/openpi/sampling/rl_sampler.py")
    sampler = runpy.run_path(str(path))
    x_t, v_t, noise, timesteps, indices = make_step(count, index, device)
    v_t.requires_grad_()
    assert timesteps.tolist() == sampler["get_timesteps"](count, device).tolist()
    for method, noise_level in (("flow_sde", NOISE_LEVEL), ("flow_ode", 0)):
        mean, std = sampler["sample_mean_var"](
            x_t, v_t, indices, noise_method=method, noise_level=NOISE_LEVEL, num_steps=count
        )
        x_next = (mean + noise * std).detach()
        log_prob = sampler["gaussian_logprob"](x_next, mean, std)
        step = flow_sde_step(x_t, v_t, timesteps, indices, noise_level=noise_level, x_next=x_next)
        sampled = flow_sde_step(x_t, v_t, timesteps, indices, noise_level=noise_level, noise=noise)
        pairs = [(sampled.x_next, x_next), (step.mean, mean), (step.log_prob, log_prob)]
        pairs.append((step.std, std[:, 0, 0]))
        if noise_level:
            pairs.append([torch.autograd.grad(x.sum(), v_t)[0] for x in (step.log_prob, log_prob)])
        for actual, expected in pairs:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
