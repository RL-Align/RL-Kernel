# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 15 tests. Set ``RLINF`` to a checkout of RLinf 926e01daf04e to run its step as well."""

import os
import runpy
from pathlib import Path

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.sampling.flow_sde_step import flow_sde_step, get_timesteps
from rl_engine.validation.common.batch_invariance import bits_equal

pytestmark = pytest.mark.unit
CONTRACT = load_contract()
NOISE_LEVEL = 0.5
STEPS = [(num_steps, index) for num_steps in (3, 4, 5, 10) for index in range(num_steps)]
DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    ),
]


def make_inputs(num_steps, index, device):
    """State, velocity, noise, times and indices for four samples."""
    generator = torch.Generator().manual_seed(100 * num_steps + index)
    x_t, v_t, noise = torch.randn(3, 4, 10, 32, generator=generator).to(device)
    return x_t, v_t, noise, get_timesteps(num_steps, device), torch.full((4,), index, device=device)


def reference(x_t, v_t, timesteps, indices, noise_level=NOISE_LEVEL):
    """Mean and standard deviation in FP64, from the formula."""
    x_t, v_t, timesteps = (x.double() for x in (x_t, v_t, timesteps))
    time, time_next = (timesteps[i][:, None, None] for i in (indices, indices + 1))
    sigma = noise_level * (time / (1 - torch.where(time == 1, timesteps[1], time))).sqrt()
    clean, noisy = x_t - time * v_t, x_t + (1 - time) * v_t
    x1_weight = time_next - sigma**2 * (time - time_next) / (2 * time)
    mean = (1 - time_next) * clean + x1_weight * noisy
    return mean, sigma * (time - time_next).sqrt()


def assert_tier(actual, expected, tier, scale=1.0):
    limit = resolve_tolerance(CONTRACT, judgment="forward_accuracy", op_class=tier, dtype="float32")
    assert actual.dtype == torch.float32
    torch.testing.assert_close(
        actual.double(), expected, rtol=limit.rtol * scale, atol=limit.atol * scale
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("num_steps, index", STEPS)
def test_reference(num_steps, index, device):
    """Sampler and scorer against FP64 under the FP32 tiers of the RFC, and with equal bits.

    The score follows the recorded state. One from the drawn noise would ignore the change.
    """
    x_t, v_t, noise, timesteps, indices = make_inputs(num_steps, index, device)
    arguments = x_t, v_t, timesteps, indices
    step = flow_sde_step(*arguments, noise_level=NOISE_LEVEL, noise=noise)
    mean, std = reference(*arguments)
    assert_tier(step.mean, mean, "elementwise")
    assert_tier(step.std, std[:, 0, 0], "elementwise")
    assert_tier(step.x_next, mean + std * noise, "elementwise")
    same = flow_sde_step(*arguments, noise_level=NOISE_LEVEL, x_next=step.x_next)
    assert all(map(bits_equal, step, same))
    changed = step.x_next + 0.5 * step.std[:, None, None]
    score = flow_sde_step(*arguments, noise_level=NOISE_LEVEL, x_next=changed)
    for actual in (step, score):
        log_prob = torch.distributions.Normal(mean, std).log_prob(actual.x_next)
        assert_tier(actual.log_prob, log_prob, "logprob", max(1, 0.2 / std[0].item()))


@pytest.mark.parametrize("num_steps, index", STEPS)
def test_deterministic(num_steps, index):
    x_t, v_t, noise, timesteps, indices = make_inputs(num_steps, index, "cpu")
    v_t.requires_grad_()
    step = flow_sde_step(x_t, v_t, timesteps, indices, noise_level=0, noise=noise)
    mean, _ = reference(x_t, v_t, timesteps, indices, 0)
    assert_tier(step.x_next, mean, "elementwise")
    (gradient,) = torch.autograd.grad(step.log_prob.sum(), v_t)
    assert not step.std.any() and not step.log_prob.any() and not gradient.any()


@pytest.mark.parametrize("num_steps, index", STEPS)
def test_velocity_gradient(num_steps, index):
    x_t, v_t, noise, timesteps, indices = make_inputs(num_steps, index, "cpu")
    v_t.requires_grad_()
    x_next = x_t + noise
    score = flow_sde_step(x_t, v_t, timesteps, indices, noise_level=NOISE_LEVEL, x_next=x_next)
    wide = v_t.detach().double().requires_grad_()
    mean, std = reference(x_t, wide, timesteps, indices)
    log_prob = torch.distributions.Normal(mean, std).log_prob(x_next)
    (actual,) = torch.autograd.grad(score.log_prob.sum(), v_t)
    (expected,) = torch.autograd.grad(log_prob.sum(), wide)
    rms = expected.square().mean().sqrt()
    scale = max(1, 0.2 / std[0].item())
    assert_tier((actual.double() / rms).float(), expected / rms, "elementwise", scale)


@pytest.mark.parametrize("device", DEVICES)
def test_mixed_indices(device):
    """Samples with different steps give the bits that each gives alone."""
    x_t, v_t, noise, timesteps, _ = make_inputs(4, 0, device)
    indices = torch.arange(4, device=device)
    step = flow_sde_step(x_t, v_t, timesteps, indices, noise_level=NOISE_LEVEL, noise=noise)
    mean, std = reference(x_t, v_t, timesteps, indices)
    assert_tier(step.mean, mean, "elementwise")
    assert_tier(step.std, std[:, 0, 0], "elementwise")
    for row in torch.arange(4)[:, None]:
        alone = flow_sde_step(
            x_t[row], v_t[row], timesteps, indices[row], noise_level=NOISE_LEVEL, noise=noise[row]
        )
        assert all(bits_equal(batched[row], single) for batched, single in zip(step, alone))


def test_timesteps():
    assert get_timesteps(4, "cpu").tolist() == [1, 0.75, 0.5, 0.25, 0]
    for num_steps in (3, 5, 10):
        expected = torch.arange(num_steps, -1, -1, dtype=torch.float64) / num_steps
        assert_tier(get_timesteps(num_steps, "cpu"), expected, "elementwise")


@pytest.fixture(scope="module")
def rlinf_sampler():
    if "RLINF" not in os.environ:
        pytest.skip("RLINF is not set")
    path = Path(os.environ["RLINF"], "rlinf/models/embodiment/openpi/sampling/rl_sampler.py")
    return runpy.run_path(str(path))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("num_steps, index", STEPS)
def test_rlinf(num_steps, index, device, rlinf_sampler):
    """Every bit of RLinf's step, log-probability and gradient, for both kinds of step."""
    x_t, v_t, noise, timesteps, indices = make_inputs(num_steps, index, device)
    v_t.requires_grad_()
    assert timesteps.tolist() == rlinf_sampler["get_timesteps"](num_steps, device).tolist()
    for method, noise_level in (("flow_sde", NOISE_LEVEL), ("flow_ode", 0)):
        mean, std = rlinf_sampler["sample_mean_var"](
            x_t, v_t, indices, noise_method=method, noise_level=NOISE_LEVEL, num_steps=num_steps
        )
        x_next = (mean + noise * std).detach()
        log_prob = rlinf_sampler["gaussian_logprob"](x_next, mean, std)
        step = flow_sde_step(x_t, v_t, timesteps, indices, noise_level=noise_level, x_next=x_next)
        sampled = flow_sde_step(x_t, v_t, timesteps, indices, noise_level=noise_level, noise=noise)
        pairs = [(sampled.x_next, x_next), (step.mean, mean), (step.log_prob, log_prob)]
        pairs.append((step.std, std[:, 0, 0]))
        pairs.append([torch.autograd.grad(x.sum(), v_t)[0] for x in (step.log_prob, log_prob)])
        assert all(bits_equal(actual, expected) for actual, expected in pairs)
