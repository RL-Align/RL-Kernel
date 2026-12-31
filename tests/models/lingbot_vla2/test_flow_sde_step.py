# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 19 tests. Set ``RLINF`` to a checkout of RLinf 926e01daf04e to run its step as well."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.lingbot_vla2.flow_sde_step import flow_sde_step, get_timesteps
from rl_engine.validation.common.batch_invariance import bits_equal

pytestmark = pytest.mark.unit
CONTRACT = load_contract()
NUM_STEPS, NOISE_LEVEL = 10, 0.3
STEPS = range(NUM_STEPS)
DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    ),
]


def make_inputs(indices, device):
    rng = torch.Generator().manual_seed(1539)
    x_t, v_t, noise = torch.randn(3, len(indices), 50, 55, generator=rng, dtype=torch.float32).to(
        device
    )
    indices = torch.tensor(indices, device=device)
    mask = torch.arange(55, device=device) % 4 == 1  # 14 dimensions
    return x_t, v_t, noise, (get_timesteps(NUM_STEPS, device), indices, mask)


def reference(x_t, v_t, timesteps, indices, noise_level=NOISE_LEVEL):
    """Mean and standard deviation in FP64, from the formula."""
    x_t, v_t, timesteps = (x.double() for x in (x_t, v_t, timesteps))
    time, time_next = (timesteps[i][:, None, None] for i in (indices, indices + 1))
    sigma = noise_level * (time / (1 - torch.where(time == 1, timesteps[1], time))).sqrt()
    clean, noisy = x_t - time * v_t, x_t + (1 - time) * v_t
    x1_weight = time_next - sigma**2 * (time - time_next) / (2 * time)
    mean = (1 - time_next) * clean + x1_weight * noisy
    return mean, sigma * (time - time_next).sqrt()


def assert_tier(actual, expected, tier, scale=1.0, judgment="forward_accuracy"):
    limit = resolve_tolerance(CONTRACT, judgment=judgment, op_class=tier, dtype="float32")
    assert actual.dtype == torch.float32
    torch.testing.assert_close(
        actual.double(), expected, rtol=limit.rtol * scale, atol=limit.atol * scale
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("index", STEPS)
def test_reference(index, device):
    """Sampler and scorer against FP64 under the FP32 tiers of the RFC, and with equal bits.

    The score follows the recorded state. One from the drawn noise would ignore the change.
    """
    x_t, v_t, noise, grid = make_inputs([index] * 2, device)
    step = flow_sde_step(x_t, v_t, *grid, noise_level=NOISE_LEVEL, noise=noise)
    mean, std = reference(x_t, v_t, *grid[:2])
    assert_tier(step.mean, mean, "elementwise")
    assert_tier(step.std, std[:, 0, 0], "elementwise")
    assert_tier(step.x_next, mean + std * noise, "elementwise")
    same = flow_sde_step(x_t, v_t, *grid, noise_level=NOISE_LEVEL, x_next=step.x_next)
    assert all(map(bits_equal, step, same))
    changed = step.x_next + 0.5 * step.std[:, None, None]
    score = flow_sde_step(x_t, v_t, *grid, noise_level=NOISE_LEVEL, x_next=changed)
    for actual in (step, score):
        log_prob = torch.distributions.Normal(mean, std).log_prob(actual.x_next)[..., grid[2]]
        assert_tier(actual.log_prob, log_prob, "logprob", max(1, 0.2 / std[0].item()))


@pytest.mark.parametrize("index", STEPS)
def test_deterministic(index):
    x_t, v_t, noise, grid = make_inputs([index] * 2, "cpu")
    v_t.requires_grad_()
    step = flow_sde_step(x_t, v_t, *grid, noise_level=0, noise=noise)
    assert_tier(step.x_next, reference(x_t, v_t, *grid[:2], 0)[0], "elementwise")
    (gradient,) = torch.autograd.grad(step.log_prob.sum(), v_t)
    assert not step.std.any() and not step.log_prob.any() and not gradient.any()
    # Adding a noise of zero would change the sign of a zero.
    zero = torch.zeros_like(x_t)
    step = flow_sde_step(-zero, zero, *grid, noise_level=0, noise=zero + 1)
    assert bits_equal(step.x_next, -zero)
    # The correction for the noise would overflow here and give NaN.
    large = zero + 2e38
    step = flow_sde_step(large, large, *grid, noise_level=0, noise=noise)
    assert step.x_next.isfinite().all()


@pytest.mark.parametrize("index", STEPS)
def test_velocity_gradient(index):
    x_t, v_t, noise, grid = make_inputs([index] * 2, "cpu")
    v_t.requires_grad_()
    x_next = x_t + noise
    score = flow_sde_step(x_t, v_t, *grid, noise_level=NOISE_LEVEL, x_next=x_next)
    wide = v_t.detach().double().requires_grad_()
    mean, std = reference(x_t, wide, *grid[:2])
    log_prob = torch.distributions.Normal(mean, std).log_prob(x_next)[..., grid[2]]
    (actual,) = torch.autograd.grad(score.log_prob.sum(), v_t)
    (expected,) = torch.autograd.grad(log_prob.sum(), wide)
    rms = expected.square().mean().sqrt()
    actual = (actual.double() / rms).float()
    assert_tier(actual, expected / rms, "elementwise", judgment="gradient_accuracy")


@pytest.mark.parametrize("device", DEVICES)
def test_mixed_indices(device):
    """Samples with different steps give the bits that each gives alone."""
    x_t, v_t, noise, (timesteps, indices, mask) = make_inputs(list(STEPS), device)
    step = flow_sde_step(x_t, v_t, timesteps, indices, mask, noise_level=NOISE_LEVEL, noise=noise)
    for row in torch.arange(NUM_STEPS)[:, None]:
        arguments = x_t[row], v_t[row], timesteps, indices[row], mask
        alone = flow_sde_step(*arguments, noise_level=NOISE_LEVEL, noise=noise[row])
        assert all(bits_equal(batched[row], single) for batched, single in zip(step, alone))


def test_all_dimensions():
    """RL-Kernel scores the 14 decoded dimensions, not the 55 of the latent."""
    x_t, v_t, noise, (timesteps, indices, mask) = make_inputs([0], "cpu")
    with pytest.raises(ValueError, match="14 decoded"):
        flow_sde_step(
            x_t, v_t, timesteps, indices, mask | True, noise_level=NOISE_LEVEL, noise=noise
        )


@pytest.mark.parametrize("device", DEVICES)
def test_timesteps(device):
    expected = torch.arange(NUM_STEPS, -1, -1, dtype=torch.float64, device=device) / NUM_STEPS
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        timesteps = get_timesteps(NUM_STEPS, device)
    finally:
        torch.set_default_dtype(default)
    assert_tier(timesteps, expected, "elementwise")


@pytest.fixture(scope="module")
def rlinf():
    """The functions of the step and of its time grid, without the imports of their files."""
    if "RLINF" not in os.environ:
        pytest.skip("RLINF is not set")
    folder = Path(os.environ["RLINF"], "rlinf/models/embodiment/lingbotvlav2")
    names = {"flow_sde_transition", "gaussian_logprob", "_denoise_step"}
    names |= {"sample_with_one_sde_step", "score_sde_step", "_times"}
    tree = ast.parse("from __future__ import annotations")
    for file in ("utils.py", "lingbotvlav2_action_model.py"):
        nodes = ast.walk(ast.parse((folder / file).read_text()))
        tree.body += [x for x in nodes if isinstance(x, ast.FunctionDef) and x.name in names]
    functions = {"torch": torch}
    exec(compile(tree, str(folder), "exec"), functions)
    return functions


@pytest.mark.parametrize("device", DEVICES)
def test_rlinf(device, rlinf):
    """Every bit of the time grid of RLinf, of its rollout with ten samples, one for each
    stochastic step, and of its score with the gradient. Each sample takes the deterministic
    step at the other nine."""
    x_t, weight, _, (timesteps, sde_steps, mask) = make_inputs(list(STEPS), device)
    assert bits_equal(timesteps, rlinf["_times"](SimpleNamespace(num_steps=NUM_STEPS), device))

    def velocity_fn(latent, time):
        return torch.tanh(latent * weight + time[:, None, None])

    torch.manual_seed(0)
    final, states, logprobs = rlinf["sample_with_one_sde_step"](
        x_t, velocity_fn, timesteps, NOISE_LEVEL, sde_steps
    )
    torch.manual_seed(0)
    latent = x_t
    for index in STEPS:
        indices = torch.full_like(sde_steps, index)
        arguments = latent, velocity_fn(latent, timesteps[indices]), timesteps, indices, mask
        noise = torch.randn_like(latent)
        step, ode = (
            flow_sde_step(*arguments, noise_level=s, noise=noise) for s in (NOISE_LEVEL, 0)
        )
        assert bits_equal(latent[index], states[index, 0])
        assert bits_equal(step.x_next[index], states[index, 1])
        assert bits_equal(step.log_prob[index], logprobs[index][:, mask])
        latent = torch.where((sde_steps == index)[:, None, None], step.x_next, ode.x_next)
    assert bits_equal(latent, final)

    velocity = velocity_fn(states[:, 0], timesteps[sde_steps]).requires_grad_()
    arguments = states[:, 0], velocity, timesteps, sde_steps, mask
    actual = flow_sde_step(*arguments, noise_level=NOISE_LEVEL, x_next=states[:, 1]).log_prob
    expected = rlinf["score_sde_step"](
        states, lambda *_: velocity, timesteps, sde_steps, NOISE_LEVEL
    )[..., mask]
    assert bits_equal(actual, expected)
    gradients = [torch.autograd.grad(x.sum(), velocity)[0] for x in (actual, expected)]
    assert bits_equal(*gradients)
