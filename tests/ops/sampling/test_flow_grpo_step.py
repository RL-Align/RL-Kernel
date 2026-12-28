# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 14 tests. Set ``MILES`` and ``SGLANG`` to checkouts of the pinned revisions to run both."""

import math
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.sampling.flow_grpo_step import flow_ode_step, flow_sde_step
from rl_engine.validation.common.batch_invariance import bits_equal

pytestmark = pytest.mark.unit
CONTRACT = load_contract()
NOISE_LEVEL = 0.7
STEPS = range(10)
DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    ),
]


def make_schedule(device):
    """Ten steps from 1 to 0 with a shift of 5."""
    times = torch.linspace(1, 0, 11, device=device)
    return 5 * times / (1 + 4 * times)


def make_inputs(index, device):
    """BF16 velocity, latent, three sigmas and noise for four images of 384 x 384."""
    generator = torch.Generator().manual_seed(index)
    model_output, sample, noise = torch.randn(3, 4, 576, 128, generator=generator).to(device)
    sigmas = make_schedule(device)
    return (
        model_output.bfloat16(),
        sample,
        *(sigmas[i].expand(4) for i in (index, index + 1, 1)),
    ), noise


def reference(model_output, sample, sigmas, next_sigmas, sigma_max):
    """Mean and standard deviation in FP64: the Euler step plus the drift against the noise."""
    velocity, sample = model_output.double(), sample.double()
    sigma, next_sigma, sigma_max = (
        x.double()[:, None, None] for x in (sigmas, next_sigmas, sigma_max)
    )
    dt = next_sigma - sigma
    variance = (
        NOISE_LEVEL**2
        * sigma
        / (1 - torch.where(sigma.isclose(sigma.new_tensor(1)), sigma_max, sigma))
    )
    drift = variance / (2 * sigma) * (sample + (1 - sigma) * velocity)
    return sample + dt * (velocity + drift), (variance * -dt).sqrt()


def assert_tier(actual, expected, tier):
    limit = resolve_tolerance(CONTRACT, judgment="forward_accuracy", op_class=tier, dtype="float32")
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.double(), expected, rtol=limit.rtol, atol=limit.atol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("index", STEPS)
def test_reference(index, device):
    """Both sides against FP64 under the FP32 tiers, and with equal bits and gradients."""
    arguments, noise = make_inputs(index, device)
    velocity = arguments[0].requires_grad_()
    step = flow_sde_step(*arguments, noise_level=NOISE_LEVEL, noise=noise)
    mean, std = reference(*arguments)
    assert_tier(step.prev_mean, mean, "elementwise")
    assert_tier(step.noise_std, std[:, 0, 0], "elementwise")
    assert_tier(step.prev_sample, mean + std * noise, "elementwise")
    recorded = step.prev_sample.detach()
    same = flow_sde_step(*arguments, noise_level=NOISE_LEVEL, prev_sample=recorded)
    assert all(map(bits_equal, step, same))
    assert bits_equal(*(torch.autograd.grad(x.log_prob.sum(), velocity)[0] for x in (step, same)))
    changed = recorded + 0.5 * step.noise_std[:, None, None]
    score = flow_sde_step(*arguments, noise_level=NOISE_LEVEL, prev_sample=changed)
    for actual in (step, score):
        log_prob = torch.distributions.Normal(mean, std).log_prob(actual.prev_sample)
        assert_tier(actual.log_prob, log_prob.mean((1, 2)), "logprob")


@pytest.mark.parametrize("device", DEVICES)
def test_batch_size(device):
    """Samples at different steps, in another memory layout, give the bits that each gives alone."""
    arguments, noise = make_inputs(0, device)
    sigmas = make_schedule(device)
    velocity, sample, *_, sigma_max = arguments
    sample = sample.transpose(0, 1).contiguous().transpose(0, 1)
    arguments = velocity, sample, sigmas[:4], sigmas[1:5], sigma_max
    step = flow_sde_step(*arguments, noise_level=NOISE_LEVEL, noise=noise)
    for row in torch.arange(4)[:, None]:
        alone = flow_sde_step(
            *(x[row] for x in arguments), noise_level=NOISE_LEVEL, noise=noise[row]
        )
        assert all(bits_equal(batched[row], single) for batched, single in zip(step, alone))


@pytest.mark.parametrize("device", DEVICES)
def test_noise_score(device):
    """A log-probability from the drawn noise, as in SGLang, is close but has other bits."""
    equal = []
    for index in STEPS:
        arguments, noise = make_inputs(index, device)
        step = flow_sde_step(*arguments, noise_level=NOISE_LEVEL, noise=noise)
        std = step.noise_std[:, None, None]
        density = (
            -((noise * std) ** 2) / (2 * std**2) - std.log() - math.log(math.sqrt(2 * math.pi))
        )
        from_noise = torch.stack([x.mean() for x in density])
        torch.testing.assert_close(step.log_prob, from_noise)
        equal.append(bits_equal(step.log_prob, from_noise))
    assert not all(equal)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("index", STEPS)
def test_ode_step(index, device):
    """``dt`` and its product round to BF16. A step in FP32 has other bits."""
    (velocity, sample, sigmas, next_sigmas, _), _ = make_inputs(index, device)
    sigma, next_sigma = sigmas[0], next_sigmas[0]
    step = flow_ode_step(velocity, sample, sigma, next_sigma)
    change = (next_sigma - sigma).bfloat16().double() * velocity.double()
    assert bits_equal(step, sample + change.bfloat16())
    assert not bits_equal(step, flow_ode_step(velocity.float(), sample, sigma, next_sigma))


def test_no_noise():
    arguments, noise = make_inputs(1, "cpu")
    velocity, sample, sigmas, _, sigma_max = arguments
    with pytest.raises(ValueError, match="no log-probability"):
        flow_sde_step(*arguments, noise_level=0, noise=noise)
    with pytest.raises(ValueError, match="no log-probability"):
        flow_sde_step(velocity, sample, sigmas, sigmas, sigma_max, noise_level=1, noise=noise)


@pytest.fixture(scope="module")
def miles_score():
    if "MILES" not in os.environ:
        pytest.skip("MILES is not set")
    path = Path(os.environ["MILES"], "miles/backends/fsdp_utils/sde_step_backend.py")
    return runpy.run_path(str(path))["FlowSdeStepBackend"]().sde_step_logprob


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("index", STEPS)
def test_miles(index, device, miles_score):
    """Miles's score, mean, noise scale and gradient bit for bit, for one sample as it trains."""
    arguments, noise = make_inputs(index, device)
    *arguments, noise = (x[:1] for x in (*arguments, noise))
    velocity, sample, sigmas, next_sigmas, sigma_max = arguments
    velocity.requires_grad_()
    # Not detached, so that both have to do it.
    prev_sample = flow_sde_step(*arguments, noise_level=NOISE_LEVEL, noise=noise).prev_sample
    keywords = dict(
        prev_sample=prev_sample,
        noise_level=NOISE_LEVEL,
        sigmas=sigmas,
        next_sigmas=next_sigmas,
        sigma_max=sigma_max,
    )
    actual, expected = (
        score(velocity, sample, **keywords) for score in (flow_sde_step, miles_score)
    )
    pairs = [(actual.log_prob, expected.log_prob), (actual.prev_mean, expected.prev_mean)]
    pairs.append((actual.noise_std, expected.noise_std.view(-1)))
    pairs.append(
        [
            torch.autograd.grad(x.log_prob.sum(), velocity, retain_graph=True)[0]
            for x in (actual, expected)
        ]
    )
    assert all(bits_equal(*pair) for pair in pairs)


@pytest.fixture(scope="module")
def sglang_controller():
    if "SGLANG" not in os.environ:
        pytest.skip("SGLANG is not set")
    name = "sglang.multimodal_gen.runtime.post_training.rl_dataclasses"
    folder = Path(os.environ["SGLANG"], "python/sglang/multimodal_gen/runtime/post_training")
    records = SimpleNamespace(
        RolloutDebugTensors=None, RolloutDitTrajectory=None, RolloutStreamData=None
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, name, records)
        return runpy.run_path(str(folder / "flow_rollout_controller.py"))["FlowRolloutController"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("index", STEPS)
def test_sglang(index, device, sglang_controller):
    """Every bit of SGLang's next latent, for both kinds of step."""
    arguments, _ = make_inputs(index, device)
    velocity, sample, *_ = arguments
    schedule = make_schedule(device)

    def run(sde_type):
        controller = sglang_controller(
            sde_type=sde_type,
            noise_level=NOISE_LEVEL,
            log_prob_no_const=sde_type == "ode",
            debug_mode=False,
            sde_step_indices=None,
            generator=[torch.Generator(device).manual_seed(i) for i in range(4)],
            return_dit_trajectory=False,
            return_step_indices=None,
            shard_for_sp=lambda _, x: x,
            gather_for_sp=lambda _, x: x,
            sigmas=schedule,
            timesteps=1000 * schedule[:-1],
            latents_shape=sample.shape,
        )
        prev_sample = controller.flow_sde_sampling(
            None, velocity, sample, schedule[index], schedule[index + 1], index
        )
        return prev_sample, controller

    prev_sample, controller = run("sde")
    step = flow_sde_step(*arguments, noise_level=NOISE_LEVEL, noise=controller.noise_buffer)
    assert bits_equal(step.prev_sample, prev_sample)

    step = flow_ode_step(velocity, sample, schedule[index], schedule[index + 1])
    assert bits_equal(step, run("ode")[0])
