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
from rl_engine.ops.sampling.sde_step import score_tensor_step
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
    """BF16 velocity, latent and noise for four images of 384 x 384, and the options of the step."""
    generator = torch.Generator().manual_seed(index)
    velocity, sample, noise = torch.randn(3, 4, 576, 128, generator=generator).to(device)
    sigmas = make_schedule(device)
    options = dict(
        sigma=sigmas[index],
        sigma_next=sigmas[index + 1],
        sigma_max=sigmas[1],
        noise_level=NOISE_LEVEL,
    )
    return velocity.bfloat16(), sample, noise, options


def reference(velocity, sample, *, sigma, sigma_next, sigma_max, noise_level):
    """Mean and standard deviation in FP64: the Euler step plus the drift against the noise."""
    velocity, sample = velocity.double(), sample.double()
    sigma, sigma_next, sigma_max = (x.double() for x in (sigma, sigma_next, sigma_max))
    dt = sigma_next - sigma
    variance = (
        noise_level**2 * sigma / (1 - (sigma_max if sigma.isclose(sigma.new_tensor(1)) else sigma))
    )
    drift = variance / (2 * sigma) * (sample + (1 - sigma) * velocity)
    return sample + dt * (velocity + drift), (variance * -dt).sqrt()


def assert_tier(actual, expected, tier):
    limit = resolve_tolerance(CONTRACT, judgment="forward_accuracy", op_class=tier, dtype="float32")
    assert actual.dtype == torch.float32
    torch.testing.assert_close(
        actual.double(), expected.expand(actual.shape), rtol=limit.rtol, atol=limit.atol
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("index", STEPS)
def test_reference(index, device):
    """Engine and trainer against FP64 under the FP32 tiers, and with equal bits."""
    velocity, sample, noise, options = make_inputs(index, device)
    next_sample, step = flow_sde_step(velocity, sample, noise, **options)
    mean, std = reference(velocity, sample, **options)
    assert_tier(step.mean, mean, "elementwise")
    assert_tier(step.noise_scale, std, "elementwise")
    assert_tier(next_sample, mean + std * noise.double(), "elementwise")
    changed = next_sample + 0.5 * step.noise_scale[:, None, None]
    trainer, score = (
        score_tensor_step(sample, velocity.float(), x, sde_type="sde", **options)
        for x in (next_sample, changed)
    )
    assert all(map(bits_equal, step, trainer))
    for actual, observed in ((step, next_sample), (score, changed)):
        log_prob = torch.distributions.Normal(mean, std).log_prob(observed)
        assert_tier(actual.log_prob, log_prob.mean((1, 2)), "logprob")


@pytest.mark.parametrize("device", DEVICES)
def test_batch_size(device):
    """Samples at different steps give the bits that each gives alone."""
    velocity, sample, noise, options = make_inputs(0, device)
    sigmas = make_schedule(device)

    def run(rows):
        options.update(sigma=sigmas[:4][rows], sigma_next=sigmas[1:5][rows])
        next_sample, step = flow_sde_step(velocity[rows], sample[rows], noise[rows], **options)
        return next_sample, *step

    batched = run(slice(4))
    for row in torch.arange(4)[:, None]:
        assert all(bits_equal(x[row], alone) for x, alone in zip(batched, run(row)))


@pytest.mark.parametrize("device", DEVICES)
def test_noise_score(device):
    """A log-probability from the drawn noise, as in SGLang, is close but has other bits."""
    equal = []
    for index in STEPS:
        velocity, sample, noise, options = make_inputs(index, device)
        _, step = flow_sde_step(velocity, sample, noise, **options)
        std = step.noise_scale[:, None, None]
        log_prob = (
            -((noise * std) ** 2) / (2 * std**2) - std.log() - math.log(math.sqrt(2 * math.pi))
        )
        from_noise = torch.stack([x.mean() for x in log_prob])
        torch.testing.assert_close(step.log_prob, from_noise)
        equal.append(bits_equal(step.log_prob, from_noise))
    assert not all(equal)


@pytest.mark.parametrize("sigma_device", DEVICES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("index", STEPS)
def test_euler(index, device, sigma_device):
    """``dt`` and its product round to BF16 from sigmas on any device. FP32 has other bits."""
    velocity, sample, _, options = make_inputs(index, device)
    sigma, sigma_next = (options[name].to(sigma_device) for name in ("sigma", "sigma_next"))
    step = flow_ode_step(velocity, sample, sigma, sigma_next)
    change = (sigma_next - sigma).to(device).bfloat16().double() * velocity.double()
    assert bits_equal(step, sample + change.bfloat16())
    assert not bits_equal(step, flow_ode_step(velocity.float(), sample, sigma, sigma_next))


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
    velocity, sample, noise, options = make_inputs(index, device)
    velocity, sample, noise = velocity[:1].requires_grad_(), sample[:1], noise[:1]
    observed, _ = flow_sde_step(velocity.detach(), sample, noise, **options)
    actual = score_tensor_step(sample, velocity.float(), observed, sde_type="sde", **options)
    expected = miles_score(
        velocity,
        sample,
        prev_sample=observed,
        noise_level=NOISE_LEVEL,
        sigmas=options["sigma"][None],
        next_sigmas=options["sigma_next"][None],
        sigma_max=options["sigma_max"][None],
    )
    assert bits_equal(actual.log_prob, expected.log_prob)
    assert bits_equal(actual.mean, expected.prev_mean)
    assert bits_equal(actual.noise_scale, expected.noise_std.view(-1))
    assert bits_equal(
        *(torch.autograd.grad(x.log_prob.sum(), velocity)[0] for x in (actual, expected))
    )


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
    velocity, sample, _, options = make_inputs(index, device)
    sigmas = make_schedule(device)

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
            sigmas=sigmas,
            timesteps=1000 * sigmas[:-1],
            latents_shape=sample.shape,
        )
        next_sample = controller.flow_sde_sampling(
            None, velocity, sample, sigmas[index], sigmas[index + 1], index
        )
        return next_sample, controller

    expected, controller = run("sde")
    next_sample, _ = flow_sde_step(velocity, sample, controller.noise_buffer, **options)
    assert bits_equal(next_sample, expected)

    step = flow_ode_step(velocity, sample, sigmas[index], sigmas[index + 1])
    assert bits_equal(step, run("ode")[0])
