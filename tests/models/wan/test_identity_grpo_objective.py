# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU checks for the loss and the advantages of Identity-GRPO (RFC #1353 row 20)."""

import inspect
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.wan.fixtures import IDENTITY_GRPO, require_fixture
from rl_engine.models.wan.identity_grpo_objective import (
    identity_grpo_advantages,
    identity_grpo_loss,
)
from rl_engine.ops.sampling.vace_sde import vace_sde_step
from tests.models.wan.identity_grpo_recipe import (
    PerPromptStatTracker,
    TableScheduler,
    grpo_loss,
    sde_step_with_logprob,
)

pytestmark = pytest.mark.ws1

FIXTURE = require_fixture("vace-recipe", "wan2.1-vace-1.3b")
SMALL = (16, 3, 6, 8)
REAL = tuple(FIXTURE["latent"][key] for key in ("channels", "frames", "height", "width"))

# Each case has its own step of the stored table.
STEPS = torch.tensor([0, 3, 7, 11, 14, 17, 20, 23])
RATIOS = (1.0005, 0.9995, 1.0015, 1.0015, 0.9985, 0.9985, 1.0005, 0.9985)
ADVANTAGES = (1.3, -0.8, 0.9, -1.2, 1.1, -0.7, 8.0, -6.5)
SIDE = [0, 0, 1, 1, -1, -1, 0, -1]  # Of the clip range: inside, above or below.
CLIPPED = [False, False, True, False, False, True, False, True]
ALL = range(len(STEPS))


def _table():
    return torch.tensor(FIXTURE["sampler"]["sigmas"], dtype=torch.float32)


def _ends():
    table = _table()
    return dict(sigma_max=table[1].item(), sigma_min=table[-1].item())


def _reference(case):
    """FP64 with the numbers of the published config, and a gradient without autograd.

    The losses and gradients are those of each sample alone.
    """
    case = {key: value.double() for key, value in case.items() if key != "step"}
    sigma, sigma_next = (case[key].view(-1, 1, 1, 1, 1) for key in ("sigma", "sigma_next"))
    sigma_max, sigma_min = _ends().values()
    delta = sigma - sigma_next
    scale = sigma_min * (1 - sigma) + sigma_max * sigma
    variance = scale.square() * delta
    slope = -delta * (1 + scale.square() * (1 - sigma) / (2 * sigma))  # d mean / d velocity
    mean = case["x"] * (1 - scale.square() * delta / (2 * sigma)) + slope * case["velocity"]
    shift = slope * (case["velocity"] - case["reference_velocity"])
    miss = case["target"] - mean

    def average(value):
        return value.expand_as(mean).flatten(1).mean(1)

    log_prob = average(-miss.square() / (2 * variance) - torch.log(2 * math.pi * variance) / 2)
    ratio = torch.exp(log_prob - case["old_log_prob"])
    advantage = case["advantages"].clamp(-5, 5)
    clipped = torch.where(advantage > 0, ratio > 1.001, ratio < 0.999)
    policy = -advantage * torch.where(clipped, ratio.clamp(0.999, 1.001), ratio)
    kl = average(shift.square() / (2 * variance))
    active = torch.where(clipped, 0, -advantage * ratio).view(-1, 1, 1, 1, 1)
    gradient = slope * (active * miss + 0.004 * shift) / (variance * mean[0].numel())
    return SimpleNamespace(
        mean=mean,
        std=variance.sqrt(),
        slope=slope,
        log_prob=log_prob,
        ratio=ratio,
        clipped=clipped,
        policy=policy,
        kl=kl,
        loss=policy + 0.004 * kl,
        gradient=gradient,
    )


def _cases(shape, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x, velocity, noise, other = (
        torch.randn((len(STEPS), *shape), generator=generator) for _ in range(4)
    )
    case = dict(
        step=STEPS,
        x=x,
        velocity=1.3 * velocity,
        reference_velocity=1.3 * velocity,
        target=x,
        sigma=_table()[STEPS],
        sigma_next=_table()[STEPS + 1],
        old_log_prob=torch.zeros(len(STEPS)),
        advantages=torch.tensor(ADVANTAGES, dtype=torch.float64),
    )
    step = _reference(case)
    case["target"] = (step.mean + step.std * noise).float()
    # The two means are 2 standard deviations apart, so the KL term is near 2.
    shift = 2 * step.std * other
    case["reference_velocity"] = (case["velocity"] - shift / step.slope).float()
    ratio = torch.tensor(RATIOS, dtype=torch.float64)
    case["old_log_prob"] = (_reference(case).log_prob - ratio.log()).float()
    return case


def _part(case, index):
    return {key: value[index] for key, value in case.items()}


def _run(case, *, change_std=lambda std: std, **settings):
    """From the velocities, through the step of row 07."""

    def step(velocity):
        pair = (case["sigma"], case["sigma_next"])
        return vace_sde_step(case["x"], velocity, *pair, prev_sample=case["target"], **_ends())

    velocity = case["velocity"].clone().requires_grad_()
    policy = step(velocity)
    with torch.no_grad():
        reference = step(case["reference_velocity"])
    result = identity_grpo_loss(
        policy.log_prob,
        case["old_log_prob"],
        case["advantages"],
        policy.prev_sample_mean,
        reference.prev_sample_mean,
        change_std(policy.std_dev_t),
        **settings,
    )
    return result, torch.autograd.grad(result.loss, velocity)[0]


def _run_recipe(case):
    def step(velocity):
        return sde_step_with_logprob(
            TableScheduler(_table()),
            velocity,
            case["step"].tolist(),
            case["x"],
            prev_sample=case["target"],
            return_dt_and_std_dev_t=True,
        )[1:]

    settings = dict(adv_clip_max=5, clip_range=1e-3, beta=0.004)
    config = SimpleNamespace(train=SimpleNamespace(**settings))
    # The recipe keeps one advantage and one log-probability for each step.
    sample = dict(
        advantages=case["advantages"][:, None],
        log_probs=case["old_log_prob"][:, None],
    )
    velocity = case["velocity"].clone().requires_grad_()
    log_prob, mean, std_dev_t, root = step(velocity)
    with torch.no_grad():
        reference_mean = step(case["reference_velocity"])[1]
    loss = grpo_loss(config, sample, 0, log_prob, mean, reference_mean, std_dev_t, root)
    return loss.detach(), torch.autograd.grad(loss, velocity)[0]


def _alone(run, case):
    """Loss and gradient of each case in a batch of one."""
    results = [run(_part(case, slice(i, i + 1))) for i in ALL]
    losses = [getattr(result, "loss", result).detach() for result, _ in results]
    return torch.stack(losses), torch.cat([gradient for _, gradient in results])


def _share(actual, expected, *, gradient=False):
    """Largest error of each sample as a share of the FP32 *reduction* limit."""
    assert actual.shape == expected.shape and torch.isfinite(expected).all()
    limit = resolve_tolerance(
        load_contract(),
        judgment="gradient_accuracy" if gradient else "forward_accuracy",
        op_class="reduction",
        dtype=torch.float32,
    )
    assert (limit.atol, limit.rtol) == (1e-4, 1e-4)
    actual, expected = (value.double().reshape(len(expected), -1) for value in (actual, expected))
    if gradient:  # One scale for the batch would hide the samples with small gradients.
        rms = expected.square().mean(1, keepdim=True).sqrt()
        actual, expected = actual / rms, expected / rms
    return ((actual - expected).abs() / (limit.atol + limit.rtol * expected.abs())).amax(1)


def _check(name, actual, expected, *, gradient=False):
    share = _share(actual, expected, gradient=gradient)
    print(f"{name}: at most {share.max():.5f} of the limit, sample {int(share.argmax())}")
    assert (share <= 1).all(), (name, share)
    for factor in (0, 0.5, 1.1):  # The limit must also reject a wrong result.
        wrong = _share(actual * factor, expected, gradient=gradient)
        print(f"  times {factor}: at least {wrong.min():.1f}")
        assert (wrong > 10).all(), (name, factor, wrong)


def test_defaults_are_the_published_settings():
    parameters = inspect.signature(identity_grpo_loss).parameters.values()
    defaults = {p.name: p.default for p in parameters if p.default is not p.empty}
    assert defaults == dict(clip_range=1e-3, adv_clip_max=5, kl_weight=0.004)
    pins = {
        "train.clip_range": 1e-3,
        "train.adv_clip_max": 5,
        "train.beta": 0.004,
        # What the two functions leave out is off in the recipe.
        "sample.global_std": False,
        "sample.kl_reward": 0,
    }
    assert {key: IDENTITY_GRPO["settings"][key] for key in pins} == pins


@pytest.mark.parametrize("shape", [SMALL, REAL], ids=["small", "vace-recipe"])
def test_loss_matches_recipe_and_fp64(shape):
    case = _cases(shape)
    expected = _reference(case)
    result, gradient = _run(case)

    # FP32 and FP64 take the same branch, and every case has a KL term.
    for ratio in (result.ratio, expected.ratio):
        assert ((ratio > 1.001).int() - (ratio < 0.999).int()).tolist() == SIDE
    assert expected.clipped.tolist() == CLIPPED
    assert (expected.kl > 1).all()

    assert result.loss.dtype == result.policy_loss.dtype == torch.float64
    assert result.kl.dtype == result.ratio.dtype == gradient.dtype == torch.float32
    assert result.loss.shape == () and result.loss.requires_grad
    assert not any(value.requires_grad for value in result[1:])
    for name in ("policy", "kl", "ratio"):
        actual = getattr(result, "policy_loss" if name == "policy" else name)
        _check(f"{name}, FP64", actual, getattr(expected, name))

    recipe_loss, recipe_gradient = _run_recipe(case)
    assert result.loss.dtype == recipe_loss.dtype and gradient.dtype == recipe_gradient.dtype
    batch = {
        "FP64": (expected.loss.mean(), expected.gradient / len(STEPS)),
        "recipe": (recipe_loss, recipe_gradient),
    }
    for name, (loss, grad) in batch.items():
        _check(f"batch loss, {name}", result.loss.detach()[None], loss[None])
        _check(f"batch gradient, {name}", gradient, grad, gradient=True)

    losses, gradients = _alone(_run, case)
    alone = {"FP64": (expected.loss, expected.gradient), "recipe": _alone(_run_recipe, case)}
    for name, (loss, grad) in alone.items():
        _check(f"losses alone, {name}", losses, loss)
        _check(f"gradients alone, {name}", gradients, grad, gradient=True)


WRONG = {  # The settings, and the cases that they change.
    "clip range of base.py": (dict(clip_range=1e-4), (0, 1, 6)),
    "clip range 2e-3": (dict(clip_range=2e-3), (2, 5, 7)),
    "clip range 1e-2": (dict(clip_range=1e-2), (2, 5, 7)),
    "advantage clip 10": (dict(adv_clip_max=10), (6, 7)),
    "no advantage clip": (dict(adv_clip_max=1e9), (6, 7)),
    "wrong branch": ({}, (2, 3, 4, 5, 7)),
    "no KL term": (dict(kl_weight=0), ALL),
    "KL divisor 2 * s**2": ({}, ALL),
    "KL divisor 2 * s**2 * delta**2": ({}, ALL),
}


@pytest.mark.parametrize("name", WRONG)
def test_wrong_variants_exceed_ten_times_the_limit(name, monkeypatch):
    settings, changed = WRONG[name]
    case = _cases(SMALL)
    expected = _reference(case)
    if name == "wrong branch":
        monkeypatch.setattr(torch, "maximum", torch.minimum)

    def run(part):
        # The divisor is 2 * s**2 * (-delta), because the recipe's ``dt`` is already sqrt(-delta).
        root = (part["sigma"] - part["sigma_next"]).sqrt().view(-1, 1, 1, 1, 1)
        change_std = {
            "KL divisor 2 * s**2": lambda std: std / root,
            "KL divisor 2 * s**2 * delta**2": lambda std: std * root,
        }.get(name, lambda std: std)
        return _run(part, change_std=change_std, **settings)

    losses, gradients = _alone(run, case)
    changed = list(changed)
    loss = _share(losses, expected.loss)[changed]
    gradient = _share(gradients, expected.gradient, gradient=True)[changed]
    for key, share in (("loss", loss), ("gradient", gradient)):
        print(f"{name}, {key}: {[round(value, 1) for value in share.tolist()]} times the limit")
    assert ((loss > 10) | (gradient > 10)).all()
    if name == "no KL term":
        assert (loss > 10).all() and (gradient > 10).all()


def _valid_loss_inputs(batch=2):
    return dict(
        log_prob=torch.zeros(batch),
        old_log_prob=torch.zeros(batch),
        advantages=torch.ones(batch, dtype=torch.float64),
        mean=torch.zeros(batch, 1, 3, 2, 2),
        reference_mean=torch.zeros(batch, 1, 3, 2, 2),
        std=torch.ones(batch, 1, 1, 1, 1),
    )


@pytest.mark.parametrize("bound, sign", [(1.001, 1), (0.999, -1)], ids=["above", "below"])
def test_gradient_at_the_clip_bound(bound, sign):
    """A ratio on the bound keeps its full gradient; one FP32 step outside, it has none."""
    bound = torch.tensor(bound, dtype=torch.float32)
    log_prob = bound.double().log().float() + torch.linspace(-4e-7, 4e-7, 81)
    count = len(log_prob)
    log_prob = log_prob.requires_grad_()
    inputs = _valid_loss_inputs(count) | dict(
        log_prob=log_prob,
        advantages=torch.full((count,), 2.0 * sign, dtype=torch.float64),
        mean=torch.zeros(count, 1, requires_grad=True),
        reference_mean=torch.zeros(count, 1),
    )
    result = identity_grpo_loss(**inputs)
    ratio = result.ratio
    for value in (0.0, bound.item(), 2.0):  # Both neighbours, and the bound itself.
        assert (ratio == torch.nextafter(bound, torch.tensor(value))).any()
    inside = ratio * sign <= bound * sign
    gradient = torch.autograd.grad(result.loss, log_prob)[0].double() * count
    expected = torch.where(inside, -2.0 * sign * ratio.double(), 0)
    torch.testing.assert_close(gradient, expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize("autocast", [False, True], ids=["plain", "autocast"])
def test_batch_does_not_change_a_sample(autocast):
    case = _cases(REAL)

    def run(part):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            result, gradient = _run(_part(case, part))
        # The loss is a mean, and these batch sizes divide without rounding.
        return (*result[1:], gradient * len(gradient))

    threads = torch.get_num_threads()
    torch.set_num_threads(8)  # On one CPU thread a plain sum has the same bits in a batch too.
    try:
        full = run(slice(None))
        for size in (1, 2, 4):
            for start in range(0, len(STEPS), size):
                part = slice(start, start + size)
                for whole, alone in zip(full, run(part), strict=True):
                    assert torch.equal(whole[part], alone), part
    finally:
        torch.set_num_threads(threads)


NAN, INF = float("nan"), float("inf")


def _f32(*values):
    return torch.tensor(values, dtype=torch.float32)


def _f64(*values):
    return torch.tensor(values, dtype=torch.float64)


LATENT = torch.zeros(2, 1, 3, 2, 2)
ONE_BAD = LATENT.clone()
ONE_BAD[1, 0, 2, 1, 1] = NAN
SHAPES = "must have the shape"
NO_GRADIENT = "must not require a gradient"
INVALID_LOSS = {
    (ValueError, SHAPES): {
        "old log-probabilities of all steps": dict(old_log_prob=torch.zeros(2, 25)),
        "old log-probability of one sample": dict(old_log_prob=_f32(0)),
        "advantage of one sample": dict(advantages=_f64(1)),
        "advantages as a column": dict(advantages=_f64(1, 1)[:, None]),
        "log-probability of one sample": dict(log_prob=_f32(0)),
        "one log-probability for two means": dict(
            log_prob=_f32(0), old_log_prob=_f32(0), advantages=_f64(1), std=_f32(1)
        ),
        "log-probabilities as columns": dict(
            log_prob=torch.zeros(2, 1),
            old_log_prob=torch.zeros(2, 1),
            advantages=_f64(1, 1)[:, None],
        ),
        "reference mean of one sample": dict(reference_mean=LATENT[:1]),
        "reference mean without a frame": dict(reference_mean=LATENT[:, :, 1:]),
        "means with batch and channels swapped": dict(
            mean=LATENT.transpose(0, 1), reference_mean=LATENT.transpose(0, 1)
        ),
        "means without latent axes": dict(mean=torch.zeros(2), reference_mean=torch.zeros(2)),
        "std of one sample": dict(std=_f32(1)),
        "std without batch": dict(std=_f32(1)[0]),
        "std along another axis": dict(std=_f32(1, 1)[None]),
        "std of each value": dict(std=torch.ones_like(LATENT)),
    },
    (ValueError, "nonempty"): {
        "no samples": {key: value[:0] for key, value in _valid_loss_inputs().items()},
        "no frames": dict(mean=LATENT[:, :, :0], reference_mean=LATENT[:, :, :0]),
    },
    (TypeError, "must be torch.float"): {
        "log-probability FP64": dict(log_prob=_f64(0, 0)),
        "old log-probability BF16": dict(old_log_prob=_f32(0, 0).bfloat16()),
        "advantages FP32": dict(advantages=_f32(1, 1)),
        "mean BF16": dict(mean=LATENT.bfloat16()),
        "reference mean BF16": dict(reference_mean=LATENT.bfloat16()),
        "std FP64": dict(std=_f64(1, 1)),
    },
    (ValueError, NO_GRADIENT): {
        f"{key} with gradient": {key: _valid_loss_inputs()[key].requires_grad_()}
        for key in ("old_log_prob", "advantages", "reference_mean", "std")
    },
    (ValueError, "must both require a gradient"): {
        "log-probability detached": dict(mean=LATENT.clone().requires_grad_()),
        "mean detached": dict(log_prob=_f32(0, 0).requires_grad_()),
    },
    (ValueError, "must be finite"): {
        "log-probability NaN": dict(log_prob=_f32(0, NAN)),
        "log-probability -Inf": dict(log_prob=_f32(0, -INF)),
        "old log-probability NaN": dict(old_log_prob=_f32(NAN, 0)),
        "old log-probability Inf": dict(old_log_prob=_f32(0, INF)),
        "advantage Inf": dict(advantages=_f64(1, INF)),
        "advantage -Inf": dict(advantages=_f64(-INF, 1)),
        "advantage NaN": dict(advantages=_f64(1, NAN)),
    },
    # The clipped loss is finite here, and its gradient is NaN.
    (ValueError, "ratio overflows"): {"log-ratio 100": dict(log_prob=_f32(0, 100))},
    (ValueError, "KL term"): {
        "mean NaN": dict(mean=ONE_BAD),
        "reference mean NaN": dict(reference_mean=ONE_BAD),
        "means far apart": dict(mean=LATENT + 1e30),
    },
    (ValueError, "std must be positive"): {
        f"std {value}": dict(std=_f32(1, value)) for value in (0, -1, NAN, INF, 1e-20, 1e20)
    },
    (ValueError, "clip_range must be"): {
        f"clip range {value}": dict(clip_range=value) for value in (0, -1e-3, 1, NAN)
    },
    (ValueError, "adv_clip_max must be"): {
        f"advantage clip {value}": dict(adv_clip_max=value) for value in (0, -5, INF, NAN)
    },
    (ValueError, "kl_weight must be"): {
        f"KL weight {value}": dict(kl_weight=value) for value in (-0.004, INF, NAN)
    },
}


@pytest.mark.parametrize(
    "error, match, change",
    [
        pytest.param(*expected, change, id=name)
        for expected, changes in INVALID_LOSS.items()
        for name, change in changes.items()
    ],
)
def test_loss_rejects_invalid_inputs(error, match, change):
    valid = _valid_loss_inputs()
    for std in (valid["std"], valid["std"].flatten()):
        assert identity_grpo_loss(**(valid | dict(std=std))).loss == -1
    with pytest.raises(error, match=match):
        identity_grpo_loss(**(valid | change))


def _exact_advantages(rewards, prompts):
    """Correctly rounded sums, and the numbers of the tracker written out."""
    rewards = [float(reward) for reward in rewards]
    advantages = []
    for reward, prompt in zip(rewards, prompts, strict=True):
        group = [r for r, p in zip(rewards, prompts, strict=True) if p == prompt]
        mean = math.fsum(group) / len(group)
        variance = math.fsum((r - mean) ** 2 for r in group) / len(group)
        advantages.append((reward - mean) / (math.sqrt(variance) + 0.0001))
    return np.array(advantages)


@pytest.mark.parametrize("equal", [8, 5])
def test_advantages_match_recipe_and_exact_reference(equal):
    generator = torch.Generator().manual_seed(0)
    prompts = (["a cat", "two dogs"] * 8)[: 2 * equal] + ["a cat"] * (8 - equal)
    second = torch.tensor([prompt == "two dogs" for prompt in prompts])
    rewards = 3 + 0.4 * torch.randn(len(prompts), generator=generator)
    rewards[second] = 2.7
    assert (int((~second).sum()), int(second.sum())) == (8, equal)

    advantages = identity_grpo_advantages(rewards, prompts)
    assert advantages.dtype == torch.float64 and advantages.shape == rewards.shape
    assert (advantages[second] == 0).all() and (advantages[~second] != 0).all()

    expected = _exact_advantages(rewards, prompts)
    # The trainer repeats the rewards over the 25 steps.
    columns = PerPromptStatTracker().update(prompts, rewards[:, None].expand(-1, 25).numpy())
    recipe = PerPromptStatTracker().update(prompts, rewards.numpy())
    for name, reference in {
        "exact": expected,
        "recipe": recipe,
        "recipe, 25 steps": columns[:, 0],
    }.items():
        error = np.abs(advantages.numpy() - reference).max()
        print(f"{name}: error {error:.2e}")
        assert error <= 1e-9, name
    # One standard deviation over all samples.
    wrong = PerPromptStatTracker(global_std=True).update(prompts, rewards.numpy())
    error = np.abs(wrong - expected).max()
    print(f"standard deviation over all samples: error {error:.2e}")
    assert error > 10 * 1e-9

    # A key can be more than the text, and its type does not matter.
    keys = [(prompt, 7) for prompt in prompts]
    assert torch.equal(identity_grpo_advantages(rewards, keys), advantages)
    keys = [1 if prompt == "a cat" else "1" for prompt in prompts]
    assert torch.equal(identity_grpo_advantages(rewards, keys), advantages)


def test_equal_rewards_of_a_tenth_give_zero():
    """The trainer drops a sample only if its advantages of the 24 trained steps are exactly 0."""
    prompts = ["a"] * 8
    rewards = torch.full((8,), 0.1, dtype=torch.float64)
    assert (identity_grpo_advantages(rewards, prompts) == 0).all()
    assert (identity_grpo_advantages(rewards.float(), prompts) == 0).all()
    steps = rewards[:, None].expand(-1, 24)
    assert (PerPromptStatTracker().update(prompts, steps.float().numpy()) == 0).all()
    # Without the FP32 step of the recipe.
    wrong = np.abs(PerPromptStatTracker().update(prompts, steps.numpy()))
    print(f"rewards that start in FP64: advantages up to {wrong.max():.2e}")
    assert (wrong > 1e-14).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("size", [3, 5, 6, 7, 8])
def test_equal_rewards_give_zero(size, dtype):
    generator = torch.Generator().manual_seed(0)
    prompts, wrong = ["a"] * size, 0
    for reward in 3 + torch.randn(100, generator=generator, dtype=dtype):
        rewards = reward.repeat(size)
        assert (identity_grpo_advantages(rewards, prompts) == 0).all()
        wrong += PerPromptStatTracker().update(prompts, rewards.numpy()).any()
    # NumPy adds 8 equal values without rounding; other sizes need the FP32 step.
    assert (wrong > 0) == (dtype == torch.float64 and size != 8)


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_rewards_are_converted_to_fp32(dtype):
    rewards = torch.tensor([0.1, 0.7, 0.3, 0.2], dtype=dtype)
    expected = identity_grpo_advantages(rewards.float(), list("aabb"))
    assert torch.equal(identity_grpo_advantages(rewards, list("aabb")), expected)


INVALID_REWARDS = {
    "NaN": (_f32(1, 2, NAN, 4), "aabb", ValueError, "finite"),
    "Inf": (_f32(1, 2, INF, 4), "aabb", ValueError, "finite"),
    "above FP32": (_f64(1, 2, 1e39, 4), "aabb", ValueError, "finite"),
    "column": (_f32(1, 2, 3, 4)[:, None], "aabb", ValueError, "one key"),
    "one reward": (_f32(1)[0], "a", ValueError, "one key"),
    "no rewards": (_f32(), "", ValueError, "one key"),
    "too few keys": (_f32(1, 2, 3, 4), "aab", ValueError, "one key"),
    "too many keys": (_f32(1, 2, 3, 4), "aabbb", ValueError, "one key"),
    "group of one": (_f32(1, 2, 3, 4), "aaab", ValueError, "gather"),
    "batch of one": (_f32(1), "a", ValueError, "gather"),
    "with gradient": (_f32(1, 2, 3, 4).requires_grad_(), "aabb", ValueError, "gradient"),
}


@pytest.mark.parametrize(
    "rewards, prompts, error, match", INVALID_REWARDS.values(), ids=INVALID_REWARDS
)
def test_advantages_reject_invalid_inputs(rewards, prompts, error, match):
    identity_grpo_advantages(_f32(1, 2, 3, 4), list("aabb"))
    with pytest.raises(error, match=match):
        identity_grpo_advantages(rewards, list(prompts))
