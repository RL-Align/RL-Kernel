# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU and CUDA checks for the Identity-GRPO step of Wan VACE (RFC #1353 row 07)."""

import math

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.wan.fixtures import require_fixture
from rl_engine.ops.sampling.vace_sde import vace_sde_step
from tests.models.wan.identity_grpo_recipe import TableScheduler, sde_step_with_logprob

pytestmark = pytest.mark.ws1

STORED = ("vace-recipe", "vace-long")
SMALL = (16, 3, 6, 10)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def _table(name):
    if name == "nonzero-end":  # Starts at pure noise; the stored tables end at 0.
        return torch.tensor([1.0, 0.7, 0.4, 0.2], dtype=torch.float32)
    sigmas = require_fixture(name, "wan2.1-vace-1.3b")["sampler"]["sigmas"]
    return torch.tensor(sigmas, dtype=torch.float32)


def _latent_shape(name):
    latent = require_fixture(name, "wan2.1-vace-1.3b")["latent"]
    return tuple(latent[key] for key in ("channels", "frames", "height", "width"))


def _ends(table):
    return dict(sigma_max=table[1].item(), sigma_min=table[-1].item())


def _inputs(batch, shape, device, seed=0):
    # CPU draws, so that every GPU model gets the same values.
    generator = torch.Generator().manual_seed(seed)
    x, v, noise = (torch.randn((batch, *shape), generator=generator) for _ in range(3))
    return x.to(device), (1.4 * v).to(device), noise.to(device)


def _reference(x, v, target, sigma, sigma_next, *, sigma_max, sigma_min, root=True):
    """FP64: Euler step along the drift, and the density of torch.distributions."""
    x, v, target = x.double(), v.double(), target.detach().double()
    sigma, sigma_next = (s.to(x).view(-1, 1, 1, 1, 1) for s in (sigma, sigma_next))
    step = sigma - sigma_next
    scale = sigma_min * (1 - sigma) + sigma_max * sigma
    mean = x - step * (v + 0.5 * scale.square() * (x + (1 - sigma) * v) / sigma)
    std = (scale * step.sqrt() if root else scale).expand(len(x), 1, 1, 1, 1)
    return mean, std, torch.distributions.Normal(mean, std).log_prob(target).flatten(1).mean(1)


def _share(actual, expected, op_class, *, gradient=False):
    """Largest error of each sample as a share of its limit; ``op_class`` may name one tier each."""
    assert actual.shape == expected.shape and torch.isfinite(expected).all()
    count = len(expected)
    classes = [op_class] * count if isinstance(op_class, str) else op_class
    limits = [
        resolve_tolerance(
            load_contract(),
            judgment="gradient_accuracy" if gradient else "forward_accuracy",
            op_class=name,
            dtype=actual.dtype,
        )
        for name in classes
    ]
    atol, rtol = (
        torch.tensor([getattr(x, key) for x in limits], dtype=torch.float64, device=actual.device)
        for key in ("atol", "rtol")
    )
    actual, expected = actual.double().reshape(count, -1), expected.double().reshape(count, -1)
    if gradient:  # The tiers have a fixed part, so scale each reference gradient to RMS 1.
        rms = expected.square().mean(1, keepdim=True).sqrt()
        actual, expected = actual / rms, expected / rms
    limit = atol[:, None] + rtol[:, None] * expected.abs()
    return ((actual - expected).abs() / limit).amax(1)


def _check(name, actual, expected, op_class, *, gradient=False):
    share = _share(actual, expected, op_class, gradient=gradient)
    print(f"{name}: at most {share.max():.3f} of the limit, sample {int(share.argmax())}")
    assert (share <= 1).all(), (name, share)
    for factor in (0, 0.5, 1.1):  # The limit must also reject a wrong result.
        assert (_share(actual * factor, expected, op_class, gradient=gradient) > 1).all()


def _gradient_tiers(name, table):
    """The last step of ``vace-recipe`` misses *elementwise*, with the recipe's own bits.

    Its standard deviation is 0.0365, so the FP32 rounding of the mean weighs most there. It takes
    the tier that section 3 of the RFC gives to the same gradient in row 20.
    """
    tiers = ["elementwise"] * (len(table) - 1)
    if name == "vace-recipe":
        tiers[24] = "reduction"
    return tiers


@pytest.mark.parametrize("name", [*STORED, "nonzero-end"])
def test_matches_fp64(name, device):
    # One sample for each step of the table.
    table, ends = _table(name), _ends(_table(name))
    pair, steps = (table[:-1], table[1:]), len(table) - 1
    x, v, noise = _inputs(steps, SMALL, device)
    leaves = (x.requires_grad_(), v.requires_grad_())
    result = vace_sde_step(x, v, *pair, noise=noise, **ends)
    grads = torch.autograd.grad(result.log_prob.sum(), leaves)

    leaves64 = tuple(t.detach().double().requires_grad_() for t in leaves)
    mean, std, logp = _reference(*leaves64, result.prev_sample, *pair, **ends)
    grads64 = torch.autograd.grad(logp.sum(), leaves64)

    assert {t.dtype for t in (*result, *grads)} == {torch.float32}
    assert result.log_prob.shape == (steps,) and result.std_dev_t.shape == (steps, 1, 1, 1, 1)
    _check("mean", result.prev_sample_mean, mean, "elementwise")
    _check("std", result.std_dev_t, std, "elementwise")
    _check("next latent", result.prev_sample, mean + std * noise.double(), "elementwise")
    _check("log-probability", result.log_prob, logp, "logprob")
    for key, grad, grad64 in zip("xv", grads, grads64, strict=True):
        _check(f"gradient of {key}", grad, grad64, _gradient_tiers(name, table), gradient=True)

    # The noise coefficient without the root, and a table with equal steps.
    _, other_std, other_logp = _reference(x, v, result.prev_sample, *pair, **ends, root=False)
    assert (_share(result.std_dev_t, other_std, "elementwise") > 1).all()
    assert (_share(result.log_prob, other_logp, "logprob") > 1).all()
    equal = (pair[0], pair[0] - (table[0] - table[-1]) / steps)
    other_mean, other_std, _ = _reference(x, v, result.prev_sample, *equal, **ends)
    if name in STORED:
        assert (_share(result.prev_sample_mean, other_mean, "elementwise") > 1).all()
        assert (_share(result.std_dev_t, other_std, "elementwise") > 1).all()


@pytest.mark.parametrize("name", STORED)
def test_first_table_entry_is_not_sigma_max(name, device):
    table, ends = _table(name), _ends(_table(name))
    pair = (table[:-1], table[1:])
    x, v, noise = _inputs(len(table) - 1, SMALL, device)
    # Twice the noise: near the expected action the log-probability hardly depends on its scale.
    target = vace_sde_step(x, v, *pair, noise=2 * noise, **ends).prev_sample
    mean, std, logp = _reference(x, v, target, *pair, **ends)
    wrong = vace_sde_step(
        x, v, *pair, prev_sample=target, sigma_max=table[0].item(), sigma_min=ends["sigma_min"]
    )
    assert (_share(wrong.prev_sample_mean, mean, "elementwise") > 1).all()
    assert (_share(wrong.std_dev_t, std, "elementwise") > 1).all()
    assert (_share(wrong.log_prob, logp, "logprob") > 1).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("name", [*STORED, "nonzero-end"])
def test_has_the_recipes_bits(name, dtype, device):
    table, ends = _table(name), _ends(_table(name))
    steps = len(table) - 1
    x, v, _ = _inputs(steps, SMALL, device)
    v = v.to(dtype)
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(1)).to(device)

    def run(step):
        leaves = tuple(t.clone().requires_grad_() for t in (x, v))
        result = step(*leaves)
        # The recipe scores a stored action, so the gradient does not pass through the sampler.
        return (*result, *torch.autograd.grad(result[1].sum(), leaves))

    ours = run(lambda x, v: vace_sde_step(x, v, table[:-1], table[1:], noise=noise, **ends))
    recipe = run(
        lambda x, v: sde_step_with_logprob(
            TableScheduler(table.clone()),
            v,
            range(steps),
            x,
            generator=torch.Generator().manual_seed(1),
        )
    )
    keys = ("next latent", "log-probability", "mean", "std", "gradient of x", "gradient of v")
    for key, actual, expected in zip(keys, ours, recipe, strict=True):
        assert actual.dtype == expected.dtype
        other = sum(not torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
        print(f"{key}: other bits than the recipe on {other} of {steps} steps")
        if key == "log-probability":  # The recipe's mean depends on the batch.
            _check(key, actual, expected, "logprob")
        elif device == "cpu":
            assert other == 0, key
        elif key.startswith("gradient"):
            _check(key, actual, expected, _gradient_tiers(name, table), gradient=True)
        else:
            _check(key, actual, expected, "elementwise")


def test_log_of_std_is_rounded_once(device):
    """At the mean, a log-probability of one value is ``-log(std) - log(sqrt(2 * pi))``.

    An FP32 ``log`` misses the last bit on a few of these steps, and card and host miss it on
    different ones.
    """
    sigma = torch.linspace(0.05, 0.95, 1 << 17)
    zeros = torch.zeros(len(sigma), 1, 1, 1, 1, device=device)
    result = vace_sde_step(
        zeros, zeros, sigma, sigma - 0.04, prev_sample=zeros, sigma_max=0.96875, sigma_min=0.0
    )
    log_std = torch.tensor([math.log(std) for std in result.std_dev_t.flatten().tolist()])
    constant = torch.tensor(math.log(2 * math.pi) / 2, dtype=torch.float32)
    assert torch.equal(result.log_prob.cpu(), -log_std.float() - constant)


def test_reference_frames_count(device):
    fixture = require_fixture("vace-recipe", "wan2.1-vace-1.3b")
    count = fixture["latent"]["frames"] - (fixture["pixels"]["frames"] + 3) // 4
    assert count == 2
    table, ends = _table("vace-recipe"), _ends(_table("vace-recipe"))
    index = torch.tensor([0, 12, 24])
    pair = (table[index], table[index + 1])
    x, v, noise = _inputs(len(index), _latent_shape("vace-recipe"), device)
    # With equal noise everywhere, leaving frames out can change the average by less than the limit.
    noise[:, :, :count] *= 2
    target = vace_sde_step(x, v, *pair, noise=noise, **ends).prev_sample

    logp = _reference(x, v, target, *pair, **ends)[2]
    _check(
        "all frames",
        vace_sde_step(x, v, *pair, prev_sample=target, **ends).log_prob,
        logp,
        "logprob",
    )
    x, v, target = (t[:, :, count:] for t in (x, v, target))
    left_out = vace_sde_step(x, v, *pair, prev_sample=target, **ends).log_prob
    assert (_share(left_out, logp, "logprob") > 1).all()


@pytest.mark.parametrize("name", STORED)
def test_batch_does_not_change_a_sample(name, device):
    table, ends = _table(name), _ends(_table(name))
    index = torch.linspace(0, len(table) - 2, 4).long()
    inputs = _inputs(4, _latent_shape(name), device)

    def run(part):
        x, v, noise = (t[part].clone() for t in inputs)
        leaves = (x.requires_grad_(), v.requires_grad_())
        at = index[part]
        result = vace_sde_step(x, v, table[at], table[at + 1], noise=noise, **ends)
        return (*result, *torch.autograd.grad(result.log_prob.sum(), leaves))

    threads = torch.get_num_threads()
    torch.set_num_threads(8)  # On one CPU thread a plain sum has the same bits in a batch too.
    try:
        full = run(slice(0, 4))
        for cuts in ((0, 1, 2, 3, 4), (0, 2, 4), (0, 1, 4)):
            for start, stop in zip(cuts[:-1], cuts[1:], strict=True):
                part = slice(start, stop)
                for whole, alone in zip(full, run(part), strict=True):
                    assert torch.equal(whole[part], alone), (start, stop)
    finally:
        torch.set_num_threads(threads)


def test_replay_scores_the_sampled_action(device):
    table, ends = _table("vace-recipe"), _ends(_table("vace-recipe"))
    index = torch.tensor([0, 5, 12])
    x, v, noise = _inputs(len(index), SMALL, device)
    v = v.bfloat16()
    with torch.inference_mode():
        pair = (table[index], table[index + 1])
        rollout = vace_sde_step(x, v, *pair, noise=noise, **ends)
    assert not rollout.log_prob.requires_grad

    # Tensors made in inference mode, as a rollout hands them over.
    policy = v.clone().requires_grad_()
    replay = vace_sde_step(x, policy, *pair, prev_sample=rollout.prev_sample, **ends)
    for sampled, scored in zip(rollout, replay, strict=True):
        assert torch.equal(sampled, scored)
    assert replay.log_prob.requires_grad and replay.prev_sample_mean.requires_grad
    assert not replay.std_dev_t.requires_grad
    grad = torch.autograd.grad(replay.log_prob.sum(), policy)[0]
    assert torch.isfinite(grad).all() and (grad != 0).any()

    # The sampled action is fixed, also when it carries a gradient.
    target = rollout.prev_sample.clone().requires_grad_()
    scored = vace_sde_step(x, policy, *pair, prev_sample=target, **ends).log_prob
    assert torch.autograd.grad(scored.sum(), target, allow_unused=True) == (None,)

    # The schedule is data, so the noise scale has no gradient even if a sigma asks for one.
    asking = [sigma.clone().requires_grad_() for sigma in pair]
    assert not vace_sde_step(x, v, *asking, noise=noise, **ends).std_dev_t.requires_grad

    # The latent that enters the step instead of the one that leaves it.
    moved = vace_sde_step(x, v, *pair, prev_sample=x, **ends).log_prob
    assert (_share(moved, rollout.log_prob, "logprob") > 1).all()

    # One sigma for the whole batch: as float, as scalar tensor, with one entry and on the device.
    each = [table[t].expand(3) for t in (7, 8)]
    expected = vace_sde_step(x, v, *each, noise=noise, **ends)
    shared = [[t[0].item() for t in each], [t[0] for t in each], [t[:1] for t in each]]
    shared.append((each[0].to(device), each[1][0].item()))
    for sigmas in shared:
        result = vace_sde_step(x, v, *sigmas, prev_sample=expected.prev_sample, **ends)
        for actual, wanted in zip(result, expected, strict=True):
            assert torch.equal(actual, wanted)


def _sigmas(*values):
    return torch.tensor(values, dtype=torch.float32)


ZEROS = torch.zeros(2, 1, 3, 2, 2)
NAN, INF = float("nan"), float("inf")
INVALID = {
    "sigma NaN": (dict(sigma=_sigmas(0.75, NAN)), ValueError, "table"),
    "sigma Inf": (dict(sigma=INF, sigma_next=0.875), ValueError, "table"),
    "sigma above 1": (dict(sigma=1.25, sigma_next=0.875), ValueError, "table"),
    "sigma_next NaN": (dict(sigma_next=_sigmas(NAN, 0.625)), ValueError, "table"),
    "no step": (dict(sigma_next=_sigmas(0.625, 0.75)), ValueError, "table"),
    "swapped pair": (dict(sigma=0.625, sigma_next=0.75), ValueError, "table"),
    "below the last entry": (dict(sigma_min=0.6875), ValueError, "table"),
    "negative sigma_min": (dict(sigma_min=-0.125), ValueError, "table"),
    "sigma_min NaN": (dict(sigma_min=NAN), ValueError, "table"),
    "sigma_max NaN": (dict(sigma_max=NAN), ValueError, "table"),
    "sigma_max from a table that starts at 1": (dict(sigma_max=1.0), ValueError, "table"),
    "sigma_max is a timestep": (dict(sigma_max=961.0), ValueError, "table"),
    "third entry at the first step": (dict(sigma=0.9375, sigma_max=0.6875), ValueError, "table"),
    "other last bits at the first step": (
        dict(sigma=0.9375, sigma_next=0.875, sigma_max=0.875 - 2**-24),
        ValueError,
        "table",
    ),
    "sigma_max in FP64": (dict(sigma_max=0.9), ValueError, "FP32 value"),
    "sigma_min in FP64": (dict(sigma_min=0.1), ValueError, "FP32 value"),
    "one-step table": (dict(sigma_next=0.0, sigma_max=0.0), ValueError, "variance"),
    "subnormal variance": (dict(sigma=2.0**-43, sigma_next=0.0), ValueError, "variance"),
    "integer timesteps": (dict(sigma=torch.tensor([1, 1])), TypeError, "sigma"),
    "sigma_next FP64": (dict(sigma_next=_sigmas(0.625).double()), TypeError, "sigma"),
    "sigma_max tensor": (dict(sigma_max=torch.tensor(0.875)), TypeError, "Python floats"),
    "sigma_min tensor": (dict(sigma_min=torch.tensor(0.0)), TypeError, "Python floats"),
    "three sigmas": (dict(sigma=_sigmas(0.75, 0.75, 0.75)), ValueError, "one entry"),
    "three next sigmas": (dict(sigma_next=_sigmas(0.5, 0.5, 0.5)), ValueError, "one entry"),
    "no sigma": (dict(sigma=_sigmas()), ValueError, "one entry"),
    "sigma matrix": (dict(sigma=_sigmas(0.75, 0.75)[:, None]), ValueError, "one entry"),
    "sample BF16": (dict(sample=ZEROS.bfloat16()), TypeError, "FP32"),
    "noise BF16": (dict(noise=ZEROS.bfloat16()), TypeError, "FP32"),
    "target FP64": (dict(noise=None, prev_sample=ZEROS.double()), TypeError, "FP32"),
    "velocity FP16": (dict(model_output=ZEROS.half()), TypeError, "BF16 or FP32"),
    "velocity FP64": (dict(model_output=ZEROS.double()), TypeError, "BF16 or FP32"),
    "four axes": (
        dict(sample=ZEROS[:, 0], model_output=ZEROS[:, 0], noise=ZEROS[:, 0]),
        ValueError,
        "nonempty",
    ),
    "no frames": (
        dict(sample=ZEROS[:, :, :0], model_output=ZEROS[:, :, :0], noise=ZEROS[:, :, :0]),
        ValueError,
        "nonempty",
    ),
    "velocity without a frame": (dict(model_output=ZEROS[:, :, 1:]), ValueError, "shape"),
    "velocity of one sample": (dict(model_output=ZEROS[:1]), ValueError, "shape"),
    "noise without a frame": (dict(noise=ZEROS[:, :, 1:]), ValueError, "shape"),
    "target of one frame": (dict(noise=None, prev_sample=ZEROS[:, :, :1]), ValueError, "shape"),
    "velocity elsewhere": (dict(model_output=ZEROS.to("meta")), ValueError, "device"),
    "noise elsewhere": (dict(noise=ZEROS.to("meta")), ValueError, "device"),
    "neither noise nor target": (dict(noise=None), ValueError, "exactly one"),
    "noise and target": (dict(prev_sample=ZEROS), ValueError, "exactly one"),
}


@pytest.mark.parametrize("change, error, match", INVALID.values(), ids=INVALID)
def test_rejects_invalid_inputs(change, error, match):
    valid = dict(
        sample=ZEROS,
        model_output=ZEROS,
        sigma=0.75,
        sigma_next=0.625,
        sigma_max=0.875,
        sigma_min=0.0,
        noise=ZEROS,
    )
    vace_sde_step(**valid)
    with pytest.raises(error, match=match):
        vace_sde_step(**(valid | change))
