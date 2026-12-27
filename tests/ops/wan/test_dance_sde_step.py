# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU and CUDA checks for the Wan Dance-GRPO step (RFC #1352 row 16)."""

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.sampling.dance_sde import DanceSDETransition, dance_sde_step

pytestmark = pytest.mark.ws1


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda_only)])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def _reference(x, velocity, target, sigma, sigma_next, noise_level):
    # Eliminate x0 analytically and use the Gaussian density independently of the step.
    x, v = x.double(), velocity.double()
    dt = sigma - sigma_next
    drift = v + 0.5 * noise_level**2 * (x + (1 - sigma) * v) / sigma
    mean = x - dt * drift
    std = noise_level * dt.sqrt()
    density = torch.distributions.Normal(mean, std).log_prob(target.detach().double())
    return mean, std, density.flatten(1).mean(1)


def _check_fp64(actual, expected, op_class="elementwise", *, gradient=False):
    limit = resolve_tolerance(
        load_contract(),
        judgment="gradient_accuracy" if gradient else "forward_accuracy",
        op_class=op_class,
        dtype=torch.float32,
    )
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.double(), expected, atol=limit.atol, rtol=limit.rtol)


def test_cfg_before_mean_and_per_sample_logp(device):
    # A plain CPU sum can change reduction order between a wide row and a batch.
    x = torch.linspace(-1, 1, 2 * 37_440, device=device).reshape(2, 3, 2, 60, 104)
    pos = torch.full_like(x, 0.1, dtype=torch.bfloat16)
    neg = torch.full_like(pos, 0.3)
    noise = torch.stack((x[0].square(), x[1]))
    sigma = torch.tensor([1.0, 0.375], device=device)
    next_sigma = torch.tensor([0.8125, 0.0], device=device)
    options = dict(noise_level=1.2, cfg_scale=5.0)
    result = dance_sde_step(
        x, pos, sigma, next_sigma, negative_model_output=neg, noise=noise, **options
    )

    # BF16 sub, mul and add yield -0.70703125. Combining in FP32 would yield -0.70263671875.
    assert result.velocity.dtype == torch.bfloat16
    assert (result.velocity == -0.70703125).all()
    s = sigma.double().view(2, 1, 1, 1, 1)
    mean, std, logp = _reference(
        x, result.velocity, result.prev_sample, s, next_sigma.double().view_as(s), 1.2
    )
    _check_fp64(result.prev_sample_mean, mean)
    _check_fp64(result.std_dev_t, std)
    _check_fp64(result.prev_sample, mean + std * noise.double())
    _check_fp64(result.log_prob, logp, "logprob")

    alone = dance_sde_step(
        x[1:],
        pos[1:],
        sigma[1],
        next_sigma[1],
        negative_model_output=neg[1:],
        noise=noise[1:],
        **options,
    )
    for batched, single in zip(result, alone, strict=True):
        assert torch.equal(batched[1:].view(torch.uint8), single.view(torch.uint8))


def test_replay_scores_the_fixed_action_and_preserves_gradients(device):
    x, pos, neg = torch.linspace(-0.5, 0.5, 18, device=device).view(3, 2, 3).unbind()
    noise = torch.tensor([[0.1, 0.5, -1.0], [-0.3, 0.4, 0.7]], device=device)
    weights = torch.tensor([0.25, -0.75], device=device)
    with torch.inference_mode():
        step = DanceSDETransition(0.75, 0.5, noise_level=0.7, device=device)
        rollout = step(x, pos, negative_model_output=neg, noise=noise, cfg_scale=5)
        rollout.std_dev_t.zero_()  # Returned scales must not alias the prepared schedule.

    def gradients(x, pos, neg, target, weight):
        inputs = tuple(t.detach().requires_grad_() for t in (x, pos, neg, target))
        x, pos, neg, target = inputs
        replay = step(x, pos, negative_model_output=neg, prev_sample=target, cfg_scale=5)
        dx, dpos, dneg, dtarget = torch.autograd.grad(
            replay.log_prob, inputs, weight, allow_unused=True
        )
        assert dx is not None and dpos is not None and dneg is not None
        assert dtarget is None
        return replay.log_prob, dx, dpos, dneg

    target = rollout.prev_sample.clone()
    batch = gradients(x, pos, neg, target, weights)
    assert torch.equal(rollout.log_prob.view(torch.uint8), batch[0].view(torch.uint8))
    single = gradients(x[1:], pos[1:], neg[1:], target[1:], weights[1:])
    for full, alone in zip(batch, single, strict=True):
        assert torch.equal(full[1:].view(torch.uint8), alone.view(torch.uint8))

    inputs = tuple(t.double().requires_grad_() for t in (x, pos, neg))
    x64, pos64, neg64 = inputs
    s, sn = torch.tensor([0.75, 0.5], device=device, dtype=torch.float64)
    _, _, logp = _reference(x64, neg64 + 5 * (pos64 - neg64), target, s, sn, 0.7)
    reference = torch.autograd.grad(logp, inputs, weights.double())
    for actual, expected in zip(batch[1:], reference, strict=True):
        _check_fp64(actual, expected, gradient=True)


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prepared_step_does_not_sync_cuda():
    s = torch.tensor([0.75, 0.5], device="cuda")
    step = DanceSDETransition(s, s - 0.25, noise_level=0.7, device="cuda")
    x = torch.ones(2, 3, device="cuda", requires_grad=True)
    v = torch.zeros_like(x, requires_grad=True)
    mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        rollout = step(x, v, noise=x)
        replay = step(x, v, prev_sample=rollout.prev_sample)
        torch.autograd.grad(replay.log_prob.sum(), (x, v))
    finally:
        torch.cuda.set_sync_debug_mode(mode)


def test_ode_and_invalid_transitions(device):
    x = torch.tensor([[1.0, 2.0]], device=device)
    v = torch.tensor([[0.5, -0.25]], device=device)
    step = dance_sde_step(x, v, 0.5, 0.0, noise_level=0, return_logprobs=False)
    assert step.log_prob is None and step.std_dev_t.item() == 0
    assert torch.equal(step.prev_sample, x - 0.5 * v)
    with pytest.raises(ValueError, match="outside the SDE window"):
        dance_sde_step(x, v, 0.5, 0.0, noise_level=0)
    with pytest.raises(ValueError, match="exactly one"):
        dance_sde_step(x, v, 0.5, 0.0, noise_level=1, noise=x, prev_sample=v)
    with pytest.raises(ValueError, match="sigma_next"):
        dance_sde_step(x, v, 0.5, 0.5, noise_level=1, noise=x)
    # Reject zero variance and subnormal denominators in the density or score.
    for s, sn, level in ((0.8, 0.78, 1e-30), (0.8, 0.78, 1e-20), (1e-20, 0.0, 0.7)):
        with pytest.raises(ValueError, match="variance"):
            dance_sde_step(x, v, s, sn, noise_level=level, noise=x)
    with pytest.raises(ValueError, match="negative_model_output"):
        dance_sde_step(x, v, 0.5, 0.0, noise_level=1, cfg_scale=5, noise=x)
