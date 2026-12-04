# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import math

import pytest
import torch

from rl_engine.backends.extension import _C
from rl_engine.ops.diffusion import BagelSDEStep, bagel_flow_sde_step_logp, bagel_shifted_schedule
from rl_engine.reference.diffusion import bagel_flow_sde_reference
from rl_engine.runtime.registry import kernel_registry

CUDA_SDE = pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(_C, "bagel_flow_sde_backward"),
    reason="requires the BAGEL NVIDIA CUDA extension",
)


def _latents(batch, tokens, dtype=torch.float32, device="cpu"):
    generator = torch.Generator(device=device).manual_seed(435)
    shape = (batch, tokens, 64)
    sample = torch.randn(shape, generator=generator, device=device)
    velocity = torch.randn(shape, generator=generator, dtype=dtype, device=device)
    noise = torch.randn(shape, generator=generator, device=device)
    return sample, velocity, noise


def _bits_equal(left, right):
    assert left.shape == right.shape
    assert left.dtype == right.dtype == torch.float32
    assert torch.equal(left.contiguous().view(torch.int32), right.contiguous().view(torch.int32))


@pytest.mark.parametrize("count,shift", [(2, 1.0), (24, 0.5), (50, 3.0)])
def test_schedule(count, shift):
    schedule = bagel_shifted_schedule(count, shift)
    grid = [1.0 - i / (count - 1) for i in range(count)]
    golden = torch.tensor([shift * u / (1.0 + (shift - 1.0) * u) for u in grid])
    _bits_equal(schedule, golden)
    assert schedule[0].item() == 1.0
    assert schedule[-1].item() == 0.0
    assert torch.all(schedule[:-1] > schedule[1:])


@pytest.mark.parametrize("count,shift", [(1, 1.0), (2, 0.0), (4, math.nan), (4, 1e40)])
def test_reject_invalid_schedule(count, shift):
    with pytest.raises(ValueError):
        bagel_shifted_schedule(count, shift)


@pytest.mark.parametrize(
    "t,next_t,eta",
    [
        (0.0, 0.0, 0.7),
        (0.9, 0.9, 0.7),
        (0.4, 0.6, 0.7),
        (1.0, -0.2, 0.7),
        (0.9, 0.5, 0.0),
        (0.9, 0.5, math.inf),
        (0.9, 0.5, 1e-30),
    ],
)
def test_reject_invalid_step(t, next_t, eta):
    with pytest.raises(ValueError):
        BagelSDEStep(t, next_t, eta)


def test_first_step_density_sums_only_valid_latents():
    sample = torch.ones(2, 2, 64, requires_grad=True)
    velocity = torch.full_like(sample, 2.0, requires_grad=True)
    noise = torch.full_like(sample, 0.5, requires_grad=True)
    step = BagelSDEStep(1.0, 0.75, 0.5)
    action, logp = bagel_flow_sde_step_logp(
        sample, velocity, step, noise=noise, valid_tokens=(1, 2)
    )

    # At the first step, std = eta, x scale = 1 - eta^2 / 2, v scale = -dt.
    mean = 1.0 - 0.5**2 / 2.0 - 0.25 * 2.0
    expected_action = mean + 0.5 * 0.5
    expected_element_logp = torch.distributions.Normal(mean, 0.5).log_prob(
        torch.tensor(expected_action)
    )
    torch.testing.assert_close(logp, expected_element_logp * torch.tensor([64, 128]))
    torch.testing.assert_close(action[0, 0], torch.full_like(action[0, 0], expected_action))
    assert torch.count_nonzero(action[0, 1]) == 0
    assert not action.requires_grad
    dx, dv, d_noise = torch.autograd.grad(logp.sum(), (sample, velocity, noise), allow_unused=True)
    torch.testing.assert_close(dx[1], torch.full_like(dx[1], 0.875))
    torch.testing.assert_close(dv[1], torch.full_like(dv[1], -0.25))
    assert d_noise is None
    assert torch.count_nonzero(dx[0, 1]) == torch.count_nonzero(dv[0, 1]) == 0


def test_reject_invalid_execution_inputs():
    sample, velocity, noise = _latents(2, 5)
    step = BagelSDEStep(1.0, 0.8, 0.7)
    with pytest.raises(ValueError, match="exactly one"):
        bagel_flow_sde_step_logp(sample, velocity, step)
    with pytest.raises(ValueError, match="exactly one"):
        bagel_flow_sde_step_logp(sample, velocity, step, noise=noise, observed_next=sample)
    with pytest.raises(ValueError, match="valid_tokens"):
        bagel_flow_sde_step_logp(sample, velocity, step, noise=noise, valid_tokens=(6, 1))
    with pytest.raises(ValueError, match="dtype"):
        bagel_flow_sde_step_logp(sample, velocity, step, noise=noise.half())
    with pytest.raises(ValueError, match="shape"):
        bagel_flow_sde_step_logp(sample, velocity[:, :-1], step, noise=noise)
    with pytest.raises(ValueError, match="requires an NVIDIA"):
        bagel_flow_sde_step_logp(sample, velocity, step, noise=noise, backend="cuda")


@pytest.mark.ws1
@CUDA_SDE
@pytest.mark.parametrize("tokens", [1, 1024, 4096])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("index", [0, 21, 48])
def test_cuda_forward_and_vjp_match_fp64(tokens, dtype, index):
    sample, velocity, noise = _latents(2, tokens, dtype=dtype, device="cuda")
    sample.requires_grad_()
    velocity.requires_grad_()
    schedule = bagel_shifted_schedule(50, 3.0)
    step = BagelSDEStep(schedule[index].item(), schedule[index + 1].item(), 0.7)
    assert kernel_registry.get_op("bagel_flow_sde_step_logp", sample.device).backend_id == (
        "rlkernel.cuda.bagel_flow_sde_step_logp"
    )

    action, rollout_logp = bagel_flow_sde_step_logp(sample, velocity, step, noise=noise)
    gold_action, _ = bagel_flow_sde_reference(
        sample, velocity, step, noise=noise, dtype=torch.float64
    )
    torch.testing.assert_close(action, gold_action.float(), rtol=3e-6, atol=3e-6)

    target = action.detach().clone().requires_grad_()
    replay_action, logp = bagel_flow_sde_step_logp(sample, velocity, step, observed_next=target)
    _, gold_logp = bagel_flow_sde_reference(
        sample, velocity, step, observed_next=target, dtype=torch.float64
    )
    _bits_equal(replay_action, action)
    _bits_equal(rollout_logp, logp)
    torch.testing.assert_close(logp, gold_logp.float(), rtol=5e-5, atol=1e-3)

    weight = torch.tensor([0.5, -0.75], device="cuda")
    dx, dv, d_target = torch.autograd.grad(
        logp, (sample, velocity, target), weight, allow_unused=True
    )
    dx_ref, dv_ref = torch.autograd.grad(gold_logp, (sample, velocity), weight.double())
    assert d_target is None
    torch.testing.assert_close(dx, dx_ref, rtol=8e-5, atol=8e-5)
    torch.testing.assert_close(dv, dv_ref)


@pytest.mark.ws1
@CUDA_SDE
@pytest.mark.parametrize("tokens", [7, 16, 17, 65])
def test_cuda_padding_and_batch_position_preserve_bits(tokens):
    sample, velocity, noise = _latents(1, tokens, device="cuda")
    sample.requires_grad_()
    velocity.requires_grad_()
    step = BagelSDEStep(0.6, 0.5, 0.7)
    action, logp = bagel_flow_sde_step_logp(sample, velocity, step, noise=noise)
    dx, dv = torch.autograd.grad(logp.sum(), (sample, velocity))

    # Use a wider physical row and strided source storage. Padding holds NaNs
    # so accidental reads into the arithmetic cannot pass the parity test.
    packed = []
    for values in (sample, velocity, noise):
        value = torch.randn((3, 64, tokens + 35), device="cuda").transpose(-1, -2)
        value[1].fill_(float("nan"))
        value[1, :tokens] = values[0].detach()
        packed.append(value.requires_grad_(values.requires_grad))
    batch_action, batch_logp = bagel_flow_sde_step_logp(
        packed[0], packed[1], step, noise=packed[2], valid_tokens=(tokens + 1, tokens, 5)
    )
    _bits_equal(batch_action[1, :tokens], action[0])
    _bits_equal(batch_logp[1:2], logp)
    batch_dx, batch_dv = torch.autograd.grad(batch_logp[1], packed[:2])
    _bits_equal(batch_dx[1, :tokens], dx[0])
    _bits_equal(batch_dv[1, :tokens], dv[0])
    assert torch.count_nonzero(batch_action[1, tokens:]) == 0
    assert torch.count_nonzero(batch_dx[1, tokens:]) == 0
    assert torch.count_nonzero(batch_dv[1, tokens:]) == 0


@pytest.mark.ws1
@CUDA_SDE
def test_cuda_multi_step_trace_recomputes_on_another_stream():
    sample, velocity, noise = _latents(2, 23, device="cuda")
    schedule = bagel_shifted_schedule(12, 3.0).tolist()
    records = []
    for t, next_t in zip(schedule[:-1], schedule[1:], strict=True):
        step = BagelSDEStep(t, next_t, 0.7)
        action, logp = bagel_flow_sde_step_logp(sample, velocity, step, noise=noise)
        records.append((step, sample, action, logp))
        sample = action
    replay_stream = torch.cuda.Stream()
    replay_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(replay_stream):
        scores = [
            bagel_flow_sde_step_logp(previous, velocity, step, observed_next=action)[1]
            for step, previous, action, _ in records
        ]
    torch.cuda.current_stream().wait_stream(replay_stream)
    for (_, _, _, rollout_logp), replay_logp in zip(records, scores, strict=True):
        _bits_equal(rollout_logp, replay_logp)


def test_reference_replay_keeps_recorded_action():
    sample, velocity, observed = _latents(1, 5)
    saved = observed.clone()
    step = BagelSDEStep(0.75, 0.5, 0.7)
    replay, _ = bagel_flow_sde_step_logp(sample, velocity, step, observed_next=observed)
    replay.zero_()
    _bits_equal(observed, saved)


@pytest.mark.ws1
@CUDA_SDE
def test_cuda_inference_latents_can_be_replayed_with_gradients():
    step = BagelSDEStep(0.75, 0.5, 0.7)
    with torch.inference_mode():
        sample, velocity, noise = _latents(2, 17, device="cuda")
        observed, rollout = bagel_flow_sde_step_logp(sample, velocity, step, noise=noise)
    velocity = velocity.clone().requires_grad_()
    _, logp = bagel_flow_sde_step_logp(sample, velocity, step, observed_next=observed)
    _bits_equal(logp, rollout)
    actual = torch.autograd.grad(logp.sum(), velocity)[0]
    _, expected = bagel_flow_sde_step_logp(sample.clone(), velocity, step, observed_next=observed)
    _bits_equal(actual, torch.autograd.grad(expected.sum(), velocity)[0])


@pytest.mark.ws1
@CUDA_SDE
@pytest.mark.parametrize("name", ["sample", "velocity", "noise", "observed_next"])
def test_cuda_materializes_negative_views(name):
    sample, velocity, data = _latents(2, 17, device="cuda")
    inputs = {"sample": sample, "velocity": velocity}
    inputs["noise" if name != "observed_next" else "observed_next"] = data
    inputs[name] = torch._neg_view(inputs[name])
    step = BagelSDEStep(0.75, 0.5, 0.7)
    materialized = {**inputs, name: inputs[name].resolve_neg()}
    expected = bagel_flow_sde_step_logp(step=step, **materialized)
    actual = bagel_flow_sde_step_logp(step=step, **inputs)
    for a, b in zip(actual, expected, strict=True):
        _bits_equal(a, b)


@pytest.mark.ws1
@CUDA_SDE
def test_cuda_materializes_negative_upstream_view():
    sample, velocity, observed = _latents(2, 17, device="cuda")
    velocity.requires_grad_()
    step = BagelSDEStep(0.75, 0.5, 0.7)
    _, logp = bagel_flow_sde_step_logp(sample, velocity, step, observed_next=observed)
    upstream = torch._neg_view(torch.ones_like(logp))
    expected = torch.autograd.grad(logp, velocity, upstream.resolve_neg(), retain_graph=True)
    actual = torch.autograd.grad(logp, velocity, upstream)
    _bits_equal(actual[0], expected[0])


@pytest.mark.ws1
@CUDA_SDE
def test_cuda_near_zero_logp_for_full_image():
    schedule = bagel_shifted_schedule(50, 3.0).tolist()
    step = BagelSDEStep(schedule[9], schedule[10], 0.7)
    t, next_t, eta = step.timestep, step.next_timestep, step.noise_level
    variance = eta**2 * (t - next_t) * t / (1 - t)
    # Choose a recorded action with a density near one, so its log density is near zero.
    value = math.sqrt(-variance * math.log(2.0 * math.pi * variance))
    sample = torch.zeros((1, 4096, 64), device="cuda")
    observed = torch.full_like(sample, value)
    _, logp = bagel_flow_sde_step_logp(sample, sample, step, observed_next=observed)
    _, golden = bagel_flow_sde_reference(
        sample, sample, step, observed_next=observed, dtype=torch.float64
    )
    torch.testing.assert_close(logp, golden.float(), atol=1e-3, rtol=5e-5)


@pytest.mark.ws1
@CUDA_SDE
@pytest.mark.parametrize("lengths", [None, (17, 12)])
def test_cuda_graph_replay_matches_eager(lengths):
    sample, velocity, noise = _latents(2, 23, device="cuda")
    step = BagelSDEStep(0.75, 0.5, 0.7)

    def run():
        return bagel_flow_sde_step_logp(sample, velocity, step, noise=noise, valid_tokens=lengths)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        action, logp = run()
    for factor in (0.5, 2.0):
        noise.mul_(factor)
        graph.replay()
        eager_action, eager_logp = run()
        _bits_equal(action, eager_action)
        _bits_equal(logp, eager_logp)
