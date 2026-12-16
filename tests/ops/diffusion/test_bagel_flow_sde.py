# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import math

import pytest
import torch

from rl_engine.backends.extension import _C
from rl_engine.ops.diffusion import BagelSDEStep, bagel_flow_sde_step_logp, bagel_shifted_schedule
from rl_engine.reference.diffusion import BagelFlowSDEReference
from rl_engine.validation.operators.operator_specs import _bagel_logp

REPLAY_STEP = BagelSDEStep(0.75, 0.5, 0.7)
fp64_reference = BagelFlowSDEReference.forward_fp64


def _cuda_latents(batch, tokens, velocity_dtype=torch.float32):
    generator = torch.Generator(device="cuda").manual_seed(435)
    shape = (batch, tokens, 64)
    sample = torch.randn(shape, generator=generator, device="cuda")
    velocity = torch.randn(shape, generator=generator, dtype=velocity_dtype, device="cuda")
    noise = torch.randn(shape, generator=generator, device="cuda")
    return sample, velocity, noise


def _bits_equal(left, right):
    assert left.dtype == right.dtype == torch.float32
    assert torch.equal(left.contiguous().view(torch.int32), right.contiguous().view(torch.int32))


@pytest.mark.parametrize("count,shift", [(2, 1.0), (24, 0.5), (50, 3.0)])
def test_schedule(count, shift):
    schedule = bagel_shifted_schedule(count, shift)
    grid = [1.0 - i / (count - 1) for i in range(count)]
    golden = torch.tensor([shift * u / (1.0 + (shift - 1.0) * u) for u in grid])
    _bits_equal(schedule, golden)
    assert torch.all(schedule[:-1] > schedule[1:])


def test_first_step_density_sums_only_valid_latents():
    sample = torch.ones(2, 2, 64)
    sample[0, 1] = torch.nan
    sample.requires_grad_()
    velocity = torch.full_like(sample, 2.0, requires_grad=True)
    noise = torch.full_like(sample, 0.5, requires_grad=True)
    step = BagelSDEStep(1.0, 0.75, 0.5)
    action, logp = bagel_flow_sde_step_logp(
        sample, velocity, step, noise=noise, valid_tokens=(1, 2)
    )

    # At the first step, std = eta, x scale = 1 - eta^2 / 2, v scale = -dt.
    mean = 1.0 - 0.5**2 / 2.0 - 0.25 * 2.0
    expected_action = mean + 0.5 * 0.5
    element_logp = torch.distributions.Normal(mean, 0.5).log_prob(torch.tensor(expected_action))
    torch.testing.assert_close(logp, element_logp * torch.tensor([64, 128]))
    torch.testing.assert_close(action[0, 0], torch.full_like(action[0, 0], expected_action))
    dx, dv, d_noise = torch.autograd.grad(logp.sum(), (sample, velocity, noise), allow_unused=True)
    torch.testing.assert_close(dx[1], torch.full_like(dx[1], 0.875))
    torch.testing.assert_close(dv[1], torch.full_like(dv[1], -0.25))
    assert not action.requires_grad and d_noise is None
    for tensor in (action, dx, dv):
        assert torch.count_nonzero(tensor[0, 1]) == 0


@pytest.mark.ws1
@pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(_C, "bagel_flow_sde_backward"),
    reason="requires the BAGEL NVIDIA CUDA extension",
)
class TestBAGELCUDA:
    @pytest.mark.parametrize(
        "tokens,dtype,index",
        [(1, torch.float32, 0), (1024, torch.float16, 21), (4096, torch.bfloat16, 48)],
    )
    def test_forward_and_vjp_match_fp64(self, tokens, dtype, index):
        sample, velocity, noise = _cuda_latents(2, tokens, dtype)
        sample.requires_grad_()
        velocity.requires_grad_()
        schedule = bagel_shifted_schedule(50, 3.0).tolist()
        step = BagelSDEStep(schedule[index], schedule[index + 1], 0.7)
        with torch.no_grad():
            action, rollout_logp = bagel_flow_sde_step_logp(sample, velocity, step, noise=noise)
        gold_action, _ = fp64_reference(sample, velocity, step, noise=noise)
        torch.testing.assert_close(action, gold_action.float(), rtol=3e-6, atol=3e-6)

        target = action.clone().requires_grad_()
        replay_action, logp = bagel_flow_sde_step_logp(sample, velocity, step, observed_next=target)
        _, gold_logp = fp64_reference(sample, velocity, step, observed_next=target)
        _bits_equal(replay_action, action)
        _bits_equal(rollout_logp, logp)
        torch.testing.assert_close(logp, gold_logp.float(), rtol=5e-5, atol=1e-3)

        weight = torch.tensor([0.5, -0.75], device="cuda")
        dx, dv, d_target = torch.autograd.grad(
            logp, (sample, velocity, target), weight, allow_unused=True
        )
        dx_ref, dv_ref = torch.autograd.grad(gold_logp, (sample, velocity), weight.double())
        assert d_target is None and not replay_action.requires_grad
        torch.testing.assert_close(dx, dx_ref, rtol=8e-5, atol=8e-5)
        torch.testing.assert_close(dv, dv_ref)

    @pytest.mark.parametrize("tokens", [7, 17])
    def test_padding_and_batch_position_preserve_bits(self, tokens):
        sample, velocity, noise = _cuda_latents(1, tokens)
        # An offset view exercises the unaligned loads with the same reduction order.
        noise = torch.cat((noise.new_zeros(1), noise.flatten()))[1:].view_as(noise)
        sample.requires_grad_()
        velocity.requires_grad_()
        action, logp = bagel_flow_sde_step_logp(sample, velocity, REPLAY_STEP, noise=noise)
        dx, dv = torch.autograd.grad(logp.sum(), (sample, velocity))

        # A wider strided row with NaN padding detects reads into excluded tokens.
        packed = []
        for values in (sample, velocity, noise):
            value = torch.randn((3, 64, tokens + 35), device="cuda").transpose(-1, -2)
            value[1].fill_(float("nan"))
            value[1, :tokens] = values[0].detach()
            packed.append(value.requires_grad_(values.requires_grad))
        batch_action, batch_logp = bagel_flow_sde_step_logp(
            packed[0], packed[1], REPLAY_STEP, noise=packed[2], valid_tokens=(tokens + 1, tokens, 5)
        )
        batch_dx, batch_dv = torch.autograd.grad(batch_logp[1], packed[:2])
        _bits_equal(batch_logp[1:2], logp)
        for actual, expected in zip(
            (batch_action, batch_dx, batch_dv), (action, dx, dv), strict=True
        ):
            _bits_equal(actual[1, :tokens], expected[0])
            assert torch.count_nonzero(actual[1, tokens:]) == 0

    def test_inference_latents_can_be_replayed_with_gradients(self):
        with torch.inference_mode():
            sample, velocity, noise = _cuda_latents(2, 17, torch.bfloat16)
            observed, rollout = bagel_flow_sde_step_logp(sample, velocity, REPLAY_STEP, noise=noise)
        velocity = velocity.clone().requires_grad_()
        _, logp = bagel_flow_sde_step_logp(sample, velocity, REPLAY_STEP, observed_next=observed)
        _bits_equal(logp, rollout)
        (grad,) = torch.autograd.grad(logp.sum(), velocity)
        assert grad.dtype == velocity.dtype and torch.isfinite(grad).all()

    @pytest.mark.parametrize(
        "step,actions,upstream",
        [
            (REPLAY_STEP, [0.0, 0.125, 7.5], [1e38, 1e38, 5e37]),
            (BagelSDEStep(1.0, 0.5, 1e18), [1e18, 1e-9], [1e-33, 1e-12]),
        ],
    )
    def test_vjp_preserves_representable_gradients(self, step, actions, upstream):
        sample = torch.zeros((len(actions), 1, 64), device="cuda", requires_grad=True)
        velocity = torch.zeros_like(sample, requires_grad=True)
        observed = sample.new_tensor(actions)[:, None, None].expand_as(sample)
        weight = sample.new_tensor(upstream)

        _, logp = bagel_flow_sde_step_logp(sample, velocity, step, observed_next=observed)
        _, gold = fp64_reference(sample, velocity, step, observed_next=observed)
        assert torch.isfinite(logp).all()
        inputs = (sample, velocity)
        actual = torch.autograd.grad(logp, inputs, weight)
        expected = torch.autograd.grad(gold, inputs, weight.double())
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=0)

    def test_near_zero_logp_for_full_image(self):
        schedule = bagel_shifted_schedule(50, 3.0).tolist()
        step = BagelSDEStep(schedule[9], schedule[10], 0.7)
        t, next_t, eta = step.timestep, step.next_timestep, step.noise_level
        variance = eta**2 * (t - next_t) * t / (1 - t)
        # Choose a recorded action with a density near one.
        value = math.sqrt(-variance * math.log(2.0 * math.pi * variance))
        sample = torch.zeros((1, 4096, 64), device="cuda")
        observed = torch.full_like(sample, value)
        _, logp = bagel_flow_sde_step_logp(sample, sample, step, observed_next=observed)
        _, golden = fp64_reference(sample, sample, step, observed_next=observed)
        torch.testing.assert_close(logp, golden.float(), atol=1e-3, rtol=5e-5)

    @pytest.mark.parametrize("batch", [2, 9])
    def test_padded_graph_replay_matches_eager(self, batch):
        sample, velocity, noise = _cuda_latents(batch, 23)
        masks = [tuple(tokens - row for row in range(batch)) for tokens in (17, 21)]

        def run():
            return [
                bagel_flow_sde_step_logp(
                    sample, velocity, REPLAY_STEP, noise=noise, valid_tokens=lengths
                )
                for lengths in masks
            ]

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = run()
        noise.mul_(0.5)
        graph.replay()
        for captured, eager in zip(outputs, run(), strict=True):
            for captured_output, eager_output in zip(captured, eager, strict=True):
                _bits_equal(captured_output, eager_output)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_checker_preserves_score_gradient_and_checks_action(dtype):
    sample = torch.ones(2, 3, 64, requires_grad=True)
    logp = sample.to(dtype).sum(dim=(1, 2))
    action = torch.zeros_like(sample, dtype=dtype)

    def check(outputs):
        return _bagel_logp(lambda **kwargs: outputs, dtype=dtype)(sample=sample)

    score = check((action, logp))
    assert score is logp
    torch.testing.assert_close(torch.autograd.grad(score.sum(), sample)[0], torch.ones_like(sample))
    with pytest.raises(TypeError, match="tuple"):
        check(logp)
    with pytest.raises(TypeError, match="tuple"):
        check((action, logp, logp))
    with pytest.raises(TypeError, match="action"):
        check((None, logp))
    for bad in (
        action[:, :1],
        action.half(),
        action.to("meta"),
        action.clone().requires_grad_(),
        torch.full_like(action, torch.nan),
    ):
        with pytest.raises(ValueError, match="action"):
            check((bad, logp))
    with pytest.raises(ValueError, match="logp"):
        check((action, logp[:, None]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_checker_validates_replay_values_padding_and_storage(dtype):
    sample = torch.zeros(2, 3, 64)
    observed = torch.ones_like(sample)
    observed[0, 0, 0] = -0.0
    observed[1, 1:] = torch.nan
    logp = torch.zeros(2, dtype=dtype)

    def check(action, source, lengths=None):
        score = _bagel_logp(lambda **kwargs: (action, logp), dtype=dtype)
        return score(sample=sample, observed_next=source, valid_tokens=lengths)

    correct = observed.to(dtype).clone()
    correct[1, 1:] = 0
    assert check(correct, observed, (3, 1)) is logp
    padded = correct.clone()
    padded[1, 1:] = 1
    wrong_sign = correct.clone()
    wrong_sign[0, 0, 0] = 0.0
    for bad in (torch.zeros_like(correct), padded, wrong_sign):
        with pytest.raises(ValueError, match="replay action"):
            check(bad, observed, (3, 1))

    # The offset view has a different data pointer but still aliases the input storage.
    storage = torch.ones(sample.numel() + 1, dtype=dtype)
    source = storage[:-1].view_as(sample)
    alias = storage[1:].view_as(sample)
    assert check(alias.clone(), source) is logp
    for bad in (source, alias):
        with pytest.raises(ValueError, match="independent storage"):
            check(bad, source)
