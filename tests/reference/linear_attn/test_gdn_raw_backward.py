# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Gate/norm VJPs and checkpoint recomputation, before CUDA qualification."""

import pytest
import torch
import torch.nn.functional as F

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.reference.linear_attn.gdn_backward import gdn_raw_backward, gdn_raw_forward
from rl_engine.reference.linear_attn.sequence import gated_delta_rule_sequence


def case(dtype=torch.float64, normalize=True, tokens=7):
    c = GDNContract(2, 4, 3, 2, 0.75, use_qk_l2norm=normalize)
    gen = torch.Generator().manual_seed(2318)

    def leaf(*shape):
        return (torch.randn(shape, dtype=dtype, generator=gen) * 0.2).requires_grad_()

    hv, kd, vd = c.num_v_heads, c.key_dim, c.value_dim
    width = 2 * c.num_k_heads * kd + hv * vd
    args = (
        leaf(tokens, width),
        leaf(tokens, hv),
        leaf(tokens, hv),
        leaf(hv),
        leaf(hv),
        leaf(4, hv, vd, kd),
    )
    dy, ds = leaf(tokens, hv, vd).detach(), leaf(4, hv, vd, kd).detach()
    return c, args, dy, ds


def oracle(args, slots, bounds, c):
    packed, a, b, alog, bias, state = args
    heads, hv, kd, vd = c.num_k_heads, c.num_v_heads, c.key_dim, c.value_dim
    q, k, v = torch.split(packed, [heads * kd, heads * kd, hv * vd], dim=-1)
    q, k, v = q.reshape(-1, heads, kd), k.reshape(-1, heads, kd), v.reshape(-1, hv, vd)
    if c.use_qk_l2norm:
        q = q / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    q = (q * c.scale).repeat_interleave(hv // heads, 1)
    k = k.repeat_interleave(hv // heads, 1)
    decay = torch.exp(-alog.exp() * F.softplus(a + bias, threshold=20))
    beta = b.sigmoid()
    bank, outputs = list(state.unbind()), []
    for request, slot in enumerate(slots.tolist()):
        h = bank[slot]
        for t in range(int(bounds[request]), int(bounds[request + 1])):
            decayed = h * decay[t, :, None, None]
            delta = (v[t] - torch.bmm(decayed, k[t, :, :, None]).squeeze(-1)) * beta[t, :, None]
            h = decayed + torch.bmm(delta[:, :, None], k[t, :, None, :])
            outputs.append(torch.bmm(h, q[t, :, :, None]).squeeze(-1))
        bank[slot] = h
    return torch.stack(outputs), torch.stack(bank)


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("interval", [None, 1, 2, 4, 32])
def test_full_fp64_backward_matches_independent_autograd(normalize, interval):
    c, args, dy, ds = case(normalize=normalize)
    slots, bounds = torch.tensor([2, 0, 3]), torch.tensor([0, 3, 3, 7])
    expected = oracle(args, slots, bounds, c)
    actual = gdn_raw_forward(*args, slots, bounds, contract=c)
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, e, rtol=1e-12, atol=1e-12)
    gradients = torch.autograd.grad(expected, args, grad_outputs=(dy, ds))
    result = gdn_raw_backward(
        *args, slots, bounds, dy, ds, contract=c, checkpoint_interval=interval
    )
    for a, e in zip(result, gradients, strict=True):
        torch.testing.assert_close(a, e, rtol=1e-10, atol=1e-11)
        assert not a.requires_grad


@pytest.mark.parametrize("normalize", [False, True])
def test_fp32_matches_existing_contract_gradients(normalize):
    c, args, dy, ds = case(torch.float32, normalize)
    slots, bounds = torch.tensor([2, 0]), torch.tensor([0, 3, 7])
    expected = gated_delta_rule_sequence(*args, slots, bounds, contract=c)
    actual = gdn_raw_forward(*args, slots, bounds, contract=c)
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, e)
    gradients = torch.autograd.grad(expected, args, grad_outputs=(dy, ds))
    result = gdn_raw_backward(*args, slots, bounds, dy, ds, contract=c)
    for a, e in zip(result, gradients, strict=True):
        torch.testing.assert_close(a, e, rtol=5e-5, atol=5e-7)


@pytest.mark.parametrize("gate_input", [-1000.0, -20.0, 0.0, 19.999, 20.0, 20.001, 1000.0])
def test_softplus_branch_and_saturated_sigmoid(gate_input):
    c, args, dy, ds = case(tokens=2)
    with torch.no_grad():
        args[1].fill_(gate_input)
        args[2].fill_(gate_input)
        args[4].zero_()
        args[3].fill_(-2)
    slots, bounds = torch.tensor([0]), torch.tensor([0, 2])
    expected = torch.autograd.grad(oracle(args, slots, bounds, c), args, grad_outputs=(dy, ds))
    actual = gdn_raw_backward(*args, slots, bounds, dy, ds, contract=c)
    for a, e in zip(actual, expected, strict=True):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, e, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("value", [0.0, 1e-8])
def test_qk_norm_zero_and_near_zero(value):
    c, args, dy, ds = case(tokens=2)
    with torch.no_grad():
        args[0][:, :12].fill_(value)
    slots, bounds = torch.tensor([0]), torch.tensor([0, 2])
    expected = torch.autograd.grad(oracle(args, slots, bounds, c), args, grad_outputs=(dy, ds))
    actual = gdn_raw_backward(*args, slots, bounds, dy, ds, contract=c)
    for a, e in zip(actual, expected, strict=True):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, e, rtol=1e-10, atol=1e-10)


def test_raw_fp64_directional_finite_differences():
    c, args, dy, ds = case(tokens=2)
    slots, bounds = torch.tensor([0]), torch.tensor([0, 2])
    actual = gdn_raw_backward(*args, slots, bounds, dy, ds, contract=c)
    generator = torch.Generator().manual_seed(618)

    def objective(inputs):
        y, s = oracle(inputs, slots, bounds, c)
        return (y * dy).sum() + (s * ds).sum()

    for i, x in enumerate(args):
        d = torch.randn(x.shape, dtype=x.dtype, generator=generator)
        plus, minus = list(args), list(args)
        plus[i], minus[i] = x + 1e-6 * d, x - 1e-6 * d
        numerical = (objective(plus) - objective(minus)) / 2e-6
        torch.testing.assert_close((actual[i] * d).sum(), numerical, rtol=2e-7, atol=1e-9)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_checkpoint_intervals_preserve_gradient_bits(dtype):
    c, args, dy, ds = case(dtype, tokens=17)
    saved = [x.detach().clone() for x in args]
    slots, bounds = torch.tensor([2, 0, 3]), torch.tensor([0, 7, 7, 17])
    full = gdn_raw_backward(*args, slots, bounds, dy, ds, contract=c, checkpoint_interval=None)
    for interval in (1, 2, 3, 7, 16, 32):
        chunked = gdn_raw_backward(
            *args, slots, bounds, dy, ds, contract=c, checkpoint_interval=interval
        )
        for a, e in zip(chunked, full, strict=True):
            assert torch.equal(a, e)
    for x, before in zip(args, saved, strict=True):
        assert torch.equal(x, before)


def test_empty_sequence_has_zero_parameter_gradients_and_identity_state_gradient():
    c, args, dy, ds = case(tokens=0)
    slots, bounds = torch.tensor([0]), torch.tensor([0, 0])
    result = gdn_raw_backward(*args, slots, bounds, dy, ds, contract=c)
    assert all(torch.count_nonzero(g) == 0 for g in result[:-1])
    assert torch.equal(result.state, ds)


@pytest.mark.parametrize("interval", [0, -1, True, 1.5])
def test_invalid_checkpoint_interval_rejected(interval):
    c, args, dy, ds = case()
    with pytest.raises(ValueError, match="checkpoint_interval"):
        gdn_raw_backward(
            *args,
            torch.tensor([0]),
            torch.tensor([0, 7]),
            dy,
            ds,
            contract=c,
            checkpoint_interval=interval,
        )


def test_bf16_remains_explicitly_unsupported():
    c, args, dy, ds = case()
    with pytest.raises(ValueError, match="FP32/FP64"):
        gdn_raw_backward(
            *(x.detach().bfloat16() for x in args),
            torch.tensor([0]),
            torch.tensor([0, 7]),
            dy.bfloat16(),
            ds.bfloat16(),
            contract=c,
        )


def test_qwen4_head_geometry_against_existing_reference():
    c = GDNContract(16, 32, 128, 128, 128**-0.5)
    gen = torch.Generator().manual_seed(418)

    def leaf(*shape):
        return (torch.randn(shape, generator=gen) * 0.1).requires_grad_()

    args = (leaf(2, 8192), leaf(2, 32), leaf(2, 32), leaf(32), leaf(32), leaf(1, 32, 128, 128))
    slots, bounds = torch.tensor([0]), torch.tensor([0, 2])
    dy, ds = leaf(2, 32, 128).detach(), leaf(1, 32, 128, 128).detach()
    expected_out = gated_delta_rule_sequence(*args, slots, bounds, contract=c)
    actual_out = gdn_raw_forward(*args, slots, bounds, contract=c)
    for actual, expected in zip(actual_out, expected_out, strict=True):
        torch.testing.assert_close(actual, expected, rtol=5e-5, atol=5e-7)
    expected = torch.autograd.grad(expected_out, args, grad_outputs=(dy, ds))
    actual = gdn_raw_backward(*args, slots, bounds, dy, ds, contract=c, checkpoint_interval=1)
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, e, rtol=2e-4, atol=2e-6)
