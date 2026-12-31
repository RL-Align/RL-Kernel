# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Independent einsum/autograd and finite-difference checks for reverse GDN."""

import pytest
import torch

from rl_engine.reference.linear_attn.gdn_backward import gdn_core_backward, gdn_core_forward


def oracle(q, k, v, decay, beta, state, indices, boundaries):
    """Independent differentiable tensor formulation, preserving FP64 throughout."""
    groups = v.shape[1] // q.shape[1]
    queries = q.repeat_interleave(groups, dim=1)
    keys = k.repeat_interleave(groups, dim=1)
    bank = list(state.unbind())
    outputs = []
    for request, slot in enumerate(indices.tolist()):
        h = bank[slot]
        for t in range(int(boundaries[request]), int(boundaries[request + 1])):
            h = torch.einsum("hvk,h->hvk", h, decay[t])
            error = v[t] - torch.einsum("hvk,hk->hv", h, keys[t])
            h = h + torch.einsum("hv,h,hk->hvk", error, beta[t], keys[t])
            outputs.append(torch.einsum("hvk,hk->hv", h, queries[t]))
        bank[slot] = h
    return torch.stack(outputs) if outputs else v.clone(), torch.stack(bank)


def fixture(dtype=torch.float64, heads=1, groups=2, tokens=5):
    gen = torch.Generator().manual_seed(1818)
    hv = heads * groups

    def rand(*shape):
        return (torch.randn(shape, dtype=dtype, generator=gen) * 0.2).requires_grad_()

    return (
        rand(tokens, heads, 3),
        rand(tokens, heads, 3),
        rand(tokens, hv, 2),
        torch.sigmoid(rand(tokens, hv)).detach().requires_grad_(),
        torch.sigmoid(rand(tokens, hv)).detach().requires_grad_(),
        rand(4, hv, 2, 3),
    )


def cotangents(args):
    gen = torch.Generator().manual_seed(19)
    return tuple(torch.randn(x.shape, dtype=x.dtype, generator=gen) for x in (args[2], args[5]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("heads,groups", [(1, 1), (1, 2), (2, 3)])
@pytest.mark.parametrize("loss_parts", ["output", "state", "both"])
def test_reverse_matches_independent_autograd(dtype, heads, groups, loss_parts):
    args = fixture(dtype, heads, groups)
    slots, bounds = torch.tensor([2, 0, 3]), torch.tensor([0, 2, 2, 5])
    dy, ds = cotangents(args)
    if loss_parts == "output":
        ds.zero_()
    if loss_parts == "state":
        dy.zero_()
    original = tuple(x.detach().clone() for x in args)
    actual_out = gdn_core_forward(*args, slots, bounds)
    expected_out = oracle(*args, slots, bounds)
    for a, e in zip(actual_out, expected_out, strict=True):
        torch.testing.assert_close(a, e)
    expected = torch.autograd.grad(expected_out, args, grad_outputs=(dy, ds))
    actual = gdn_core_backward(*args, slots, bounds, dy, ds)
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(
            a,
            e,
            rtol=2e-5 if dtype == torch.float32 else 1e-11,
            atol=2e-7 if dtype == torch.float32 else 1e-12,
        )
        assert not a.requires_grad
    for x, saved in zip(args, original, strict=True):
        assert torch.equal(x.detach(), saved)


def test_fp64_directional_finite_differences_for_every_input():
    args = fixture(tokens=3)
    slots, bounds = torch.tensor([1]), torch.tensor([0, 3])
    dy, ds = cotangents(args)
    gradients = gdn_core_backward(*args, slots, bounds, dy, ds)
    gen = torch.Generator().manual_seed(1018)
    eps = 1e-6

    def loss(inputs):
        out, state = oracle(*inputs, slots, bounds)
        return (out * dy).sum() + (state * ds).sum()

    for index, x in enumerate(args):
        direction = torch.randn(x.shape, dtype=x.dtype, generator=gen)
        plus, minus = list(args), list(args)
        plus[index], minus[index] = x + eps * direction, x - eps * direction
        numerical = (loss(plus) - loss(minus)) / (2 * eps)
        analytical = (gradients[index] * direction).sum()
        torch.testing.assert_close(analytical, numerical, rtol=1e-7, atol=1e-9)


def test_backward_across_chunks_and_final_state():
    args = fixture()
    slots = torch.tensor([2])
    dy, ds = cotangents(args)
    # This core traverses tokens in the same reverse order and folds shared
    # heads in ascending order. Splitting only passes the carry across calls.
    # No shared parameter gradients are regrouped here, so require exact equality.
    all_grads = gdn_core_backward(*args, slots, torch.tensor([0, 5]), dy, ds)
    left = (*[x[:2] for x in args[:5]], args[5])
    _, middle = gdn_core_forward(*left, slots, torch.tensor([0, 2]))
    right = (*[x[2:] for x in args[:5]], middle)
    rg = gdn_core_backward(*right, slots, torch.tensor([0, 3]), dy[2:], ds)
    lg = gdn_core_backward(*left, slots, torch.tensor([0, 2]), dy[:2], rg.state)
    for full, a, b in zip(all_grads[:5], lg[:5], rg[:5], strict=True):
        torch.testing.assert_close(full, torch.cat((a, b)), rtol=0, atol=0)
    torch.testing.assert_close(all_grads.state, lg.state, rtol=0, atol=0)


def test_packed_request_gradient_isolation_and_state_passthrough():
    args = fixture()
    slots, bounds = torch.tensor([2, 0, 3]), torch.tensor([0, 2, 2, 5])
    dy, ds = cotangents(args)
    dy[:2] = 0
    ds.zero_()
    ds[3] = 1
    grads = gdn_core_backward(*args, slots, bounds, dy, ds)
    for grad in grads[:5]:
        assert torch.count_nonzero(grad[:2]) == 0
    assert torch.count_nonzero(grads.state[:3]) == 0
    assert torch.count_nonzero(grads.state[3]) > 0
    ds[0], ds[1] = 2, 3  # empty request and unassigned slot
    other = gdn_core_backward(*args, slots, bounds, dy, ds)
    assert torch.equal(other.state[:2], ds[:2])


@pytest.mark.parametrize("bounds,slots", [([0, 0], [0]), ([0], [])])
def test_no_tokens_pass_state_gradient_through(bounds, slots):
    args = fixture(tokens=0)
    dy, ds = cotangents(args)
    grads = gdn_core_backward(
        *args, torch.tensor(slots, dtype=torch.long), torch.tensor(bounds), dy, ds
    )
    assert torch.equal(grads.state, ds)
    assert grads.state.data_ptr() != ds.data_ptr()
    assert all(g.numel() == 0 for g in grads[:5])


def test_single_token_matches_hand_derived_core_gradients():
    args = (
        torch.tensor([[[0.7]]]),
        torch.tensor([[[0.5]]]),
        torch.tensor([[[2.0]]]),
        torch.tensor([[0.5]]),
        torch.tensor([[0.5]]),
        torch.tensor([[[[0.25]]]]),
    )
    grads = gdn_core_backward(
        *args,
        torch.tensor([0]),
        torch.tensor([0, 1]),
        torch.ones_like(args[2]),
        torch.full_like(args[5], 0.3),
    )
    expected = (39 / 64, 15 / 16, 1 / 4, 7 / 32, 31 / 32, 7 / 16)
    for grad, number in zip(grads, expected, strict=True):
        torch.testing.assert_close(grad.flatten(), torch.tensor([number]))


@pytest.mark.parametrize(
    "slots,bounds",
    [([0, 0], [0, 2, 5]), ([-1], [0, 5]), ([4], [0, 5]), ([0], [1, 5]), ([0, 1], [0, 5, 4])],
)
def test_bad_metadata_rejected(slots, bounds):
    args = fixture()
    with pytest.raises(ValueError):
        gdn_core_forward(*args, torch.tensor(slots), torch.tensor(bounds))


def test_bf16_is_rejected_until_gradient_profile_is_defined():
    args = tuple(x.detach().bfloat16() for x in fixture())
    with pytest.raises(ValueError, match="FP32/FP64"):
        gdn_core_forward(*args, torch.tensor([0]), torch.tensor([0, 5]))


def test_bad_cotangent_rejected():
    args = fixture()
    dy, ds = cotangents(args)
    with pytest.raises(ValueError, match="cotangent"):
        gdn_core_backward(*args, torch.tensor([0]), torch.tensor([0, 5]), dy[:1], ds)


@pytest.mark.parametrize("normalize", [False, True])
def test_core_composes_with_existing_contract_forward_and_autograd(normalize):
    from rl_engine.contracts.operators.gdn import GDNContract
    from rl_engine.reference.linear_attn.gated_delta_rule import _l2_normalize, _softplus
    from rl_engine.reference.linear_attn.sequence import gated_delta_rule_sequence

    contract = GDNContract(1, 2, 3, 2, 3**-0.5, use_qk_l2norm=normalize)
    gen = torch.Generator().manual_seed(42)

    def leaf(*shape):
        return (torch.randn(shape, generator=gen) * 0.2).requires_grad_()

    raw = (leaf(5, 10), leaf(5, 2), leaf(5, 2), leaf(2), leaf(2), leaf(4, 2, 2, 3))
    qkv, a, b, alog, bias, state = raw
    q, k = qkv[:, :3].unsqueeze(1), qkv[:, 3:6].unsqueeze(1)
    if normalize:
        q, k = _l2_normalize(q), _l2_normalize(k)
    decay = torch.stack([torch.exp(-alog.exp() * _softplus(row + bias)) for row in a])
    beta = torch.stack([torch.sigmoid(row) for row in b])
    core = (q * contract.scale, k, qkv[:, 6:].reshape(5, 2, 2), decay, beta, state)
    slots, bounds = torch.tensor([2, 0]), torch.tensor([0, 2, 5])
    expected = gated_delta_rule_sequence(*raw, slots, bounds, contract=contract)
    actual = gdn_core_forward(*core, slots, bounds)
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right)
    dy, ds = cotangents(core)
    reference_grad = torch.autograd.grad(expected, raw, grad_outputs=(dy, ds))
    core_grad = gdn_core_backward(*core, slots, bounds, dy, ds)
    # Autograd is used only to bridge the existing gate/norm expressions in this
    # test. The recurrent core being checked contains no autograd backward calls.
    assembled_grad = torch.autograd.grad(core, raw, grad_outputs=tuple(core_grad))
    for left, right in zip(assembled_grad, reference_grad, strict=True):
        torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-7)
