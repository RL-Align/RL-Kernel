# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.contracts.operators.moe_routing import MoERoutingContract
from rl_engine.reference.moe import (
    route_softmax_topk,
    route_weights,
    router_probs,
    select_topk,
    softmax_router,
)

QWEN4 = MoERoutingContract(256, 8)
DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
    ),
]


def _logits(tokens, experts=256, *, seed=0, device="cpu"):
    return (3 * torch.randn(tokens, experts, generator=torch.Generator().manual_seed(seed))).to(
        device
    )


def _assert_same_bits(a, b):
    assert a.dtype == b.dtype == torch.float32
    assert torch.equal(a.view(torch.int32), b.view(torch.int32))


def test_probs_follow_pairwise_tree_with_odd_width():
    x = _logits(4, 5)
    e = (x - x.amax(dim=1, keepdim=True)).exp()
    total = ((e[:, 0] + e[:, 1]) + (e[:, 2] + e[:, 3])) + e[:, 4]
    _assert_same_bits(router_probs(x, MoERoutingContract(5, 2)), e / total[:, None])


def test_ties_at_the_topk_boundary_prefer_lower_expert_id():
    x = torch.zeros(2, 256)
    x[0, [3, 10]] = 5
    ids = select_topk(router_probs(x, QWEN4), QWEN4)
    assert ids.dtype == torch.int32
    assert ids.tolist() == [[3, 10, 0, 1, 2, 4, 5, 6], list(range(8))]


def test_select_topk_rejects_non_fp32_scores():
    with pytest.raises(ValueError, match="probs must be FP32"):
        select_topk(torch.zeros(1, 256, dtype=torch.bfloat16), QWEN4)


def test_route_only_evaluates_full_softmax_once(monkeypatch):
    calls = []

    def counted(logits, contract):
        calls.append(logits.shape)
        return router_probs(logits, contract)

    monkeypatch.setattr(softmax_router, "router_probs", counted)
    route_softmax_topk(_logits(4), QWEN4)
    assert calls == [(4, 256)]


@pytest.mark.parametrize("device", DEVICES)
def test_batch_invariant(device):
    x = _logits(97, seed=1, device=device)
    weights, ids = route_softmax_topk(x, QWEN4)
    torch.testing.assert_close(
        router_probs(x, QWEN4).double(), x.double().softmax(dim=1), rtol=1e-6, atol=1e-9
    )
    for rows in (slice(0, 1), slice(13, 14), slice(5, 40), slice(96, 97)):
        part_w, part_ids = route_softmax_topk(x[rows], QWEN4)
        _assert_same_bits(part_w, weights[rows])
        assert torch.equal(part_ids, ids[rows])


def test_weights_follow_expert_id_sum_order():
    x = _logits(32, seed=8)
    weights, ids = route_softmax_topk(x, QWEN4)
    picked = router_probs(x, QWEN4).gather(1, ids.long())
    ascending = picked.gather(1, ids.argsort(dim=1))
    columns = ascending.unbind(dim=1)
    total = sum(columns[1:], columns[0])
    _assert_same_bits(weights, picked / total[:, None])
    perm = [5, 0, 7, 2, 6, 1, 4, 3]
    _assert_same_bits(route_weights(x, ids[:, perm], QWEN4), weights[:, perm].contiguous())

    # Check the documented order as well as invariance to slot permutation.
    d = _logits(32, 8, seed=9)
    products = (weights * d).gather(1, ids.argsort(dim=1)).unbind(dim=1)
    g = sum(products[1:], products[0])
    expected = torch.zeros_like(x).scatter_(1, ids.long(), weights * (d - g[:, None]))
    leaf = x.clone().requires_grad_()
    (grad,) = torch.autograd.grad(route_weights(leaf, ids, QWEN4), leaf, d)
    _assert_same_bits(grad, expected)

    leaf_p = x.clone().requires_grad_()
    (grad_p,) = torch.autograd.grad(route_weights(leaf_p, ids[:, perm], QWEN4), leaf_p, d[:, perm])
    _assert_same_bits(grad_p, grad)


def test_weights_reject_zero_selected_probability_mass():
    x = torch.tensor([[0.0, -200.0, -200.0]])
    ids = torch.tensor([[1, 2]], dtype=torch.int32)
    with pytest.raises(ValueError, match="probabilities sum to zero"):
        route_weights(x, ids, MoERoutingContract(3, 2))


@pytest.mark.parametrize("device", DEVICES)
def test_backward_matches_independent_double_autograd(device):
    x = _logits(64, seed=4, device=device).requires_grad_()
    weights, ids = route_softmax_topk(x, QWEN4)
    d = _logits(64, 8, seed=5, device=device)
    (grad,) = torch.autograd.grad(weights, x, d)

    x64 = x.detach().double().requires_grad_()
    expected = x64.gather(1, ids.long()).softmax(dim=1)
    (expected_grad,) = torch.autograd.grad(expected, x64, d.double())
    torch.testing.assert_close(weights.double(), expected, rtol=1e-6, atol=1e-9)
    torch.testing.assert_close(grad.double(), expected_grad, rtol=1e-5, atol=2e-7)
    selected = torch.zeros_like(grad, dtype=torch.bool).scatter_(1, ids.long(), True)
    assert not grad[~selected].view(torch.int32).any()
