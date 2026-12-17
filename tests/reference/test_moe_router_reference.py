# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""MoE router reference (RFC #642 task 29).

1. Selection follows the contract exactly, including ties and signed zeros.
2. Weights and gradients are within the shared FP32 tolerance of an FP64 oracle.
3. A token's result is bitwise identical for any batch size, position and order.
"""

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.moe_router import MoERouterContract, MoERouterContractError
from rl_engine.reference.moe import (
    NativeMoERouterOp,
    adjacent_tree,
    route,
    route_backward,
    select_experts,
)
from tests.helpers.moe_router import (
    EXPECTED_IDS,
    NUM_EXPERTS,
    TOP_K,
    oracle_ids,
    oracle_weights,
    planted_row,
)

CONTRACT = MoERouterContract(NUM_EXPERTS, TOP_K)


def _logits(num_tokens: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(num_tokens, NUM_EXPERTS, generator=torch.Generator().manual_seed(seed)) * 2


def _tolerance(judgment: str) -> dict:
    spec = resolve_tolerance(
        load_contract(), judgment=judgment, op_class="reduction", dtype="float32"
    )
    return {"atol": spec.atol, "rtol": spec.rtol}


@pytest.mark.parametrize("kind", sorted(EXPECTED_IDS))
def test_tie_cases(kind):
    torch.manual_seed(0)
    logits = planted_row(kind)
    result = route(CONTRACT, logits)
    assert result.expert_ids.tolist() == [EXPECTED_IDS[kind]]
    torch.testing.assert_close(
        result.weights.double(),
        oracle_weights(logits, result.expert_ids),
        **_tolerance("forward_accuracy"),
    )


def test_bf16_rounded_logits_match_independent_sort():
    # BF16 rounding makes rank-8 ties common, as in today's SGLang router.
    logits = _logits(2048).bfloat16().float()
    values = logits.sort(dim=1, descending=True).values
    assert bool((values[:, TOP_K - 1] == values[:, TOP_K]).any())
    assert torch.equal(select_experts(CONTRACT, logits), oracle_ids(logits))


def test_weights_match_fp64_oracle():
    logits = _logits(256, seed=1)
    result = route(CONTRACT, logits)
    assert torch.equal(result.expert_ids, oracle_ids(logits))
    torch.testing.assert_close(
        result.weights.double(),
        oracle_weights(logits, result.expert_ids),
        **_tolerance("forward_accuracy"),
    )


def test_adjacent_tree_order_and_signed_zero():
    tiny = 2.0**-24
    # ((1 + t) + (t + t)) + t = (1 + 2^-23) + 2^-24, a tie that rounds to even.
    # A left-to-right sum would give exactly 1.0.
    assert adjacent_tree(torch.tensor([[1.0, tiny, tiny, tiny, tiny]])).item() == 1.0 + 2.0**-22
    assert str(adjacent_tree(torch.tensor([[-0.0, -0.0, -0.0]])).item()) == "-0.0"


def test_batch_size_position_and_order_invariance():
    base = _logits(1, seed=2)
    alone = route(CONTRACT, base)
    for num_tokens in (2, 7, 300):
        batch = _logits(num_tokens, seed=num_tokens)
        for position in (0, num_tokens // 2, num_tokens - 1):
            batch[position] = base[0]
            result = route(CONTRACT, batch)
            assert torch.equal(result.expert_ids[position], alone.expert_ids[0])
            assert torch.equal(result.weights[position], alone.weights[0])
    logits = _logits(97, seed=3)
    perm = torch.randperm(97, generator=torch.Generator().manual_seed(0))
    result, permuted = route(CONTRACT, logits), route(CONTRACT, logits[perm])
    assert torch.equal(permuted.expert_ids, result.expert_ids[perm])
    assert torch.equal(permuted.weights, result.weights[perm])


def test_backward_matches_fp64_softmax_and_is_zero_elsewhere():
    logits = _logits(64, seed=4)
    grad = torch.randn(64, TOP_K, generator=torch.Generator().manual_seed(1))
    result = route(CONTRACT, logits)
    grad_logits = route_backward(CONTRACT, result, grad)

    selected = logits.double().gather(1, result.expert_ids).requires_grad_()
    torch.softmax(selected, dim=1).backward(grad.double())
    expected = torch.zeros(64, NUM_EXPERTS, dtype=torch.float64)
    expected.scatter_(1, result.expert_ids, selected.grad)
    torch.testing.assert_close(grad_logits.double(), expected, **_tolerance("gradient_accuracy"))
    unselected = torch.ones_like(grad_logits, dtype=torch.bool).scatter_(
        1, result.expert_ids, False
    )
    assert bool((grad_logits[unselected] == 0).all())


def test_replay_uses_the_given_ids():
    logits = _logits(16, seed=5)
    ids = torch.stack([torch.randperm(NUM_EXPERTS)[:TOP_K] for _ in range(16)])
    result = route(CONTRACT, logits, expert_ids=ids)
    assert torch.equal(result.expert_ids, ids)
    torch.testing.assert_close(
        result.weights.double(), oracle_weights(logits, ids), **_tolerance("forward_accuracy")
    )
    selected = route(CONTRACT, logits)
    replayed = route(CONTRACT, logits, expert_ids=selected.expert_ids.clone())
    assert torch.equal(replayed.weights, selected.weights)


def test_native_op_dense_output_and_autograd():
    op = NativeMoERouterOp()
    logits = _logits(32, seed=6).bfloat16().requires_grad_()
    dense = op(logits, TOP_K)
    result = route(CONTRACT, logits.detach().float())
    assert dense.dtype == torch.float32
    assert torch.equal(dense.gather(1, result.expert_ids), result.weights)
    assert int((dense != 0).sum()) == 32 * TOP_K
    grad = torch.randn(32, NUM_EXPERTS, generator=torch.Generator().manual_seed(2))
    dense.backward(grad)
    expected = route_backward(CONTRACT, result, grad.gather(1, result.expert_ids))
    assert torch.equal(logits.grad, expected.bfloat16())


@pytest.mark.parametrize(
    "logits, expert_ids",
    [
        (torch.zeros(2, NUM_EXPERTS, dtype=torch.bfloat16), None),
        (torch.full((2, NUM_EXPERTS), float("nan")), None),
        (torch.zeros(1, NUM_EXPERTS), torch.tensor([[0, 1, 2, 3, 4, 5, 6, 6]])),
    ],
)
def test_route_rejects_undefined_inputs(logits, expert_ids):
    with pytest.raises(MoERouterContractError):
        route(CONTRACT, logits, expert_ids=expert_ids)
