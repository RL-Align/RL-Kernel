# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import itertools

import pytest
import torch

from rl_engine.contracts.moe_hybrid import (
    FAMILY_GROUPS,
    GROUP_CONTRACTS,
    GROUPS,
    QWEN3_30B_A3B_ROUTER,
    ModelFamily,
    R3Setting,
    RouterReplayMode,
    RouterSpec,
    ScoreFunction,
    assert_r3_fixed,
    reference_combine,
    reference_route,
    strict_r3_acceptance,
    validate_moe_group_selection,
)

pytestmark = pytest.mark.unit


def _subsets(groups: frozenset[str]):
    for size in range(len(groups) + 1):
        yield from (frozenset(c) for c in itertools.combinations(sorted(groups), size))


@pytest.mark.parametrize("family", list(ModelFamily))
def test_dependency_matrix_is_exhaustive(family: ModelFamily) -> None:
    allowed = FAMILY_GROUPS[family]
    valid_relaxed = 0
    for subset in _subsets(allowed):
        violates = "G5" in subset and "G2" not in subset
        proper = bool(subset) and subset != allowed
        if violates or not proper:
            with pytest.raises(ValueError):
                validate_moe_group_selection(subset, "relaxed", family)
        else:
            assert validate_moe_group_selection(subset, "relaxed", family) == subset
            valid_relaxed += 1
    # 2^n subsets minus empty, full, and the 2^(n-2) subsets with G5 but not G2.
    n = len(allowed)
    assert valid_relaxed == 2**n - 2 - 2 ** (n - 2)
    assert validate_moe_group_selection(allowed, "strict", family) == allowed
    assert validate_moe_group_selection((), "off", family) == frozenset()


def test_moe_groups_rejected_on_dense_and_hybrid() -> None:
    for family in (ModelFamily.DENSE, ModelFamily.HYBRID):
        with pytest.raises(ValueError, match="does not support G6"):
            validate_moe_group_selection({"G6"}, "relaxed", family)


def test_g7_with_expert_tp_requires_g5() -> None:
    with pytest.raises(ValueError, match="expert TP"):
        validate_moe_group_selection({"G2", "G7"}, "relaxed", "moe", expert_tp_size=2)
    assert validate_moe_group_selection({"G2", "G5", "G7"}, "relaxed", "moe", expert_tp_size=2)
    assert validate_moe_group_selection({"G7"}, "relaxed", "moe", expert_tp_size=1)


def test_g6_and_g7_are_independently_selectable() -> None:
    assert validate_moe_group_selection({"G6"}, "relaxed", "moe") == {"G6"}
    assert validate_moe_group_selection({"G7"}, "relaxed", "hybrid_moe") == {"G7"}


def test_unknown_inputs_rejected() -> None:
    with pytest.raises(ValueError, match="unknown groups"):
        validate_moe_group_selection({"G8"}, "relaxed", "moe")
    with pytest.raises(ValueError, match="unknown mode"):
        validate_moe_group_selection({"G1"}, "auto", "moe")


def test_contracts_cover_every_comparison_stage() -> None:
    assert set(GROUP_CONTRACTS) == {"G6", "G7", "G3/hybrid"}
    text = " ".join(" ".join(c.compared_separately) for c in GROUP_CONTRACTS.values())
    for stage in ("route changes", "gate weights", "expert outputs", "combine", "state"):
        assert stage in text
    for contract in GROUP_CONTRACTS.values():
        assert contract.group in GROUPS
        payload = contract.to_dict()
        assert payload["strict_guarantees"] and payload["fail_closed"]


def test_reference_route_ties_go_to_lowest_expert_id() -> None:
    spec = RouterSpec(num_experts=6, top_k=3)
    logits = torch.tensor([[0.0, 1.0, 1.0, 0.0, 1.0, 1.0]])
    ids, weights = reference_route(logits, spec)
    assert ids.tolist() == [[1, 2, 4]]
    assert weights.dtype == torch.float32
    assert torch.equal(weights, torch.full_like(weights, 1.0 / 3.0))


def test_reference_route_normalization_is_left_to_right() -> None:
    gen = torch.Generator().manual_seed(7)
    logits = torch.randn(64, QWEN3_30B_A3B_ROUTER.num_experts, generator=gen)
    ids, weights = reference_route(logits, QWEN3_30B_A3B_ROUTER)
    scores = torch.softmax(logits, dim=-1).gather(1, ids)
    total = scores[:, 0].clone()
    for slot in range(1, ids.shape[1]):
        total = total + scores[:, slot]
    assert torch.equal(weights, scores / total.unsqueeze(1))
    assert bool((scores[:, :-1] >= scores[:, 1:]).all())


def test_reference_route_sigmoid_without_normalization() -> None:
    spec = RouterSpec(num_experts=4, top_k=2, score_function="sigmoid", normalize_topk=False)
    assert spec.score_function is ScoreFunction.SIGMOID
    ids, weights = reference_route(torch.tensor([[0.0, 2.0, -1.0, 1.0]]), spec)
    assert ids.tolist() == [[1, 3]]
    assert torch.equal(weights, torch.sigmoid(torch.tensor([[2.0, 1.0]])))


def test_reference_combine_slot_order_and_single_cast() -> None:
    outputs = torch.tensor([[[1.0], [1e-8], [-1.0]]], dtype=torch.float32)
    weights = torch.ones(1, 3)
    # (1 + 1e-8) rounds to 1 in FP32, so slot order is observable.
    assert reference_combine(outputs, weights).item() == 0.0
    bf16 = reference_combine(outputs.to(torch.bfloat16), weights)
    assert bf16.dtype == torch.bfloat16
    with pytest.raises(ValueError):
        reference_combine(outputs, torch.ones(1, 2))


def test_router_spec_validation() -> None:
    with pytest.raises(ValueError):
        RouterSpec(num_experts=4, top_k=5)


def test_r3_must_be_fixed_within_a_comparison() -> None:
    on = R3Setting(RouterReplayMode.REPLAY_ROUTES)
    assert assert_r3_fixed({"native": on, "strict": on, "relaxed": on}) == on
    with pytest.raises(ValueError, match="fixed within a comparison"):
        assert_r3_fixed({"native": R3Setting(), "strict": on})
    with pytest.raises(ValueError):
        assert_r3_fixed({})
    with pytest.raises(ValueError):
        R3Setting(scope="prompt_only")


def test_strict_r3_acceptance_rejects_masked_flips() -> None:
    on = R3Setting("replay_routes")
    strict_r3_acceptance("strict", on, 0)
    strict_r3_acceptance("relaxed", on, 3)
    strict_r3_acceptance("strict", R3Setting(), 3)
    with pytest.raises(ValueError, match="masked"):
        strict_r3_acceptance("strict", on, 1)
