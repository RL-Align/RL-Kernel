# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.moe_hybrid import RouterSpec, reference_combine, reference_route
from rl_engine.validation.common.bitwise import bit_equal, summarize_diff, ulp_distance
from rl_engine.validation.common.gdn_state_comparison import GDNLayerCapture, compare_gdn_layer
from rl_engine.validation.common.moe_comparison import (
    STAGES,
    MoELayerCapture,
    audit_router_replay,
    compare_moe_layer,
    compare_moe_model,
    compare_routes,
    first_diverging_stage,
)

pytestmark = pytest.mark.unit

T, E, K, H = 16, 8, 2, 4


def _capture(seed: int = 0, logits: torch.Tensor | None = None) -> MoELayerCapture:
    gen = torch.Generator().manual_seed(seed)
    if logits is None:
        logits = torch.randn(T, E, generator=gen)
    spec = RouterSpec(num_experts=E, top_k=K)
    ids, weights = reference_route(logits, spec)
    outputs = torch.randn(T, K, H, generator=gen).to(torch.bfloat16)
    combined = reference_combine(outputs, weights, torch.bfloat16)
    return MoELayerCapture(
        topk_ids=ids,
        topk_weights=weights,
        expert_outputs=outputs,
        combined=combined,
        router_scores=torch.softmax(logits, dim=-1),
    )


def _replace(capture: MoELayerCapture, **changes: torch.Tensor) -> MoELayerCapture:
    fields = {
        "topk_ids": capture.topk_ids,
        "topk_weights": capture.topk_weights,
        "expert_outputs": capture.expert_outputs,
        "combined": capture.combined,
        "router_scores": capture.router_scores,
    }
    fields.update({name: value.clone() for name, value in changes.items()})
    return MoELayerCapture(**fields)


def test_bit_equal_distinguishes_signed_zero_and_nan_payload() -> None:
    a = torch.tensor([0.0, 1.0, float("nan")])
    b = torch.tensor([-0.0, 1.0, float("nan")])
    assert bit_equal(a, b).tolist() == [False, True, True]
    assert ulp_distance(a[:2], b[:2]).tolist() == [1, 0]


def test_ulp_distance_is_monotone_across_zero_for_bf16() -> None:
    a = torch.tensor([1.0, -1.0], dtype=torch.bfloat16)
    up = torch.nextafter(a.float(), torch.tensor([2.0, -2.0])).to(torch.bfloat16)
    assert ulp_distance(a, a).tolist() == [0, 0]
    smallest = torch.tensor([1e-40], dtype=torch.float32)
    assert int(ulp_distance(smallest, -smallest)) == 2 * int(smallest.view(torch.int32)) + 1
    assert summarize_diff(a.reshape(2, 1), up.reshape(2, 1)).max_ulp >= 0


def test_identical_captures_are_equal_at_every_stage() -> None:
    ref = _capture()
    diff = compare_moe_layer(ref, _capture())
    assert diff.routes.route_set_mismatch_tokens == 0
    assert diff.gates is not None and diff.gates.bitwise
    assert diff.expert_outputs is not None and diff.expert_outputs.bitwise
    assert diff.combine_route_matched is not None and diff.combine_route_matched.bitwise
    assert diff.first_stage_counts["equal"] == T
    assert diff.combine_only_mismatch_tokens == 0
    assert diff.skipped == ()


def test_slot_order_does_not_count_as_route_change() -> None:
    ref = _capture()
    flip = torch.arange(K - 1, -1, -1)
    cand = _replace(
        ref,
        topk_ids=ref.topk_ids[:, flip],
        topk_weights=ref.topk_weights[:, flip],
        expert_outputs=ref.expert_outputs[:, flip],
    )
    diff = compare_moe_layer(ref, cand)
    assert diff.routes.route_set_mismatch_tokens == 0
    assert diff.routes.slot_order_mismatch_tokens == T
    assert diff.routes.top1_mismatch_tokens == 0
    assert diff.gates.bitwise and diff.expert_outputs.bitwise


def test_route_flip_is_isolated_from_gate_expert_and_combine() -> None:
    ref = _capture()
    ids = ref.topk_ids.clone()
    unused = [e for e in range(E) if e not in ids[3].tolist()][0]
    ids[3, 1] = unused
    combined = ref.combined.clone()
    combined[3] += 1
    cand = _replace(ref, topk_ids=ids, combined=combined)
    diff = compare_moe_layer(ref, cand, num_experts=E)
    assert diff.routes.route_set_mismatch_tokens == 1
    assert diff.routes.changed_slots == 1
    assert diff.routes.changed_slots_histogram == (T - 1, 1, 0)
    assert diff.routes.flipped_margin_p50 is not None
    # Gate/expert/combine on the remaining T-1 route-matched tokens are untouched.
    assert diff.gates.rows == T - 1 and diff.gates.bitwise
    assert diff.expert_outputs.rows == (T - 1) * K and diff.expert_outputs.bitwise
    assert diff.combine_route_matched.bitwise
    assert diff.combine_route_changed.rows == 1 and not diff.combine_route_changed.bitwise
    assert diff.first_stage_counts["route"] == 1
    assert diff.first_stage_counts["equal"] == T - 1


def test_stage_attribution_gate_expert_combine() -> None:
    ref = _capture()
    weights = ref.topk_weights.clone()
    weights[0, 0] = torch.nextafter(weights[0, 0], torch.tensor(2.0))
    outputs = ref.expert_outputs.clone()
    outputs[1, 1, 0] += 1
    combined = ref.combined.clone()
    combined[2, 0] += 1
    cand = _replace(ref, topk_weights=weights, expert_outputs=outputs, combined=combined)
    stage = first_diverging_stage(ref, cand)
    assert [STAGES[i] for i in stage[:4].tolist()] == ["gate", "expert", "combine", "equal"]
    diff = compare_moe_layer(ref, cand, num_experts=E)
    assert diff.gates.mismatched_rows == 1 and diff.gates.max_ulp == 1
    assert diff.expert_outputs.mismatched_rows == 1
    assert diff.combine_only_mismatch_tokens == 1
    expert = int(ref.topk_ids[1, 1])
    assert diff.experts is not None and diff.experts.worst() == [
        (expert, 1, diff.experts.compared_rows[expert])
    ]


def test_token_mask_restricts_every_stage() -> None:
    ref = _capture()
    combined = ref.combined.clone()
    combined[0] += 1
    cand = _replace(ref, combined=combined)
    mask = torch.ones(T, dtype=torch.bool)
    mask[0] = False
    diff = compare_moe_layer(ref, cand, token_mask=mask)
    assert diff.routes.tokens == T - 1
    assert diff.first_stage_counts["equal"] == T - 1
    assert diff.combine_route_matched.bitwise


def test_missing_tensors_are_reported_as_skipped() -> None:
    ref = MoELayerCapture(topk_ids=_capture().topk_ids)
    diff = compare_moe_layer(ref, ref)
    assert diff.skipped == ("gate", "expert", "combine")
    assert diff.gates is None and diff.combine_only_mismatch_tokens is None


def test_model_reports_first_diverging_layer() -> None:
    ref = {0: _capture(0), 1: _capture(1), 2: _capture(2)}
    cand = dict(ref)
    combined = ref[1].combined.clone()
    combined[5] += 1
    cand[1] = _replace(ref[1], combined=combined)
    ids = ref[2].topk_ids.clone()
    ids[5] = torch.tensor([e for e in range(E) if e not in ids[5].tolist()][:K])
    ids[6] = torch.tensor([e for e in range(E) if e not in ids[6].tolist()][:K])
    cand[2] = _replace(ref[2], topk_ids=ids)
    diff = compare_moe_model(ref, cand)
    assert diff.first_divergence["combine"] == 1  # token 5: layer 1 before its layer-2 flip
    assert diff.first_divergence["route"] == 1  # token 6
    assert diff.first_divergence["equal"] == T - 2
    assert diff.first_divergence_layer_histogram == {1: 1, 2: 1}
    assert diff.to_dict()["layers"]["2"]["routes"]["route_set_mismatch_tokens"] == 2


def test_replay_audit_counts_masked_flips() -> None:
    ref = _capture()
    shadow = ref.topk_ids.clone()
    shadow[4] = torch.tensor([e for e in range(E) if e not in shadow[4].tolist()][:K])
    audit = audit_router_replay(
        {0: ref.topk_ids}, {0: shadow}, shadow_scores={0: ref.router_scores}
    )
    assert audit.masked_route_flips == 1
    assert audit.layers[0].flipped_margin_max is not None
    assert audit_router_replay({0: ref.topk_ids}, {0: ref.topk_ids}).masked_route_flips == 0


def test_capture_validation() -> None:
    with pytest.raises(ValueError, match="repeat"):
        MoELayerCapture(topk_ids=torch.tensor([[1, 1]]))
    with pytest.raises(ValueError, match="aligned"):
        MoELayerCapture(topk_ids=torch.tensor([[0, 1]]), expert_outputs=torch.zeros(1, 3, 2))
    with pytest.raises(ValueError, match="same tokens"):
        compare_routes(_capture(), MoELayerCapture(topk_ids=torch.tensor([[0, 1]])))


def test_compare_routes_without_scores_has_no_margins() -> None:
    diff = compare_routes(MoELayerCapture(topk_ids=_capture().topk_ids), _capture())
    assert diff.all_margin_p50 is None and diff.mean_jaccard == 1.0


def _gdn(seed: int, lengths: tuple[int, ...]) -> GDNLayerCapture:
    gen = torch.Generator().manual_seed(seed)
    total = sum(lengths)
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    return GDNLayerCapture(
        output=torch.randn(total, 2, 4, generator=gen).to(torch.bfloat16),
        cu_seqlens=cu,
        final_state=torch.randn(len(lengths), 2, 4, 3, generator=gen),
        conv_state=torch.randn(len(lengths), 6, 3, generator=gen).to(torch.bfloat16),
    )


def test_gdn_first_mismatch_positions_and_chunk_boundary() -> None:
    ref = _gdn(0, (10, 7, 9))
    out = ref.output.clone()
    out[4:] += 1  # sequence 0 diverges at position 4 and stays diverged
    out[10 + 0] += 0  # sequence 1 equal until its own tokens are perturbed below
    out[10:17] = ref.output[10:17]
    state = ref.final_state.clone()
    state[2, 1, 0, 0] = torch.nextafter(state[2, 1, 0, 0], torch.tensor(9.0))
    cand = GDNLayerCapture(
        output=out, cu_seqlens=ref.cu_seqlens, final_state=state, conv_state=ref.conv_state
    )
    diff = compare_gdn_layer(ref, cand, chunk_size=4)
    assert diff.first_mismatch_positions == (4, None, 0)
    assert diff.diverged_sequences == 2
    assert diff.first_mismatch_on_chunk_boundary == 2
    assert diff.final_state.mismatched_rows == 1 and diff.final_state.max_ulp == 1
    assert diff.conv_state.bitwise


def test_gdn_requires_same_packing() -> None:
    with pytest.raises(ValueError, match="same sequences"):
        compare_gdn_layer(_gdn(0, (4, 4)), _gdn(0, (3, 5)))
    with pytest.raises(ValueError, match="cu_seqlens"):
        GDNLayerCapture(output=torch.zeros(3, 1), cu_seqlens=torch.tensor([0, 2]))
