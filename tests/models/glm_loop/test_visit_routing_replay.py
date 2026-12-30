# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.models.glm_loop.moe_router import expert_ids, gate_logits, route_weights
from rl_engine.models.glm_loop.visit_routing_replay import slot_experts


def make_inputs():
    """The logits of layer 7 in its slots 7 and 11, and a trace, best expert or last ID first."""
    generator = torch.Generator().manual_seed(25)
    logits = 4 * torch.randn(12, 256, generator=generator)
    logits[:, 1] = logits[:, 0]
    again = logits.clone()
    again[[5, 8]] = logits[[6, 9]]  # only these tokens have other experts on the second visit
    bias = 0.1 * torch.randn(256, generator=generator)
    bias[:2] = 2  # all tokens choose the experts 0 and 1, which tie
    trace = torch.zeros(12, 19, 8, dtype=torch.int16)
    trace[:, 7] = expert_ids(logits, bias)
    trace[:, 11] = expert_ids(again, bias).sort(descending=True).values
    return {7: logits, 11: again}, bias, trace


def test_recorded_order():
    visits, bias, trace = make_inputs()
    for slot, logits in visits.items():
        experts, report = slot_experts(logits, bias, trace, slot)
        assert torch.equal(experts, expert_ids(logits, bias))
        assert (report.mismatch_count, report.compared_count) == (0, 96)


def test_swapped_streams():
    visits, bias, trace = make_inputs()
    trace[:, 7] = trace[:, 11]
    visits[7][9, 100] = torch.nan  # the router puts this expert first
    experts, report = slot_experts(visits[7], bias, trace, 7)
    chosen = expert_ids(visits[7], bias)
    token, place = (experts != chosen).nonzero()[0].tolist()
    assert (token, report.first.tensor_name) == (5, "experts of slot 7")
    assert report.first.to_dict()["coordinate_map"] == {"token": token, "place": place}
    assert report.first.expected_value == chosen[token, place]
    assert report.first.actual_value == experts[token, place]
    assert torch.equal(experts.sort(descending=True).values, trace[:, 7])
    keys = (torch.sigmoid(visits[7]) + bias).gather(1, experts)
    assert torch.equal(keys, keys.sort(descending=True).values)


def test_unrecorded_tokens():
    visits, bias, trace = make_inputs()
    trace[[0, 11]] = -1
    experts, report = slot_experts(visits[7], bias, trace, 7)
    assert torch.equal(experts, expert_ids(visits[7], bias))
    assert (report.mismatch_count, report.compared_count) == (0, 80)
    trace[:] = -1
    unrecorded, report = slot_experts(visits[7], bias, trace, 7)
    assert torch.equal(unrecorded, experts) and report is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_actor_batch():
    """The rollout computes its logits one token at a time, the actor all of them at once."""
    pytest.importorskip("triton")
    generator = torch.Generator().manual_seed(25)
    gate = (0.02 * torch.randn(256, 6144, generator=generator)).bfloat16().cuda()
    bias = 0.01 * torch.randn(256, generator=generator).cuda()
    gate[1] = gate[0]
    bias[:2] = 2  # the experts 0 and 1 tie for every token
    trace = torch.zeros(64, 106, 8, dtype=torch.uint8, device="cuda")
    for slot in (26, 54):
        hidden = torch.randn(64, 6144, generator=generator).bfloat16().cuda()
        logits = torch.cat([gate_logits(token[None], gate) for token in hidden])
        chosen = expert_ids(logits, bias)
        trace[:, slot] = chosen.sort().values
        actor_logits = gate_logits(hidden, gate)
        experts, report = slot_experts(actor_logits, bias, trace, slot)
        assert (report.mismatch_count, report.compared_count) == (0, 512)
        assert torch.equal(route_weights(actor_logits, experts), route_weights(logits, chosen))
