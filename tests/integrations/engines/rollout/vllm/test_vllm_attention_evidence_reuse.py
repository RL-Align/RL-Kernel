# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Layers that run the same way share one attention record without losing evidence."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.common import runtime as common_runtime
from rl_engine.integrations.common.runtime import GroupExecution
from rl_engine.integrations.engines.rollout.vllm import operators as vllm_operators
from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
from rl_engine.integrations.engines.rollout.vllm.operators import VllmAttentionOperator
from rl_engine.integrations.engines.rollout.vllm.runtime import _merge_group_calls
from rl_engine.runtime.groups import OperatorGroup
from rl_engine.runtime.plan import IntegrationPlan
from rl_engine.runtime.provenance.dispatch import SettledProvenance

BACKEND = "rlkernel.attention.test_paged"
LAYERS = 4


class Harness:
    """The real operator and integration around a fake paged runtime."""

    def __init__(self, monkeypatch, plan):
        monkeypatch.setattr(vllm_operators, "_require_attention_accelerator", lambda _: "cuda")
        monkeypatch.setattr(vllm_operators, "_vllm_tp_coordinates", lambda: (1, 0, None))
        self.record = {"actual_backend": BACKEND, "fallback": False}
        self.executed = 0
        runtime = SimpleNamespace(forward_paged_with_lse=self._forward)
        bound = SimpleNamespace(bind_accelerator_runtime=lambda _tensor: runtime)
        handle = SimpleNamespace(get=lambda _tensor, *, topology: bound, provenance={})
        self.operator = VllmAttentionOperator(handle=handle, projection_stats=self._stats)
        self.operator.backend_id = BACKEND
        self.integration = VllmIntegration(plan, rl_kernel_operators={"attention": self.operator})
        self.layers = [object() for _ in range(LAYERS)]
        self.kv_cache = torch.zeros(2, 1, 4, 16, dtype=torch.bfloat16)

    def _forward(self, q, k, v, *, out, **kwargs):
        out.copy_(q)
        return SimpleNamespace(out=out, provenance=dict(self.record))

    def _stats(self):
        count = self.executed
        return {
            "bound_projections": {"qkv": 1, "o_proj": 1},
            "executed_projections": {"qkv": count, "o_proj": count},
        }

    def forward(self, tokens=1, decodes=1):
        query = torch.zeros(tokens, 2, 8, dtype=torch.bfloat16)
        metadata = SimpleNamespace(
            block_table=torch.zeros(tokens, 1, dtype=torch.int32),
            query_start_loc=torch.arange(tokens + 1, dtype=torch.int32),
            seq_lens=torch.ones(tokens, dtype=torch.int32),
            num_actual_tokens=tokens,
            num_decodes=decodes,
            max_seq_len=1,
        )
        impl = SimpleNamespace(head_size=8, num_heads=2, num_kv_heads=1, scale=8**-0.5)
        records = []
        for layer in self.layers:
            self.integration.execute(
                "attention",
                lambda *_args: None,
                impl,
                layer,
                query,
                query,
                query,
                self.kv_cache,
                metadata,
            )
            records.append(self.operator.settled_provenance)
            self.executed += 1
        return records

    def attention(self):
        return self.integration.readback()["operators"]["attention"]


PLANS = {
    "cases": lambda: IntegrationPlan.from_case_ids(attention="R/R", ffn="P/P", logp="P/P"),
    "groups": lambda: IntegrationPlan.from_groups("G3"),
}


@pytest.fixture(params=sorted(PLANS))
def harness(request, monkeypatch):
    return Harness(monkeypatch, PLANS[request.param]())


def test_repeated_layers_are_counted_but_read_once(harness, monkeypatch):
    harness.executed = 1
    reads = []
    original = common_runtime.fallback_reasons

    def counted(provenance):
        reads.append(provenance)
        return original(provenance)

    monkeypatch.setattr(common_runtime, "fallback_reasons", counted)
    records = harness.forward()

    # Only the first layer builds the page metadata, so the forward has two records.
    assert records[1] is records[2] is records[3] is not records[0]
    assert len(reads) == 2
    attention = harness.attention()
    assert attention["call_count"] == LAYERS
    projection = attention["provenance"]["execution"]["deterministic_projection"]
    assert projection["executed_projections"] == {"qkv": LAYERS + 1, "o_proj": LAYERS + 1}

    harness.forward(tokens=2)
    execution = harness.attention()["provenance"]["execution"]
    assert harness.attention()["call_count"] == 2 * LAYERS
    assert execution["row_count"] == 2


def test_first_verified_projection_and_new_phase_start_a_new_record(harness):
    records = harness.forward()
    # Layer 1 is the first to see an executed projection, after layer 0 saw none.
    assert records[0] is not records[1]
    verified = [
        record["execution"]["deterministic_projection"]["executed_projections"]["qkv"]
        for record in records[:2]
    ]
    assert verified == [0, 1]

    assert harness.forward(decodes=0)[-1]["phase"] == "prefill"
    assert harness.forward()[-1]["phase"] == "decode"
    observed = harness.attention()["observed_backends"]
    assert {item["phase"] for item in observed} == {"prefill", "decode"}


def test_fallback_in_a_later_layer_is_not_hidden_by_the_shared_record(harness):
    harness.forward()
    harness.record.update(fallback=True, fallback_reason="kernel refused")
    with pytest.raises(RuntimeError, match="fallback|kernel refused"):
        harness.forward()


def test_conflicting_backend_in_a_later_layer_is_not_hidden(harness):
    harness.forward()
    harness.record["core"] = {"actual_backend": "rlkernel.attention.other"}
    if harness.integration.plan.uses_group_routing:
        with pytest.raises(RuntimeError, match="conflicting backend evidence"):
            harness.forward()
    else:
        harness.forward()
        assert harness.attention()["has_ambiguous_execution"] is True


def _event(subpath, *, group=OperatorGroup.G3, calls=1, reused=True, **fields):
    provenance = {"phase": "decode", "actual_backend": BACKEND, "reused": reused}
    return GroupExecution(group, subpath, BACKEND, calls, None, provenance, **fields)


def test_merged_graph_calls_publish_the_same_evidence():
    attention = "attention_core"
    calls = [
        _event(attention, reused=False),
        _event("rope", group=OperatorGroup.G1),
        _event(attention),
        _event("rope", group=OperatorGroup.G1),
        _event(attention),
        _event("o_proj_collective", group=OperatorGroup.G5, calls=0, topology={"tp_world": 1}),
        _event(attention),
    ]
    merged = _merge_group_calls(calls)

    assert [(event.subpath, event.call_count) for event in merged] == [
        (attention, 1),
        ("rope", 2),
        (attention, 3),
        ("o_proj_collective", 0),
    ]
    assert all(isinstance(event.provenance, SettledProvenance) for event in merged)

    readbacks = []
    for events in (calls, merged):
        integration = VllmIntegration(
            IntegrationPlan.from_groups("G1,G2,G3,G5"), rl_kernel_operators={}
        )
        for _replay in range(3):
            for event in events:
                integration.publish_group_execution(event, execution_mode="compiled_cuda_graph")
        readback = integration.readback()
        readbacks.append({key: readback[key] for key in ("groups", "operators", "fallbacks")})
    assert readbacks[0] == readbacks[1]
    assert readbacks[1]["operators"]["attention"]["call_count"] == 12
