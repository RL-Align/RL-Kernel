# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 router contract: pinned-config parsing, fail-closed validation, provenance (CPU)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.operators.k31_router import (
    PROFILE,
    TIE_RULE,
    K31RouterContract,
    kimi_k31_router_contract,
)

# The router fields of moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16.
PINNED = {
    "num_experts": 896,
    "num_experts_per_token": 16,
    "hidden_size": 7168,
    "routed_scaling_factor": 1.0,
    "moe_renormalize": True,
    "moe_router_activation_func": "sigmoid",
    "topk_method": "noaux_tc",
    "num_expert_group": 1,
    "topk_group": 1,
}


def test_pinned_config_builds_the_contract():
    c = kimi_k31_router_contract(PINNED)
    assert c == K31RouterContract()
    assert (c.num_experts, c.top_k, c.hidden_size) == (896, 16, 7168)
    assert c.profile == PROFILE == "k31-router-sigmoid-top16-v1"


@pytest.mark.parametrize(
    "field,value",
    [
        ("num_experts", 897),
        ("num_experts", 256),
        ("num_experts_per_token", 8),
        ("hidden_size", 7164),
        ("routed_scaling_factor", 0.0),
        ("routed_scaling_factor", float("nan")),
        ("routed_scaling_factor", float("inf")),
        ("moe_renormalize", False),
        ("moe_router_activation_func", "softmax"),
        ("topk_method", "greedy"),
        ("num_expert_group", 8),
        ("topk_group", 4),
    ],
)
def test_config_fails_closed(field, value):
    with pytest.raises(ValueError):
        kimi_k31_router_contract({**PINNED, field: value})


def test_missing_field_fails_closed():
    cfg = dict(PINNED)
    del cfg["topk_method"]
    with pytest.raises(ValueError, match="topk_method"):
        kimi_k31_router_contract(cfg)


def test_profile_must_match():
    with pytest.raises(ValueError):
        K31RouterContract(profile="other")


def _gate(seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return (
        (torch.randn(896, 7168, generator=g) * 0.02).to(dtype),
        torch.randn(896, generator=g) * 1e-2,
    )


def test_validate_gate_rejects_bad_tensors():
    c = K31RouterContract()
    w, b = _gate()
    c.validate_gate(w, b)
    c.validate_gate(w.bfloat16(), b)
    with pytest.raises(ValueError):
        c.validate_gate(w[:, :7160], b)
    with pytest.raises(ValueError):
        c.validate_gate(w.half(), b)
    with pytest.raises(ValueError):
        c.validate_gate(w, b[:-1])
    with pytest.raises(ValueError):
        c.validate_gate(w, b.long())
    with pytest.raises(ValueError, match="frozen"):
        c.validate_gate(w.requires_grad_(True), b)


def test_provenance_records_profile_tie_rule_and_hashes():
    c = K31RouterContract()
    w, b = _gate()
    p = c.provenance(w, b)
    assert p["profile"] == PROFILE and p["tie_rule"] == TIE_RULE
    assert p == c.provenance(w.clone(), b.clone())
    w2 = w.clone()
    w2[3, 5] = torch.nextafter(w2[3, 5], torch.tensor(1.0))
    b2 = b.clone()
    b2[7] += 1e-3
    assert c.provenance(w2, b)["weight"]["sha256"] != p["weight"]["sha256"]
    assert c.provenance(w2, b)["bias"]["sha256"] == p["bias"]["sha256"]
    assert c.provenance(w, b2)["bias"]["sha256"] != p["bias"]["sha256"]
    assert p["weight"]["dtype"] == "float32" and p["weight"]["shape"] == [896, 7168]


def test_trace_reuses_expert_trace():
    c = K31RouterContract()
    w, b = _gate()
    ids = torch.arange(16, dtype=torch.int32)[None]
    weights = torch.full((1, 16), 1 / 16)
    t = c.trace(w, b, ids, weights)
    assert t.numeric_profile == PROFILE
    assert t.notes["weight_sha256"] == c.provenance(w, b)["weight"]["sha256"]
    assert [r.name for r in t.records] == ["router_expert_ids", "router_weights"]
