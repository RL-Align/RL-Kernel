# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
from dataclasses import replace

import pytest
import torch

from rl_engine.contracts.operators.moe_routing import MoERoutingContract
from rl_engine.ops.moe.route_replay import RouteRecord
from rl_engine.validation.ablation.router_r3 import RouterLayerInput, run_router_r3_ablation
from tools.validation.operators.check_router_r3_ablation import QWEN4, _synthetic_inputs, main


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                torch.version.cuda is None or not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_synthetic_cases_isolate_each_perturbation(device):
    inputs = _synthetic_inputs(torch.device(device))
    cases = {case.name: case for case in run_router_r3_ablation(inputs[::-1], QWEN4)}
    for name, first in (
        ("native_fp32", None),
        ("r3_on", 1),
        ("bf16_logits_roundtrip", 2),
        ("higher_expert_id_on_ties", 3),
    ):
        case = cases[name]
        assert case.first_expert_set_mismatch_layer_vs_native == first
        assert [x.layer for x in case.layers] == [0, 1, 2, 3]
        assert [x.expert_set_mismatches_vs_native for x in case.layers] == [
            int(layer == first) for layer in range(4)
        ]
        assert [x.expert_set_mismatch_rate_vs_native for x in case.layers] == [
            0.25 if layer == first else 0.0 for layer in range(4)
        ]
    assert cases["native_fp32"].first_expert_set_mismatch_layer_vs_rollout == 1
    r3 = cases["r3_on"]
    assert r3.first_expert_set_mismatch_layer_vs_rollout is None
    assert all(x.route_hash == x.rollout_hash for x in r3.layers)
    assert all(x.expert_set_mismatch_rate_vs_rollout == 0.0 for x in r3.layers)


def _one_sequence(logits, ids):
    tokens = logits.shape[0]
    seq_ids = torch.tensor([42])
    cu = torch.tensor([0, tokens])
    pos = torch.arange(tokens)
    record = RouteRecord(8, ids, cu.clone(), seq_ids.clone(), pos.clone())
    return RouterLayerInput(logits, seq_ids, cu, pos, record)


def test_slot_order_change_is_not_an_expert_set_mismatch():
    entry = _one_sequence(
        torch.tensor([[1.0, 1.0, 0.0]]), torch.tensor([[1, 0]], dtype=torch.int32)
    )
    baseline, r3, _, high = run_router_r3_ablation([entry], MoERoutingContract(3, 2))
    for case in (r3, high):
        assert case.first_expert_set_mismatch_layer_vs_native is None
        (layer,) = case.layers
        assert layer.expert_set_mismatches_vs_native == 0
        assert layer.ordered_id_mismatches_vs_native == 1
        assert layer.route_hash == baseline.layers[0].route_hash


def test_zero_token_layer_does_not_report_an_observed_zero_rate():
    entry = _one_sequence(torch.empty(0, 3), torch.empty(0, 2, dtype=torch.int32))
    for case in run_router_r3_ablation([entry], MoERoutingContract(3, 2)):
        assert case.layers[0].tokens == 0
        assert case.layers[0].expert_set_mismatch_rate_vs_native is None
        assert case.layers[0].expert_set_mismatch_rate_vs_rollout is None


def test_invalid_layer_identity_and_misaligned_rollout_are_rejected():
    entry = _synthetic_inputs(torch.device("cpu"))[0]
    with pytest.raises(ValueError, match="unique layer IDs"):
        run_router_r3_ablation([entry, entry], QWEN4)
    with pytest.raises(ValueError, match="token_positions"):
        run_router_r3_ablation([replace(entry, token_positions=entry.token_positions + 1)], QWEN4)


def test_cli_scopes_the_json_to_the_synthetic_router(capsys):
    main(["--device", "cpu"])
    report = json.loads(capsys.readouterr().out)
    assert report["scope"] == "synthetic_router_only"
    assert report["backend"] == "pytorch_reference"
    assert (report["num_experts"], report["top_k"]) == (256, 8)
    assert len(report["cases"]) == 4
    assert {"shared_expert_gate", "selected_token_logprobs"} <= set(report["not_exercised"])
