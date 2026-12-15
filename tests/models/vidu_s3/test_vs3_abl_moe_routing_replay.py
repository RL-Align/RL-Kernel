# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row 48 ablation: routing replay (R3) vs recompute (CPU, small shapes)."""

from __future__ import annotations

import argparse

import pytest
import torch

from benchmarks.vidu_s3 import _ablation as A
from benchmarks.vidu_s3 import abl_moe_routing_replay as R
from rl_engine.reference.vidu_s3 import ops

E, K = R.E, R.K


def _logits(t=512, seed=0, scale=2.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(t, E, generator=g) * scale


def test_no_perturbation_changes_nothing():
    logits, bias = _logits(), torch.zeros(E)
    roll = ops.route_from_logits(logits, bias, K)
    res = R.scenario(roll, logits, bias, None)
    for arm in ("recompute", "replay"):
        assert res[arm]["rows_set_flip"] == 0
        assert res[arm]["weights_identical_to_rollout"]


def test_replay_is_immune_to_a_bias_update_recompute_is_not():
    logits = _logits()
    bias = torch.randn(E, generator=torch.Generator().manual_seed(1)) * 0.01
    roll = ops.route_from_logits(logits, bias, K)
    res = R.scenario(roll, logits, bias + 0.05 * torch.rand(E), None)
    assert res["recompute"]["rows_set_flip"] > 0.5
    assert res["replay"]["rows_set_flip"] == 0 and res["replay"]["rows_slot_flip"] == 0
    # replay weights come from the unbiased scores: untouched by the bias
    assert res["replay"]["weights_identical_to_rollout"]


def test_replay_keeps_rollout_ids_under_logit_noise():
    logits, bias = _logits(), torch.zeros(E)
    roll = ops.route_from_logits(logits, bias, K)
    noisy = R.noise_like(logits, 0.1, 3)
    replay = ops.route_replay(noisy, roll.indices)
    assert torch.equal(replay.indices, roll.indices)
    res = R.scenario(roll, noisy, bias, None)
    assert res["recompute"]["rows_set_flip"] > 0 and res["replay"]["rows_set_flip"] == 0
    assert 0 < res["replay"]["weight_l1_mean"] < 0.5


def test_flip_rate_grows_with_noise_and_is_binned_by_margin():
    logits, bias = _logits(2048), torch.zeros(E)
    roll = ops.route_from_logits(logits, bias, K)
    rates = [
        R.scenario(roll, R.noise_like(logits, s, 3), bias, None)["recompute"]["rows_set_flip"]
        for s in (1e-6, 1e-3, 1e-1)
    ]
    assert rates[0] <= rates[1] <= rates[2] and rates[2] > rates[0]
    bins = R.margin_bins(roll, ops.route_from_logits(R.noise_like(logits, 1e-2, 3), bias, K))
    assert sum(b["rows"] for b in bins) == 2048
    tiny = next(b for b in bins if b["bin"] == "(0,1e-06]")
    big = bins[-1]
    if tiny["rows"] and big["rows"]:
        assert tiny["flip_rate"] >= big["flip_rate"]


def test_topk_routing_equals_stable_selection_without_ties():
    logits, bias = _logits(), torch.zeros(E)
    a, b = R.topk_routing(logits, bias, K), ops.route_from_logits(logits, bias, K)
    assert torch.equal(a.indices, b.indices) and torch.equal(a.weights, b.weights)


def test_near_tie_grid_flips_only_when_noise_exceeds_gap():
    grid = R.near_tie_grid(256, "cpu")
    assert grid["gap=0"]["sigma=0.1"] > 0.2
    assert grid["gap=0.01"]["sigma=1e-06"] == 0
    assert grid["gap=0.01"]["sigma=0.1"] > grid["gap=0.01"]["sigma=1e-06"]


def test_expert_bank_output_effect_recompute_vs_replay():
    bank = R.ExpertBank(16, 32, 16, "cpu", seed=3)
    logits = _logits(64)
    bias = torch.zeros(E)
    roll = ops.route_from_logits(logits, bias, K)
    res = R.scenario(roll, R.noise_like(logits, 0.3, 3), bias, bank)
    assert res["replay"]["output_rel_l2"] <= res["recompute"]["output_rel_l2"] + 1e-12
    same = R.scenario(roll, logits, bias, bank)
    assert same["recompute"]["output_rel_l2"] == 0 == same["replay"]["output_rel_l2"]


def test_measure_is_reproducible_and_has_no_path_or_weights():
    args = argparse.Namespace(device="cpu", quick=True)
    a, b = R.measure(args, None), R.measure(args, None)
    assert A.results_digest(a) == A.results_digest(b)
    assert a["real_block1"].startswith("skipped")
    assert a["synthetic"]["strict_vs_torch"].startswith("skipped")
    assert "/" not in A.canonical(a).replace("(0,1e-06]", "")  # no filesystem paths


def test_digest_is_order_independent_and_sensitive():
    assert A.results_digest({"a": 1, "b": [1.5, 2]}) == A.results_digest({"b": [1.5, 2], "a": 1})
    assert A.results_digest({"a": 1}) != A.results_digest({"a": 2})


@pytest.mark.parametrize("bad", [0, 1])
def test_run_requires_two_repeats(bad, tmp_path):
    args = argparse.Namespace(device="cpu", quick=True, repeat=bad, out=str(tmp_path / "o.json"))
    calls = []
    rc = A.run(0, "x", lambda: calls.append(1) or {"v": 1}, args=args, not_claimed=[])
    assert rc == 0 and len(calls) == 2
