# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU checks of the Qwen3-Next ablation bench: rows, environments, forcing and analysis."""

from types import SimpleNamespace

import pytest
import torch

from benchmarks.models.qwen3_next import ablation_bench_cases as cases


def certified_identity():
    return {
        "scheduler_profile_certificate": {"path": "/x/result.json", "sha256": "0" * 64},
        "provider_config": {"profile": "p", "sources": {"a": "b"}},
    }


def test_rows_are_a0_or_one_known_ablation_each():
    assert cases.parse_rows("A0,A2,A11") == ["A0", "A2", "A11"]
    for bad in ("A0,A0", "A2,A2,A3", "B1", "A2,A3,"):
        with pytest.raises(ValueError):
            cases.parse_rows(bad)


def test_row_identity_derives_a_qualification_twin_without_touching_the_original():
    identity = certified_identity()
    assert cases.row_identity(identity, "A0") is identity
    derived = cases.row_identity(identity, "A7")
    assert "scheduler_profile_certificate" not in derived
    assert derived["provider_config"] == {**identity["provider_config"], "ablation": "A7"}
    assert "ablation" not in identity["provider_config"]
    with pytest.raises(ValueError, match="strict identity"):
        cases.row_identity(derived, "A2")
    uncertified = dict(identity)
    uncertified.pop("scheduler_profile_certificate")
    with pytest.raises(ValueError, match="certified"):
        cases.row_identity(uncertified, "A0")


def test_row_environment_keeps_a0_certified_and_ablations_in_qualification():
    base = {"VLLM_BATCH_INVARIANT": "1", "QWEN_SHARED_PROFILE_RESULT": "/x", "OTHER": "1"}
    assert cases.row_environment(base, "A0") == base
    ablated = cases.row_environment(base, "A1")
    assert ablated == {"VLLM_BATCH_INVARIANT": "0", "OTHER": "1"}
    with pytest.raises(ValueError, match="certified"):
        cases.row_environment(ablated, "A0")


def test_sampling_budget_stays_inside_the_strict_sequence_limit():
    assert cases.sampling_budget(240) == 800
    with pytest.raises(ValueError):
        cases.sampling_budget(1040)


def test_forcing_returns_exactly_the_given_token_each_step():
    from rl_engine.integrations.engines.rollout.vllm.qwen3_next_forced_logprobs import (
        ForceResponseTokens,
    )

    params = SimpleNamespace(extra_args={"forced_response": {"sample": 0, "tokens": [5, 9]}})
    force = ForceResponseTokens.new_req_logits_processor(None, params)
    logits = torch.zeros(16)
    first = force([], logits)
    assert first[5] == 0 and torch.isinf(first).sum() == 15
    assert force([5], logits).argmax() == 9
    with pytest.raises(ValueError, match="exceeded"):
        force([5, 9], logits)
    with pytest.raises(ValueError, match="carry"):
        ForceResponseTokens.new_req_logits_processor(None, SimpleNamespace(extra_args={}))


def _timing(scale):
    return {
        "time-rollout": {
            "shapes": {"p512-b1-r512": {"total_values_s": [10 * scale], "prefill_values_s": [1]}}
        },
        "time-replay": {"shapes": {"long": {"p512-b4": {"values_s": [2 * scale, 4 * scale]}}}},
        "time-train": {
            "shapes": {"p512-b4": {"step_values_s": [30 * scale], "optimizer_values_s": [10]}}
        },
    }


def test_analysis_pairs_each_row_with_itself_and_with_a0():
    reference = [[-0.5, -1.0], [-0.25]]
    shifted = [[-0.5, -1.5], [-0.25]]
    records = {
        "A0/gsm8k-rollout": {"logprobs": reference},
        "A0/gsm8k-replay": {"logprobs": reference},
        "A2/gsm8k-rollout": {"logprobs": reference},
        "A2/gsm8k-replay": {"logprobs": shifted},
        "A3/gsm8k-rollout": {"error": "exit 3"},
    }
    for row, scale in (("A0", 1.0), ("A2", 0.5)):
        for step, value in _timing(scale).items():
            records[f"{row}/{step}"] = value
    tokens = {"responses": [[1, 2], [3]], "finish_reasons": ["stop", "length"]}
    report = cases.analyze(records, tokens)
    assert report["errors"] == {"A3/gsm8k-rollout": "exit 3"}
    assert report["gsm8k_inputs"] == {
        "sequences": 2,
        "response_tokens": 3,
        "finish_reasons": {"length": 1, "stop": 1},
    }
    a0, a2 = report["results"]["A0"], report["results"]["A2"]
    assert a0["gsm8k"]["rollout_vs_replay"]["bitwise_equal_fraction"] == 1.0
    assert set(a0["gsm8k"]) == {"rollout_vs_replay"}
    assert a2["gsm8k"]["rollout_vs_replay"]["bitwise_equal_fraction"] == pytest.approx(2 / 3)
    assert a2["gsm8k"]["rollout_vs_strict_rollout"]["bitwise_equal_fraction"] == 1.0
    assert a2["timing"]["train"]["p512-b4"]["forward_backward_s"] == 5.0
    assert a2["timing_vs_strict"] == {
        "replay_s/long/p512-b4": 0.5,
        "rollout_total_s/p512-b1-r512": 0.5,
        "train_forward_backward_s/p512-b4": 0.25,
    }
    assert report["results"]["A3"]["gsm8k"] == {}


def test_replay_timing_builds_one_actor_per_workload(monkeypatch, tmp_path):
    # Megatron's parallel state is process-global, so a second actor in the same process
    # fails ("data parallel group is already initialized"): each workload gets its own spawn.
    bench = pytest.importorskip("benchmarks.models.qwen3_next.qwen3_next_ablation_bench")
    import json

    import torch.multiprocessing as mp

    spawned = []

    def spawn(fn, args, nprocs, join):
        step, _manifest, _row, _payload, staging, workload = args
        spawned.append((step, workload))
        (tmp_path / staging).joinpath("rank-0.json").write_text(json.dumps({workload: 1}))

    monkeypatch.setattr(mp, "spawn", spawn)
    # A preempted attempt's rank directory must not block the next one.
    (tmp_path / "A2-time-replay-long-ranks").mkdir()
    result = bench.actor_worker("time-replay", {}, "A2", 1, tmp_path / "A2-time-replay.json")
    assert spawned == [("time-replay", "certified"), ("time-replay", "long")]
    assert result["shapes"] == {"certified": {"certified": 1}, "long": {"long": 1}}
