# SPDX-License-Identifier: Apache-2.0
"""Same-version zero-mismatch gate of the strict arm (task 18): pilot, round-1, synthetic stats."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.areal.experiments.outcome import consistency_gate as G
from rl_engine.integrations.orchestrators.areal.experiments.outcome.capture import read_stats

pytestmark = pytest.mark.unit

ROUND1 = Path(__file__).parent / "fixtures" / "round1"
PILOT = Path(__file__).parent / "fixtures" / "pilot_a_seed3"
PREFIX = G.PREFIX
# A complete strict row: every gate counter measured, nothing wrong.
COMPLETE = {
    "n_same_version_tokens": 10.0,
    "same_version_mismatch_tokens": 0.0,
    "nonfinite_tokens": 0.0,
    "n_mixed_seq_same_version_tokens": 4.0,
    "mixed_seq_same_version_mismatch_tokens": 0.0,
    "same_version_logp_abs_diff/max": 0.0,
}


def _rows(*per_update: dict) -> list[dict]:
    return [
        {"global_step": i, "index": 0, "stats": {PREFIX + k: v for k, v in counts.items()}}
        for i, counts in enumerate(per_update)
    ]


def _complete(**changes) -> dict:
    return {**COMPLETE, **changes}


def _run_dir(tmp_path: Path, name: str, arm: dict | None = None, root: Path = ROUND1) -> Path:
    run = tmp_path / name
    (run / "launch").mkdir(parents=True)
    shutil.copy(root / name / "stats.jsonl", run / "launch" / "stats.jsonl")
    if arm is not None:
        (run / "arm.json").write_text(json.dumps(arm))
    return run


def test_pilot_strict_run_passes():
    result = G.evaluate(read_stats(PILOT / "pilot_a-B1-s3" / "stats.jsonl"))
    assert result["verdict"] == "PASS", result["problems"]
    assert result["updates"] == 10 and result["incomplete_evidence"] == {}
    assert result["same_version_mismatch"] == 0 and result["same_version_tokens"] > 0
    assert result["mixed_seq_same_version_tokens"] > 0  # the mixed population is there
    assert result["mixed_seq_same_version_mismatch"] == 0
    assert result["nonfinite_tokens"] == 0 and result["same_version_abs_diff_max"] == 0
    assert result["stale_mismatch"] > 0  # policy lag is not numerical error


def test_pilot_native_run_is_observed_and_fails_strict():
    rows = read_stats(PILOT / "pilot_a-B0-s3" / "stats.jsonl")
    observed = G.evaluate(rows, expect="observe")
    assert observed["verdict"] == "OBSERVED" and observed["incomplete_evidence"] == {}
    strict = G.evaluate(rows)
    assert strict["verdict"] == "FAIL" and strict["first_mismatch_update"] == 1


@pytest.mark.parametrize("name", ["S3-sync-rlk-round1", "Y2-async-rlk-round1"])
def test_round1_stats_predate_the_gate_counters_and_fail_strict(name):
    """The round-1 strict runs have zero same-version mismatches but no non-finite,
    mixed-sequence or maximum |delta logp| counters: not measured is not zero."""

    result = G.evaluate(read_stats(ROUND1 / name / "stats.jsonl"))
    assert result["verdict"] == "FAIL"
    assert result["same_version_mismatch"] == 0 and result["same_version_tokens"] > 0
    problems = " | ".join(result["problems"])
    for counter in ("nonfinite_tokens", "mixed_seq_same_version_tokens",
                    "mixed_seq_same_version_mismatch", "same_version_abs_diff_max"):  # fmt: skip
        assert f"{counter} not measured" in problems, problems
    # the maximum is needed only on updates with same-version tokens
    missing_max = result["incomplete_evidence"]["same_version_abs_diff_max"]["missing"]
    assert len(missing_max) == result["updates_with_same_version_tokens"]


# Removing one counter from a passing pilot row (update 2 of B1 seed 3: same-version tokens,
# mixed-version sequences, zero mismatches) leaves it unmeasured, never zero.
@pytest.mark.parametrize(
    "key, name",
    [
        ("nonfinite_tokens", "nonfinite_tokens"),
        ("n_mixed_seq_same_version_tokens", "mixed_seq_same_version_tokens"),
        ("mixed_seq_same_version_mismatch_tokens", "mixed_seq_same_version_mismatch"),
        ("same_version_logp_abs_diff/max", "same_version_abs_diff_max"),
    ],
)
def test_strict_gate_fails_when_a_counter_is_removed(key, name):
    rows = read_stats(PILOT / "pilot_a-B1-s3" / "stats.jsonl")
    assert rows[1]["stats"][PREFIX + "n_mixed_seq_same_version_tokens"] > 0
    del rows[1]["stats"][PREFIX + key]
    result = G.evaluate(rows)
    assert result["verdict"] == "FAIL"
    assert result["incomplete_evidence"] == {name: {"missing": [2]}}
    assert f"{name} not measured on 1 updates: [2]" in result["problems"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "0", None, True])
@pytest.mark.parametrize(
    "key, name",
    [
        ("nonfinite_tokens", "nonfinite_tokens"),
        ("mixed_seq_same_version_mismatch_tokens", "mixed_seq_same_version_mismatch"),
        ("same_version_logp_abs_diff/max", "same_version_abs_diff_max"),
    ],
)
def test_strict_gate_fails_on_a_non_finite_counter(key, name, value):
    rows = read_stats(PILOT / "pilot_a-B1-s3" / "stats.jsonl")
    rows[1]["stats"][PREFIX + key] = value
    result = G.evaluate(rows)
    assert result["verdict"] == "FAIL"
    assert result["incomplete_evidence"] == {name: {"invalid": [2]}}
    assert f"{name} not a finite number on 1 updates: [2]" in result["problems"]


def test_conditional_counters_are_needed_only_for_their_population():
    """A maximum over no same-version tokens and a mismatch count over no mixed-version
    sequences need not be logged; the populations themselves must be."""

    rows = read_stats(PILOT / "pilot_a-B1-s3" / "stats.jsonl")
    no_mixed = rows[0]["stats"]  # update 1: no mixed-version sequences
    assert no_mixed[PREFIX + "n_mixed_seq_same_version_tokens"] == 0
    del no_mixed[PREFIX + "mixed_seq_same_version_mismatch_tokens"]
    lag1 = copy.deepcopy(rows[1])  # an all-lag-1 update, built from update 2
    lag1["global_step"] = 10
    lag1["stats"][PREFIX + "n_same_version_tokens"] = 0.0
    lag1["stats"][PREFIX + "n_mixed_seq_same_version_tokens"] = 0.0
    del lag1["stats"][PREFIX + "same_version_logp_abs_diff/max"]
    result = G.evaluate([*rows, lag1])
    assert result["verdict"] == "PASS", result["problems"]
    assert result["updates_with_same_version_tokens"] == 10


def test_observe_reports_incomplete_evidence_without_failing():
    rows = read_stats(ROUND1 / "Y3-async-native-fused" / "stats.jsonl")
    observed = G.evaluate(rows, expect="observe")
    assert observed["verdict"] == "OBSERVED" and observed["problems"] == []
    assert set(observed["incomplete_evidence"]) == set(G.GATE_EVIDENCE)


def test_round1_native_fails_the_strict_gate_and_is_observed_otherwise():
    rows = read_stats(ROUND1 / "Y3-async-native-fused" / "stats.jsonl")
    strict = G.evaluate(rows, expect="strict")
    assert strict["verdict"] == "FAIL"
    assert strict["first_mismatch_update"] == 1
    assert strict["same_version_mismatch_rate"] > 0.5  # RFC #872: > 60 % of same-version tokens
    observed = G.evaluate(rows, expect="observe")
    assert observed["verdict"] == "OBSERVED" and observed["problems"] == []
    assert observed["same_version_mismatch"] == strict["same_version_mismatch"]


def test_gate_run_reads_the_run_layout_and_arm(tmp_path):
    run = _run_dir(tmp_path, "pilot_a-B1-s3", {"numerics": "strict"}, root=PILOT)
    assert G.main([str(run)]) == 0
    saved = json.loads((run / "consistency.json").read_text())
    assert saved["verdict"] == "PASS" and saved["expect"] == "strict"
    assert saved["run_id"] == "pilot_a-B1-s3"

    native = _run_dir(tmp_path, "Y3-async-native-fused", {"numerics": "native"})
    assert G.main([str(native)]) == 0  # observe: reports, never fails
    assert G.main([str(native), "--expect", "strict"]) == 1


def test_first_rows_gates_the_start_of_a_run(tmp_path):
    native = _run_dir(tmp_path, "Y3-async-native-fused")
    early = G.gate_run(native, expect="strict", first_rows=1)
    assert early["verdict"] == "FAIL" and early["updates"] == 1
    strict = _run_dir(tmp_path, "pilot_a-B1-s3", root=PILOT)
    first = G.gate_run(strict, first_rows=1)
    assert first["verdict"] == "PASS" and first["updates"] == 1


@pytest.mark.parametrize(
    "rows, problem",
    [
        (
            _rows(_complete(n_same_version_tokens=0.0, n_mixed_seq_same_version_tokens=0.0)),
            "vacuous",
        ),
        (_rows({"n_valid_tokens": 5.0}), "without consistency counts"),
        ([], "no stats rows"),
        (
            _rows(_complete(mixed_seq_same_version_mismatch_tokens=1.0)),
            "mixed_seq_same_version_mismatch = 1",
        ),  # fmt: skip
        (_rows(_complete(nonfinite_tokens=2.0)), "nonfinite_tokens = 2"),
        (_rows(_complete(**{"same_version_logp_abs_diff/max": 1e-6})), "max |delta logp|"),
    ],
)
def test_strict_gate_failures(rows, problem):
    result = G.evaluate(rows)
    assert result["verdict"] == "FAIL"
    assert any(problem in p for p in result["problems"]), result["problems"]


def test_complete_synthetic_row_passes():
    assert G.evaluate(_rows(_complete()))["verdict"] == "PASS"


def test_nonfinite_count_string_is_unmeasured():
    rows = _rows({"n_same_version_tokens": "nan", "same_version_mismatch_tokens": 0.0})
    assert G.evaluate(rows)["unmeasured_updates"] == [1]


def test_readback_fallback_fails_strict(tmp_path):
    readback = tmp_path / "rb"
    readback.mkdir()
    (readback / "megatron-train-1.json").write_text(
        json.dumps({"framework": "megatron", "target": "train", "fallbacks": []})
    )
    (readback / "vllm-rollout-2.json").write_text(
        json.dumps({"framework": "vllm", "target": "rollout",
                    "fallbacks": [{"module": "attention", "reason": "unsupported"}]})
    )  # fmt: skip
    (readback / "cuda-rope-train-3.json").write_text(
        json.dumps({"module": "rope", "role": "train", "backend_id": "rlkernel.rope"})
    )
    summary = G.readback_summary(readback)
    assert summary["files"] == 3
    assert summary["frameworks"] == {"megatron-train": 1, "vllm-rollout": 1}
    assert summary["rope_roles"] == ["train"]
    result = G.evaluate(_rows(_complete()), readback=summary)
    assert result["verdict"] == "FAIL"
    assert result["problems"] == [f"readback fallbacks: {summary['fallbacks']}"]


def test_unknown_expectation_is_rejected():
    with pytest.raises(ValueError, match="expect"):
        G.evaluate([], expect="relaxed")
