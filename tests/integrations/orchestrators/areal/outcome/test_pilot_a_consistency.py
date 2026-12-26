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


# The readback summary every pilot B1 run recorded: 4 Megatron training and 7 vLLM rollout
# framework readbacks, and a RoPE marker per side; no fallback, nothing unreadable.
READBACK = {
    "files": 19,
    "frameworks": {"megatron-training": 4, "vllm-rollout": 7},
    "rope_roles": ["rollout", "training"],
    "fallbacks": [],
    "unreadable": [],
}
FRAMEWORK = {"training": "megatron", "rollout": "vllm"}


def _eval(rows: list[dict], **kwargs) -> dict:
    """The gate with complete readback evidence, to test the stats on their own."""

    return G.evaluate(rows, **{"readback": READBACK, **kwargs})


def _write_readbacks(
    directory: Path, sides=("training", "rollout"), rope=("training", "rollout"), fallbacks=()
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for pid, side in enumerate(sides, 1):
        payload = {"framework": FRAMEWORK[side], "target": side, "fallbacks": list(fallbacks)}
        (directory / f"{FRAMEWORK[side]}-{side}-{pid}.json").write_text(json.dumps(payload))
    for pid, role in enumerate(rope, 11):
        marker = {"module": "rope", "role": role, "backend_id": "rlkernel.rope"}
        (directory / f"cuda-rope-{role}-{pid}.json").write_text(json.dumps(marker))


def _run_dir(tmp_path: Path, name: str, arm: dict | None = None, root: Path = ROUND1) -> Path:
    run = tmp_path / name
    (run / "launch").mkdir(parents=True)
    shutil.copy(root / name / "stats.jsonl", run / "launch" / "stats.jsonl")
    if arm is not None:
        (run / "arm.json").write_text(json.dumps(arm))
    return run


def test_pilot_strict_run_passes():
    result = _eval(read_stats(PILOT / "pilot_a-B1-s3" / "stats.jsonl"))
    assert result["verdict"] == "PASS", result["problems"]
    assert result["updates"] == 10 and result["incomplete_evidence"] == {}
    assert result["same_version_mismatch"] == 0 and result["same_version_tokens"] > 0
    assert result["mixed_seq_same_version_tokens"] > 0  # the mixed population is there
    assert result["mixed_seq_same_version_mismatch"] == 0
    assert result["nonfinite_tokens"] == 0 and result["same_version_abs_diff_max"] == 0
    assert result["stale_mismatch"] > 0  # policy lag is not numerical error


def test_pilot_native_run_is_observed_and_fails_strict():
    rows = read_stats(PILOT / "pilot_a-B0-s3" / "stats.jsonl")
    observed = _eval(rows, expect="observe")
    assert observed["verdict"] == "OBSERVED" and observed["incomplete_evidence"] == {}
    strict = _eval(rows)
    assert strict["verdict"] == "FAIL" and strict["first_mismatch_update"] == 1


@pytest.mark.parametrize("name", ["S3-sync-rlk-round1", "Y2-async-rlk-round1"])
def test_round1_stats_predate_the_gate_counters_and_fail_strict(name):
    """The round-1 strict runs have zero same-version mismatches but no non-finite,
    mixed-sequence or maximum |delta logp| counters: not measured is not zero."""

    result = _eval(read_stats(ROUND1 / name / "stats.jsonl"))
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
    result = _eval(rows)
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
    result = _eval(rows)
    assert result["verdict"] == "FAIL"
    assert result["incomplete_evidence"] == {name: {"invalid": [2]}}
    assert f"{name} not a finite non-negative number on 1 updates: [2]" in result["problems"]


@pytest.mark.parametrize(
    "key, name",
    [
        ("mixed_seq_same_version_mismatch_tokens", "mixed_seq_same_version_mismatch"),
        ("nonfinite_tokens", "nonfinite_tokens"),
        ("same_version_logp_abs_diff/max", "same_version_abs_diff_max"),
    ],
)
def test_negative_gate_counter_is_invalid_and_cannot_cancel_a_positive_one(key, name):
    """A count or a maximum |delta logp| cannot be negative. Summed (or maximised) with a
    positive one it would hide it: -1 and +1 total 0, max(-0.5, 0.25) is still positive but
    max(-0.5, 0) reads 0."""

    positive = 0.0 if name == "same_version_abs_diff_max" else 1.0
    rows = _rows(_complete(**{key: -1.0}), _complete(**{key: positive}))
    result = _eval(rows)
    assert result["verdict"] == "FAIL"
    assert result["incomplete_evidence"] == {name: {"invalid": [1]}}
    assert f"{name} not a finite non-negative number on 1 updates: [1]" in result["problems"]
    observed = _eval(rows, expect="observe")
    assert observed["verdict"] == "OBSERVED" and observed["problems"] == []
    assert observed["incomplete_evidence"] == {name: {"invalid": [1]}}


@pytest.mark.parametrize("key", ["same_version_mismatch_tokens", "n_same_version_tokens"])
def test_negative_required_count_leaves_the_update_unmeasured(key):
    """A negative same-version mismatch count in one update and a positive one in another used
    to total 0 and pass."""

    rows = _rows(_complete(**{key: -1.0}), _complete(same_version_mismatch_tokens=1.0))
    result = _eval(rows)
    assert result["verdict"] == "FAIL"
    assert result["unmeasured_updates"] == [1]
    assert "updates without valid consistency counts: [1]" in result["problems"]
    assert result["same_version_mismatch"] == 1.0  # the positive one is no longer cancelled
    observed = _eval(rows, expect="observe")
    assert observed["verdict"] == "OBSERVED" and observed["unmeasured_updates"] == [1]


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
    result = _eval([*rows, lag1])
    assert result["verdict"] == "PASS", result["problems"]
    assert result["updates_with_same_version_tokens"] == 10


def test_observe_reports_incomplete_evidence_without_failing():
    rows = read_stats(ROUND1 / "Y3-async-native-fused" / "stats.jsonl")
    observed = _eval(rows, expect="observe")
    assert observed["verdict"] == "OBSERVED" and observed["problems"] == []
    assert set(observed["incomplete_evidence"]) == set(G.GATE_EVIDENCE)


def test_round1_native_fails_the_strict_gate_and_is_observed_otherwise():
    rows = read_stats(ROUND1 / "Y3-async-native-fused" / "stats.jsonl")
    strict = _eval(rows, expect="strict")
    assert strict["verdict"] == "FAIL"
    assert strict["first_mismatch_update"] == 1
    assert strict["same_version_mismatch_rate"] > 0.5  # RFC #872: > 60 % of same-version tokens
    observed = _eval(rows, expect="observe")
    assert observed["verdict"] == "OBSERVED" and observed["problems"] == []
    assert observed["same_version_mismatch"] == strict["same_version_mismatch"]


def test_gate_run_reads_the_run_layout_and_arm(tmp_path):
    run = _run_dir(tmp_path, "pilot_a-B1-s3", {"numerics": "strict"}, root=PILOT)
    _write_readbacks(run / "launch" / "readback")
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
    # While the run is going no worker has exited: the readbacks are pending, not missing.
    strict = _run_dir(tmp_path, "pilot_a-B1-s3", root=PILOT)
    first = G.gate_run(strict, first_rows=1)
    assert first["verdict"] == "PASS" and first["updates"] == 1
    assert first["readback_required"] is False and first["readback"]["files"] == 0


@pytest.mark.parametrize(
    "rows, problem",
    [
        (
            _rows(_complete(n_same_version_tokens=0.0, n_mixed_seq_same_version_tokens=0.0)),
            "vacuous",
        ),
        (_rows({"n_valid_tokens": 5.0}), "without valid consistency counts"),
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
    result = _eval(rows)
    assert result["verdict"] == "FAIL"
    assert any(problem in p for p in result["problems"]), result["problems"]


def test_complete_synthetic_row_passes():
    assert _eval(_rows(_complete()))["verdict"] == "PASS"


def test_nonfinite_count_string_is_unmeasured():
    rows = _rows({"n_same_version_tokens": "nan", "same_version_mismatch_tokens": 0.0})
    assert _eval(rows)["unmeasured_updates"] == [1]


def test_readback_summary_counts_sides_and_fallbacks(tmp_path):
    readback = tmp_path / "rb"
    _write_readbacks(readback, fallbacks=[{"module": "attention", "reason": "unsupported"}])
    summary = G.readback_summary(readback)
    assert summary["files"] == 4 and summary["unreadable"] == []
    assert summary["frameworks"] == {"megatron-training": 1, "vllm-rollout": 1}
    assert summary["rope_roles"] == ["rollout", "training"]
    assert G.readback_sides(summary) == {
        "training": {"framework_files": 1, "rope": True},
        "rollout": {"framework_files": 1, "rope": True},
    }
    result = G.evaluate(_rows(_complete()), readback=summary)
    assert result["verdict"] == "FAIL"
    assert result["problems"] == [f"readback fallbacks: {summary['fallbacks']}"]


def test_complete_readbacks_pass(tmp_path):
    _write_readbacks(tmp_path / "rb")
    result = G.evaluate(_rows(_complete()), readback=G.readback_summary(tmp_path / "rb"))
    assert result["verdict"] == "PASS", result["problems"]


@pytest.mark.parametrize(
    "sides, rope, missing",
    [
        ((), (), ["training framework", "training RoPE", "rollout framework", "rollout RoPE"]),
        (("training",), ("training",), ["rollout framework", "rollout RoPE"]),
        (("rollout",), ("rollout",), ["training framework", "training RoPE"]),
        (("training", "rollout"), ("rollout",), ["training RoPE"]),
    ],
)
def test_missing_readback_side_is_not_measured(tmp_path, sides, rope, missing):
    """No readback is not "no fallback": a complete strict run needs both sides' evidence."""

    _write_readbacks(tmp_path / "rb", sides=sides, rope=rope)
    result = G.evaluate(_rows(_complete()), readback=G.readback_summary(tmp_path / "rb"))
    assert result["verdict"] == "FAIL"
    marker = {"framework": "framework readback", "RoPE": "RoPE evidence"}
    expected = [f"readback not measured: no {m.split()[0]} {marker[m.split()[1]]}" for m in missing]
    assert sorted(result["problems"]) == sorted(expected)


def test_no_readback_summary_is_not_measured():
    result = G.evaluate(_rows(_complete()))
    assert result["verdict"] == "FAIL"
    assert result["problems"] == ["readback not measured: no readback summary"]


def test_gate_run_requires_readbacks_for_a_complete_run(tmp_path):
    run = _run_dir(tmp_path, "pilot_a-B1-s3", root=PILOT)
    result = G.gate_run(run)
    assert result["verdict"] == "FAIL" and result["readback_required"] is True
    assert "readback not measured: no training framework readback" in result["problems"]
    assert G.main([str(run), "--expect", "strict"]) == 1


def test_in_run_check_does_not_need_readbacks_but_fails_on_a_fallback(tmp_path):
    run = _run_dir(tmp_path, "pilot_a-B1-s3", root=PILOT)
    readback = run / "launch" / "readback"
    _write_readbacks(readback, sides=("training",), rope=())  # training exited early
    assert G.gate_run(run, first_rows=5)["verdict"] == "PASS"
    assert G.main([str(run), "--expect", "strict", "--first-rows", "5"]) == 0
    # --readback required overrides the in-run default
    assert G.gate_run(run, first_rows=5, require_readback=True)["verdict"] == "FAIL"
    assert (
        G.main([str(run), "--expect", "strict", "--first-rows", "5", "--readback", "required"]) == 1
    )
    _write_readbacks(readback, sides=("rollout",), rope=(),
                     fallbacks=[{"module": "attention", "reason": "unsupported"}])  # fmt: skip
    early = G.gate_run(run, first_rows=5)
    assert early["verdict"] == "FAIL"
    assert early["problems"] == [f"readback fallbacks: {early['readback']['fallbacks']}"]


@pytest.mark.parametrize(
    "name, content, reason",
    [
        ("vllm-rollout-9.json", '{"framework": "vllm", "target": "rollo', "JSONDecodeError"),
        ("vllm-rollout-9.json", "[]", "not a JSON object"),
        ("vllm-rollout-9.json", '{"framework": "vllm", "target": "rollout"}',
         "fallbacks is not a list of objects"),
        ("vllm-rollout-9.json", '{"framework": "vllm", "target": "rollout", "fallbacks": "none"}',
         "fallbacks is not a list of objects"),
        ("vllm-rollout-9.json", '{"target": "rollout", "fallbacks": []}', "no framework or target"),
        ("cuda-rope-x-9.json", '{"module": "rope"}', "RoPE marker without a side"),
    ],
)  # fmt: skip
def test_unreadable_readback_fails_a_complete_check(tmp_path, name, content, reason):
    """A file that cannot be read as a readback is neither evidence nor "no fallback"."""

    run = _run_dir(tmp_path, "pilot_a-B1-s3", root=PILOT)
    readback = run / "launch" / "readback"
    _write_readbacks(readback)  # both sides present, so only the bad file can fail it
    (readback / name).write_text(content)
    summary = G.readback_summary(readback)
    assert summary["unreadable"] == [{"file": name, "reason": reason}]
    assert summary["files"] == 4
    result = G.gate_run(run)
    assert result["verdict"] == "FAIL"
    assert result["problems"] == [
        f"readback files not readable as readbacks: {summary['unreadable']}"
    ]
    # while the run is going a marker can be mid-write: reported, not failed
    early = G.gate_run(run, first_rows=5)
    assert early["verdict"] == "PASS" and early["readback"]["unreadable"] == summary["unreadable"]


def test_unreadable_file_cannot_stand_in_for_a_side(tmp_path):
    readback = tmp_path / "rb"
    _write_readbacks(readback, sides=("training",))
    (readback / "vllm-rollout-9.json").write_text("{not json")
    result = G.evaluate(_rows(_complete()), readback=G.readback_summary(readback))
    assert result["verdict"] == "FAIL"
    assert "readback not measured: no rollout framework readback" in result["problems"]
    assert any("not readable" in p for p in result["problems"])


def test_recorded_readback_summary_rechecks_published_stats(tmp_path):
    """Published results carry no launch/readback/: the recorded consistency.json does."""

    run = _run_dir(tmp_path, "pilot_a-B1-s3", root=PILOT)
    assert G.gate_run(run)["verdict"] == "FAIL"  # no launch/readback
    recorded = run / "consistency.recorded.json"
    legacy = {
        k: v for k, v in READBACK.items() if k != "unreadable"
    }  # recorded before 'unreadable'
    recorded.write_text(json.dumps({"verdict": "PASS", "readback": legacy}))
    result = G.gate_run(run, readback_from=recorded)
    assert result["verdict"] == "PASS", result["problems"]
    assert result["readback_source"] == "recorded summary: consistency.recorded.json"
    assert "cannot be ruled out" in result["readback_note"]
    out = tmp_path / "re.json"
    assert G.main([str(run), "--expect", "strict", "--readback-summary", str(recorded),
                   "--out", str(out)]) == 0  # fmt: skip
    recorded.write_text(json.dumps({"verdict": "PASS", "readback": None}))
    assert G.gate_run(run, readback_from=recorded)["problems"] == [
        "readback not measured: no readback summary"
    ]


def test_unknown_expectation_is_rejected():
    with pytest.raises(ValueError, match="expect"):
        G.evaluate([], expect="relaxed")
