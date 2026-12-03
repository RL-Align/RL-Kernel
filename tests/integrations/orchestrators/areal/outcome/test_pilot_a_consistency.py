# SPDX-License-Identifier: Apache-2.0
"""Same-version zero-mismatch gate of the strict arm (task 18), on round-1 and synthetic stats."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.areal.experiments.outcome import consistency_gate as G
from rl_engine.integrations.orchestrators.areal.experiments.outcome.capture import read_stats

pytestmark = pytest.mark.unit

ROUND1 = Path(__file__).parent / "fixtures" / "round1"
PREFIX = G.PREFIX


def _rows(*per_update: dict) -> list[dict]:
    return [
        {"global_step": i, "index": 0, "stats": {PREFIX + k: v for k, v in counts.items()}}
        for i, counts in enumerate(per_update)
    ]


def _run_dir(tmp_path: Path, name: str, arm: dict | None = None) -> Path:
    run = tmp_path / name
    (run / "launch").mkdir(parents=True)
    shutil.copy(ROUND1 / name / "stats.jsonl", run / "launch" / "stats.jsonl")
    if arm is not None:
        (run / "arm.json").write_text(json.dumps(arm))
    return run


def test_round1_strict_async_passes():
    result = G.evaluate(read_stats(ROUND1 / "Y2-async-rlk-round1" / "stats.jsonl"))
    assert result["verdict"] == "PASS", result["problems"]
    assert result["updates"] == 10
    assert result["same_version_mismatch"] == 0
    assert result["same_version_tokens"] > 0
    # async: every other update is all lag-1, so not every update has same-version tokens
    assert 0 < result["updates_with_same_version_tokens"] < result["updates"]
    assert result["stale_mismatch"] > 0  # policy lag is not numerical error


def test_round1_strict_sync_passes():
    result = G.evaluate(read_stats(ROUND1 / "S3-sync-rlk-round1" / "stats.jsonl"))
    assert result["verdict"] == "PASS"
    assert result["updates_with_same_version_tokens"] == result["updates"]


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
    run = _run_dir(tmp_path, "Y2-async-rlk-round1", {"numerics": "strict"})
    assert G.main([str(run)]) == 0
    saved = json.loads((run / "consistency.json").read_text())
    assert saved["verdict"] == "PASS" and saved["expect"] == "strict"
    assert saved["run_id"] == "Y2-async-rlk-round1"

    native = _run_dir(tmp_path, "Y3-async-native-fused", {"numerics": "native"})
    assert G.main([str(native)]) == 0  # observe: reports, never fails
    assert G.main([str(native), "--expect", "strict"]) == 1


def test_first_rows_gates_the_start_of_a_run(tmp_path):
    native = _run_dir(tmp_path, "Y3-async-native-fused")
    early = G.gate_run(native, expect="strict", first_rows=1)
    assert early["verdict"] == "FAIL" and early["updates"] == 1
    # The second update of Y2 has no same-version tokens: two rows are the earliest
    # non-vacuous check together with the first.
    strict = _run_dir(tmp_path, "Y2-async-rlk-round1")
    assert G.gate_run(strict, first_rows=2)["verdict"] == "PASS"


@pytest.mark.parametrize(
    "rows, problem",
    [
        (_rows({"n_same_version_tokens": 0.0, "same_version_mismatch_tokens": 0.0}), "vacuous"),
        (_rows({"n_valid_tokens": 5.0}), "without consistency counts"),
        ([], "no stats rows"),
        (
            _rows({"n_same_version_tokens": 10.0, "same_version_mismatch_tokens": 0.0,
                   "n_mixed_seq_same_version_tokens": 4.0,
                   "mixed_seq_same_version_mismatch_tokens": 1.0}),
            "mixed_seq_same_version_mismatch",
        ),  # fmt: skip
        (
            _rows({"n_same_version_tokens": 10.0, "same_version_mismatch_tokens": 0.0,
                   "nonfinite_tokens": 2.0}),
            "nonfinite_tokens",
        ),  # fmt: skip
        (
            _rows({"n_same_version_tokens": 10.0, "same_version_mismatch_tokens": 0.0,
                   "same_version_logp_abs_diff/max": 1e-6}),
            "max |delta logp|",
        ),  # fmt: skip
    ],
)
def test_strict_gate_failures(rows, problem):
    result = G.evaluate(rows)
    assert result["verdict"] == "FAIL"
    assert any(problem in p for p in result["problems"]), result["problems"]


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
    rows = _rows({"n_same_version_tokens": 10.0, "same_version_mismatch_tokens": 0.0})
    result = G.evaluate(rows, readback=summary)
    assert result["verdict"] == "FAIL"
    assert "readback fallbacks" in result["problems"][0]


def test_unknown_expectation_is_rejected():
    with pytest.raises(ValueError, match="expect"):
        G.evaluate([], expect="relaxed")
