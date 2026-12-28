"""CPU tests for timing and memory aggregation."""

import json

import pytest

from tools.validation.kimi_k31_h100_perf import indexed_rows
from tools.validation.kimi_k31_perf_report import main, summarize


def row(step, seconds, tokens):
    return dict(schema="kimi-k31.perf-step.v1", run_id="n", step=step,
                clock="synchronized_wall", step_s=seconds,
                rollout_s=seconds / 2, train_s=seconds / 3, logprob_s=1, sync_s=1,
                generated_tokens=tokens, optimized_tokens=tokens,
                peak_hbm_bytes_by_rank=[2**30, 2 * 2**30],
                peak_host_bytes_by_node=[3 * 2**30])


def test_weighted_throughput():
    result = summarize([row(0, 100, 1), row(1, 10, 100), row(2, 30, 900)], "n", 2, 1, 1)
    assert result["generated_tokens_per_e2e_s"] == 25
    assert result["median_step_s"] == 20
    assert result["peak_hbm_gib_per_rank"] == 2
    assert result["measured_gpu_hours"] == pytest.approx(80 / 3600)


@pytest.mark.parametrize("change", [
    {"step_s": float("nan")}, {"peak_hbm_bytes_by_rank": [1]},
    {"run_id": "other"}, {"generated_tokens": 0}, {"clock": "unsynced"},
    {"step": False}, {"peak_host_bytes_by_node": [1.5]},
])
def test_invalid_record(change):
    with pytest.raises(ValueError):
        summarize([row(0, 10, 100) | change], "n", 2, 1, 0)


def test_empty_measured_window():
    with pytest.raises(ValueError):
        summarize([row(0, 10, 100)], "n", 2, 1, 1)


def test_plot_rows_are_keyed_by_backend_and_shape():
    def measure(name, shape):
        return {
            "backend": name, "shape": list(shape), "latency_ms": [1.0, 2.0],
            "peak_allocated_bytes": 1024, "peak_reserved_bytes": 2048,
        }

    left, right = (32, 1024, 32768), (128, 1024, 32768)
    rows = [measure("Native", left), measure("Triton", left),
            measure("Native", right), measure("Triton", right)]
    shapes, indexed = indexed_rows({"rows": list(reversed(rows))})
    assert shapes == [left, right]
    assert indexed["Native", left]["backend"] == "Native"
    assert indexed["Triton", right]["backend"] == "Triton"


def test_plot_rows_reject_missing_or_duplicate_arm():
    row = {
        "backend": "Native", "shape": [32, 1024, 32768],
        "latency_ms": [1.0], "peak_allocated_bytes": 1,
        "peak_reserved_bytes": 2,
    }
    with pytest.raises(ValueError, match="Both Native"):
        indexed_rows({"rows": [row]})
    with pytest.raises(ValueError, match="Duplicate"):
        indexed_rows({"rows": [row, dict(row)]})


def test_plot_rows_reject_invalid_latency():
    rows = [{
        "backend": name, "shape": [32, 1024, 32768],
        "latency_ms": [float("nan") if name == "Native" else 1.0],
        "peak_allocated_bytes": 1, "peak_reserved_bytes": 2,
    } for name in ("Native", "Triton")]
    with pytest.raises(ValueError, match="Invalid measured latency"):
        indexed_rows({"rows": rows})


@pytest.mark.parametrize("missing", [
    "step", "run_id", "step_s", "rollout_s", "generated_tokens",
    "peak_hbm_bytes_by_rank", "peak_host_bytes_by_node",
])
def test_missing_step_field_rejected(missing):
    data = row(0, 10, 100)
    data.pop(missing)
    with pytest.raises(ValueError):
        summarize([data], "n", 2, 1, 0)


@pytest.mark.parametrize("conditions", [
    [], None, "invalid", {},
    {"schema": "kimi-k31.comparison-check.v1", "conditions_match": True},
    {"schema": "kimi-k31.comparison-check.v1", "conditions_match": True,
     "match": {"topology": {"nodes": 4.0, "gpus_per_node": 8}, "steps": 2}},
    {"schema": "kimi-k31.comparison-check.v1", "conditions_match": True,
     "match": {"topology": {"nodes": 4, "gpus_per_node": 8}, "steps": 2}},
])
def test_main_rejects_malformed_conditions(tmp_path, monkeypatch, conditions):
    conditions_file = tmp_path / "conditions.json"
    conditions_file.write_text(json.dumps(conditions), encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "perf-report", "--conditions", str(conditions_file),
            "--native", str(tmp_path / "native.jsonl"),
            "--strict", str(tmp_path / "strict.jsonl"),
            "--out", str(tmp_path / "report.json"),
        ],
    )
    with pytest.raises(ValueError):
        main()
