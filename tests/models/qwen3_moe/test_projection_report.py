# SPDX-License-Identifier: Apache-2.0
"""Task 64 evidence must cover every requested rank and projection."""

import json
from pathlib import Path

import pytest
import torch

from benchmarks.operators.moe import benchmark_projections as bench
from rl_engine.validation.reports.moe import PROJECTIONS, assemble_report, load_config

CONFIG = {"seed": 64, "tokens": [1], "warmup": 0, "iterations": 1}


@pytest.mark.parametrize(
    "change",
    [
        {"tokens": []},
        {"tokens": [1, 1]},
        {"tokens": [False]},
        {"seed": -1},
        {"warmup": -1},
        {"iterations": 0},
        {"unknown": 0},
    ],
)
def test_invalid_config(tmp_path, change):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**CONFIG, **change}))
    with pytest.raises(ValueError):
        load_config(path)


def test_profile():
    path = Path(__file__).resolve().parents[3] / "configs/benchmarks/qwen3_moe.json"
    assert load_config(path)["tokens"] == [1, 8, 33]
    assert PROJECTIONS == {"router": (2048, 256), "gate_up": (2048, 1024), "down": (512, 2048)}


def _row(rank):
    return {
        "rank": rank,
        "chip": "cpu",
        "device": "cpu",
        "backend": "linear",
        "cases": [
            {
                "operator": op,
                "tokens": 1,
                "accuracy_mismatches": 0,
                "bit_mismatches": 0,
                "output_sha256": "a" * 64,
                "mean_ms": 1.0,
            }
            for op in PROJECTIONS
        ],
    }


def test_all_ranks_required():
    meta = {"topology": {"world_size": 2}, "config": CONFIG, "device": "cpu", "untested": []}
    a, b = _row(0), _row(1)
    report = assemble_report(meta, [b, a])
    assert report["passed"] and report["ranks"] == [a, b]
    assert "Ascend NPU" in report["untested"]
    for rows in ([a], [a, a, b], [a, b, _row(2)], [a, {"rank": 1, "error": "crash"}]):
        assert not assemble_report(meta, rows)["passed"]
    b["cases"][0]["output_sha256"] = "b" * 64
    assert not assemble_report(meta, [a, b])["passed"]


@pytest.mark.parametrize("fault", ["missing", "duplicate", "timing", "accuracy", "bits", "device"])
def test_incomplete_or_failed_rank(fault):
    meta = {"topology": {"world_size": 1}, "config": CONFIG, "device": "cpu", "untested": []}
    row = _row(0)
    cases = row["cases"]
    if fault == "missing":
        cases.pop()
    elif fault == "duplicate":
        cases[1] = cases[0]
    elif fault == "timing":
        del cases[0]["mean_ms"]
    elif fault == "accuracy":
        cases[0]["accuracy_mismatches"] = 1
    elif fault == "bits":
        cases[0]["bit_mismatches"] = 1
    else:
        row["device"] = "npu:0"
    assert not assemble_report(meta, [row])["passed"]


def test_bad_output_is_never_timed(monkeypatch):
    def wrong(x, weight):
        return torch.full((x.shape[0], weight.shape[0]), float("nan"), dtype=x.dtype)

    monkeypatch.setattr(bench, "_backend", lambda *args: (torch.device("cpu"), wrong))
    row = bench.run_rank(0, "cpu", CONFIG)
    assert len(row["cases"]) == 3
    for case in row["cases"]:
        assert case["accuracy_mismatches"] > 0
        assert case["bit_mismatches"] == 0
        assert "mean_ms" not in case


@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_cli_records_revision_and_no_fallback(tmp_path, monkeypatch, device):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(bench.accelerator, "is_available", lambda _: False)
    output = tmp_path / "results.json"
    config = tmp_path / "config.json"
    config.write_text(json.dumps(CONFIG))
    args = ["--device", device, "--output", str(output), "--config", str(config)]
    rc = bench.main(args)
    report = json.loads(output.read_text())
    assert len(report["revision"]) == 40
    assert report["command"][3:] == args
    assert report["model"] == "Qwen3.6-35B-A3B"
    assert report["weights"]["seed"] == CONFIG["seed"]
    assert report["software"]["torch"] == str(torch.__version__)
    (rank,) = report["ranks"]
    if device == "cpu":
        assert rc == 0 and report["passed"]
        assert rank["backend"] == "torch.nn.functional.linear"
        assert len(rank["cases"]) == 3
    else:
        assert rc == 1 and not report["passed"]
        assert "AcceleratorUnavailable" in rank["error"]
        assert not rank["cases"]
