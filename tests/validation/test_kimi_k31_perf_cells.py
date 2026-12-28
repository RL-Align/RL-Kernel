# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for the row-55 multi-cell report (deltas on top of #994's summarize)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from tools.validation import kimi_k31_perf_cells as cells

pytestmark = pytest.mark.unit
GIB = 2**30


def _rows(run_id: str, step_s: float, tokens: int, steps: int = 3, hbm: int = 100) -> list[dict]:
    return [
        {
            "schema": "kimi-k31.perf-step.v1", "run_id": run_id, "step": k,
            "clock": "synchronized_wall",
            "step_s": step_s, "rollout_s": step_s * 0.5, "train_s": step_s * 0.3, "logprob_s": 0.0,
            "sync_s": step_s * 0.1, "generated_tokens": tokens, "optimized_tokens": tokens - 10,
            "peak_hbm_bytes_by_rank": [hbm * GIB] * 8, "peak_host_bytes_by_node": [500 * GIB],
            "trainer_allocator_peak_bytes": 40 * GIB,
        }
        for k in range(steps)
    ]  # fmt: skip


def _write(tmp_path, name: str, rows: list[dict]) -> str:
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def _conditions(tmp_path) -> str:
    report = {
        "schema": "kimi-k31.comparison-check.v1", "conditions_match": True,
        "native_run_id": "n", "strict_run_id": "s",
        "checker_mode": "b200-reduced-fixture-scope-substituted",
        "match": {"steps": 3, "topology": {"gpu": "B200", "nodes": 1, "gpus_per_node": 8},
                  "workload": {"model": "fixture", "layers": 4},
                  "algorithm": "score_centering"},
    }  # fmt: skip
    path = tmp_path / "comparison.json"
    path.write_text(json.dumps(report))
    return str(path)


def test_cell_deltas_and_aligned_arm(tmp_path):
    spec = cells.parse_cell(
        f"label=4L-1node,conditions={_conditions(tmp_path)},"
        f"native={_write(tmp_path, 'n.jsonl', _rows('n', 10.0, 1000))},"
        f"strict={_write(tmp_path, 's.jsonl', _rows('s', 12.0, 1000, hbm=110))},"
        f"aligned-sgldet={_write(tmp_path, 'a.jsonl', _rows('a', 11.0, 1000))}"
    )
    cell = cells.build_cell(spec, warmup=1)
    d = cell["deltas"]["strict_vs_native"]
    assert d["median_step_s"]["ratio"] == pytest.approx(1.2)
    assert d["generated_tokens_per_e2e_s"]["ratio"] == pytest.approx(1 / 1.2)
    assert d["peak_hbm_gib_per_rank"]["diff"] == pytest.approx(10.0)
    assert d["median_rollout_s"]["diff"] == pytest.approx(1.0)
    assert cell["deltas"]["strict_vs_aligned-sgldet"]["median_step_s"]["ratio"] == pytest.approx(
        12 / 11
    )
    native = cell["arms"]["native"]
    assert native["measured_gpu_hours"] == pytest.approx(8 * 20.0 / 3600)
    assert native["gpu_hours_per_million_generated_tokens"] == pytest.approx(
        8 * 20.0 / 3600 / 2000 * 1e6
    )
    assert native["trainer_allocator_peak_gib"] == pytest.approx(40.0)
    assert native["median_other_s"] == pytest.approx(1.0)


def test_cell_rejects_unmatched_and_short_runs(tmp_path):
    cond = _conditions(tmp_path)
    spec = cells.parse_cell(
        f"label=x,conditions={cond},"
        f"native={_write(tmp_path, 'n.jsonl', _rows('n', 10.0, 1000, steps=2))},"
        f"strict={_write(tmp_path, 's.jsonl', _rows('s', 12.0, 1000))}"
    )
    with pytest.raises(ValueError, match="declared steps"):
        cells.build_cell(spec, warmup=1)
    spec = cells.parse_cell(
        f"label=x,conditions={cond},"
        f"native={_write(tmp_path, 'n2.jsonl', _rows('wrong', 10.0, 1000))},"
        f"strict={_write(tmp_path, 's2.jsonl', _rows('s', 12.0, 1000))}"
    )
    with pytest.raises(ValueError, match="Mixed or unknown run"):
        cells.build_cell(spec, warmup=1)
    with pytest.raises(ValueError, match="needs strict"):
        cells.parse_cell("label=x,conditions=c,native=n")


def test_charts_render(tmp_path):
    pytest.importorskip("matplotlib")
    spec = cells.parse_cell(
        f"label=4L-1node,conditions={_conditions(tmp_path)},"
        f"native={_write(tmp_path, 'n.jsonl', _rows('n', 10.0, 1000))},"
        f"strict={_write(tmp_path, 's.jsonl', _rows('s', 12.0, 1000))}"
    )
    cell = cells.build_cell(spec, warmup=1)
    row = {"op": "kda", "case": "c", "native_fwd_ms": 1.0, "strict_fwd_ms": 2.0}
    row.update(native_fwdbwd_ms=3.0, strict_fwdbwd_ms=4.0)
    lat = {"device": "B200", "rows": [row]}
    written = cells.charts(
        {"cells": [cell, {**cell, "cell": "13L"}], "kernel_latency": lat}, tmp_path / "c"
    )
    expected = {"perf-4L-1node.png", "perf-13L.png", "perf-cells-ratio.png", "seam-latency.png"}
    assert {p.name for p in written} == expected


def test_conditions_only_record_is_accepted_and_labelled_rejection_is_not(tmp_path):
    path = Path(_conditions(tmp_path))
    record = json.loads(path.read_text())
    record["schema"] = "kimi-k31.comparison-conditions-only.v1"
    record["strict_provenance"] = {"accepted": False, "failures": ["independent_logp is not true"]}
    path.write_text(json.dumps(record))
    spec = cells.parse_cell(
        f"label=x,conditions={path},"
        f"native={_write(tmp_path, 'n.jsonl', _rows('n', 10.0, 1000))},"
        f"strict={_write(tmp_path, 's.jsonl', _rows('s', 12.0, 1000))}"
    )
    cell = cells.build_cell(spec, warmup=1)
    assert cell["strict_provenance"]["accepted"] is False
    assert cell["conditions_schema"] == "kimi-k31.comparison-conditions-only.v1"
    path.write_text(
        json.dumps({"schema": "kimi-k31.comparison-rejection.v1", "conditions_match": False})
    )
    with pytest.raises(ValueError, match="matched conditions"):
        cells.build_cell(spec, warmup=1)


def test_loss_substituted_cell_keeps_its_algorithm_and_mode(tmp_path):
    path = Path(_conditions(tmp_path))
    record = json.loads(path.read_text())
    record["schema"] = "kimi-k31.comparison-conditions-only.v1"
    record["checker_mode"] = "b200-reduced-fixture-scope-and-loss-substituted"
    record["substituted_fields"] = ["model_revision", "algorithm"]
    record["match"]["algorithm"] = "policy_loss"
    record["strict_provenance"] = {"accepted": True, "failures": []}
    path.write_text(json.dumps(record))
    spec = cells.parse_cell(
        f"label=4L-1node-policy,conditions={path},"
        f"native={_write(tmp_path, 'n.jsonl', _rows('n', 10.0, 1000))},"
        f"strict={_write(tmp_path, 's.jsonl', _rows('s', 12.0, 1000))}"
    )
    cell = cells.build_cell(spec, warmup=1)
    assert cell["algorithm"] == "policy_loss"
    assert "algorithm" in cell["substituted_fields"]
    assert cell["strict_provenance"]["accepted"] is True
    if importlib.util.find_spec("matplotlib"):
        written = cells.charts({"cells": [cell]}, tmp_path / "c")
        assert {p.name for p in written} >= {"perf-4L-1node-policy.png"}


def test_not_comparable_cell_keeps_arms_but_has_no_deltas(tmp_path):
    cond = _conditions(tmp_path)
    native = _write(tmp_path, "n.jsonl", _rows("n", 10.0, 1000))
    strict = _write(tmp_path, "s.jsonl", _rows("s", 12.0, 1000))
    spec = cells.parse_cell(
        f"label=4L-2node,conditions={cond},native={native},strict={strict},"
        "perf_note=shared JIT cache between arms"
    )
    cell = cells.build_cell(spec, warmup=1)
    assert cell["perf_comparable"] is False
    assert cell["perf_note"] == "shared JIT cache between arms"
    assert cell["deltas"] == {}
    assert set(cell["arms"]) == {"native", "strict"}
    ok = cells.build_cell(
        cells.parse_cell(f"label=4L-1node,conditions={cond},native={native},strict={strict}"), 1
    )
    assert ok["perf_comparable"] is True and ok["deltas"]["strict_vs_native"]
    if importlib.util.find_spec("matplotlib"):
        names = {p.name for p in cells.charts({"cells": [cell, ok]}, tmp_path / "c")}
        assert names == {"perf-4L-2node.png", "perf-4L-1node.png", "perf-cells-ratio.png"}
        names = {p.name for p in cells.charts({"cells": [cell, cell]}, tmp_path / "d")}
        assert "perf-cells-ratio.png" not in names
