# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Gate charts (RFC #1015) on every report shape that can share a results directory."""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

pytest.importorskip("matplotlib")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from benchmarks.vidu_s3 import plot_gates  # noqa: E402

ACCURACY = {
    "name": "dx", "kind": "accuracy", "gated": True, "pass": True,
    "rel_l2": 1e-3, "eager_rel_l2": 2e-3,
}  # fmt: skip
FLAG = {"name": "ledger", "kind": "check", "gated": True, "pass": True}


def _gate(checks, timings):
    return {"gate": "vidu_s3.row", "checks": checks, "timings_ms": timings}


def _plot(tmp_path, monkeypatch, **reports):
    src, out = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    for name, rep in reports.items():
        (src / f"{name}.json").write_text(json.dumps(rep))
    monkeypatch.setattr(sys, "argv", ["plot_gates.py", str(src), "--out", str(out)])
    assert plot_gates.main() == 0
    return {p.name for p in out.glob("*.png")}


def test_other_schemas_are_skipped(tmp_path, monkeypatch, capsys):
    names = _plot(
        tmp_path, monkeypatch,
        row03={"gate": "fp", "checks": [{"name": "a", "pass": True}], "pass": True},
        row09={"row": 9, "checks": [{"check": "a", "pass": True}]},
        row16=_gate([ACCURACY, FLAG], {"fwd.strict": 1.0, "fwd.eager": 2.0}),
        row18={"row": 18, "env": {}, "pass": True},
    )  # fmt: skip
    assert names == {"accuracy.png", "performance.png"}
    said = capsys.readouterr().out
    assert all(f"row{n}.json: not a Gate report" in said for n in ("03", "09", "18"))


def test_charts_without_data_are_not_written(tmp_path, monkeypatch):
    assert _plot(tmp_path, monkeypatch, row26=_gate([FLAG], {"step": 1.0})) == {"performance.png"}


def test_flags_only_report_writes_nothing(tmp_path, monkeypatch):
    assert _plot(tmp_path, monkeypatch, row43=_gate([FLAG], {})) == set()


def test_no_gate_report_at_all_is_an_error(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="no Gate report"):
        _plot(tmp_path, monkeypatch, row18={"row": 18})


@pytest.mark.parametrize(
    ("name", "want"),
    [
        ("fwd.tc.T256", ("fwd.tc.T256", "ours")),
        ("fwd.tma.T256", ("fwd.tma.T256", "ours")),
        ("fwd.ieee.T256", ("fwd.T256", "ieee")),
        ("fwd.eager_cublas.T256", ("fwd.T256", "eager")),
        ("fwd.strict", ("fwd", "ours")),
        ("video fwd mini native", ("video fwd mini", "eager")),
        ("video fwd mini strict", ("video fwd mini", "ours")),
    ],
)
def test_timing_names_give_a_label_and_an_implementation(name, want):
    assert plot_gates._impl(name) == want
