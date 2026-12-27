# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 55: report assembly of the strict-kernel gate (CPU, synthetic run reports)."""

from __future__ import annotations

import json

import pytest

from benchmarks.vidu_s3 import row55_strict_gate as g

FAMILIES = ("attention", "linear", "mlp", "norm", "qk_norm", "rope", "rope_table")


def run_report(arm="native", sec=0.30, quant="bf16", **strict):
    r = {
        "ranks": 4,
        "config": {
            "task": "avatar", "variant": "mini", "duration": "30", "seed": 1,
            "upstream_code_revision": "r", "inputs": "official bundled example",
        },
        "env": {"torch": "2.11", "gpu": "B200", "capability": [10, 0], "attention_path": "x"},
        "arm": {"name": arm, "patched": [] if arm == "native" else ["linear:x"]},
        "latency": {"backbone": {"per_call_seconds": [9.0, 9.0, sec, sec, 2 * sec, 2 * sec]}},
        "realtime": {"chunk_seconds_of_video": 0.5},
        "upstream": {"checkpoints": [{"role": "backbone", "quantization": quant}]},
        "outputs": {"backbone": {"calls": 6}},
        "finite": True,
    }  # fmt: skip
    if strict:
        r["arm"]["strict"] = {
            "calls_per_rank": [dict.fromkeys(FAMILIES, 5)] * 4,
            "kernels": {},
            "operator_ms": {},
            "audit": {"ranks": 4, "outside_sites": {"add": 1}, "not_allowed": []},
            "distances": {
                "families": {f: {"max_rel_l2": 0.004} for f in FAMILIES},
                "per_engine_call": [],
            },
            **strict,
        }
    return r


def build(
    strict_sec=0.32,
    bound=0.05,
    repeats=(True, True),
    native=None,
    shadow=None,
    prof=None,
    same=True,
):
    strict = run_report("strict", strict_sec, operator_ms={})
    return g.build_report(
        [native or run_report()] * 2,
        [strict] * 2,
        shadow or run_report("strict", operator_ms={}),
        prof,
        [run_report(sec=0.2, quant="int8")],
        dict(zip(("native", "strict"), repeats, strict=True)),
        None,
        {"strict = strict-shadow": same},
        bound,
    )


def failing(rep):
    return {c["name"] for c in rep["checks"] if not c["pass"]}


def test_a_clean_run_passes_and_reports_the_bar():
    rep = build()
    assert rep["pass"], failing(rep)
    perf = rep["performance"]
    assert perf["met"] and perf["ratio_p50"] == pytest.approx(0.32 / 0.30)
    assert rep["latency_steady_seconds"]["backbone"]["native"]["p50_second_half"] == 0.6
    assert rep["released_backbone_quantization"] == ["int8"]
    assert perf["ratio_p50_to_released"] == pytest.approx(1.6)


def test_missing_the_latency_bar_is_reported_and_does_not_fail_the_gate():
    rep = build(strict_sec=0.45)
    assert rep["pass"] and not rep["performance"]["met"]


def test_each_check_fails_for_its_own_reason():
    assert failing(build(repeats=(True, False))) == {"strict_repeats_bitwise"}
    assert failing(build(native=run_report(quant="int8"))) == {"both_arms_loaded_bf16"}
    assert failing(build(same=False)) == {"timed_runs_equal_the_instrumented_runs"}
    hole = {"ranks": 4, "outside_sites": {}, "not_allowed": ["mm"]}
    assert failing(build(shadow=run_report("strict", audit=hole))) == {
        "nothing_numeric_outside_the_call_sites"
    }
    assert failing(build(bound=0.001)) == {"distance_to_native_within_bound"}
    partial = {"families": {"norm": {"max_rel_l2": 0.0}}, "per_engine_call": []}
    assert failing(build(shadow=run_report("strict", distances=partial))) == {
        "distance_to_native_within_bound"
    }


def test_ledgers_must_match_on_every_rank_and_hold_entries(tmp_path):
    def run(name, *digests):
        for k, d in enumerate(digests):
            p = tmp_path / name / "private" / f"ledger-rank{k}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"label": name, "entries": [{"digest": d}] if d else []}))
        return tmp_path / name

    a = run("a", "x", "y")
    assert g.same_ledger(a, run("b", "x", "y"), 2)
    assert not g.same_ledger(a, run("c", "x", "z"), 2)
    assert not g.same_ledger(run("d", "", ""), run("e", "", ""), 2)


def test_operator_split_puts_the_largest_slowdown_first():
    prof = (
        run_report("native", 0.1, operator_ms={"norm": 10.0, "mlp": 40.0}),
        run_report("strict", 0.13, operator_ms={"norm": 35.0, "mlp": 45.0}),
    )
    rows = build(prof=prof)["operator_split_ms"]
    # mean 150 and 195 ms per call: 100 and 115 ms are left outside the call sites
    assert [r["family"] for r in rows] == ["norm", "outside the call sites", "mlp"]
    assert [r["delta_ms"] for r in rows] == pytest.approx([25.0, 15.0, 5.0])
    assert sum(r["strict_ms"] for r in rows) == pytest.approx(195.0)


def test_charts_are_drawn_from_the_report(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from benchmarks.vidu_s3 import plot_row55_strict as plot

    prof = (
        run_report("native", 0.1, operator_ms={"norm": 10.0}),
        run_report("strict", 0.13, operator_ms={"norm": 35.0}),
    )
    path = tmp_path / "strict_report.json"
    path.write_text(json.dumps(build(prof=prof)))
    out = tmp_path / "charts"
    monkeypatch.setattr("sys.argv", ["plot", str(path), "--out", str(out)])
    assert plot.main() == 0
    assert {p.name for p in out.iterdir()} == {"latency.png", "operators.png"}


def test_loose_bounds_and_single_runs_are_refused():
    base = ["--upstream", "u", "--model-root", "m", "--out", "o"]
    for extra in (["--repeat", "1"], ["--max-rel-l2", "0.2"]):
        with pytest.raises(SystemExit):
            g.parse_args([*base, *extra, "--", "avatar"])
    with pytest.raises(SystemExit):
        g.parse_args(base)
    args, cli = g.parse_args([*base, "--", "avatar", "--variant", "mini"])
    assert args.repeat == 2 and cli == ["avatar", "--variant", "mini"]


def test_the_row_probe_names_the_side_whose_rows_depend_on_the_batch():
    torch = pytest.importorskip("torch")
    from benchmarks.vidu_s3.row55_gemm_rows_probe import sweep

    out = sweep(lambda t: t + (len(t) < 4), lambda t: t, torch.zeros(8, 2), (1, 4, 8))
    assert out == {"native_equals_strict": [4, 8], "native_changed": [1], "strict_changed": []}
