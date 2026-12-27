# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 55: report assembly of the e2e gate (CPU, synthetic run reports)."""

from __future__ import annotations

import copy

import pytest

from benchmarks.vidu_s3 import row55_e2e_gate as g

STEADY = {"count": 6, "p50": 0.30, "p90": 0.35}


def run_report(arm="native", p50=0.30, finite=True, calls=(10, 10, 10, 10), consistency=None):
    steady = dict(STEADY, p50=p50)
    r = {
        "ranks": 4,
        "env": {"torch": "2.11", "gpu": "B200", "capability": [10, 0], "attention_path": "x"},
        "arm": {
            "name": arm,
            "shadow": consistency is not None,
            "patched": [] if arm == "native" else ["dense.sage_attention"],
        },
        "latency": {"backbone": {"steady": steady}},
        "realtime": {"chunk_seconds_of_video": 0.5, "backbone_p50_seconds": p50},
        "outputs": {"backbone": {"calls": 9}},
        "finite": finite,
    }
    if arm != "native":
        r["arm"]["attention_calls_per_rank"] = list(calls)
    if consistency is not None:
        r["arm"]["consistency"] = consistency
    return r


def build(**kw):
    native = [run_report()]
    rlk = [run_report("rlkernel", p50=kw.pop("p50", 0.45), calls=kw.pop("calls", (10,) * 4))]
    cons = kw.pop("cons", [{"role": "backbone", "index": 0, "max_rel_l2": 0.004}])
    shadow = run_report("rlkernel", consistency=cons)
    repeats = kw.pop("repeats", {"native": True, "rlkernel": True})
    return g.build_report(native, rlk, shadow, repeats, None, kw.pop("bound", 0.05))


def test_a_clean_run_passes_and_reports_latency_ratio_and_throughput():
    rep = build()
    assert rep["pass"], [c for c in rep["checks"] if not c["pass"]]
    assert abs(rep["latency_steady_seconds"]["backbone"]["ratio_p50"] - 1.5) < 1e-9
    assert (
        rep["throughput"]["rlkernel"]["video_seconds_per_second"]
        < rep["throughput"]["native"]["video_seconds_per_second"]
    )
    assert rep["not_covered"]


def test_each_gate_fails_for_its_own_reason():
    failing = lambda rep: {c["name"] for c in rep["checks"] if not c["pass"]}  # noqa: E731
    assert failing(build(repeats={"native": True, "rlkernel": False})) == {
        "rlkernel_repeats_bitwise"
    }
    assert failing(build(calls=(10, 0, 10, 10))) == {"rlkernel_attention_ran_on_every_rank"}
    assert failing(build(cons=[{"role": "backbone", "index": 0, "max_rel_l2": 0.2}])) == {
        "attention_distance_to_native_within_bound"
    }
    assert failing(build(cons=[])) == {"attention_distance_to_native_within_bound"}


def test_a_different_engine_call_sequence_or_nonfinite_output_fails():
    native, rlk = [run_report()], [run_report("rlkernel")]
    rlk[0]["outputs"] = {"backbone": {"calls": 8}}
    shadow = run_report("rlkernel", consistency=[{"role": "b", "index": 0, "max_rel_l2": 0.0}])
    rep = g.build_report(native, rlk, shadow, {"native": True, "rlkernel": True}, None, 0.05)
    assert {c["name"] for c in rep["checks"] if not c["pass"]} == {"same_engine_call_sequence"}
    bad = copy.deepcopy(shadow)
    bad["finite"] = False
    rep = g.build_report(
        [run_report()],
        [run_report("rlkernel")],
        bad,
        {"native": True, "rlkernel": True},
        None,
        0.05,
    )
    assert "all_finite" in {c["name"] for c in rep["checks"] if not c["pass"]}


BASE = ["--upstream", "U", "--model-root", "M", "--out", "O"]
CLI = ["--", "avatar", "--variant", "mini"]


def test_a_single_repeat_is_an_argument_error(capsys):
    args, cli = g.parse_args([*BASE, *CLI])
    assert args.repeat == 2 and cli == CLI[1:]
    with pytest.raises(SystemExit) as err:
        g.parse_args([*BASE, "--repeat", "1", *CLI])
    assert err.value.code == 2 and "--repeat must be at least 2" in capsys.readouterr().err


def test_a_looser_bound_needs_a_reason_and_the_report_carries_it(capsys):
    with pytest.raises(SystemExit):
        g.parse_args([*BASE, "--max-rel-l2", "0.25", *CLI])
    assert "--max-rel-l2-reason" in capsys.readouterr().err
    args, _ = g.parse_args([*BASE, "--max-rel-l2", "0.25", "--max-rel-l2-reason", "Sage", *CLI])
    shadow = run_report("rlkernel", consistency=[{"role": "b", "index": 0, "max_rel_l2": 0.09}])
    ok = {"native": True, "rlkernel": True}
    rep = g.build_report(
        [run_report()],
        [run_report("rlkernel")],
        shadow,
        ok,
        None,
        args.max_rel_l2,
        args.max_rel_l2_reason,
    )
    bound = rep["attention_distance_bound"]
    assert rep["pass"] and bound["value"] == 0.25 and bound["reason"] == "Sage"
    assert not bound["is_default"] and build()["attention_distance_bound"]["is_default"]
