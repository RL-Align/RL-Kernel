# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 47: gate and report assembly (CPU, synthetic run records)."""

from __future__ import annotations

import copy
import json

import pytest
import torch

from benchmarks.vidu_s3 import row47_quant_backend_gate as G

CHUNKS = 4


def row(arm, mode, chunk, d2=0.0):
    calls = {"quant": {"int8": 5}, "strict": {"strict": 7}, "bf16": {}}[arm]
    out = {"case": "a", "seed": 42, "arm": arm, "mode": mode, "chunk": chunk}
    out |= {"d2": d2, "r2": 100.0, "finite": True, "calls": dict(calls), "seconds": 0.1}
    if arm != "bf16":
        out |= {"steps": [2, 1], "evaluations": 2, "first_input_equal": True}
        out["sums"] = [[[1.0, 4.0], [1.0, 2.0]], [[2.0, 4.0], [0.0, 0.0]]]
    return out


def ranks(model="avatar-mini"):
    rows = [row("bf16", "free", c) for c in range(CHUNKS)]
    for arm, d in (("strict", 1.0), ("quant", 4.0)):
        for mode in G.MODES:
            step = 1 if mode in ("free", "chunk") else 3
            rows += [row(arm, mode, c, d * c) for c in range(0, CHUNKS, step)]
    repeats = {"rows_equal": True, "chunks": 2}
    repeats |= {"bf16_equals_release": True, "quant_equals_release": True}
    one = {
        "schema": "s",
        "model": model,
        "backend": "int8",
        "detail_every": 3,
        "cases": [{"name": "a", "seed": 42, "resolution": 512, "chunks": CHUNKS}],
        "repeats": repeats,
        "quantized_layers": 2,
        "not_served": [],
        "exports": {
            "source_header_equal": True,
            "shared_tensors_compared": 3,
            "shared_tensors_different": 0,
        },
        "peak_memory_gib": 1.0,
        "cpu_threads": 16,
        "env": {},
        "rows": rows,
    }
    return [copy.deepcopy(one) | {"rank": r} for r in range(G.WORLD)]


def failing(rs):
    checks = G.Checks()
    G.check_run(checks, rs)
    return {c["name"].split(".")[1] for c in checks.rows if not c["pass"]}


def find(r, arm, mode="free", chunk=1):
    return next(x for x in r["rows"] if (x["arm"], x["mode"], x["chunk"]) == (arm, mode, chunk))


def test_a_clean_run_passes():
    assert failing(ranks()) == set()


PAIRING = "arms_share_chunks_steps_and_noise"
KERNELS = "quantized_kernels_ran_on_every_rank"


@pytest.mark.parametrize(
    "name, breakage",
    [
        (PAIRING, lambda r: find(r[2], "quant").update(first_input_equal=False)),
        (PAIRING, lambda r: find(r[2], "quant").pop("first_input_equal")),
        (PAIRING, lambda r: find(r[0], "strict").update(evaluations=1)),
        (PAIRING, lambda r: r[1]["rows"].remove(find(r[1], "quant", "chunk"))),
        (KERNELS, lambda r: find(r[3], "quant").update(calls={"int8": 4})),
        (KERNELS, lambda r: find(r[3], "strict").update(calls={"int8": 1, "strict": 7})),
        (KERNELS, lambda r: find(r[0], "strict").update(calls={})),
        ("repeat_bitwise", lambda r: r[2]["repeats"].update(rows_equal=False)),
        (
            "instrumented_equals_release",
            lambda r: r[0]["repeats"].update(quant_equals_release=False),
        ),
        ("finite", lambda r: find(r[1], "quant").update(finite=False)),
        ("every_quantized_layer_served", lambda r: r[1]["not_served"].append("x")),
        ("exports_of_one_checkpoint", lambda r: r[0].pop("exports")),
        (
            "exports_of_one_checkpoint",
            lambda r: r[0]["exports"].update(shared_tensors_different=1),
        ),
        (
            "exports_of_one_checkpoint",
            lambda r: r[0]["exports"].update(source_header_equal=False),
        ),
        ("all_ranks_reported", lambda r: r[1].update(rank=0)),
    ],
)
def test_each_gate_fails_for_its_own_reason(name, breakage):
    rs = ranks()
    breakage(rs)
    assert failing(rs) == {name}


def test_quantized_calls_missing_everywhere_still_fail():
    rs = ranks()
    for r in rs:
        for x in r["rows"]:
            if x["arm"] == "quant":
                x["calls"] = {}
    assert failing(rs) == {KERNELS}


def test_a_large_gap_is_reported_and_does_not_fail():
    rs = ranks()
    find(rs[0], "quant").update(d2=1e9)
    assert failing(rs) == set()


def test_strict_refuses_every_quantized_backbone():
    assert G.strict_refuses("avatar-mini", "int8") and G.strict_refuses("editing-mini", "int8")
    assert G.strict_refuses("avatar-pro", "w4a8") and G.strict_refuses("editing-pro", "w4a8")
    assert not G.strict_refuses("avatar-pro", "bf16") and not G.strict_refuses(
        "avatar-mini", "bf16"
    )


def test_report_tables(tmp_path):
    private = tmp_path / "private"
    for seed, scale in ((42, 1.0), (43, 3.0)):
        d = private / f"a-s{seed}"
        d.mkdir(parents=True)
        torch.save({"bf16.free": [torch.full((2,), scale)] * 2}, d / "latents.pt")
    rep = G.report_run(ranks(), tmp_path)
    free = rep["chunk_nmse"]["512"]["quant.free"]
    assert [free[c]["median"] for c in range(CHUNKS)] == [0.0, 0.04, 0.08, 0.12]
    assert rep["chunk_nmse"]["512"]["strict.free"][3]["median"] == 0.03
    assert rep["step_nmse"]["quant.free"][2]["median"] == 0.25
    assert rep["layer_nmse"]["quant.layer"][0]["max"] == 0.5
    assert rep["sessions"][0]["quant.chunk"] == pytest.approx(0.08)
    assert rep["other_seed_nmse"]["512"][0] == {"median": 4 / 9, "min": 4 / 9, "max": 4 / 9, "n": 1}


def test_spread_and_released_calibration(tmp_path):
    assert G.spread([3.0, 1.0, 2.0, 4.0]) == {"median": 2.5, "min": 1.0, "max": 4.0, "n": 4}
    rows = [{"case": c, "chunk": k, "nmse": 0.1 * k} for c in "ab" for k in range(3)]
    path = tmp_path / "calibration_verification.json"
    path.write_text(json.dumps(rows))
    table = G.calibration_table(path)
    assert table["cases"] == 2 and table["chunks"][2]["median"] == 0.2


def training():
    run = {"chunks": [1], "cases": ["a:42"], "rank": 4, "lr": 1e-4, "steps": 1, "layers": 2}
    run["orders"] = 1
    run |= {"layers_total": 2, "adapter_targets": 8, "profile": "strict_bf16"}
    run |= {"base_untouched": True, "losses": {"flow/a/42": {"1": 0.5}}, "updates": {"flow": [0.5]}}
    return {"runs": {"bf16": run, "quant": copy.deepcopy(run)}, "repeat_bitwise": True}


@pytest.mark.parametrize(
    "name, breakage",
    [
        (None, lambda t: None),
        ("training_arms_share_settings", lambda t: t["runs"]["quant"].update(lr=1.0)),
        (
            "training_on_all_layers_under_strict",
            lambda t: t["runs"]["quant"].update(layers_total=3),
        ),
        ("training_repeat_bitwise", lambda t: t.pop("repeat_bitwise")),
        ("base_untouched", lambda t: t["runs"]["quant"].update(base_untouched=False)),
        (
            "training_losses_finite",
            lambda t: t["runs"]["quant"]["updates"].update(flow=[float("inf")]),
        ),
    ],
)
def test_training_gates(name, breakage):
    t, checks = training(), G.Checks()
    breakage(t)
    G.check_training(checks, "avatar-mini", t)
    got = {c["name"].split(".")[1] for c in checks.rows if not c["pass"]}
    assert got == ({name} if name else set())


def test_charts_are_drawn_from_a_report(tmp_path):
    pytest.importorskip("matplotlib")
    from benchmarks.vidu_s3 import plot_row47_quant as plot

    private = tmp_path / "private"
    for seed in (42, 43):
        (private / f"a-s{seed}").mkdir(parents=True)
        latents = {"bf16.free": [torch.full((2,), float(seed))] * CHUNKS}
        torch.save(latents, private / f"a-s{seed}" / "latents.pt")
    arm = {
        "gradient": [{"loss": "flow", "cosine": c} for c in (0.5, 0.9)],
        "update": {f"flow/{o}/{k}": {"cosine": 0.8} for o in (0, 1) for k in (1, 9)},
    }
    report = {
        "models": {"avatar-mini": G.report_run(ranks(), tmp_path)},
        "training": {
            "avatar-mini": {"arms": dict.fromkeys(("strict", "quant", "seed", "noise"), arm)}
        },
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    assert plot.main([str(path), "--out", str(tmp_path / "charts")]) == 0
    names = {p.name for p in (tmp_path / "charts").iterdir()}
    assert names == {"drift.png", "one_chunk.png", "layers.png", "training.png"}
