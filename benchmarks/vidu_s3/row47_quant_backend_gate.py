# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 47 (``abl_quant_backend``): gate and report over the recorded runs.

Reads the output directories of ``row47_quant_rollout.py`` (one per model) and, when given, the
report of ``row47_quant_training.py compare``. It runs no model and needs no GPU.

Gated, because a comparison that fails one of these says nothing about the quantizer:

* every arm ran the same chunks, denoising steps and evaluations, on bitwise the same noise;
* a second run of the first chunks gives equal rows, and the instrumented arms give the latents
  of the untouched release bitwise;
* every latent is finite on every rank;
* the quantized arm ran the quantized kernels on every rank, equally often, on every quantized
  layer; the BF16 arms never did;
* both exports come from one checkpoint (tensors stored as BF16 in both are bitwise equal);
* the strict profile refuses the quantized backbone.

Never gated: the gaps. The report gives them as normalized mean squared errors
``NMSE = |x - ref|^2 / |ref|^2`` of the chunk latent (relative L2 is its square root), next to the
gap between two BF16 kernels (``strict``, the floor) and between two noise seeds of the BF16
rollout (``other_seed``: latents that share nothing but the conditioning).

Usage::

    row47_quant_backend_gate.py RUN_DIR... --out report.json [--calibration MODEL_ROOT]
        [--training compare.json ...]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from rl_engine.models.vidu_s3 import profile as P  # noqa: E402

SCHEMA = "vidu_s3.row47_gate.v1"
WORLD = 4
QUANT_CALLS = {"int8": ("int8",), "w4a8": ("w4a8", "w4a8_experts")}
MODES = ("free", "chunk", "step", "layer")
ARMS = ("strict", "quant")

Row = Mapping[str, Any]


class Checks:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def add(self, name: str, ok: bool, **info: Any) -> None:
        self.rows.append({"name": name, "pass": bool(ok), **info})
        print(f"[{'OK ' if ok else 'BAD'}] {name} {info or ''}", flush=True)

    @property
    def passed(self) -> bool:
        return bool(self.rows) and all(r["pass"] for r in self.rows)


def load_run(root: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(root.glob("rollout-rank*.json"))]


# --------------------------------------------------------------------------------------- checks


def key(row: Row) -> tuple[Any, ...]:
    return row["case"], row["seed"], row["arm"], row["mode"], row["chunk"]


def expected_keys(cases: Iterable[Row], detail_every: int) -> set[tuple[Any, ...]]:
    out: set[tuple[Any, ...]] = set()
    for c in cases:
        for chunk in range(c["chunks"]):
            at = (c["name"], c["seed"])
            out.add((*at, "bf16", "free", chunk))
            for arm in ARMS:
                for mode in MODES:
                    if mode in ("free", "chunk") or chunk % detail_every == 0:
                        out.add((*at, arm, mode, chunk))
    return out


def check_sequence(ranks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What went wrong with the pairing of the arms; empty lists when nothing did."""
    want = expected_keys(ranks[0]["cases"], ranks[0]["detail_every"])
    missing = [i for i, r in enumerate(ranks) if {key(x) for x in r["rows"]} != want]
    doubled = [i for i, r in enumerate(ranks) if len(r["rows"]) != len(want)]
    noise = [
        [i, *key(x)]
        for i, r in enumerate(ranks)
        for x in r["rows"]
        if x["arm"] != "bf16" and x.get("first_input_equal") is not True
    ]
    steps = [
        list(key(x))
        for x in ranks[0]["rows"]
        if x["arm"] != "bf16" and not x.get("evaluations") == len(x["steps"]) == len(x["sums"])
    ]
    return {
        "ranks_with_other_rows": sorted({*missing, *doubled}),
        "other_noise": noise[:5],
        "other_steps": steps[:5],
    }


def check_calls(ranks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Quantized calls per arm and rank, and every place that breaks the rule."""
    labels = QUANT_CALLS[ranks[0]["backend"]]
    every = {x for group in QUANT_CALLS.values() for x in group}
    bad = []
    for i, r in enumerate(ranks):
        for x in r["rows"]:
            if x["arm"] == "quant":
                counts = tuple(x["calls"].get(n, 0) for n in labels)
                ok = all(counts) and not any(x["calls"].get(n) for n in every - set(labels))
                ok &= x["calls"] == ranks[0]["_calls"].get(key(x))  # absent: a row rank 0 lacks
            else:
                ok = not any(x["calls"].get(n) for n in every)
                ok &= x["arm"] != "strict" or x["calls"].get("strict", 0) > 0
            if not ok:
                bad.append([i, *key(x), dict(x["calls"])])
    totals = [
        sum(x["calls"].get(n, 0) for x in r["rows"] if x["arm"] == "quant" for n in labels)
        for r in ranks
    ]
    return {"bad": bad[:5], "quantized_calls_per_rank": totals}


def strict_refuses(model: str, backend: str) -> bool:
    """The strict profile must reject this backbone, its GEMM and, on Pro, its experts."""
    selected = P.select_profile(model, None).profile
    moe = backend if model.endswith("pro") else "n/a"
    try:
        P.require(selected, checkpoint=backend, gemm=backend, moe=moe)
    except P.ProfileError:
        return selected.strict and bool(P.check_runtime(selected, checkpoint=backend))
    return False


def check_run(checks: Checks, ranks: list[dict[str, Any]]) -> None:
    model, first = ranks[0]["model"], ranks[0]
    first["_calls"] = {key(x): x["calls"] for x in first["rows"]}
    same = all(r["model"] == model and r["schema"] == first["schema"] for r in ranks)
    checks.add(
        f"{model}.all_ranks_reported", same and [r["rank"] for r in ranks] == [*range(WORLD)]
    )
    seq = check_sequence(ranks)
    checks.add(f"{model}.arms_share_chunks_steps_and_noise", not any(seq.values()), **seq)
    reps = [r["repeats"] for r in ranks]
    checks.add(
        f"{model}.repeat_bitwise", all(r["rows_equal"] for r in reps), chunks=reps[0]["chunks"]
    )
    checks.add(
        f"{model}.instrumented_equals_release",
        reps[0]["bf16_equals_release"] and reps[0]["quant_equals_release"],
        chunks=reps[0]["chunks"],
    )
    checks.add(f"{model}.finite", all(x["finite"] for r in ranks for x in r["rows"]))
    calls = check_calls(ranks)
    checks.add(f"{model}.quantized_kernels_ran_on_every_rank", not calls["bad"], **calls)
    missing = sorted({n for r in ranks for n in r["not_served"]})
    checks.add(
        f"{model}.every_quantized_layer_served",
        not missing and all(r["quantized_layers"] > 0 for r in ranks),
        layers=first["quantized_layers"],
        missing=missing[:3],
    )
    exports = first.get("exports")
    checks.add(
        f"{model}.exports_of_one_checkpoint",
        bool(exports)
        and exports["shared_tensors_compared"] > 0
        and exports["shared_tensors_different"] == 0
        and exports["source_header_equal"] is not False,
        **(exports or {}),
    )
    checks.add(
        f"{model}.strict_profile_refuses_{first['backend']}",
        strict_refuses(model, first["backend"]),
    )


# --------------------------------------------------------------------------------------- report


def spread(values: Iterable[float]) -> dict[str, float]:
    v = sorted(values)
    n = len(v)
    mid = v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2
    return {"median": mid, "min": v[0], "max": v[-1], "n": n}


def ratio(pair: Sequence[float]) -> float:
    """``d2 / r2``; an all-zero reference gives 0 only when nothing differs, else infinity."""
    return pair[0] / pair[1] if pair[1] else (math.inf if pair[0] else 0.0)


def chunk_table(rows: Iterable[Row]) -> dict[str, dict[int, dict[str, float]]]:
    """``arm.mode`` to chunk to the NMSE of the chunk latent over cases and seeds."""
    by: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for x in rows:
        if x["arm"] != "bf16":
            by[f"{x['arm']}.{x['mode']}"][x["chunk"]].append(ratio((x["d2"], x["r2"])))
    return {k: {c: spread(v) for c, v in sorted(t.items())} for k, t in by.items()}


def step_table(rows: Iterable[Row], first_body: int) -> dict[str, dict[int, dict[str, float]]]:
    """``arm.mode`` to denoising step to the NMSE of the velocity (body chunks)."""
    by: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for x in rows:
        if x["arm"] != "bf16" and x["chunk"] >= first_body:
            for step, sums in zip(x["steps"], x["sums"], strict=True):
                by[f"{x['arm']}.{x['mode']}"][step].append(ratio(sums[0]))
    return {k: {c: spread(v) for c, v in sorted(t.items())} for k, t in by.items()}


def layer_table(rows: Iterable[Row], first_body: int) -> dict[str, dict[int, dict[str, float]]]:
    """``arm.mode`` to block to the NMSE of its video output (body chunks, all steps)."""
    by: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for x in rows:
        if x["arm"] != "bf16" and x["chunk"] >= first_body and x["mode"] in ("step", "layer"):
            for sums in x["sums"]:
                for layer, pair in enumerate(sums[1:]):
                    by[f"{x['arm']}.{x['mode']}"][layer].append(ratio(pair))
    return {k: {c: spread(v) for c, v in sorted(t.items())} for k, t in by.items()}


def by_session(rows: Iterable[Row], first_body: int) -> list[dict[str, Any]]:
    """Per case and seed: mean chunk NMSE of each arm, free and with forced history."""
    by: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for x in rows:
        if x["arm"] != "bf16" and x["mode"] in ("free", "chunk") and x["chunk"] >= first_body:
            by[x["case"], x["seed"]][f"{x['arm']}.{x['mode']}"].append(ratio((x["d2"], x["r2"])))
    return [
        {"case": c, "seed": s, **{k: sum(v) / len(v) for k, v in t.items()}}
        for (c, s), t in sorted(by.items())
    ]


def other_seed_table(private: pathlib.Path, names: Iterable[str]) -> dict[int, dict[str, float]]:
    """NMSE between BF16 rollouts of one case under two noise seeds, per chunk."""
    import torch

    found: dict[str, list[pathlib.Path]] = defaultdict(list)
    for p in sorted(private.glob("*/latents.pt")):
        found[p.parent.name.rsplit("-s", 1)[0]].append(p)
    cases = {name: found[name] for name in names if name in found}
    by: dict[int, list[float]] = defaultdict(list)
    for paths in cases.values():
        runs = [torch.load(p, weights_only=True)["bf16.free"] for p in paths]
        for a, b in combinations(runs, 2):
            for chunk, (x, y) in enumerate(zip(a, b, strict=True)):
                x, y = x.double(), y.double()
                by[chunk].append(ratio((float((x - y).square().sum()), float(y.square().sum()))))
    return {c: spread(v) for c, v in sorted(by.items())}


def calibration_table(path: pathlib.Path) -> dict[str, Any]:
    """The released per-chunk NMSE, by chunk over its cases."""
    rows = json.loads(path.read_text())
    by: dict[int, list[float]] = defaultdict(list)
    for r in rows:
        by[r["chunk"]].append(r["nmse"])
    return {
        "cases": len({r["case"] for r in rows}),
        "chunks": {c: spread(v) for c, v in sorted(by.items())},
    }


def report_run(ranks: list[dict[str, Any]], root: pathlib.Path) -> dict[str, Any]:
    first = ranks[0]
    first_body = 1 if first["model"].startswith("avatar") else 0
    groups: dict[str, list[Row]] = defaultdict(list)
    resolution = {c["name"]: str(c.get("resolution", 512)) for c in first["cases"]}
    for x in first["rows"]:
        groups[resolution[x["case"]]].append(x)
    main = groups.get("512") or first["rows"]
    seconds = defaultdict(list)
    for x in main:
        if x["mode"] == "free" and x["chunk"] >= first_body:
            seconds[x["arm"]].append(x["seconds"])
    return {
        "model": first["model"],
        "backend": first["backend"],
        "cases": first["cases"],
        "chunk_nmse": {res: chunk_table(rows) for res, rows in groups.items()},
        "step_nmse": step_table(main, first_body),
        "layer_nmse": layer_table(main, first_body),
        "sessions": by_session(first["rows"], first_body),
        "other_seed_nmse": {
            res: other_seed_table(root / "private", [n for n, r in resolution.items() if r == res])
            for res in groups
        },
        "chunk_seconds_with_taps": {k: spread(v)["median"] for k, v in seconds.items()},
        "peak_memory_gib": max(r["peak_memory_gib"] for r in ranks),
        "cpu_threads": first["cpu_threads"],
        "env": first["env"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("runs", nargs="+", type=pathlib.Path)
    ap.add_argument("--calibration", type=pathlib.Path, help="root with <model>/backbone/quantized")
    ap.add_argument("--training", nargs="*", type=pathlib.Path, default=[])
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args()
    checks, models = Checks(), {}
    threads = set()
    for root in a.runs:
        ranks = load_run(root)
        if len(ranks) != WORLD:
            checks.add(f"{root.name}.all_ranks_reported", False, ranks=len(ranks))
            continue
        check_run(checks, ranks)
        rep = report_run(ranks, root)
        threads.add(rep["cpu_threads"])
        if a.calibration:
            directory = a.calibration / rep["model"] / "backbone" / "quantized"
            checks.add(
                f"{rep['model']}.checkpoint_is_{rep['backend']}",
                P.checkpoint_precision(directory) == rep["backend"],
            )
            released = directory / "calibration_verification.json"
            if released.exists():
                rep["released_calibration"] = calibration_table(released)
        models[rep["model"]] = rep
    training = {}
    for path in a.training:
        t = json.loads(path.read_text())
        model = next(iter(t["runs"].values()))["model"]
        check_training(checks, model, t)
        threads |= {r["cpu_threads"] for r in t["runs"].values()}
        training[model] = t
    checks.add("one_cpu_thread_count", len(threads) == 1, threads=sorted(threads))
    out = {
        "schema": SCHEMA,
        "pass": checks.passed,
        "checks": checks.rows,
        "models": models,
        "training": training,
    }
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"row 47: {sum(r['pass'] for r in checks.rows)}/{len(checks.rows)} pass={checks.passed}")
    return 0 if checks.passed else 1


SAME_SETTINGS = "chunks cases rank lr steps orders layers adapter_targets profile".split()


def check_training(checks: Checks, model: str, t: Mapping[str, Any]) -> None:
    runs = t["runs"]
    first = next(iter(runs.values()))
    differ = [k for k in SAME_SETTINGS if any(r[k] != first[k] for r in runs.values())]
    checks.add(f"{model}.training_arms_share_settings", not differ, differ=differ)
    checks.add(
        f"{model}.training_on_all_layers_under_strict",
        all(r["layers"] == r["layers_total"] and r["profile"] == P.STRICT for r in runs.values()),
    )
    checks.add(f"{model}.training_repeat_bitwise", t.get("repeat_bitwise") is True)
    checks.add(f"{model}.base_untouched", all(r["base_untouched"] for r in runs.values()))
    finite = [
        v
        for r in runs.values()
        for v in [*(x for c in r["losses"].values() for x in c.values())]
        + [x for curve in r["updates"].values() for x in curve]
    ]
    checks.add(f"{model}.training_losses_finite", bool(finite) and all(v - v == 0 for v in finite))


if __name__ == "__main__":
    sys.exit(main())
