# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 46: attention-backend ablation inside the released Vidu S3 engine.

Runs the row 40 recorder around the released offline CLI (four GPUs) with the attention swapped
at the engine's call sites (the row 55 arm) and compares the trajectories it produces:

* ``golden``: BF16 inputs, fp32 math, the RL-Kernel reference attention (the BF16 reference here);
* ``native``: the released kernel (FlashAttention on data-center Blackwell, SageAttention INT8 QK /
  FP8 PV on Hopper);
* ``sage_ref``: the row 23 statement of SageAttention's quantisers (smooth K, per-thread INT8 Q and
  K, per-channel FP8 V), fp64 attention on the dequantised values: the quantisation error of the
  Sage arm on any GPU, without its kernel's accumulation order.

Drift is measured on what the engine emits per call, against the ``golden`` run: backbone chunk
latents, refiner window latents and decoded frames (PSNR), as relative L2, largest absolute
difference and the fraction of bitwise-equal values. The ``sage_ref`` run also runs with the shadow
mode to give the attention-level distance to the native kernel.

Gated: ``sage_ref`` repeats bitwise; all arms ran the same sequence of engine calls; all values
finite; the attention-level distance stays under ``--max-rel-l2``; drift series are complete.
Reported, not gated: the drift tables and their growth over chunks, per-chunk latency. Not covered:
Sparge / SLA (their libraries are not part of the engine environment) and reward impact (reward
models stay outside RL-Kernel, row 43). Latents and frames stay in the runs' private directories.

Usage::

    python row46_attention_ablation_gate.py --upstream U --model-root M --out OUT \
        -- avatar --variant mini --duration 4
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
RECORDER = HERE.parent / "native_baseline.py"
ROLES = ("backbone", "refiner", "decode")


# ----------------------------------------------------------------------------- pure helpers
def drift(ref: Any, x: Any) -> dict[str, float]:
    """Distance of ``x`` from ``ref`` (tensors of equal shape), in float64."""
    a, b = ref.double(), x.double()
    diff = a - b
    dist, denom = float(diff.norm()), float(a.norm())
    # Infinite, never zero, when undefined (zero reference with a nonzero x, or a NaN): the
    # drift_finite check then fails.
    undefined = math.isnan(dist) or math.isnan(denom) or (denom == 0 and dist > 0)
    return {
        "rel_l2": math.inf if undefined else (dist / denom if denom > 0 else 0.0),
        "max_abs": float(diff.abs().max()),
        "equal_fraction": float((ref == x).double().mean()),
    }


def psnr(ref: Any, x: Any) -> float:
    a, b = ref.double(), x.double()
    mse = float(((a - b) ** 2).mean())
    span = float(a.max() - a.min()) or 1.0  # a constant reference has no range
    return math.inf if mse == 0 else 10 * math.log10(span * span / mse)


def series_stats(values: list[float]) -> dict[str, float]:
    third = max(1, len(values) // 3)
    early, late = values[:third], values[-third:]
    mean = sum(values) / len(values)
    e = sum(early) / len(early)
    return {
        "max": max(values),
        "mean": mean,
        "early_mean": e,
        "late_mean": sum(late) / len(late),
        "late_over_early": (sum(late) / len(late)) / e if e > 0 else math.inf,
    }


def load_latents(run: Path, rep: int = 0) -> dict[str, list[Any]]:
    import torch

    d = run / f"rep{rep}" / "private" / "latents"
    out: dict[str, list[Any]] = {}
    for role in ROLES:
        files = sorted(d.glob(f"{role}_*.pt"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
        out[role] = [torch.load(f, map_location="cpu") for f in files]
    return out


def compare_arms(ref: dict[str, list[Any]], other: dict[str, list[Any]]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for role in ROLES:
        a, b = ref[role], other[role]
        if len(a) != len(b):
            res[role] = {"error": f"{len(a)} vs {len(b)} outputs"}
            continue
        if role == "decode":
            vals = [psnr(x, y) for x, y in zip(a, b)]
            res[role] = {"psnr_db": vals, "min_psnr_db": min(vals) if vals else None}
        else:
            rows = [drift(x, y) for x, y in zip(a, b)]
            res[role] = {
                "per_call": rows,
                "rel_l2": series_stats([r["rel_l2"] for r in rows]) if rows else None,
                "max_abs": max((r["max_abs"] for r in rows), default=None),
            }
    return res


def saved_outputs(entry: dict[str, Any] | None) -> int:
    """How many engine outputs one role of :func:`compare_arms` compared."""
    if not entry or "error" in entry:
        return 0
    return len(entry["psnr_db"] if "psnr_db" in entry else entry["per_call"])


def build_report(
    reports: dict[str, dict[str, Any]],
    repeats_equal: bool,
    drifts: dict[str, dict[str, Any]],
    max_rel_l2: float,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def flag(name: str, ok: bool, **info: Any) -> None:
        checks.append({"name": name, "pass": bool(ok), **info})

    flag("sage_ref_repeats_bitwise", repeats_equal)
    base = reports["golden"]["outputs"]
    flag(
        "same_engine_call_sequence",
        all(r["outputs"] == base for r in reports.values()),
        outputs=base,
    )
    flag("all_finite", all(r["finite"] for r in reports.values()))
    cons = reports["sage_ref_shadow"]["arm"].get("consistency", [])
    worst = max((c["max_rel_l2"] for c in cons), default=None)
    flag(
        "sage_ref_attention_distance_to_native_within_bound",
        worst is not None and worst <= max_rel_l2,
        worst_max_rel_l2=worst,
        bound=max_rel_l2,
    )
    # one saved latent / frame window per engine call of every role, and at least one of each
    expected = {role: base.get(role, {}).get("calls", 0) for role in ROLES}
    compared = {k: {role: saved_outputs(d.get(role)) for role in ROLES} for k, d in drifts.items()}
    flag(
        "drift_series_complete",
        bool(compared)
        and all(n > 0 for n in expected.values())
        and all(c == expected for c in compared.values()),
        expected=expected,
        compared=compared,
    )
    finite = all(
        math.isfinite(r["rel_l2"])
        for d in drifts.values()
        for role in ("backbone", "refiner")
        for r in d[role].get("per_call", [])
    )
    flag("drift_finite", finite)
    native_is_sage = reports["native"]["env"]["attention_path"].startswith("sageattn")
    lat = {}
    for name in ("native", "golden", "sage_ref"):
        s = reports[name]["latency"].get("backbone", {}).get("steady")
        if s and s.get("count"):
            lat[name] = {"backbone_p50_seconds": s["p50"], "calls": s["count"]}
    return {
        "schema": "vidu_s3.row46_ablation.v1",
        "gate": "vidu_s3.row46_attention_ablation (RFC #1015 row 46)",
        "pass": all(c["pass"] for c in checks),
        "checks": checks,
        "env": {
            k: reports["native"]["env"][k] for k in ("torch", "gpu", "capability", "attention_path")
        },
        "reference": "golden (BF16 inputs, fp32 math)",
        "drift_vs_golden": {k: v for k, v in drifts.items() if k.endswith("_vs_golden")},
        "drift_sage_ref_vs_native": drifts.get("sage_ref_vs_native"),
        "attention_distance_sage_ref_to_native": cons,
        "latency_steady_seconds": lat,
        "not_covered": [
            "Sparge / SLA arms (their libraries are not part of the engine environment)",
            "reward impact (reward models stay outside RL-Kernel, row 43)",
            "the refiner's attention: every arm runs the native kernel there",
            *(
                []
                if native_is_sage
                else ["the real SageAttention kernel on this GPU (sage_ref is its quantisers only)"]
            ),
        ],
    }


# ----------------------------------------------------------------------------- orchestration
def run_recorder(
    args: argparse.Namespace, name: str, extra: list[str], cli: list[str], repeat: int
) -> Path:
    out = Path(args.out) / name
    if args.reuse and (out / f"rep{repeat - 1}" / "native_report.json").exists():
        print(f"[row46] {name}: reusing finished run", flush=True)
        return out
    cmd = [
        sys.executable,
        str(RECORDER),
        "run",
        "--upstream",
        args.upstream,
        "--model-root",
        args.model_root,
        "--out",
        str(out),
        "--repeat",
        str(repeat),
        "--keep-latents",
        *extra,
        "--",
        *cli,
    ]
    print(f"[row46] {name} ...", flush=True)
    rc = subprocess.call(cmd)
    if rc != 0:
        raise SystemExit(f"[row46] {name} failed with rc={rc}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--model-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rel-l2", type=float, default=0.25)
    ap.add_argument("--reuse", action="store_true")
    argv = sys.argv[1:]
    cli: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, cli = argv[:i], argv[i + 1 :]
    args = ap.parse_args(argv)
    if not cli:
        ap.error("pass the released CLI arguments after --")
    nat = run_recorder(args, "native", [], cli, 1)
    gol = run_recorder(args, "golden", ["--arm", "rlkernel"], cli, 1)
    sag = run_recorder(args, "sage_ref", ["--arm", "rlkernel", "--backend", "sage_ref"], cli, 2)
    shd = run_recorder(
        args, "sage_ref_shadow", ["--arm", "rlkernel", "--backend", "sage_ref", "--shadow"], cli, 1
    )
    reports = {
        "native": json.loads((nat / "rep0" / "native_report.json").read_text()),
        "golden": json.loads((gol / "rep0" / "native_report.json").read_text()),
        "sage_ref": json.loads((sag / "rep0" / "native_report.json").read_text()),
        "sage_ref_shadow": json.loads((shd / "rep0" / "native_report.json").read_text()),
    }
    repeats = json.loads((sag / "repeat_compare.json").read_text())["bitwise_equal"]
    lat = {k: load_latents(v) for k, v in (("native", nat), ("golden", gol), ("sage_ref", sag))}
    drifts = {
        "native_vs_golden": compare_arms(lat["golden"], lat["native"]),
        "sage_ref_vs_golden": compare_arms(lat["golden"], lat["sage_ref"]),
        "sage_ref_vs_native": compare_arms(lat["native"], lat["sage_ref"]),
    }
    report = build_report(reports, repeats, drifts, args.max_rel_l2)
    (Path(args.out) / "ablation_report.json").write_text(json.dumps(report, indent=1) + "\n")
    for c in report["checks"]:
        print(f"[{'OK ' if c['pass'] else 'BAD'}] {c['name']}")
    print(f"{report['gate']}: pass={report['pass']}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
