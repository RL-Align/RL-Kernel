# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 55: released engine vs the released engine on the full strict kernel set.

Runs the row 40 recorder around the released offline CLI (four GPUs) and writes one report.
Both arms load the same BF16 backbone export, so the only difference is the kernels:

* ``native``: the released engine's own BF16 kernels, repeated;
* ``strict``: every numeric backbone operator on the strict RL-Kernel kernel
  (:mod:`benchmarks.vidu_s3.native_strict_arm`), repeated;
* ``strict-shadow``: one strict run that also calls the native operator on every input and
  audits what ran outside the call sites (its latency is not used);
* ``native-profile`` / ``strict-profile``: CUDA-event time per operator family (the events add
  overhead, so these runs only split the time);
* ``released``: with ``--released-model-root``, the engine as published (quantized backbone).

Gated: both BF16 arms repeat bitwise; the timed runs give the bytes of the instrumented ones
(an editing chunk is a CUDA graph when timed and eager when instrumented); every rank ran strict
kernels; both arms loaded BF16 and made the same engine calls; the audit found nothing outside
the call sites; all values finite; every family stays within ``--max-rel-l2`` of its native
operator. The 10 % latency bar is reported as ``performance.met`` and does not decide ``pass``.
Reward curves are not produced: reward models stay outside RL-Kernel (row 43).

Usage (stdlib only)::

    python row55_strict_gate.py --upstream U --model-root BF16 --overlay SITE --out OUT \
        [--released-model-root M] -- avatar --variant mini --duration 30
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean, median
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import row55_e2e_gate as e2e  # noqa: E402

LATENCY_BAR = 1.10
WARMUP_CALLS = 2
FILL_CALLS = 5  # steady calls 2 to 6: the KV cache is still growing in every released variant
BF16 = ["--backbone-gemm-backend", "bf16"]


def series(reports: list[dict[str, Any]], role: str) -> list[float]:
    """Steady per-call seconds (slowest rank) pooled over the repeats."""
    return [
        s
        for r in reports
        if role in r["latency"]
        for s in r["latency"][role]["per_call_seconds"][WARMUP_CALLS:]
    ]


def full_cache(reports: list[dict[str, Any]], role: str) -> list[float]:
    """The second half of each run, where the KV cache has stopped growing."""
    out: list[float] = []
    for r in reports:
        calls = r["latency"].get(role, {}).get("per_call_seconds", [])[WARMUP_CALLS:]
        out += calls[len(calls) // 2 :]
    return out


def same_ledger(a: Path, b: Path, ranks: int) -> bool:
    """Whether two runs recorded the same entries (every chunk, every rank)."""
    for k in range(ranks):
        x, y = (
            json.loads((d / "private" / f"ledger-rank{k}.json").read_text())["entries"]
            for d in (a, b)
        )
        if not x or x != y:
            return False
    return True


def latency(arms: dict[str, list[dict[str, Any]]], role: str) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for name, reports in arms.items():
        s, late = series(reports, role), full_cache(reports, role)
        if not s:
            continue
        rows[name] = {
            "calls": len(s),
            "p50": median(s),
            "p90": sorted(s)[min(len(s) - 1, int(0.9 * len(s)))],
            "p50_second_half": median(late),
            # the last run is warm: it compiles nothing
            "p50_filling_cache": median(series(reports[-1:], role)[:FILL_CALLS]),
            "p50_per_repeat": [median(series([r], role)) for r in reports],
            # a first run also compiles kernels for shapes it meets mid-stream
            "max_per_repeat": [max(series([r], role)) for r in reports],
            "per_chunk_seconds": series(reports[-1:], role),
        }
    return rows


def operator_split(native: dict[str, Any], strict: dict[str, Any]) -> list[dict[str, Any]]:
    """Per family: native ms, strict ms, difference; the largest slowdown first."""
    n, s = (r["arm"]["strict"]["operator_ms"] for r in (native, strict))
    rows = [
        {"family": f, "native_ms": n.get(f, 0.0), "strict_ms": s.get(f, 0.0)}
        for f in sorted(set(n) | set(s))
    ]
    totals = [1e3 * mean(series([r], "backbone")) for r in (native, strict)]
    rows.append(
        {
            "family": "outside the call sites",
            "native_ms": totals[0] - sum(n.values()),
            "strict_ms": totals[1] - sum(s.values()),
        }
    )
    for r in rows:
        r["delta_ms"] = r["strict_ms"] - r["native_ms"]
    return sorted(rows, key=lambda r: -r["delta_ms"])


def backbone_quantization(report: dict[str, Any]) -> list[str]:
    return [c["quantization"] for c in report["upstream"]["checkpoints"] if c["role"] == "backbone"]


def build_report(
    native: list[dict[str, Any]],
    strict: list[dict[str, Any]],
    shadow: dict[str, Any],
    profile: tuple[dict[str, Any], dict[str, Any]] | None,
    released: list[dict[str, Any]],
    repeats: dict[str, bool],
    first_divergence: dict[str, Any] | None,
    instrumented: dict[str, bool],
    max_rel_l2: float,
    bound_reason: str | None = None,
) -> dict[str, Any]:
    n, s = native[0], strict[0]
    checks: list[dict[str, Any]] = []

    def flag(name: str, ok: bool, **info: Any) -> None:
        checks.append({"name": name, "pass": bool(ok), **info})

    arm, shd = s["arm"]["strict"], shadow["arm"]["strict"]
    flag("native_repeats_bitwise", repeats["native"])
    flag("strict_repeats_bitwise", repeats["strict"])
    flag(
        "timed_runs_equal_the_instrumented_runs",
        bool(instrumented) and all(instrumented.values()),
        pairs=instrumented,
    )
    calls = arm["calls_per_rank"]
    needed = {"attention", "linear", "mlp", "norm", "qk_norm", "rope", "rope_table"}
    flag(
        "strict_kernels_ran_on_every_rank",
        len(calls) == s["ranks"] and all(needed <= {k for k, v in c.items() if v} for c in calls),
        calls=calls,
    )
    flag("native_arm_is_native", n["arm"]["name"] == "native" and not n["arm"]["patched"])
    flag(
        "both_arms_loaded_bf16",
        all(backbone_quantization(r) == ["bf16"] for r in (*native, *strict, shadow)),
    )
    flag("same_engine_call_sequence", n["outputs"] == s["outputs"], outputs=n["outputs"])
    flag("all_finite", all(r["finite"] for r in (*native, *strict, shadow, *released)))
    audit = shd["audit"]
    flag(
        "nothing_numeric_outside_the_call_sites",
        audit["ranks"] == shadow["ranks"] and not audit["not_allowed"],
        not_allowed=audit["not_allowed"],
    )
    families = shd["distances"]["families"]
    worst = {f: row["max_rel_l2"] for f, row in families.items()}
    flag(
        "distance_to_native_within_bound",
        bool(worst) and set(families) >= needed and max(worst.values()) <= max_rel_l2,
        worst_max_rel_l2=worst,
        bound=max_rel_l2,
    )

    arms_bf16 = ("native", "strict")
    arms = {"released": released, "native": native, "strict": strict}
    lat = {role: latency(arms, role) for role in ("backbone", "refiner", "decode")}
    base, ours = lat["backbone"]["native"], lat["backbone"]["strict"]
    ratio = ours["p50"] / base["p50"]
    video = n["realtime"]["chunk_seconds_of_video"]
    performance = {
        "bar": f"strict backbone p50 at most {LATENCY_BAR:.2f}x native BF16",
        "ratio_p50": ratio,
        "ratio_p50_second_half": ours["p50_second_half"] / base["p50_second_half"],
        "met": ratio <= LATENCY_BAR,
        "ratio_p50_filling_cache": ours["p50_filling_cache"] / base["p50_filling_cache"],
        "video_seconds_per_second": {k: video / v["p50"] for k, v in lat["backbone"].items()},
    }
    if released:
        performance["ratio_p50_to_released"] = ours["p50"] / lat["backbone"]["released"]["p50"]
    return {
        "schema": "vidu_s3.row55_strict.v1",
        "gate": "vidu_s3.row55_native_vs_strict_kernels (RFC #1015 row 55)",
        "pass": all(c["pass"] for c in checks),
        "checks": checks,
        "config": {
            k: n["config"][k]
            for k in ("task", "variant", "duration", "seed", "upstream_code_revision", "inputs")
        },
        "env": {k: n["env"][k] for k in ("torch", "gpu", "capability", "attention_path")},
        "released_backbone_quantization": (
            backbone_quantization(released[0]) if released else None
        ),
        "strict_arm": {"patched": len(s["arm"]["patched"]), "kernels": arm["kernels"]},
        "distance_bound": {"value": max_rel_l2, "reason": bound_reason},
        "distance_per_family": families,
        "distance_per_engine_call": shd["distances"]["per_engine_call"],
        "audit": audit,
        "warmup_calls": WARMUP_CALLS,
        "latency_steady_seconds": lat,
        "performance": performance,
        "operator_split_ms": operator_split(*profile) if profile else None,
        "profile_run_p50": (
            dict(zip(arms_bf16, (median(series([r], "backbone")) for r in profile)))
            if profile
            else None
        ),
        "first_ledger_divergence": first_divergence,
        "not_covered": [
            "reward curves (reward models stay outside RL-Kernel, row 43)",
            "the refiner and the VAE: released kernels in every arm",
            "the AdaLN tables: built once on the CPU by the released constructor in every arm",
        ],
    }


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--model-root", required=True, help="model root whose backbone is BF16")
    ap.add_argument("--released-model-root", help="also time the engine as published")
    ap.add_argument("--overlay", help="site directory with the packages FA4 needs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=2, help="runs per BF16 arm, at least 2")
    ap.add_argument("--max-rel-l2", type=float, default=e2e.DEFAULT_MAX_REL_L2)
    ap.add_argument("--max-rel-l2-reason", help="needed for a bound looser than the default")
    ap.add_argument("--reuse", action="store_true", help="skip runs whose reports already exist")
    cli: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, cli = argv[:i], argv[i + 1 :]
    args = ap.parse_args(argv)
    if not cli:
        ap.error("pass the released CLI arguments after --")
    if args.repeat < 2:
        ap.error("--repeat must be at least 2: the gate checks that both arms repeat bitwise")
    if args.max_rel_l2 > e2e.DEFAULT_MAX_REL_L2 and not args.max_rel_l2_reason:
        ap.error(f"a bound looser than {e2e.DEFAULT_MAX_REL_L2} needs --max-rel-l2-reason")
    return args, cli


def main() -> int:
    args, cli = parse_args(sys.argv[1:])
    out = Path(args.out)
    strict = ["--arm", "strict", *BF16, *(["--overlay", args.overlay] if args.overlay else [])]
    nat = e2e.run_recorder(args, "native", BF16, cli, args.repeat)
    stc = e2e.run_recorder(args, "strict", strict, cli, args.repeat)
    released = []
    if args.released_model_root:
        root = argparse.Namespace(**{**vars(args), "model_root": args.released_model_root})
        released = [e2e.load(e2e.run_recorder(root, "released", [], cli, 1), 0)]
    nat_prof = e2e.run_recorder(args, "native-profile", [*BF16, "--profile"], cli, 1)
    stc_prof = e2e.run_recorder(args, "strict-profile", [*strict, "--profile"], cli, 1)
    shd = e2e.run_recorder(args, "strict-shadow", [*strict, "--shadow"], cli, 1)
    repeats = {
        k: json.loads((d / "repeat_compare.json").read_text())["bitwise_equal"]
        for k, d in (("native", nat), ("strict", stc))
    }
    cross = out / "cross_compare.json"
    pair = [str(nat / "rep0"), str(stc / "rep0")]
    subprocess.run(
        [sys.executable, str(e2e.RECORDER), "compare", *pair, "--out", str(cross)],
        capture_output=True,
    )
    per_rank = json.loads(cross.read_text())["per_rank"]
    first = next(
        ({"rank": p["rank"], **p["first_drift"]} for p in per_rank if p.get("first_drift")), None
    )
    report = build_report(
        [e2e.load(nat, i) for i in range(args.repeat)],
        [e2e.load(stc, i) for i in range(args.repeat)],
        e2e.load(shd, 0),
        (e2e.load(nat_prof, 0), e2e.load(stc_prof, 0)),
        released,
        repeats,
        first,
        {
            f"{a.name} = {b.name}": same_ledger(a / "rep0", b / "rep0", 4)
            for a, b in ((nat, nat_prof), (stc, stc_prof), (stc, shd))
        },
        args.max_rel_l2,
        args.max_rel_l2_reason,
    )
    (out / "strict_report.json").write_text(json.dumps(report, indent=1) + "\n")
    for c in report["checks"]:
        print(f"[{'OK ' if c['pass'] else 'BAD'}] {c['name']}")
    perf = report["performance"]
    print(
        f"{report['gate']}: pass={report['pass']} ratio={perf['ratio_p50']:.3f} met={perf['met']}"
    )
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
