# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 55: released engine vs the released engine with RL-Kernel attention.

Orchestrates three runs of the row 40 recorder around the released offline CLI (four GPUs) and
writes one public report:

* ``native``: the released engine as published (the row 40 baseline), repeated;
* ``rlkernel``: the same CLI with the RL-Kernel golden attention at the engine's attention call
  sites (:mod:`benchmarks.vidu_s3.native_rlkernel_arm`), repeated;
* ``rlkernel`` with ``--shadow``: the same run, additionally running the native kernel on every
  call to measure the distance (its latency is not comparable and is not used).

Gated: both arms repeat bitwise; every rank issued RL-Kernel attention calls; the two arms ran
the same sequence of engine calls; all values finite; the largest attention distance to the
native kernel stays under ``--max-rel-l2`` (0.05 fits a BF16 native kernel; a looser bound needs
``--max-rel-l2-reason``, and the report carries both). Reported, not gated: per-chunk latency,
throughput (seconds of video per second of backbone time), the first ledger entry at which the
arms differ, and the per-engine-call distance series. Reward curves are not produced: reward
models stay outside RL-Kernel (row 43).

Usage (stdlib only; run it with any Python, the recorder picks the engine's interpreter)::

    python row55_e2e_gate.py --upstream U --model-root M --out OUT [--max-rel-l2 0.05] \
        -- avatar --variant mini --duration 4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
RECORDER = HERE.parent / "native_baseline.py"
DEFAULT_MAX_REL_L2 = 0.05


def run_recorder(
    args: argparse.Namespace, name: str, extra: list[str], cli: list[str], repeat: int
) -> Path:
    out = Path(args.out) / name
    if args.reuse and (out / f"rep{repeat - 1}" / "native_report.json").exists():
        print(f"[row55] {name}: reusing finished run", flush=True)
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
        *extra,
        "--",
        *cli,
    ]
    print(f"[row55] {name}: {' '.join(cmd[2:9])} ...", flush=True)
    rc = subprocess.call(cmd)
    if rc != 0:
        raise SystemExit(f"[row55] {name} failed with rc={rc}")
    return out


def load(run_dir: Path, rep: int) -> dict[str, Any]:
    return json.loads((run_dir / f"rep{rep}" / "native_report.json").read_text())


def steady(report: dict[str, Any], role: str) -> dict[str, Any] | None:
    lat = report["latency"].get(role)
    return None if lat is None else lat["steady"]


def throughput(report: dict[str, Any]) -> dict[str, float] | None:
    rt = report.get("realtime")
    if not rt:
        return None
    return {
        "backbone_p50_seconds": rt["backbone_p50_seconds"],
        "video_seconds_per_second": rt["chunk_seconds_of_video"] / rt["backbone_p50_seconds"],
    }


def build_report(
    native: list[dict[str, Any]],
    rlk: list[dict[str, Any]],
    shadow: dict[str, Any],
    repeats: dict[str, bool],
    first_divergence: dict[str, Any] | None,
    max_rel_l2: float,
    bound_reason: str | None = None,
) -> dict[str, Any]:
    n, r = native[0], rlk[0]
    checks: list[dict[str, Any]] = []

    def flag(name: str, ok: bool, **info: Any) -> None:
        checks.append({"name": name, "pass": bool(ok), **info})

    flag("native_repeats_bitwise", repeats["native"])
    flag("rlkernel_repeats_bitwise", repeats["rlkernel"])
    calls = r["arm"].get("attention_calls_per_rank", [])
    flag(
        "rlkernel_attention_ran_on_every_rank",
        len(calls) == r["ranks"] and all(c > 0 for c in calls),
        calls=calls,
    )
    flag("native_arm_is_native", n["arm"]["name"] == "native" and not n["arm"]["patched"])
    flag("same_engine_call_sequence", n["outputs"] == r["outputs"], outputs=n["outputs"])
    flag("all_finite", all(x["finite"] for x in native + rlk + [shadow]))
    cons = shadow["arm"].get("consistency", [])
    worst = max((c["max_rel_l2"] for c in cons), default=None)
    flag(
        "attention_distance_to_native_within_bound",
        worst is not None and worst <= max_rel_l2,
        worst_max_rel_l2=worst,
        bound=max_rel_l2,
    )
    lat: dict[str, Any] = {}
    for role in ("backbone", "refiner", "decode"):
        a, b = steady(n, role), steady(r, role)
        if a and b and a.get("count"):
            lat[role] = {
                "native_p50": a["p50"],
                "rlkernel_p50": b["p50"],
                "native_p90": a["p90"],
                "rlkernel_p90": b["p90"],
                "ratio_p50": b["p50"] / a["p50"],
            }
    return {
        "schema": "vidu_s3.row55_e2e.v1",
        "gate": "vidu_s3.row55_e2e_native_vs_rlkernel (RFC #1015 row 55)",
        "pass": all(c["pass"] for c in checks),
        "checks": checks,
        "env": {k: n["env"][k] for k in ("torch", "gpu", "capability", "attention_path")},
        "rlkernel_arm": {
            "patched": r["arm"]["patched"],
            "attention": "rl_engine golden, fp32 math, eager (a reference, not a speed arm)",
            "tf32_matmul": r["env"].get("tf32_matmul"),
        },
        "attention_distance_bound": {
            "value": max_rel_l2,
            "default": DEFAULT_MAX_REL_L2,
            "is_default": max_rel_l2 == DEFAULT_MAX_REL_L2,
            "reason": bound_reason,
            "native_attention_path": n["env"]["attention_path"],
        },
        "latency_steady_seconds": lat,
        "throughput": {"native": throughput(n), "rlkernel": throughput(r)},
        "first_ledger_divergence": first_divergence,
        "consistency_per_engine_call": cons,
        "not_covered": [
            "reward curves (reward models stay outside RL-Kernel, row 43)",
            "BF16 GEMM / MoE / norm / RoPE kernels inside the engine (attention only)",
            "the refiner's attention (engine modules/refiner.py): native in both arms",
        ],
    }


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--model-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=2, help="runs per arm, at least 2")
    ap.add_argument("--max-rel-l2", type=float, default=DEFAULT_MAX_REL_L2)
    ap.add_argument(
        "--max-rel-l2-reason",
        help="why the bound is looser than the default, e.g. the native kernel is SageAttention",
    )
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
    if args.max_rel_l2 > DEFAULT_MAX_REL_L2 and not args.max_rel_l2_reason:
        ap.error(f"a bound looser than {DEFAULT_MAX_REL_L2} needs --max-rel-l2-reason")
    return args, cli


def main() -> int:
    args, cli = parse_args(sys.argv[1:])
    nat = run_recorder(args, "native", [], cli, args.repeat)
    rlk = run_recorder(args, "rlkernel", ["--arm", "rlkernel"], cli, args.repeat)
    shd = run_recorder(args, "rlkernel-shadow", ["--arm", "rlkernel", "--shadow"], cli, 1)
    repeats = {
        "native": json.loads((nat / "repeat_compare.json").read_text())["bitwise_equal"],
        "rlkernel": json.loads((rlk / "repeat_compare.json").read_text())["bitwise_equal"],
    }
    cross = subprocess.run(
        [
            sys.executable,
            str(RECORDER),
            "compare",
            str(nat / "rep0"),
            str(rlk / "rep0"),
            "--out",
            str(Path(args.out) / "cross_compare.json"),
        ],
        capture_output=True,
        text=True,
    )
    cross_json = json.loads((Path(args.out) / "cross_compare.json").read_text())
    per_rank = cross_json["per_rank"]
    first = next(
        ({"rank": p["rank"], **p["first_drift"]} for p in per_rank if p.get("first_drift")), None
    )
    if first is not None:
        first["rank0_equal_by_name"] = per_rank[0]["by_name"]
    report = build_report(
        [load(nat, i) for i in range(args.repeat)],
        [load(rlk, i) for i in range(args.repeat)],
        load(shd, 0),
        repeats,
        first,
        args.max_rel_l2,
        args.max_rel_l2_reason,
    )
    (Path(args.out) / "e2e_report.json").write_text(json.dumps(report, indent=1) + "\n")
    for c in report["checks"]:
        print(f"[{'OK ' if c['pass'] else 'BAD'}] {c['name']}")
    print(f"{report['gate']}: pass={report['pass']} (cross compare rc={cross.returncode})")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
