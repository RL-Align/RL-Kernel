# SPDX-License-Identifier: Apache-2.0
"""INK-56: the joint regression gate list of the strict stack, and its one-line verdict.

The strict stack has four layers that must give the same bits: the shared strict model
(``rl_engine.models.inkling2.strict``), the Miles TorchTitan binding (trainer), the SGLang
binding (rollout) and the WS2 / ablation probes that run on top of them. Each layer has its
own bitwise gate; this module lists them in one place so that a change in one layer re-runs
the others, and turns their outputs into a single PASS / FAIL.

Two tiers:

* CPU tier: ``tests/validation/ink56_joint`` (imports, contracts, environment wiring, stubbed
  SGLang) plus the CPU-capable suites of each layer (:data:`CPU_SUITES`). No GPU.
* GPU tier: :data:`GATES`, run by ``scripts/ink56_joint/gpu_tier.sh`` inside the Miles image,
  one pinned GPU per slot. Every gate calls the layer's own runbook script and is judged here from
  the files it leaves behind. The runbook folders are not part of this repository; they are read
  from ``$H`` (default ``<tree>/h100-handoff``).

Usage::

    python -m rl_engine.validation.models.inkling2.joint_regression plan --profile quick
    python -m rl_engine.validation.models.inkling2.joint_regression summarize \
        --work <WORK> --tag <TAG> --profile quick --out <dir>

``summarize`` exits 0 only when every gate of the profile is ``PASS``; a gate whose output is
missing is ``NOT_RUN`` and fails the summary (an optional gate may be ``NOT_RUN``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ARITHS = ("v1", "v2", "v3")
PROFILES = ("quick", "full")
SLOTS = 4  # one 1 x 4 H100 node: one pinned GPU per slot, gates of a slot run one after another

# CPU-capable suites of each layer, run with the joint tests (CUDA_VISIBLE_DEVICES empty).
CPU_SUITES = (
    "tests/validation/ink56_joint",
    "tests/integrations/inkling2",
    "tests/integrations/orchestrators/miles",
    "tests/models/inkling2/test_strict_model.py",  # skips its CUDA tests on a CPU box
    "tests/runtime/test_inkling2_provenance.py",
)


@dataclass(frozen=True)
class Gate:
    id: str
    layer: str
    slot: int
    minutes: int  # measured on B200, for the time request
    verdict: str  # key of VERDICTS
    cmd: str  # shell; $H handoff root, $W tree, $WORK, $TAG, $GPU, $PY are set by gpu_tier.sh
    arith: str | None = None
    profiles: tuple[str, ...] = PROFILES
    optional: bool = False


def _strict(stage: str, arith: str | None = None) -> str:
    env = f"ARITH={arith} " if arith else ""
    script = "$H/ink56-strict-model/scripts/in_step.sh"
    return f"{env}THIS=$H/ink56-strict-model bash {script} $GPU {stage}"


# A port nobody listens on: jobs on one node share 127.0.0.1, so a fixed port can be taken
FREE_PORT = (
    'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'
)


def _sglang(stage: str) -> str:
    return (
        "THIS=$H/ink56-sglang-binding CUDA_VISIBLE_DEVICES=$GPU INK_PORT=$($PY -c '"
        + FREE_PORT
        + "') "
        f"bash $H/ink56-sglang-binding/scripts/stage.sh {stage}"
    )


def _ablations(arith: str) -> str:
    stages = " ".join(f"A{i}" for i in range(8))
    return (
        f"ARITH={arith} CUDA_VISIBLE_DEVICES=$GPU EXPECTED_HEAD=any EXPECTED_TREE=any "
        f"bash $H/ink56-ablations-seq/scripts/run_stage.sh {stages}"
    )


MILES_M1 = (
    "THIS=$H/ink56-miles-binding RLK=$W bash $H/ink56-miles-binding/scripts/in_step.sh "
    "$GPU $H/ink56-miles-binding/scripts/m1_binding.sh"
)
WS2_W0 = (
    "THIS=$H/ink56-ws2 RLK=$W bash $H/ink56-ws2/scripts/in_alloc_1node.sh $NODE "
    "$H/ink56-ws2/scripts/w0_preflight.sh"
)

GATES: tuple[Gate, ...] = (
    # slot 0: strict model unit suite, Miles trainer binding
    Gate("strict.P0", "strict-model", 0, 1, "strict_p0", _strict("P0")),
    Gate("strict.P1", "strict-model", 0, 10, "strict_p1", _strict("P1")),
    Gate("miles.M1", "miles-binding", 0, 10, "miles_m1", MILES_M1),
    Gate("abl.v1", "ablations", 0, 15, "ablations", _ablations("v1"), "v1"),
    # slot 1: strict model on real weights, one arm per contract
    Gate("strict.P2.v1", "strict-model", 1, 7, "strict_p2", _strict("P2", "v1"), "v1"),
    Gate("strict.P2.v2", "strict-model", 1, 3, "strict_p2", _strict("P2", "v2"), "v2"),
    Gate("strict.P2.v3", "strict-model", 1, 3, "strict_p2", _strict("P2", "v3"), "v3"),
    Gate("abl.v2", "ablations", 1, 15, "ablations", _ablations("v2"), "v2"),
    # slot 2: SGLang rollout, identities then the v2 arms
    Gate("sglang.S0", "sglang-binding", 2, 1, "sglang_s0", _sglang("S0")),
    Gate("sglang.S4", "sglang-binding", 2, 9, "sglang_gate", _sglang("S4"), "v2"),
    Gate("sglang.S5", "sglang-binding", 2, 7, "sglang_gate", _sglang("S5"), "v2"),
    Gate("abl.v3", "ablations", 2, 15, "ablations", _ablations("v3"), "v3"),
    # slot 3: SGLang rollout, the v3 arms; full adds the slow v1 stages
    Gate("sglang.S6", "sglang-binding", 3, 9, "sglang_gate", _sglang("S6"), "v3"),
    Gate("sglang.S7", "sglang-binding", 3, 6, "sglang_gate", _sglang("S7"), "v3"),
    Gate("sglang.S1", "sglang-binding", 3, 10, "sglang_gate", _sglang("S1"), None, ("full",)),
    Gate("sglang.S3", "sglang-binding", 3, 10, "sglang_gate", _sglang("S3"), "v1", ("full",)),
    Gate("sglang.S2", "sglang-binding", 3, 40, "sglang_gate", _sglang("S2"), "v1", ("full",)),
    # whole node, after the slots: WS2 preflight (EP / FSDP2 unit tests on 4, 2, 1 cards)
    Gate("ws2.W0", "ws2", -1, 15, "ws2_w0", WS2_W0, None, ("full",)),
    # CPU, from reports of an existing native + strict run (INK-66 validate_pair, INK-72)
    Gate("e2e.report", "miles-e2e", -2, 0, "e2e_report", "", None, PROFILES, True),
)


def gates_for(profile: str) -> list[Gate]:
    if profile not in PROFILES:
        raise ValueError(f"profile {profile!r}; expected one of {PROFILES}")
    return [g for g in GATES if profile in g.profiles]


def plan(profile: str) -> list[tuple[int, str, str]]:
    """``(slot, gate id, command)`` of the GPU gates, slot-major in running order."""
    rows = [(g.slot, g.id, g.cmd) for g in gates_for(profile) if g.slot >= 0]
    return sorted(rows, key=lambda r: r[0])  # stable: registry order inside a slot


def minutes(profile: str) -> dict:
    per_slot: dict[int, int] = {}
    for g in gates_for(profile):
        if g.slot >= 0:
            per_slot[g.slot] = per_slot.get(g.slot, 0) + g.minutes
    node = sum(g.minutes for g in gates_for(profile) if g.slot == -1)
    return {"slots": per_slot, "node_after": node, "wall": max(per_slot.values()) + node}


# ----- verdicts: read what the layer's runbook left behind ----------------------------------------

PASS, FAIL, NOT_RUN = "PASS", "FAIL", "NOT_RUN"


def _read(path: Path) -> str | None:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return None


def _lines(text: str) -> list[str]:
    return [x.strip() for x in text.splitlines() if x.strip()]


def _walk(obj):
    """Every (key, value) of nested dicts / lists."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k, v
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)


def v_strict_p0(work: Path, tag: str, gate: Gate):
    text = _read(work / "runs" / f"P0-{tag}" / "stage.log")
    if text is None:
        return NOT_RUN, "no P0 stage.log"
    return (
        (PASS, "CHECKPOINT_IDENTICAL")
        if "CHECKPOINT_IDENTICAL" in text
        else (FAIL, "checkpoint differs")
    )


def v_strict_p1(work: Path, tag: str, gate: Gate):
    text = _read(work / "runs" / f"P1-{tag}" / "stage.log")
    if text is None:
        return NOT_RUN, "no P1 stage.log"
    bad = [a for a in ARITHS if f"pytest ARITH={a} rc=0" not in text]
    return (PASS, "pytest v1 v2 v3 rc=0") if not bad else (FAIL, f"pytest not green for {bad}")


def v_strict_p2(work: Path, tag: str, gate: Gate):
    text = _read(work / "runs" / f"P2-{gate.arith}-{tag}" / "gate.txt")
    if text is None:
        return NOT_RUN, "no P2 gate.txt"
    rows = _lines(text)
    fails = [x for x in rows if x.startswith("FAIL ")]
    if fails or "ALL_PASS" not in rows:
        return FAIL, "; ".join(fails[:3]) or "no ALL_PASS line"
    return PASS, "ALL_PASS"


def v_sglang_s0(work: Path, tag: str, gate: Gate):
    text = _read(work / "runs" / f"ink56-sglang-S0-{tag}" / "stage.log")
    if text is None:
        return NOT_RUN, "no S0 stage.log"
    ok = "CHECKPOINT_IDENTICAL" in text and re.search(r"visits\s+48\b", text)
    return (PASS, "checkpoint identical, 48 visits") if ok else (FAIL, "identity or visits")


def v_sglang_gate(work: Path, tag: str, gate: Gate):
    stage = gate.id.split(".")[1]
    text = _read(work / "runs" / f"ink56-sglang-{stage}-{tag}" / "gate.txt")
    if text is None:
        return NOT_RUN, f"no {stage} gate.txt"
    rows = _lines(text)
    fails = [x for x in rows if "FAIL" in x.split()[:2]]
    if fails or "ALL_PASS" not in rows:
        return FAIL, "; ".join(fails[:3]) or "no ALL_PASS line"
    return PASS, "ALL_PASS"


def v_miles_m1(work: Path, tag: str, gate: Gate):
    run = work / "ink56" / "runs" / f"m1_binding-{tag}"
    reports = {"tiny": run / "tiny.json", **{a: run / f"real_{a}.json" for a in ARITHS}}
    missing = [k for k, p in reports.items() if not p.exists()]
    if len(missing) == len(reports):
        return NOT_RUN, "no M1 outputs"
    if missing:
        return FAIL, f"missing {missing}"
    problems = []
    for name, path in reports.items():
        try:
            data = json.loads(path.read_text())
        except ValueError:
            problems.append(f"{name}: unreadable")
            continue
        if data.get("bit_mismatches") != 0:
            problems.append(f"{name}: bit_mismatches={data.get('bit_mismatches')}")
        for key, value in _walk(data):
            if key in ("grad_mode_bit_mismatches", "grad_nonfinite", "nonfinite") and value:
                problems.append(f"{name}: {key}={value}")
        ops = data.get("ops")
        if isinstance(ops, dict) and any(str(v).startswith("native:") for v in ops.values()):
            problems.append(f"{name}: native op in a strict run")
    return (
        (FAIL, "; ".join(problems[:4]))
        if problems
        else (PASS, "tiny + real v1 v2 v3: 0 mismatches")
    )


def v_ablations(work: Path, tag: str, gate: Gate):
    text = _read(work / f"ink56-abl-{tag}-{gate.arith}" / "verdicts.txt")
    if text is None:
        return NOT_RUN, "no verdicts.txt"
    got = {}
    for row in _lines(text):
        parts = row.split()
        if len(parts) >= 2:
            got[parts[0]] = parts[1]
    want = [f"A{i}" for i in range(8)]
    bad = [s for s in want if got.get(s) != "PASS"]
    return (PASS, "A0-A7 PASS") if not bad else (FAIL, f"not PASS: {bad}")


W0_TESTS = ("cpu",) + tuple(
    f"test_inkling2_{suite}_{n}" for n in (4, 2, 1) for suite in ("ep", "fsdp")
)


def v_ws2_w0(work: Path, tag: str, gate: Gate):
    # the W0 script reports its return codes on stdout, kept by gpu_tier.sbatch as its log
    text = _read(work / "joint" / tag / "gates" / "ws2.W0.log")
    if text is None:
        return NOT_RUN, "no W0 log"
    # whole lines only: the script runs under `set -x`, which echoes every command as well
    rcs = dict(re.findall(r"^pytest (\w+) rc=(\d+)\s*$", text, re.M))
    if not rcs:
        return NOT_RUN, "no pytest result in the W0 log"
    missing = [t for t in W0_TESTS if t not in rcs]
    if missing:
        return FAIL, f"no result for {', '.join(missing)}"
    bad = [t for t in rcs if rcs[t] != "0"]
    return (
        (FAIL, f"rc != 0: {', '.join(bad)}") if bad else (PASS, f"{len(rcs)} pytest results rc=0")
    )


def v_e2e_report(work: Path, tag: str, gate: Gate, env=None):
    import os

    env = os.environ if env is None else env
    names = ("JOINT_NATIVE_E2E", "JOINT_NATIVE_PERF", "JOINT_STRICT_E2E", "JOINT_STRICT_PERF")
    if not all(env.get(n) for n in names):
        return NOT_RUN, "set " + ", ".join(names) + " to check an existing native + strict pair"
    from rl_engine.validation.models.inkling2.miles_ab_summary import summarize

    load = lambda p: json.loads(Path(p).read_text())  # noqa: E731
    try:
        out = summarize(
            load(env["JOINT_NATIVE_E2E"]),
            [load(p) for p in env["JOINT_NATIVE_PERF"].split(",")],
            load(env["JOINT_STRICT_E2E"]),
            [load(p) for p in env["JOINT_STRICT_PERF"].split(",")],
            platform=env.get("JOINT_PLATFORM", "cuda"),
        )
    except ValueError as exc:  # validate_pair / compare_performance refuse an unmatched pair
        return FAIL, str(exc)
    pair = out["gates"]["validate_pair"]
    ratio = [
        round(p["strict_over_native"]["tokens_per_second"], 3)
        for p in out["gates"]["compare_performance"]
    ]
    detail = f"tok/s strict/native {ratio} (information, not gated)"
    if not pair["strict_zero_mismatch"]:
        return FAIL, f"strict bit mismatches {pair['counts']['strict']['bit_mismatches']}; {detail}"
    return (
        PASS,
        f"strict 0 mismatches over {pair['counts']['strict']['selected_tokens']} tokens; {detail}",
    )


VERDICTS = {
    "strict_p0": v_strict_p0,
    "strict_p1": v_strict_p1,
    "strict_p2": v_strict_p2,
    "sglang_s0": v_sglang_s0,
    "sglang_gate": v_sglang_gate,
    "miles_m1": v_miles_m1,
    "ablations": v_ablations,
    "ws2_w0": v_ws2_w0,
    "e2e_report": v_e2e_report,
}


def summarize(work, tag: str, profile: str = "quick", env=None) -> dict:
    work = Path(work)
    rows = []
    for gate in gates_for(profile):
        if gate.verdict == "e2e_report":
            status, detail = v_e2e_report(work, tag, gate, env)
        else:
            status, detail = VERDICTS[gate.verdict](work, tag, gate)
        rows.append(
            {
                "gate": gate.id,
                "layer": gate.layer,
                "arith": gate.arith,
                "status": status,
                "detail": detail,
                "optional": gate.optional,
            }
        )
    failing = [
        r for r in rows if r["status"] == FAIL or (r["status"] == NOT_RUN and not r["optional"])
    ]
    return {
        "tag": tag,
        "profile": profile,
        "gates": rows,
        "ok": not failing,
        "failing": [r["gate"] for r in failing],
    }


def markdown(result: dict) -> str:
    out = [
        f"# INK-56 joint regression: {'PASS' if result['ok'] else 'FAIL'}",
        "",
        f"profile `{result['profile']}`, tag `{result['tag']}`",
        "",
        "| gate | layer | arith | status | detail |",
        "|---|---|---|---|---|",
    ]
    for r in result["gates"]:
        out.append(
            f"| {r['gate']} | {r['layer']} | {r['arith'] or '-'} | {r['status']} | {r['detail']} |"
        )
    if not result["ok"]:
        out += ["", "Not green: " + ", ".join(result["failing"])]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan", help="print slot|gate|command lines of the GPU gates")
    pl.add_argument("--profile", choices=PROFILES, default="quick")
    pl.add_argument("--minutes", action="store_true", help="print the time estimate instead")
    su = sub.add_parser("summarize", help="judge a finished run and print one PASS / FAIL")
    su.add_argument("--work", required=True)
    su.add_argument("--tag", required=True)
    su.add_argument("--profile", choices=PROFILES, default="quick")
    su.add_argument("--out", help="directory for SUMMARY.md and summary.json")
    a = p.parse_args(argv)
    if a.cmd == "plan":
        if a.minutes:
            print(json.dumps(minutes(a.profile)))
        else:
            for slot, gid, cmd in plan(a.profile):
                print(f"{slot}|{gid}|{cmd}")
        return 0
    result = summarize(a.work, a.tag, a.profile)
    text = markdown(result)
    print(text)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "SUMMARY.md").write_text(text)
        (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print("JOINT_PASS" if result["ok"] else "JOINT_FAIL")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
