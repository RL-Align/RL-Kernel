# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Same-version consistency of one run, and the strict arm's zero-mismatch gate.

The strict contract (RFC #872, section 2): tokens whose generation version equals the actor
version at recomputation compare two log-probabilities from identical weights, so in strict
mode every one of them must agree bitwise. The prototype's actor stats
(``rl_engine/integrations/orchestrators/areal/stats.py``) export exact counts per update under
``compute_logp/consistency/``; this module sums them over a run's ``launch/stats.jsonl``.

Gate (``expect="strict"``), all must hold:

- every update has the consistency counts (a run without them was not measured);
- every update measured the gate's other counters: the non-finite count, the mixed-version
  sequence population, its mismatch count whenever that population is non-empty, and the
  same-version maximum |delta logp| whenever the update has same-version tokens. A counter
  that is absent was not measured and one that is not a finite number is invalid; neither is
  read as zero. The prototype's stats write every count on every update, zero included, and
  the maximum only for a non-empty population (``stats.record``), so a complete run has them
  all. Older stats without these counters (the round-1 runs) fail strict as not measured:
  there is no legacy pass;
- at least ``min_same_version_tokens`` same-version tokens over the run (not vacuous: in async
  runs every other update can be all lag-1);
- zero same-version mismatching tokens, zero in mixed-version sequences, zero non-finite
  differences, and a zero maximum same-version |delta logp|;
- no RL-Kernel readback reports a fallback (strict fails closed; readbacks are optional, the
  workers write them at exit).

``expect="observe"`` (the native arms) reports the same numbers and never fails: B0's
same-version mismatch rate is the effect strict removes.

    python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.consistency_gate \\
        RUN_DIR [--expect strict|observe] [--first-rows N] [--out consistency.json]

``--first-rows`` gates only the first N updates, for an early stop while the run is going.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments.outcome.capture import read_stats

SCHEMA = "rlkernel.areal.outcome.consistency.v1"
PREFIX = "compute_logp/consistency/"
# summed over updates
COUNTS = {
    "valid_tokens": "n_valid_tokens",
    "mismatch_tokens": "mismatch_tokens",
    "same_version_tokens": "n_same_version_tokens",
    "same_version_mismatch": "same_version_mismatch_tokens",
    "stale_tokens": "n_stale_tokens",
    "stale_mismatch": "stale_mismatch_tokens",
    "mixed_seq_same_version_tokens": "n_mixed_seq_same_version_tokens",
    "mixed_seq_same_version_mismatch": "mixed_seq_same_version_mismatch_tokens",
    "nonfinite_tokens": "nonfinite_tokens",
}
# maximum over updates
MAXIMA = {"same_version_abs_diff_max": "same_version_logp_abs_diff/max"}
# The counts without which a row was not measured.
REQUIRED = ("same_version_tokens", "same_version_mismatch")
# Strict-gate evidence a measured row must also carry, each with the population it needs: always,
# or only when that population count is positive (a maximum over an empty set is not logged).
GATE_EVIDENCE: dict[str, str | None] = {
    "nonfinite_tokens": None,
    "mixed_seq_same_version_tokens": None,
    "mixed_seq_same_version_mismatch": "mixed_seq_same_version_tokens",
    "same_version_abs_diff_max": "same_version_tokens",
}
KEYS = {**COUNTS, **MAXIMA}
EXPECTATIONS = ("strict", "observe")
DEFAULT_MIN_SAME_VERSION_TOKENS = 1


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def row_counts(stats: Mapping[str, Any]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for name, key in KEYS.items():
        out[name] = _number(stats.get(PREFIX + key))
    return out


def missing_evidence(
    stats: Mapping[str, Any], counts: Mapping[str, float | None]
) -> dict[str, str]:
    """Gate evidence a measured row lacks: name -> ``"missing"`` or ``"invalid"``.

    A needed counter is missing when its key is absent and invalid when its value is not a finite
    number. A conditional counter is needed when its population count is positive, or unknown.
    """

    out: dict[str, str] = {}
    for name, population in GATE_EVIDENCE.items():
        present = PREFIX + KEYS[name] in stats
        if present and counts[name] is None:
            out[name] = "invalid"  # invalid whenever it is there, needed or not
        elif not present and (population is None or counts[population] != 0):
            out[name] = "missing"
    return out


def readback_summary(readback_dir: Path) -> dict[str, Any]:
    """Counts of the RL-Kernel readback files and every fallback they report."""

    summary: dict[str, Any] = {"files": 0, "frameworks": {}, "rope_roles": [], "fallbacks": []}
    if not readback_dir.is_dir():
        return summary
    roles: set[str] = set()
    for path in sorted(readback_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        summary["files"] += 1
        if payload.get("module") == "rope":
            roles.add(str(payload.get("role")))
            continue
        name = f"{payload.get('framework')}-{payload.get('target')}"
        summary["frameworks"][name] = summary["frameworks"].get(name, 0) + 1
        for fallback in payload.get("fallbacks") or []:
            summary["fallbacks"].append({"source": name, **dict(fallback)})
    summary["rope_roles"] = sorted(roles)
    return summary


def evaluate(
    rows: Sequence[Mapping[str, Any]],
    *,
    expect: str = "strict",
    min_same_version_tokens: int = DEFAULT_MIN_SAME_VERSION_TOKENS,
    readback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Totals and the verdict over stats rows (one per update, as ``read_stats`` returns)."""

    if expect not in EXPECTATIONS:
        raise ValueError(f"expect must be one of {EXPECTATIONS}")
    totals: dict[str, float] = {name: 0.0 for name in COUNTS}
    maxima: dict[str, float | None] = {name: None for name in MAXIMA}
    unmeasured: list[int] = []
    incomplete: dict[str, dict[str, list[int]]] = {}
    first_mismatch: int | None = None
    steps_with_same_version = 0
    for row in rows:
        updates = int(row["global_step"]) + 1
        stats = row.get("stats", {})
        counts = row_counts(stats)
        if any(counts[name] is None for name in REQUIRED):
            unmeasured.append(updates)
            continue
        for name, status in missing_evidence(stats, counts).items():
            incomplete.setdefault(name, {}).setdefault(status, []).append(updates)
        for name in COUNTS:
            totals[name] += counts[name] or 0.0
        for name in MAXIMA:
            value = counts[name]
            if value is not None:
                current = maxima[name]
                maxima[name] = value if current is None else max(current, value)
        if counts["same_version_tokens"]:
            steps_with_same_version += 1
        if first_mismatch is None and (
            (counts["same_version_mismatch"] or 0) > 0
            or (counts["mixed_seq_same_version_mismatch"] or 0) > 0
            or (counts["nonfinite_tokens"] or 0) > 0
        ):
            first_mismatch = updates
    same = totals["same_version_tokens"]
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "expect": expect,
        "updates": len(rows),
        "updates_with_same_version_tokens": steps_with_same_version,
        "unmeasured_updates": unmeasured,
        "incomplete_evidence": incomplete,
        **totals,
        **maxima,
        "same_version_mismatch_rate": totals["same_version_mismatch"] / same if same else None,
        "stale_mismatch_rate": (
            totals["stale_mismatch"] / totals["stale_tokens"] if totals["stale_tokens"] else None
        ),
        "first_mismatch_update": first_mismatch,
        "readback": dict(readback) if readback is not None else None,
    }
    problems: list[str] = []
    if expect == "strict":
        if not rows:
            problems.append("no stats rows")
        if unmeasured:
            problems.append(f"updates without consistency counts: {unmeasured[:10]}")
        for name, by_status in incomplete.items():
            for status, steps in by_status.items():
                what = "not measured" if status == "missing" else "not a finite number"
                problems.append(f"{name} {what} on {len(steps)} updates: {steps[:10]}")
        if same < min_same_version_tokens:
            problems.append(
                f"{same:.0f} same-version tokens (< {min_same_version_tokens}): gate is vacuous"
            )
        for name in ("same_version_mismatch", "mixed_seq_same_version_mismatch",
                     "nonfinite_tokens"):  # fmt: skip
            if totals[name] > 0:
                problems.append(f"{name} = {totals[name]:.0f} (first at update {first_mismatch})")
        diff = maxima["same_version_abs_diff_max"]
        if diff is not None and diff != 0:
            problems.append(f"same-version max |delta logp| = {diff!r}")
        if readback and readback.get("fallbacks"):
            problems.append(f"readback fallbacks: {readback['fallbacks']}")
    result["problems"] = problems
    result["verdict"] = ("PASS" if not problems else "FAIL") if expect == "strict" else "OBSERVED"
    return result


def gate_run(
    run_dir: Path,
    *,
    expect: str = "strict",
    first_rows: int | None = None,
    min_same_version_tokens: int = DEFAULT_MIN_SAME_VERSION_TOKENS,
) -> dict[str, Any]:
    stats = run_dir / "launch" / "stats.jsonl"
    rows = read_stats(stats) if stats.is_file() else []
    if first_rows is not None:
        rows = rows[:first_rows]
    readback = readback_summary(run_dir / "launch" / "readback")
    result = evaluate(
        rows, expect=expect, min_same_version_tokens=min_same_version_tokens, readback=readback
    )
    result["run_id"] = run_dir.name
    return result


def expectation_for(arm: Mapping[str, Any]) -> str:
    """``strict`` for the strict arm (``arm.json`` numerics), else ``observe``."""

    return "strict" if arm.get("numerics") == "strict" else "observe"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--expect", choices=EXPECTATIONS, help="default: strict if arm.json says strict"
    )
    parser.add_argument("--first-rows", type=int, help="gate only the first N updates")
    parser.add_argument(
        "--min-same-version-tokens", type=int, default=DEFAULT_MIN_SAME_VERSION_TOKENS
    )
    parser.add_argument("--out", type=Path, help="default: <run_dir>/consistency.json")
    args = parser.parse_args(argv)
    expect = args.expect
    if expect is None:
        arm_file = args.run_dir / "arm.json"
        arm = json.loads(arm_file.read_text(encoding="utf-8")) if arm_file.is_file() else {}
        expect = expectation_for(arm)
    result = gate_run(
        args.run_dir,
        expect=expect,
        first_rows=args.first_rows,
        min_same_version_tokens=args.min_same_version_tokens,
    )
    out = args.out or args.run_dir / "consistency.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[consistency] {result['run_id']}: {result['verdict']} expect={expect} "
        f"updates={result['updates']} same_version={result['same_version_tokens']:.0f} "
        f"mismatch={result['same_version_mismatch']:.0f} problems={result['problems']}"
    )
    return 1 if result["verdict"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
