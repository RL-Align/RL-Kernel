# SPDX-License-Identifier: Apache-2.0
"""One recipe run directory -> JSON: the gates of every step, median phase times over steps 2..N and
the peak memory of every GPU (from the 5 s nvidia-smi samples).

usage: summarize.py [--brief] <RUN>

--brief prints three lines instead: steps and gate verdict, the step medians, the largest peak.
"""

import csv
import json
import re
import statistics
import sys
from pathlib import Path

PHASES = ["step", "gen", "old_log_prob", "update_actor", "update_weights"]
GATE_KEYS = [
    "actor/rlk_velocity_mismatch",
    "actor/rlk_mean_mismatch",
    "actor/rlk_digests_compared",
    "actor/rlk_train_velocity_mismatch",
    "actor/rlk_train_mean_mismatch",
    "rollout_corr/logprob_abs_diff_mean",
    "rollout_corr/logprob_abs_diff_max",
]


def parse_steps(log):
    steps = {}
    for line in log.splitlines():
        m = re.search(r"\bstep:(\d+) ", line)
        if not m or "timing_s/step:" not in line:
            continue
        vals = re.findall(r"(\S+?):(-?[0-9.eE+-]+|nan|inf)(?=\s|$)", line[m.start() :])
        parsed = {}
        for k, v in vals:
            try:
                parsed[k] = float(v)
            except ValueError:
                pass
        steps[int(m.group(1))] = parsed
    return steps


def summarize(run):
    log_path = run / "train.log"
    steps = parse_steps(log_path.read_text(errors="replace") if log_path.exists() else "")
    steady = [s for s in sorted(steps) if s >= 2]
    median = {
        p: round(statistics.median(steps[s][f"timing_s/{p}"] for s in steady), 2)
        for p in PHASES
        if steady and all(f"timing_s/{p}" in steps[s] for s in steady)
    }
    gates = {s: {k: steps[s][k] for k in GATE_KEYS if k in steps[s]} for s in sorted(steps)}
    peaks = {}
    for f in sorted(run.glob("smi_node*.csv")):
        per = {}
        for row in csv.reader(f.open()):
            if len(row) == 2 and row[1].strip().isdigit():
                gpu = row[0].strip()
                per[gpu] = max(per.get(gpu, 0), int(row[1]))
        peaks[f.stem.replace("smi_", "")] = per
    # R/R gate: the rollout's per-SDE-step digests were compared on every step, none differed, and
    # the log-prob gap verl-omni reports is 0.
    rr = any("actor/rlk_digests_compared" in g for g in gates.values())
    rr_pass = None
    if rr:
        rr_pass = all(
            g.get("actor/rlk_velocity_mismatch", 1) == 0
            and g.get("actor/rlk_mean_mismatch", 1) == 0
            and g.get("actor/rlk_digests_compared", 0) > 0
            and g.get("actor/rlk_train_velocity_mismatch", 0) == 0
            and g.get("actor/rlk_train_mean_mismatch", 0) == 0
            and g.get("rollout_corr/logprob_abs_diff_max", 0) == 0
            for g in gates.values()
        )
    return {
        "steps_logged": sorted(steps),
        "median_steps_2_on_s": median,
        "rr_gate_pass": rr_pass,
        "gates": gates,
        "peak_mib": peaks,
    }


def brief(s):
    n = len(s["steps_logged"])
    if s["rr_gate_pass"] is None:
        maxes = [g.get("rollout_corr/logprob_abs_diff_max") for g in s["gates"].values()]
        maxes = [m for m in maxes if m is not None]
        verdict = (
            f"no R/R digests (stock); logprob_abs_diff_max {min(maxes):.3g}..{max(maxes):.3g}"
            if maxes
            else "-"
        )
    else:
        verdict = "R/R gate PASS on every step" if s["rr_gate_pass"] else "R/R gate FAIL"
    med = " ".join(f"{k} {v}" for k, v in s["median_steps_2_on_s"].items()) or "-"
    peak = max((v for per in s["peak_mib"].values() for v in per.values()), default=0)
    return f"steps {n}: {verdict}\nmedian s (steps 2..): {med}\npeak GPU memory {peak} MiB"


def main():
    args = sys.argv[1:]
    short = "--brief" in args
    args = [a for a in args if a != "--brief"]
    s = summarize(Path(args[0]))
    print(brief(s) if short else json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
