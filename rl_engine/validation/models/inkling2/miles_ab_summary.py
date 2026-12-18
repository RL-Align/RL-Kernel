# SPDX-License-Identifier: Apache-2.0
"""INK-66/72: one table for the Miles native vs Miles + RL-Kernel strict test.

Reads the reports written by ``miles_run_report`` for each arm. With both arms it runs the
upstream gates (``validate_pair``, ``compare_performance``) unchanged and reports their
verdicts; with only the native arm it reports the native numbers and marks strict pending.
Noise is the spread of the per-run means when more than one run of the same arm is given.
"""

import argparse
import json
import statistics
from pathlib import Path

from rl_engine.validation.models.inkling2.e2e_acceptance import validate_pair
from rl_engine.validation.models.inkling2.performance import compare_performance


def arm_consistency(e2e: dict) -> dict:
    rows = e2e["step_metrics"]
    tokens = sum(r["selected_tokens"] for r in rows)
    bits = sum(r["bit_mismatches"] for r in rows)
    values = sum(r.get("value_mismatches", r["bit_mismatches"]) for r in rows)
    return {
        "steps": len(rows),
        "selected_tokens": tokens,
        "bit_mismatches": bits,
        "value_mismatches": values,
        "bit_mismatch_rate": bits / tokens if tokens else None,
    }


def arm_performance(perfs: list[dict]) -> dict:
    means = [statistics.fmean(s["step_seconds"] for s in p["samples"]) for p in perfs]
    tokens = [sum(s["generated_tokens"] for s in p["samples"]) for p in perfs]
    seconds = [sum(s["step_seconds"] for s in p["samples"]) for p in perfs]
    peaks = [
        s["peak_memory_bytes"]
        for p in perfs
        for s in p["samples"]
        if s["peak_memory_bytes"] is not None
    ]
    mean = statistics.fmean(means)
    return {
        "runs": len(perfs),
        "mean_step_seconds": mean,
        "per_run_mean_step_seconds": means,
        "noise_fraction": (max(means) - min(means)) / mean if len(means) > 1 else None,
        "tokens_per_second": sum(tokens) / sum(seconds),
        "peak_memory_bytes": max(peaks) if peaks else None,
    }


def summarize(native_e2e, native_perfs, strict_e2e=None, strict_perfs=None, *, platform="cuda"):
    out = {
        "native": {
            "consistency": arm_consistency(native_e2e),
            "performance": arm_performance(native_perfs),
        },
        "strict": None,
        "gates": None,
    }
    if strict_e2e is None:
        out["strict"] = "pending: no strict run recorded"
        return out
    out["strict"] = {
        "consistency": arm_consistency(strict_e2e),
        "performance": arm_performance(strict_perfs),
    }
    out["gates"] = {
        "validate_pair": validate_pair(
            native_e2e, strict_e2e, platform=platform, steps=native_e2e["steps"]
        ),
        "compare_performance": [
            compare_performance(a, b) for a, b in zip(native_perfs, strict_perfs, strict=True)
        ],
    }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-e2e", type=Path, required=True)
    p.add_argument("--native-perf", type=Path, nargs="+", required=True)
    p.add_argument("--strict-e2e", type=Path)
    p.add_argument("--strict-perf", type=Path, nargs="+")
    p.add_argument("--platform", choices=("cuda", "rocm"), default="cuda")
    a = p.parse_args()
    if (a.strict_e2e is None) != (a.strict_perf is None):
        p.error("give both --strict-e2e and --strict-perf, or neither")
    load = lambda path: json.loads(path.read_text())  # noqa: E731
    result = summarize(
        load(a.native_e2e),
        [load(x) for x in a.native_perf],
        a.strict_e2e and load(a.strict_e2e),
        a.strict_perf and [load(x) for x in a.strict_perf],
        platform=a.platform,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
