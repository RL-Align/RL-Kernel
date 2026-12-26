# SPDX-License-Identifier: Apache-2.0
"""Offline recount of a strict Muse Miles run (plan 6.5 "Offline recount", W9).

Generalized from [I] origin/test-Inkling ae646522b ``rl_engine/validation/models/inkling2/miles_run_report.py:163-243``
(``dump_step_metrics``: per-step selected-token bit/value mismatches from Miles ``--dump-details``
``policy_loss_debug/rank_*_call_*.pt``). For Muse the comparator is the shared
``rl_engine.integrations.common.logprob_gate.compare_logprobs`` (int32 view, nonfinite counts,
exact FP64 k3: the ``compare_fp32_bytes`` rule) and the recount must AGREE with the in-loop gate
records (``<run>/gate/gate-rank*.jsonl``): same number of calls, same compared tokens, same
mismatch counts, call by call. Miles dumps ``old_log_probs`` (the trainer's scoring pass, since
``--use-rollout-logprobs`` is off) and ``rollout_log_probs`` per sample with the CP-local loss mask.

    python -m rl_engine.validation.models.muse_glimmer.miles_run_report --run <RUN> [--json out.json]
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path
from typing import Any

CALL = re.compile(r"rank_(\d+)_call_(\d+)\.pt$")


def recount(run: Path) -> dict[str, Any]:
    import torch

    from rl_engine.integrations.common.logprob_gate import compare_logprobs

    dumps = sorted(
        glob.glob(str(run / "dump" / "policy_loss_debug" / "rank_*_call_*.pt")),
        key=lambda p: tuple(int(x) for x in CALL.search(p).groups()),
    )
    calls = []
    for path in dumps:
        rank, call = (int(x) for x in CALL.search(path).groups())
        data = torch.load(path, weights_only=False, map_location="cpu")
        train, rollout, mask = [], [], []
        for s in data["samples"]:
            if "rollout_log_probs" not in s:
                raise ValueError(f"{path}: a sample without rollout_log_probs")
            for key in ("old_log_probs", "rollout_log_probs"):
                if s[key].dtype != torch.float32:
                    raise ValueError(f"{path}: {key} is {s[key].dtype}, the gate compares FP32 only")
            train.append(s["old_log_probs"])
            rollout.append(s["rollout_log_probs"])
            mask.append((s["local_loss_mask"] != 0).to(torch.int32))
        g = compare_logprobs(train, rollout, mask)
        calls.append(dict(rank=rank, call=call, **g.as_dict()))
    gate = []
    for path in sorted(glob.glob(str(run / "gate" / "gate-rank*.jsonl"))):
        gate += [json.loads(line) for line in open(path) if line.strip()]
    problems = []
    if not calls:
        problems.append("no --dump-details policy_loss_debug files")
    if len(calls) != len(gate):
        problems.append(f"{len(calls)} dumped calls vs {len(gate)} in-loop gate records")
    by_rank_gate: dict[int, list] = {}
    for g in gate:
        by_rank_gate.setdefault(g["rank"], []).append(g)
    by_rank_dump: dict[int, list] = {}
    for c in calls:
        by_rank_dump.setdefault(c["rank"], []).append(c)
    for rank, dumped in by_rank_dump.items():
        for i, (d, g) in enumerate(zip(dumped, by_rank_gate.get(rank, []))):
            if g.get("selftest_k"):
                continue  # NC-C flips the in-loop trainer copy only
            if (d["tokens"], d["mismatches"], d["nonfinite"]) != (g["tokens"], g["mismatches"], g["nonfinite"]):
                problems.append(
                    f"rank {rank} call {i}: recount tokens/mismatches/nonfinite "
                    f"{(d['tokens'], d['mismatches'], d['nonfinite'])} != in-loop {(g['tokens'], g['mismatches'], g['nonfinite'])}"
                )
    return dict(
        status="AGREE" if not problems else "DISAGREE",
        problems=problems,
        calls=len(calls),
        tokens=sum(c["tokens"] for c in calls),
        mismatches=sum(c["mismatches"] for c in calls),
        nonfinite=sum(c["nonfinite"] for c in calls),
        per_call=calls,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--json", default=None)
    ns = ap.parse_args(argv)
    out = recount(Path(ns.run))
    text = json.dumps(out, indent=2)
    if ns.json:
        Path(ns.json).write_text(text + "\n")
    print(json.dumps({k: out[k] for k in ("status", "problems", "calls", "tokens", "mismatches")}, indent=2))
    return 0 if out["status"] == "AGREE" else 1


if __name__ == "__main__":
    sys.exit(main())
