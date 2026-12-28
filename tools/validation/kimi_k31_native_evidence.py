# SPDX-License-Identifier: Apache-2.0
"""RFC #924 row 03: acceptance gates of one native Miles Kimi-K3.1 run.

    python -m tools.validation.kimi_k31_native_evidence --run <run dir> --save <save>/<run-id>

Reads what the run left and writes ``<run>/evidence.json``:

* N1 ``optimizer_update``: Miles logged at least one train step with a finite, non-zero grad norm
  and a non-zero learning rate (a real optimizer update, not a skipped or zero step);
* N2 ``adapter_changed``: the adapter Miles saved after each update (``--save-interval 1``) has a
  different SHA-256 at every save;
* N3 ``probe_logprobs_changed``: the fixed probe tokens (``kimi_k31_native_probe``) scored by the
  same engine in two rollout windows (before and after an update) have different FP32 logprobs;
* N4 ``post_update_rollout``: an engine was probed in a later rollout window than its first, and
  Miles dumped a rollout after the first update (``rollout_data/<id>.pt`` with id >= 1).

Exit 0 only if every gate passes. Plain Python (torch only to list the rollout dump keys).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
GRAD = re.compile(r"grad_norm['\"]?\s*[:=]\s*" + NUM)
LR = re.compile(r"(?<![a-z_])(?:train/)?lr(?:-pg_\d+)?['\"]?\s*[:=]\s*" + NUM)
ROLLOUT_PT = re.compile(r"^(\d+)\.pt$")


def train_steps(log_text: str) -> dict[str, Any]:
    grads = [float(x) for x in GRAD.findall(log_text)]
    lrs = [float(x) for x in LR.findall(log_text)]
    return {"grad_norms": grads, "lrs": lrs}


def gate_update(steps: dict[str, Any]) -> dict[str, Any]:
    grads = [g for g in steps["grad_norms"] if math.isfinite(g) and g > 0]
    lrs = [x for x in steps["lrs"] if math.isfinite(x) and x > 0]
    return {
        "pass": bool(grads) and bool(lrs),
        "grad_norms": steps["grad_norms"][:8],
        "lrs": sorted(set(steps["lrs"]))[:4],
    }


def dir_digest(path: Path) -> str:
    """SHA-256 over (relative name, file SHA-256) of every file, in name order."""
    outer = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file()):
        inner = hashlib.sha256()
        with f.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 24), b""):
                inner.update(block)
        outer.update(f"{f.relative_to(path)}\0{inner.hexdigest()}\n".encode())
    return outer.hexdigest()


def adapter_saves(save: Path) -> list[Path]:
    """Miles' per-update save directories (``iter_<n>`` or ``rollout_<n>``), oldest first."""
    found = (
        [p for p in save.iterdir() if p.is_dir() and re.search(r"\d+$", p.name)]
        if save.is_dir()
        else []
    )
    return sorted(found, key=lambda p: int(re.findall(r"\d+$", p.name)[0]))


def gate_adapter(saves: list[Path]) -> dict[str, Any]:
    digests = {p.name: dir_digest(p) for p in saves}
    values = list(digests.values())
    ok = len(values) >= 2 and all(a != b for a, b in zip(values, values[1:]))
    return {"pass": ok, "digests": digests}


def read_probe(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _version_key(v: str) -> tuple[int, str]:
    return (int(v), v) if v.isdigit() else (-1, v)


def gate_probe(records: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    by_engine: dict[str, dict[str, dict[str, Any]]] = {}
    for r in records:
        key = str(r["window"]) if "window" in r else str(r["weight_version"])
        by_engine.setdefault(r["engine"], {})[key] = r
    best: dict[str, Any] = {"pass": False, "reason": "no engine probed in two rollout windows"}
    served: dict[str, Any] = {"versions": {}}
    for engine, versions in by_engine.items():
        order = sorted(versions, key=_version_key)
        served["versions"][engine] = order
        if len(order) < 2:
            continue
        first, last = versions[order[0]], versions[order[-1]]
        rows_a = {x["id"]: x for x in first["rows"]}
        changed, max_abs, n = 0, 0.0, 0
        for row in last["rows"]:
            ref = rows_a.get(row["id"])
            if ref is None or ref["token_ids"] != row["token_ids"]:
                continue
            for a, b, ba, bb in zip(ref["logprobs"], row["logprobs"], ref["bits"], row["bits"]):
                n += 1
                changed += ba != bb
                max_abs = max(max_abs, abs(a - b))
        result = {
            "pass": n > 0 and changed > 0,
            "engine_index": sorted(by_engine).index(engine),
            "from_version": order[0],
            "to_version": order[-1],
            "tokens": n,
            "tokens_changed": changed,
            "max_abs_delta": max_abs,
        }
        if result["pass"] or not best["pass"]:
            best = result
    return best, served


def rollout_ids(run: Path) -> list[int]:
    d = run / "rollout_data"
    if not d.is_dir():
        return []
    return sorted(int(m.group(1)) for p in d.iterdir() if (m := ROLLOUT_PT.match(p.name)))


def evaluate(run: Path, save: Path) -> dict[str, Any]:
    log = (run / "native.log").read_text(errors="replace") if (run / "native.log").exists() else ""
    n1 = gate_update(train_steps(log))
    n2 = gate_adapter(adapter_saves(save))
    n3, served = gate_probe(read_probe(run / "probe.jsonl"))
    ids = rollout_ids(run)
    later = any(len(v) >= 2 for v in served["versions"].values())
    n4 = {
        "pass": later and any(i >= 1 for i in ids),
        "rollout_dump_ids": ids,
        "served_versions": list(served["versions"].values()),
    }
    gates = {
        "N1_optimizer_update": n1,
        "N2_adapter_changed": n2,
        "N3_probe_logprobs_changed": n3,
        "N4_post_update_rollout": n4,
    }
    return {
        "schema": "kimi-k31.native-evidence.v1",
        "gates": gates,
        "all_pass": all(g["pass"] for g in gates.values()),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--save", type=Path, required=True, help="<save-dir>/<run-id>")
    a = p.parse_args(argv)
    ev = evaluate(a.run, a.save)
    (a.run / "evidence.json").write_text(json.dumps(ev, indent=2, sort_keys=True) + "\n")
    for name, g in ev["gates"].items():
        print(name, "PASS" if g["pass"] else "FAIL")
    return 0 if ev["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
