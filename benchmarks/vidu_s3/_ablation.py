# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared helpers for the Vidu S3 ablation scripts (RFC #1015 rows 48-50).

An ablation is not a bitwise gate: it reports numbers (tables, charts) and states what it
does not claim. The acceptance test is reproducibility: the measurement runs ``repeat``
times in one process, the canonical JSON of the ``results`` section is hashed, and the
hashes must agree (the sbatch wrapper also compares two separate processes). Only
``results`` enters the digest; device strings, timings and versions live next to it.

Report layout::

    {"row": 48, "name": ..., "args": {...}, "env": {...}, "results": {...},
     "not_claimed": [...], "digest": sha256, "digests": [...], "reproducible": bool}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import platform
import sys
from collections.abc import Callable, Sequence
from typing import Any

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ----------------------------------------------------------------------------- digests


def canonical(obj: Any) -> str:
    """Stable JSON text: sorted keys, shortest round-trip float repr, no whitespace."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default)


def _default(o: Any) -> Any:
    if isinstance(o, torch.Tensor):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def results_digest(results: Any) -> str:
    return hashlib.sha256(canonical(results).encode()).hexdigest()


# ----------------------------------------------------------------------------- metrics


def rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    g, r = got.double(), ref.double()
    return ((g - r).norm() / r.norm().clamp_min(1e-300)).item()


def max_abs(got: torch.Tensor, ref: torch.Tensor) -> float:
    return (got.double() - ref.double()).abs().max().item() if got.numel() else 0.0


def drift(got: torch.Tensor, ref: torch.Tensor) -> dict[str, float | bool]:
    """Drift of ``got`` from ``ref``: relative L2, max abs, mismatching fraction, bitwise."""
    return {
        "rel_l2": rel_l2(got, ref),
        "max_abs": max_abs(got, ref),
        "mismatch_frac": (got != ref).double().mean().item() if got.numel() else 0.0,
        "identical": bool(torch.equal(got, ref)),
    }


def sig(x: float, digits: int = 3) -> str:
    """Compact table cell for a nonnegative metric (``0`` stays ``0``)."""
    if x == 0:
        return "0"
    if not math.isfinite(x):
        return str(x)
    return f"{x:.{digits}g}"


def md_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    def cell(v: Any) -> str:
        return sig(v) if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- driver


def base_parser(doc: str | None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default=None, help="JSON report path")
    ap.add_argument("--quick", action="store_true", help="smaller shapes (smoke)")
    ap.add_argument("--repeat", type=int, default=2, help="in-process repeats (>= 2)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap


def env_info(device: str) -> dict[str, Any]:
    info: dict[str, Any] = {"torch": torch.__version__, "python": platform.python_version()}
    if device.startswith("cuda") and torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(device=p.name, capability=f"{p.major}.{p.minor}", cuda=torch.version.cuda)
    else:
        info["device"] = "cpu"
    return info


def run(
    row: int,
    name: str,
    measure: Callable[[], dict[str, Any]],
    *,
    args: argparse.Namespace,
    not_claimed: Sequence[str],
    tables: Callable[[dict[str, Any]], str] | None = None,
) -> int:
    """Run ``measure`` ``args.repeat`` times, compare digests, write the report."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    results, digests = [], []
    for i in range(max(2, args.repeat)):
        results.append(measure())
        digests.append(results_digest(results[-1]))
        print(f"[repeat {i}] digest {digests[-1]}", flush=True)
    reproducible = len(set(digests)) == 1
    report = {
        "row": row,
        "name": name,
        "args": {k: v for k, v in vars(args).items() if k not in ("out", "checkpoint")},
        "env": env_info(args.device),
        "results": results[0],
        "not_claimed": list(not_claimed),
        "digest": digests[0],
        "digests": digests,
        "reproducible": reproducible,
    }
    if tables is not None:
        print(tables(results[0]), flush=True)
    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1, sort_keys=True, default=_default))
    print(f"row {row} {name}: reproducible={reproducible} digest={digests[0]}", flush=True)
    return 0 if reproducible else 1
