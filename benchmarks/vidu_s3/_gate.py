# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared helpers for the Vidu S3 gate scripts: checks, timings, digests, JSON.

Every gate script writes one JSON file::

    {"gate": ..., "device": ..., "capability": [9, 0], "torch": ..., "triton": ...,
     "checks": [{"name", "kind", "pass", "gated", ...}], "timings_ms": {...},
     "digests": {...}, "pass": bool}

``kind`` is ``bitwise`` (``torch.equal``), ``deterministic`` (two runs, bitwise),
``invariant`` (a row computed alone vs in a batch, bitwise) or ``accuracy``
(error vs an fp64 reference, compared with the eager PyTorch error). Checks with
``gated=False`` are reported, never failed. ``digests`` are sha256 of output
bytes from fixed seeds, for comparing two GPUs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import platform
import sys
import time
from collections.abc import Callable
from typing import Any

import torch


def digest(t: torch.Tensor) -> str:
    data = t.detach().contiguous().cpu()
    if data.dtype == torch.bfloat16:
        data = data.view(torch.int16)
    return hashlib.sha256(data.numpy().tobytes()).hexdigest()


def rand(*shape, seed: int, scale: float = 1.0, dtype=torch.bfloat16, device="cuda"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).to(dtype).to(device)


class Gate:
    def __init__(self, name: str):
        self.name = name
        self.checks: list[dict[str, Any]] = []
        self.timings: dict[str, float] = {}
        self.digests: dict[str, str] = {}
        self.notes: list[str] = []
        self.t0 = time.time()

    # ------------------------------------------------------------------ checks
    def _add(self, entry: dict[str, Any]) -> bool:
        self.checks.append(entry)
        flag = "OK " if entry["pass"] else ("BAD" if entry["gated"] else "-- ")
        extra = {k: v for k, v in entry.items() if k not in ("name", "kind", "pass", "gated")}
        print(f"[{flag}] {entry['kind']:13s} {entry['name']} {extra}", flush=True)
        return bool(entry["pass"])

    def bitwise(self, name: str, ours, ref, *, gated: bool = True, kind: str = "bitwise") -> bool:
        ours, ref = ours.detach(), ref.detach()
        same = ours.shape == ref.shape and ours.dtype == ref.dtype
        eq = bool(same and torch.equal(ours, ref))
        entry: dict[str, Any] = {"name": name, "kind": kind, "pass": eq, "gated": gated}
        if same and not eq:
            entry["mismatched"] = int((ours != ref).sum().item())
            entry["numel"] = ref.numel()
            entry["max_abs_diff"] = (ours.float() - ref.float()).abs().max().item()
        if not same:
            entry["layout"] = f"{ours.dtype}{list(ours.shape)} vs {ref.dtype}{list(ref.shape)}"
        return self._add(entry)

    def deterministic(self, name: str, fn: Callable[[], Any]) -> bool:
        a, b = _flat(fn()), _flat(fn())
        # A missing output (say, a gradient that is None in both runs) is not a match.
        present = bool(a) and all(t is not None for t in (*a, *b))
        eq = present and len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))
        return self._add({"name": name, "kind": "deterministic", "pass": eq, "gated": True})

    def accuracy(
        self,
        name: str,
        ours,
        exact,
        eager=None,
        *,
        rel_tol: float | None = None,
        gated: bool = True,
    ) -> bool:
        """Relative L2 and max-abs error vs ``exact`` (fp64); pass if ours <= max(eager, tol)."""
        if ours.shape != exact.shape:
            layout = f"{list(ours.shape)} vs {list(exact.shape)}"
            return self.flag(name, False, kind="accuracy", gated=gated, layout=layout)
        e = exact.detach().double()
        norm = e.norm().item() or 1.0
        rel = (ours.detach().double() - e).norm().item() / norm
        entry: dict[str, Any] = {
            "name": name,
            "kind": "accuracy",
            "rel_l2": rel,
            "max_abs": (ours.detach().double() - e).abs().max().item(),
            "gated": gated,
        }
        bound = 0.0
        if eager is not None:
            entry["eager_rel_l2"] = (eager.detach().double() - e).norm().item() / norm
            entry["eager_max_abs"] = (eager.detach().double() - e).abs().max().item()
            bound = entry["eager_rel_l2"] * 1.05
        if rel_tol is not None:
            bound = max(bound, rel_tol)
        entry["bound"] = bound
        entry["pass"] = rel <= bound
        return self._add(entry)

    def flag(self, name: str, ok: bool, *, kind: str = "check", gated: bool = True, **info) -> bool:
        return self._add({"name": name, "kind": kind, "pass": bool(ok), "gated": gated, **info})

    def note(self, text: str) -> None:
        print(f"[note] {text}", flush=True)
        self.notes.append(text)

    # ------------------------------------------------------------------ timing
    def time(self, name: str, fn: Callable[[], Any], *, iters: int = 10, warmup: int = 2) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) / iters
        self.timings[name] = ms
        print(f"[time] {name}: {ms:.3f} ms", flush=True)
        return ms

    def digest(self, name: str, t: torch.Tensor) -> None:
        self.digests[name] = digest(t)

    # ------------------------------------------------------------------ output
    def report(self) -> dict[str, Any]:
        gated = [c for c in self.checks if c["gated"]]
        try:
            import triton

            triton_version = triton.__version__
        except ImportError:  # pragma: no cover
            triton_version = None
        return {
            "gate": self.name,
            "device": torch.cuda.get_device_name(),
            "capability": list(torch.cuda.get_device_capability()),
            "torch": torch.__version__,
            "triton": triton_version,
            "python": platform.python_version(),
            "seconds": round(time.time() - self.t0, 1),
            "gated": len(gated),
            "gated_pass": sum(c["pass"] for c in gated),
            "pass": bool(gated) and all(c["pass"] for c in gated),
            "checks": self.checks,
            "timings_ms": self.timings,
            "digests": self.digests,
            "notes": self.notes,
        }

    def finish(self, out: str | None) -> int:
        rep = self.report()
        if out:
            pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                json.dump(rep, f, indent=2)
        print(
            f"{self.name}: gated {rep['gated_pass']}/{rep['gated']} pass={rep['pass']}", flush=True
        )
        return 0 if rep["pass"] else 1


def _flat(x) -> list[torch.Tensor | None]:
    if x is None or isinstance(x, torch.Tensor):
        return [x]
    out: list[torch.Tensor | None] = []
    for item in x:
        out.extend(_flat(item))
    return out


def parse_args(doc: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("--out", default=None, help="JSON report path")
    ap.add_argument("--quick", action="store_true", help="smaller shapes (smoke)")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("needs a CUDA device")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return a
