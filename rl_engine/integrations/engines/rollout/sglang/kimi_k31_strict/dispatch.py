# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Dispatch ledger and seam-call capture for the strict SGLang binding.

A *seam* is one SGLang call site whose native op the strict mode replaces by an
RL-Kernel operator (``seams.py``). The ledger keeps, per process:

* ``calls[seam, path]``: a device ``int64`` counter per seam and path
  (``strict`` = the RL-Kernel operator ran, ``native`` = SGLang's op ran). The
  counters are bumped with an atomic ``index_add_`` on the current stream, so CUDA
  graph replays count as well as eager calls, and two seams of one kind running on
  concurrent streams (SGLang computes MLA's ``q_a`` / ``kv_a`` norms on two streams
  under graph capture) do not lose an update;
* ``forwards``: a device counter bumped once per model forward (also inside
  graphs), so ``calls / forwards`` per seam can be compared with the number of
  modules the seam was installed on: a fused SGLang path that bypasses a wrapper
  shows up as a short count;
* ``impl_ids``: the RL-Kernel profile string each seam dispatched to.

The ledger is self-reported by the wrappers. The decisive evidence is
independent: with ``RL_KERNEL_KIMI_K31_SGLANG_CAPTURE_DIR`` each seam call saves
its input and output, and the offline recompute (another process, the plain
RL-Kernel operator) must reproduce the served output bit for bit. A wrapper that
never reaches the kernel fails that check whatever its counters say: the
``noop_control`` mode is exactly such a wrapper, with counters that claim strict
dispatch.
"""

from __future__ import annotations

import itertools
import os
from typing import Any

import torch

PATHS = ("strict", "native")


class DispatchLedger:
    def __init__(self, seams: tuple[str, ...], device: torch.device):
        self.seams = tuple(seams)
        self.index = {s: i for i, s in enumerate(self.seams)}
        self.calls = torch.zeros(len(self.seams), len(PATHS), dtype=torch.int64, device=device)
        self.forwards = torch.zeros((), dtype=torch.int64, device=device)
        # flat slot of every (seam, path) and a one to add there atomically
        self._slot = {
            (seam, path): torch.tensor([i * len(PATHS) + j], dtype=torch.int64, device=device)
            for seam, i in self.index.items()
            for j, path in enumerate(PATHS)
        }
        self._one = torch.ones(1, dtype=torch.int64, device=device)
        self.impl_ids: dict[str, str] = {}
        self.installed: dict[str, int] = {}  # seam -> modules carrying the wrapper
        self.per_forward: dict[str, int] = {}  # seam -> expected calls per forward

    def bump(self, seam: str, path: str) -> None:
        # atomicAdd: concurrent streams may bump the same counter
        self.calls.view(-1).index_add_(0, self._slot[(seam, path)], self._one)

    def bump_forward(self) -> None:
        self.forwards.add_(1)

    def snapshot(self) -> dict[str, Any]:
        """Host copy of the counters (synchronises the stream)."""
        calls = self.calls.cpu().tolist()
        forwards = int(self.forwards.item())
        seams = {}
        for seam, row in zip(self.seams, calls, strict=True):
            per = self.per_forward.get(seam)
            seams[seam] = {
                "impl_id": self.impl_ids.get(seam),
                "installed_modules": self.installed.get(seam, 0),
                "expected_per_forward": per,
                **dict(zip(PATHS, row, strict=True)),
            }
        return {"forwards": forwards, "seams": seams}


def ledger_verdict(snapshot: dict[str, Any], mode: str) -> dict[str, Any]:
    """Self-reported dispatch check of one snapshot (the capture recompute is separate).

    ``strict``: every seam ran only its strict path, at least once per installed
    module and forward when the seam has a fixed per-forward count.
    """
    problems = []
    forwards = snapshot["forwards"]
    for seam, row in snapshot["seams"].items():
        if mode == "strict":
            if row["native"]:
                problems.append(f"{seam}: {row['native']} native calls in strict mode")
            if row["strict"] == 0:
                problems.append(f"{seam}: never dispatched")
            per = row["expected_per_forward"]
            if per is not None and forwards and row["strict"] < per * forwards:
                problems.append(
                    f"{seam}: {row['strict']} strict calls < {per} x {forwards} forwards"
                )
    return {"ok": not problems, "problems": problems}


class SeamCapture:
    """Saves (input, output) of the first ``limit`` calls per seam and forward kind."""

    def __init__(self, directory: str | None, limit: int):
        self.directory = directory
        self.limit = limit
        self.counts: dict[tuple[str, str], int] = {}
        self._seq = itertools.count()
        self._aux: dict[str, str] = {}
        if directory:
            os.makedirs(directory, exist_ok=True)

    def wants(self, seam: str, kind: str) -> bool:
        if not self.directory:
            return False
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return False  # inside CUDA graph capture: no host copies
        return self.counts.get((seam, kind), 0) < self.limit

    def _path(self, name: str) -> str:
        if not self.directory:
            raise RuntimeError("SeamCapture has no directory (capture is off)")
        return os.path.join(self.directory, name)

    def save(self, seam: str, kind: str, payload: dict[str, Any]) -> None:
        key = (seam, kind)
        n = self.counts.get(key, 0)
        self.counts[key] = n + 1
        cpu = {
            k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
            for k, v in payload.items()
        }
        name = f"{seam}-{kind}-{os.getpid()}-{next(self._seq):06d}.pt"
        torch.save({"seam": seam, "kind": kind, **cpu}, self._path(name))

    def save_once(self, key: str, tensor: torch.Tensor) -> str:
        """Save a tensor shared by many calls (a weight) once per ``key``; returns its file."""
        if key not in self._aux:
            name = f"aux-{key}-{os.getpid()}.pt"
            torch.save(tensor.detach().cpu().clone(), self._path(name))
            self._aux[key] = name
        return self._aux[key]


__all__ = ["PATHS", "DispatchLedger", "SeamCapture", "ledger_verdict"]
