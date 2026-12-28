# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Dispatch ledger and seam-call capture for the strict SGLang binding.

A *seam* is one SGLang call site whose native op the strict mode replaces by an
RL-Kernel operator (``seams.py``). The ledger keeps, per process:

* ``calls[seam, path]``: a device ``int64`` counter per seam and path
  (``strict`` = the RL-Kernel operator ran, ``native`` = SGLang's op ran);
* ``forwards``: a device counter of model forwards, so ``calls / forwards`` per seam
  can be compared with the number of modules the seam was installed on: a fused
  SGLang path that bypasses a wrapper shows up as a short count.

Inside a model forward (``begin_forward`` .. ``end_forward``) the wrappers' bumps go
to a host tally, and ``end_forward`` adds the forward's whole tally to the device
counters with one ``add_`` on the current stream. A CUDA graph captures that ``add_``
(with the copy of its tally from pinned host memory), so every replay counts the
calls of the captured forward, as eager forwards count theirs. Host-side tallying
also keeps the count right for seams that run on a side stream (SGLang computes MLA's
``q_a`` / ``kv_a`` norms on two streams). A bump outside a forward (the sampler's
``logp``) adds to the device counter at once;
* ``impl_ids``: the RL-Kernel profile string each seam dispatched to.

The device tensors (``buffers()``: the counters, the slot index and the one a bump
outside a forward adds) are registered on the model as non-persistent buffers. The
model is built inside SGLang's ``weights`` memory-saver region; with the weights' host
copy off, a release / resume hands that region back as fresh pages and SGLang restores
only parameters (by the next weight update) and ``named_buffers()`` (stashed before the
pause, copied back in place after it). Counters held outside that set came back as
zeros and every seam read "never dispatched" for the rest of the run (row 54, H100).
``calls`` / ``forwards`` are views taken of the registered buffer on each use, so a
buffer whose ``.data`` is swapped is followed. ``snapshot`` counts resets (a smaller
forward count, or changed constants), and ``ledger_verdict`` fails on them as lost
counters, not as bypass.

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
        self.device = torch.device(device)
        width = len(self.seams) * len(PATHS)
        self._width = width
        # one buffer: the (seam, path) counters, then the forward counter
        self._counts = torch.zeros(width + 1, dtype=torch.int64, device=self.device)
        self._flat = {
            (seam, path): i * len(PATHS) + j
            for seam, i in self.index.items()
            for j, path in enumerate(PATHS)
        }
        # a bump outside a forward: the flat slots (sliced per bump) and a one to add
        self._slots = torch.arange(width + 1, dtype=torch.int64, device=self.device)
        self._one = torch.ones(1, dtype=torch.int64, device=self.device)
        self.resets = 0  # snapshots that found the counters' memory replaced
        self._last_forwards = 0
        self._tally: list[int] | None = None  # host tally of the open forward
        self._depth = 0
        # eager: one device increment per distinct tally; captured graphs keep their own
        self._increments: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        self._graph_increments: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.impl_ids: dict[str, str] = {}
        self.installed: dict[str, int] = {}  # seam -> modules carrying the wrapper
        self.per_forward: dict[str, int] = {}  # seam -> expected calls per forward

    @property
    def calls(self) -> torch.Tensor:
        return self._counts[: self._width].view(len(self.seams), len(PATHS))

    @property
    def forwards(self) -> torch.Tensor:
        return self._counts[self._width]

    def buffers(self) -> dict[str, torch.Tensor]:
        """The device state, for the model to register as non-persistent buffers."""
        return {"counts": self._counts, "slots": self._slots, "one": self._one}

    def begin_forward(self) -> None:
        """Open a forward: bumps go to the host tally until ``end_forward``."""
        if self._depth == 0:
            self._tally = [0] * self._counts.numel()
        self._depth += 1

    def end_forward(self) -> None:
        """Close the forward: one device ``add_`` of its tally (captured with a graph)."""
        if self._depth == 0:
            return
        self._depth -= 1
        if self._depth:
            return
        tally, self._tally = self._tally, None
        if tally is None or not any(tally):
            return
        self._counts.add_(self._increment(tuple(tally)))

    def _increment(self, tally: tuple[int, ...]) -> torch.Tensor:
        capturing = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if not capturing and tally in self._increments:
            return self._increments[tally][1]
        host = torch.tensor(tally, dtype=torch.int64)
        if self.device.type == "cuda":
            # pinned and non-blocking: no host sync, and capturable (the graph copies
            # from this host buffer on every replay, so it is kept and never changed)
            host = host.pin_memory()
            dev = host.to(self.device, non_blocking=True)
        else:
            dev = host.to(self.device)
        if capturing:
            # filled only when the graph runs: never handed to an eager forward
            self._graph_increments.append((host, dev))
        else:
            self._increments[tally] = (host, dev)
        return dev

    def bump(self, seam: str, path: str) -> None:
        if self._tally is not None:
            self._tally[self._flat[(seam, path)]] += 1
            return
        # outside a forward: atomicAdd, concurrent streams may bump the same counter
        k = self._flat[(seam, path)]
        self._counts.index_add_(0, self._slots[k : k + 1], self._one)

    def bump_forward(self) -> None:
        if self._tally is not None:
            self._tally[-1] += 1
            return
        self.forwards.add_(1)

    def snapshot(self) -> dict[str, Any]:
        """Host copy of the counters (synchronises the stream); an open forward's
        tally is not in it yet."""
        counts = self._counts.cpu()
        calls = counts[: self._width].view(len(self.seams), len(PATHS)).tolist()
        forwards = int(counts[self._width])
        # the counters only grow, and the slots / one are constants: anything else
        # means the memory under them was replaced
        intact = int(self._one.item()) == 1 and torch.equal(
            self._slots.cpu(), torch.arange(self._slots.numel())
        )
        if forwards < self._last_forwards or not intact:
            self.resets += 1
        self._last_forwards = forwards
        seams = {}
        for seam, row in zip(self.seams, calls, strict=True):
            per = self.per_forward.get(seam)
            seams[seam] = {
                "impl_id": self.impl_ids.get(seam),
                "installed_modules": self.installed.get(seam, 0),
                "expected_per_forward": per,
                **dict(zip(PATHS, row, strict=True)),
            }
        return {"forwards": forwards, "seams": seams, "resets": self.resets}


def register_buffers(module: torch.nn.Module, ledger: DispatchLedger) -> None:
    """Register the ledger's device state on ``module`` as non-persistent buffers.

    SGLang stashes ``named_buffers()`` before a weights release without host copy and
    copies them back in place after the resume; its weight checker skips tensors
    flagged ``_skip_weight_check`` (the counters move every forward).
    """
    for name, tensor in ledger.buffers().items():
        tensor._skip_weight_check = True  # type: ignore[attr-defined]
        module.register_buffer(f"rlk_ledger_{name}", tensor, persistent=False)


def ledger_verdict(snapshot: dict[str, Any], mode: str) -> dict[str, Any]:
    """Self-reported dispatch check of one snapshot (the capture recompute is separate).

    ``strict``: every seam ran only its strict path, at least once per installed
    module and forward when the seam has a fixed per-forward count.
    """
    problems = []
    forwards = snapshot["forwards"]
    if snapshot.get("resets"):
        # lost counters, whatever the seams did: no dispatch verdict can stand on them
        problems.append(f"ledger: counters lost {snapshot['resets']} time(s)")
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


__all__ = ["PATHS", "DispatchLedger", "SeamCapture", "ledger_verdict", "register_buffers"]
