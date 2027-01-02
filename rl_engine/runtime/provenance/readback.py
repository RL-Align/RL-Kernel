# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Which kernel ran for each operator, and how often, as evidence of a run.

Every bound operator calls :meth:`Readback.visit` with the kernel that ran. A process appends one
JSON line per flush to ``<out_dir>/<side>-r<rank>-p<pid>.jsonl`` with cumulative counters, and
:func:`load` reads the last line of every file.
"""

from __future__ import annotations

import atexit
import json
import os
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch.distributed as dist

SCHEMA = "rlkernel.readback.v1"
_FLUSH_SECONDS = 30.0


class Readback:
    """Per-process visit counters for one side (``trainer`` / ``rollout``).

    ``header`` is written into every line, for example the profile and the versions.
    """

    def __init__(
        self,
        side: str,
        *,
        requested: Mapping[str, str],
        header: Mapping[str, Any],
        out_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.side = side
        self.requested = dict(requested)
        self.header = dict(header)
        self.out_dir = None if out_dir is None else Path(out_dir)
        self._entries: dict[str, dict[str, dict[str, int]]] = {
            operator: {} for operator in self.requested
        }
        self._group_rank = 0
        self._lock = threading.RLock()
        self._last_flush = float("-inf")
        if self.out_dir is not None:
            atexit.register(self.flush)

    @property
    def rank(self) -> int:
        """The rank in the process group is kept, as the group may be gone when the exit flushes."""
        for var in ("RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID"):
            value = os.environ.get(var)
            if value is not None and value.isdigit():
                return int(value)
        if dist.is_available() and dist.is_initialized():
            self._group_rank = dist.get_rank()
        return self._group_rank

    def visit(self, operator: str, actual: str, *, entry: str) -> None:
        """Count one call of ``operator`` on ``actual``. ``entry`` names the calling module."""
        with self._lock:
            counts = self._entries[operator].setdefault(entry, {})
            counts[actual] = counts.get(actual, 0) + 1
            due = time.monotonic() - self._last_flush > _FLUSH_SECONDS
        if due:
            self.flush()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            operators = {
                operator: {
                    "requested": kernel,
                    "entries": {e: dict(c) for e, c in self._entries[operator].items()},
                }
                for operator, kernel in self.requested.items()
            }
        return {
            "schema": SCHEMA,
            **self.header,
            "t": time.time(),
            "side": self.side,
            "rank": self.rank,
            "pid": os.getpid(),
            "ops": operators,
        }

    def flush(self) -> None:
        if self.out_dir is None:
            return
        with self._lock:
            record = self.snapshot()
            self._last_flush = time.monotonic()
            self.out_dir.mkdir(parents=True, exist_ok=True)
            path = self.out_dir / f"{self.side}-r{record['rank']}-p{record['pid']}.jsonl"
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")


def load(directory: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """The last line of every ``*.jsonl`` file in ``directory``."""
    return [
        json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
        for path in sorted(Path(directory).glob("*.jsonl"))
    ]
