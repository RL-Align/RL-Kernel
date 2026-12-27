# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 Miles binding provenance: which operator actually ran, how often, with what.

Every bound operator calls :meth:`Readback.visit` with the backend that actually executed
(``actual``). A process appends one JSON line per flush to
``$RL_KERNEL_KIMI_K31_READBACK_DIR/<side>-r<rank>-p<pid>.jsonl`` with cumulative counters;
:func:`load` / :func:`summarize` read the last line of every file back and compute the gate:

* ``complete``: every operator group the contract binds was visited at least once;
* ``fallback_free``: ``complete``, every visit ran the requested backend, no diagnostic
  override, no recorded fallback or rejection.

``unbound`` lists the Miles operators this binding does *not* replace (they stay native in
both arms); it is printed with every summary so a run cannot be read as full coverage.
"""

from __future__ import annotations

import atexit
import json
import os
import threading
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from rl_engine.integrations.common import kimi_k31_strict_env as env_contract

SCHEMA = "rlkernel.k31.miles_binding_readback.v1"

#: Miles K3.1 trainer operators that stay native under ``ARITH=v1`` (no qualified
#: RL-Kernel kernel yet, or outside the item-39 scope); recorded, never silently claimed.
TRAINER_UNBOUND = ("entropy (miles compute_entropy_from_logits; metric only)",)

#: Listed as unbound only when the contract leaves the group native (``ARITH=v1`` or an override).
GROUP_UNBOUND = {
    "kda_conv": "kda_short_conv (miles linear_attn.causal_short_conv -> fla causal_conv1d)",
    "kda_norm": "kda_gated_output_norm (miles linear_attn.rms_norm_gated -> fla)",
    "mla": "mla block: dsa_indexer_scores (miles lighting_indexer) + dsa_sparse_attention "
    "(miles sparse_attention) + absorbed MLA (ARITH v4 binds it)",
    "gemm": "dense/lora GEMMs (TE / Megatron linear, F.linear; ARITH v4 binds them)",
    "tp_reduce": "TP all-reduce / reduce-scatter (NCCL; ARITH v4 binds the fixed tree)",
    "moe": "moe_router weights + grouped experts + combine (Megatron TopKRouter / TEGroupedMLP; "
    "ARITH v4 binds them)",
    "lm_head": "lm_head GEMM (Megatron ColumnParallelLinear; ARITH v4 binds it)",
}


def trainer_unbound(backends: dict[str, object]) -> list[str]:
    """:data:`TRAINER_UNBOUND` plus every :data:`GROUP_UNBOUND` group this process leaves native."""
    return list(TRAINER_UNBOUND) + [
        text for op, text in GROUP_UNBOUND.items() if backends.get(op) == "native"
    ]


_FLUSH_SECONDS = 30.0


def _gemm_kernel() -> str:
    from rl_engine.integrations.common.kimi_k31_strict_math import gemm_kernel

    return gemm_kernel()


def _rank() -> int:
    for var in ("RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID"):
        value = os.environ.get(var)
        if value is not None and value.isdigit():
            return int(value)
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_rank())
    except Exception:  # pragma: no cover - torch missing or broken
        pass
    return 0


class Readback:
    """Per-process visit counters for one side (``trainer`` / ``rollout``)."""

    def __init__(
        self,
        side: str,
        *,
        mode: str,
        backends: Mapping[str, Any],
        out_dir: str | os.PathLike[str] | None,
        unbound: Iterable[str] = (),
    ) -> None:
        self.side = side
        self.mode = mode
        self.arith = str(backends.get("arith", env_contract.DEFAULT_ARITH))
        self.requested = {op: str(backends[op]) for op in env_contract.OP_GROUPS}
        self.overrides = [str(o) for o in backends.get("overrides", ())]  # type: ignore[union-attr]
        self.unbound = list(unbound)
        self.out_dir = None if out_dir is None else Path(out_dir)
        self._visits: dict[str, dict[str, int]] = {op: {} for op in env_contract.OP_GROUPS}
        self._entries: dict[str, dict[str, dict[str, int]]] = {
            op: {} for op in env_contract.OP_GROUPS
        }
        self._profiles: dict[str, str] = {}
        self._fallbacks: list[str] = []
        self._audit: dict[str, dict[str, Any]] = {}
        self._limits: list[str] = []
        self._lock = threading.Lock()
        self._last_flush = 0.0
        self._path: Path | None = None
        if self.out_dir is not None:
            atexit.register(self.flush)

    # ------------------------------------------------------------------ recording
    def visit(
        self, op: str, actual: str, profile: str | None = None, *, entry: str | None = None
    ) -> None:
        """Count one call of ``op`` on backend ``actual``; ``entry`` names the Miles seam
        (one group can be reached through several, e.g. the logp of each loss type)."""
        with self._lock:
            by_backend = self._visits[op]
            by_backend[actual] = by_backend.get(actual, 0) + 1
            if entry is not None:
                slot = self._entries[op].setdefault(entry, {})
                slot[actual] = slot.get(actual, 0) + 1
            if profile is not None:
                self._profiles[op] = profile
            due = time.monotonic() - self._last_flush > _FLUSH_SECONDS
        if due:
            self.flush()

    def fallback(self, op: str, reason: str) -> None:
        with self._lock:
            self._fallbacks.append(f"{op}: {reason}")
        self.flush()

    def audit(self, op: str, **stats: Any) -> None:
        """Audit mode: accumulate independent-recompute drift for ``op`` (never blocks)."""
        with self._lock:
            slot = self._audit.setdefault(
                op, {"calls": 0, "tokens": 0, "mismatched": 0, "max_abs": 0.0, "unavailable": []}
            )
            slot["calls"] += 1
            if "unavailable" in stats:
                slot["unavailable"].append(str(stats["unavailable"]))
            else:
                slot["tokens"] += int(stats["tokens"])
                slot["mismatched"] += int(stats["mismatched"])
                slot["max_abs"] = max(float(slot["max_abs"]), float(stats["max_abs"]))

    def note_limit(self, text: str) -> None:
        """Record a known limit of a bound seam once (a path the strict seam does not cover)."""
        with self._lock:
            if text not in self._limits:
                self._limits.append(text)

    # ------------------------------------------------------------------ state
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            visits = {op: dict(v) for op, v in self._visits.items()}
            entries = {op: {e: dict(c) for e, c in v.items()} for op, v in self._entries.items()}
            fallbacks = list(self._fallbacks)
            profiles = dict(self._profiles)
            audit = {op: dict(v) for op, v in self._audit.items()}
            limits = list(self._limits)
        expected = [op for op, backend in self.requested.items() if backend != "native"]
        ops: dict[str, dict[str, Any]] = {
            op: {
                "requested": self.requested[op],
                "actual": sorted(visits[op]),
                "profile": profiles.get(op),
                "visits": sum(visits[op].values()),
                "visits_by_backend": visits[op],
                "entries": entries[op],
            }
            for op in env_contract.OP_GROUPS
        }
        complete = all(sum(visits[op].values()) > 0 for op in expected)
        mismatched = [
            op for op in expected if any(backend != self.requested[op] for backend in visits[op])
        ]
        fallback_free = (
            self.mode == "strict"
            and complete
            and not mismatched
            and not self.overrides
            and not fallbacks
        )
        return {
            "schema": SCHEMA,
            "t": time.time(),
            "side": self.side,
            "rank": _rank(),
            "pid": os.getpid(),
            "mode": self.mode,
            "arith": self.arith,
            "gemm_kernel": _gemm_kernel(),
            "ops": ops,
            "bound": expected,
            "unbound": self.unbound,
            "overrides": self.overrides,
            "fallbacks": fallbacks + [f"{op}: ran a non-requested backend" for op in mismatched],
            "audit": audit,
            "limits": limits,
            "complete": complete,
            "fallback_free": fallback_free,
        }

    def flush(self) -> Path | None:
        if self.out_dir is None:
            return None
        record = self.snapshot()
        with self._lock:
            self._last_flush = time.monotonic()
            if self._path is None:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                self._path = self.out_dir / f"{self.side}-r{record['rank']}-p{record['pid']}.jsonl"
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
        return self._path


# ---------------------------------------------------------------------- read back
def load(directory: str | os.PathLike[str], side: str | None = None) -> list[dict[str, Any]]:
    """The last line of every ``<side>-*.jsonl`` file in ``directory``."""
    records = []
    for path in sorted(Path(directory).glob("*.jsonl")):
        if side is not None and not path.name.startswith(f"{side}-"):
            continue
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if lines:
            records.append(json.loads(lines[-1]))
    return records


def summarize(records: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Gate over processes: every process complete and fallback-free, visits summed."""
    if not records:
        return {"processes": 0, "complete": False, "fallback_free": False, "ops": {}}
    ops: dict[str, dict[str, Any]] = {}
    for record in records:
        for op, info in record["ops"].items():
            slot = ops.setdefault(
                op,
                {
                    "requested": info["requested"],
                    "actual": set(),
                    "profiles": set(),
                    "visits": 0,
                    "entries": {},
                },
            )
            if info.get("profile") is not None:
                slot["profiles"].add(info["profile"])
            slot["actual"].update(info["actual"])
            slot["visits"] += int(info["visits"])
            for entry, counts in info.get("entries", {}).items():
                merged = slot["entries"].setdefault(entry, {})
                for backend, n in counts.items():
                    merged[backend] = merged.get(backend, 0) + int(n)
    return {
        "processes": len(records),
        "sides": sorted({str(r["side"]) for r in records}),
        "modes": sorted({str(r["mode"]) for r in records}),
        "arith": sorted({str(r["arith"]) for r in records}),
        "ops": {
            op: {**v, "actual": sorted(v["actual"]), "profiles": sorted(v["profiles"])}
            for op, v in ops.items()
        },
        "unbound": sorted({u for r in records for u in r.get("unbound", ())}),
        "overrides": sorted({o for r in records for o in r.get("overrides", ())}),
        "fallbacks": [f for r in records for f in r.get("fallbacks", ())],
        "complete": all(bool(r["complete"]) for r in records),
        "fallback_free": all(bool(r["fallback_free"]) for r in records),
    }


__all__ = [
    "GROUP_UNBOUND",
    "SCHEMA",
    "TRAINER_UNBOUND",
    "Readback",
    "load",
    "summarize",
    "trainer_unbound",
]
