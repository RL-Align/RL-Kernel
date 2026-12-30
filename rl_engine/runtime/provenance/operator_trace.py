# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Per-layer operator trace for train and rollout, with a fail-closed completeness check.

A *site* is an operator that must run: side, phase, layer, layer type, operator family and
tensor role. A *record* says what actually ran there: requested and actual backend, kernel ID,
dtype, accumulator, split policy and fallback state, per rank. Which sites exist is model
specific (for Qwen3.8 see ``rl_engine.models.qwen3_8.operator_sites``).

``check_operator_trace`` follows ``RL_KERNEL_MODE``: strict raises on any problem, audit
returns the problems, auto and off do not check.

A complete trace says what ran, not that it is bitwise correct or that a route is qualified.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from rl_engine.runtime.policy import RLKernelMode, rl_kernel_mode_policy
from rl_engine.utils.logger import logger

SCHEMA = "rlkernel.operator_trace.v1"
SIDE_PHASES = {
    "train": ("forward", "backward"),
    "rollout": ("prefill", "decode"),
}
# Phases a runtime may also report; their records are checked but not required.
OPTIONAL_PHASES = {"train": (), "rollout": ("chunked_prefill",)}
# A value that names nothing is the same as a missing field.
_UNSET = {"", "unknown", "unpinned", "unset", "tbd"}
_REQUIRED_TEXT = (
    "requested_backend",
    "actual_backend",
    "kernel_id",
    "dtype",
    "accumulator",
    "split_policy",
)


class OperatorTraceError(RuntimeError):
    """A strict run produced an incomplete or non-strict operator trace."""


@dataclass(frozen=True)
class OperatorSite:
    side: str
    phase: str
    layer_id: int | None
    layer_type: str
    family: str
    tensor_role: str
    # Stateful operators must name the GDN state slot or KV page they used in rollout.
    needs_state_slot: bool = False
    needs_kv_page: bool = False

    @property
    def key(self) -> tuple[str, str, int | None, str, str, str]:
        return (
            self.side,
            self.phase,
            self.layer_id,
            self.layer_type,
            self.family,
            self.tensor_role,
        )

    def describe(self) -> str:
        layer = "model" if self.layer_id is None else f"layer {self.layer_id}"
        return f"{self.side}/{self.phase} {layer} {self.family}[{self.tensor_role}]"


@dataclass(frozen=True)
class OperatorTraceRecord:
    side: str
    phase: str
    layer_id: int | None
    layer_type: str
    family: str
    tensor_role: str
    rank: int = 0
    requested_backend: str | None = None
    actual_backend: str | None = None
    kernel_id: str | None = None
    dtype: str | None = None
    accumulator: str | None = None
    split_policy: str | None = None
    fallback: bool | None = None
    fallback_reason: str | None = None
    state_slot: int | None = None
    kv_page: int | None = None

    @property
    def key(self) -> tuple[str, str, int | None, str, str, str]:
        return (
            self.side,
            self.phase,
            self.layer_id,
            self.layer_type,
            self.family,
            self.tensor_role,
        )


_RECORD_FIELDS = tuple(field.name for field in fields(OperatorTraceRecord))


class OperatorTrace:
    """Thread-safe collector of the records one side and rank produced."""

    def __init__(self, side: str, *, rank: int = 0) -> None:
        if side not in SIDE_PHASES:
            raise ValueError(f"side must be one of {list(SIDE_PHASES)}; got {side!r}")
        self.side = side
        self.rank = rank
        self._records: dict[OperatorTraceRecord, int] = {}
        self._lock = threading.Lock()

    def record(self, **values: Any) -> None:
        """Add one execution; identical executions are counted, not repeated."""

        entry = OperatorTraceRecord(side=self.side, rank=self.rank, **values)
        with self._lock:
            self._records[entry] = self._records.get(entry, 0) + 1

    @property
    def records(self) -> list[OperatorTraceRecord]:
        with self._lock:
            return list(self._records)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            rows = [asdict(entry) | {"calls": calls} for entry, calls in self._records.items()]
        return {"schema": SCHEMA, "side": self.side, "rank": self.rank, "records": rows}

    def write(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1) + "\n", encoding="utf-8")


def load_records(paths: Iterable[str | Path]) -> list[OperatorTraceRecord]:
    """Records of one or more trace files; a field absent from a file stays missing.

    ``calls`` is not part of a record, so a row without a positive count is rejected here: it
    would otherwise cover a site that never ran.
    """

    records: list[OperatorTraceRecord] = []
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema") != SCHEMA:
            raise OperatorTraceError(f"{path}: schema must be {SCHEMA}")
        for row in payload["records"]:
            unknown = sorted(set(row) - set(_RECORD_FIELDS) - {"calls"})
            if unknown:
                raise OperatorTraceError(f"{path}: unknown record fields {unknown}")
            calls = row.get("calls")
            if type(calls) is not int or calls < 1:
                raise OperatorTraceError(f"{path}: calls must be a positive integer, got {calls!r}")
            records.append(
                OperatorTraceRecord(**{name: row[name] for name in _RECORD_FIELDS if name in row})
            )
    return records


def _unset(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in _UNSET)


def _record_problems(record: OperatorTraceRecord, site: OperatorSite) -> list[str]:
    missing = [name for name in _REQUIRED_TEXT if _unset(getattr(record, name))]
    if not isinstance(record.fallback, bool):
        missing.append("fallback")
    if site.needs_state_slot and record.state_slot is None:
        missing.append("state_slot")
    if site.needs_kv_page and record.kv_page is None:
        missing.append("kv_page")
    where = f"{site.describe()} rank {record.rank}"
    problems = [f"{where}: missing {', '.join(missing)}"] if missing else []
    if record.fallback is True:
        problems.append(f"{where}: fallback ({record.fallback_reason or 'no reason given'})")
    requested, actual = record.requested_backend, record.actual_backend
    if not _unset(requested) and not _unset(actual) and requested != actual:
        problems.append(f"{where}: requested {requested}, ran {actual}")
    return problems


def operator_trace_problems(
    records: Sequence[OperatorTraceRecord],
    sites: Sequence[OperatorSite],
    *,
    world_size: int = 1,
) -> list[str]:
    """Everything that keeps ``records`` from being a complete strict trace of ``sites``.

    Every rank must cover every site of a required phase; a site of an optional phase is only
    checked where it was recorded.
    """

    if world_size < 1:
        raise ValueError("world_size must be positive")
    if not sites:
        return ["no operator sites to check against"]
    by_key = {site.key: site for site in sites}
    problems: list[str] = []
    covered: set[tuple[Any, ...]] = set()
    for record in records:
        site = by_key.get(record.key)
        if site is None:
            problems.append(
                f"unexpected operator: {record.side}/{record.phase} layer {record.layer_id} "
                f"({record.layer_type}) {record.family}[{record.tensor_role}]"
            )
            continue
        if record.rank not in range(world_size):
            problems.append(f"{site.describe()}: rank {record.rank} outside 0..{world_size - 1}")
            continue
        covered.add((record.rank, *record.key))
        problems.extend(_record_problems(record, site))
    for site in sites:
        if site.phase not in SIDE_PHASES[site.side]:
            continue
        for rank in range(world_size):
            if (rank, *site.key) not in covered:
                problems.append(f"{site.describe()} rank {rank}: no record")
    return problems


def check_operator_trace(
    records: Sequence[OperatorTraceRecord],
    sites: Sequence[OperatorSite],
    *,
    world_size: int = 1,
    mode: str | RLKernelMode | None = None,
) -> list[str]:
    """Apply the runtime policy: strict raises, audit reports, auto and off skip the check."""

    policy = rl_kernel_mode_policy(mode)
    if not (policy.require_complete_trace or policy.report_only):
        return []
    problems = operator_trace_problems(records, sites, world_size=world_size)
    if problems and policy.require_complete_trace:
        shown = "\n  ".join(problems[:20])
        more = "" if len(problems) <= 20 else f"\n  ... and {len(problems) - 20} more"
        raise OperatorTraceError(
            f"strict operator trace has {len(problems)} problem(s):\n  {shown}{more}"
        )
    if problems:
        logger.warning(f"[RL-Kernel][trace] audit: {len(problems)} problem(s): {problems[:3]}")
    return problems
