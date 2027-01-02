# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Trajectory evidence ledger for Vidu S3 streaming-vs-replay gates (RFC #1015).

A ledger records, in call order, one entry per
``(chunk, step, layer, stream, name)``: the tensor's dtype, shape and sha256
of its raw bytes. Two ledgers from two execution paths (streaming rollout and
windowed replay, TP1 and TP4, ...) are compared entry by entry; the first
entry whose bytes differ is the *first drift*. Keeping a tensor copy is
optional and only used to report ``max_abs_diff`` for that first drift.

The noise ledger records every generator draw (shape, dtype, digest) so a
replay can prove it consumed the same draws in the same order.

Digests are over tensor bytes, so they carry no weights; reports may be
published after the usual redaction pass.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
from torch import Tensor


def tensor_digest(t: Tensor) -> str:
    """sha256 over the contiguous CPU bytes (dtype-exact, layout-independent)."""
    data = t.detach().contiguous().cpu().reshape(-1)
    # a one-element tensor counts as contiguous with any stride, but a byte view needs stride 1
    data = data.as_strided((data.numel(),), (1,)).view(torch.uint8)
    return hashlib.sha256(data.numpy().tobytes()).hexdigest()


@dataclass(frozen=True)
class EntryKey:
    chunk: int
    step: int
    layer: int
    stream: str
    name: str

    def label(self) -> str:
        return f"chunk={self.chunk} step={self.step} layer={self.layer} {self.stream}.{self.name}"


@dataclass
class Entry:
    key: EntryKey
    dtype: str
    shape: tuple[int, ...]
    digest: str


@dataclass
class Drift:
    key: EntryKey
    reason: str
    max_abs_diff: float | None = None


@dataclass
class Ledger:
    """Ordered digest record; ``keep`` stores CPU copies for drift magnitudes."""

    label: str
    keep: bool = False
    entries: list[Entry] = field(default_factory=list)
    noise: list[Entry] = field(default_factory=list)
    _tensors: dict[EntryKey, Tensor] = field(default_factory=dict, repr=False)

    def record(
        self, t: Tensor, *, chunk: int, step: int = -1, layer: int = -1, stream: str = "", name: str
    ) -> None:
        key = EntryKey(chunk, step, layer, stream, name)
        self.entries.append(Entry(key, str(t.dtype), tuple(t.shape), tensor_digest(t)))
        if self.keep:
            self._tensors[key] = t.detach().to("cpu", copy=True)

    def record_noise(self, t: Tensor, *, chunk: int, name: str = "chunk_noise") -> None:
        key = EntryKey(chunk, -1, -1, "noise", name)
        self.noise.append(Entry(key, str(t.dtype), tuple(t.shape), tensor_digest(t)))

    def tensor(self, key: EntryKey) -> Tensor | None:
        return self._tensors.get(key)

    def to_json(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "entries": [asdict(e) for e in self.entries],
            "noise": [asdict(e) for e in self.noise],
        }


def _index(entries: Iterable[Entry]) -> dict[EntryKey, Entry]:
    out: dict[EntryKey, Entry] = {}
    for e in entries:
        if e.key in out:
            raise ValueError(f"duplicate ledger key {e.key.label()}")
        out[e.key] = e
    return out


def first_drift(
    reference: Ledger, candidate: Ledger, *, keys: Iterable[EntryKey] | None = None
) -> Drift | None:
    """First entry (in ``reference`` order) that differs; ``None`` means no difference found.

    ``keys`` restricts the comparison (e.g. replay covers only window chunks);
    by default both ledgers must hold the same entries. An empty comparison also
    returns ``None``; :func:`gate_report` raises on it.
    """
    ref = _index(reference.entries)
    cand = _index(candidate.entries)
    order = list(keys) if keys is not None else list(ref) + [k for k in cand if k not in ref]
    for key in order:
        a, b = ref.get(key), cand.get(key)
        if a is None or b is None:
            return Drift(key, f"missing in {'reference' if a is None else 'candidate'}")
        if (a.dtype, a.shape) != (b.dtype, b.shape):
            return Drift(key, f"layout {a.dtype}{list(a.shape)} vs {b.dtype}{list(b.shape)}")
        if a.digest != b.digest:
            ta, tb = reference.tensor(key), candidate.tensor(key)
            diff = None
            if ta is not None and tb is not None:
                diff = (ta.float() - tb.float()).abs().max().item()
            return Drift(key, "bytes differ", diff)
    return None


def noise_drift(reference: Ledger, candidate: Ledger) -> Drift | None:
    """Noise draws must match in count, order, dtype, shape and bytes."""
    for i, (a, b) in enumerate(zip(reference.noise, candidate.noise)):
        if a.key != b.key:
            return Drift(a.key, f"noise draw {i} is {b.key.label()} in the candidate")
        if (a.dtype, a.shape) != (b.dtype, b.shape):
            return Drift(
                a.key,
                f"noise draw {i} layout {a.dtype}{list(a.shape)} vs {b.dtype}{list(b.shape)}",
            )
        if a.digest != b.digest:
            return Drift(a.key, f"noise draw {i} differs")
    if len(reference.noise) != len(candidate.noise):
        key = EntryKey(-1, -1, -1, "noise", "count")
        return Drift(key, f"{len(reference.noise)} vs {len(candidate.noise)} draws")
    return None


def gate_report(
    reference: Ledger, candidate: Ledger, *, keys: Iterable[EntryKey] | None = None
) -> dict[str, Any]:
    """JSON-ready verdict; ``pass`` only when every compared entry and the noise ledger match.

    Comparing nothing raises instead of passing: an explicit ``keys`` must select
    at least one entry, and without ``keys`` there must be an entry or a noise
    draw (a noise-only ledger is a valid gate).
    """
    keys = list(keys) if keys is not None else None
    compared = len(keys) if keys is not None else len(reference.entries)
    if compared == 0 and (keys is not None or not reference.noise):
        raise ValueError(f"nothing to compare: {reference.label} vs {candidate.label}")
    drift = first_drift(reference, candidate, keys=keys)
    nd = noise_drift(reference, candidate)
    return {
        "reference": reference.label,
        "candidate": candidate.label,
        "compared_entries": compared,
        "noise_draws": len(reference.noise),
        "first_drift": (
            None
            if drift is None
            else {**asdict(drift.key), "reason": drift.reason, "max_abs_diff": drift.max_abs_diff}
        ),
        "noise_drift": None if nd is None else {**asdict(nd.key), "reason": nd.reason},
        "pass": drift is None and nd is None,
    }


def dump(report: dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
