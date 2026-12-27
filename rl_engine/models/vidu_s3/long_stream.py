# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Long-horizon streaming drift gate for Vidu S3 Avatar (RFC #1015 row 45).

Row 14 (:mod:`.streaming`) proves a streaming rollout equals a windowed replay
on a short session. This module scales the same comparison to >= 100 chunks
with the sink + rolling window cycling the whole time, and adds what a long run
needs on top:

* **per-chunk drift** (:func:`chunk_drift`): max abs and relative L2 of every
  window chunk against the rollout, and the first chunk whose bytes differ;
* **window sweep** (:func:`sweep`): the stream is tiled by replay windows, each
  with its prefix KV recomputed from the committed latents (never copied);
* **cache bookkeeping** (:func:`expected_evicted`): the rolling window must
  keep exactly the head, the sink chunks and the newest window chunks, so the
  compacted positions never grow with the stream length;
* **condition-cache probe** (:func:`probe_conditions`): records every caption /
  reference KV cache lookup (hit or rebuild) per chunk, for the rebuild checks.

Everything here is a comparison harness: the numerics under test stay in
:mod:`.streaming`, :mod:`.kv_cache` and the kernels the caller passes in.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace

import torch

from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.config import ViduS3Config
from rl_engine.models.vidu_s3.kv_cache import ConditionCache
from rl_engine.reference.vidu_s3 import ops
from rl_engine.reference.vidu_s3.block import Kernels
from rl_engine.validation.models.vidu_s3_trajectory import Ledger

# ----------------------------------------------------------------------------- digests


def ledger_digest(ledger: Ledger) -> str:
    """One sha256 over every entry (key, dtype, shape, digest) and noise draw, in order."""
    h = hashlib.sha256()
    for e in (*ledger.entries, *ledger.noise):
        h.update(f"{e.key.label()}|{e.dtype}|{e.shape}|{e.digest}\n".encode())
    return h.hexdigest()


# ----------------------------------------------------------------------------- per-chunk drift


def chunk_drift(
    reference: Ledger,
    candidate: Ledger,
    chunks: Sequence[int],
    *,
    prefix_kv_below: int | None = None,
) -> list[dict]:
    """Drift of ``candidate`` against ``reference`` for each chunk in ``chunks``.

    Both ledgers must have been created with ``keep=True``. All entries of a
    chunk (hidden states, velocities, latents, committed KV) are pooled:
    ``max_abs`` is their largest absolute difference, ``rel_l2`` is
    ``||diff|| / ||reference||`` over the pooled entries, ``entries_differing``
    counts entries whose bytes differ. ``prefix_kv_below`` additionally appends
    one row (``stream == "prefix_kv"``) per chunk ``< prefix_kv_below`` that pools
    only its committed-KV entries (the replay's recomputed prefix).
    """
    cand = {e.key: e for e in candidate.entries}
    ref_by_chunk: dict[int, list] = {}
    for e in reference.entries:
        ref_by_chunk.setdefault(e.key.chunk, []).append(e)
    rows = [
        _pool(reference, candidate, cand, c, ref_by_chunk.get(c, []), kv_only=False) for c in chunks
    ]
    if prefix_kv_below is not None:
        for c in range(prefix_kv_below):
            if c in ref_by_chunk:
                row = _pool(reference, candidate, cand, c, ref_by_chunk[c], kv_only=True)
                if row["entries"]:
                    rows.append({**row, "stream": "prefix_kv"})
    return rows


def _pool(reference, candidate, cand, chunk, entries, *, kv_only) -> dict:
    num = den = 0.0
    max_abs = 0.0
    n = differing = 0
    first: str | None = None
    for e in entries:
        if kv_only and e.key.stream != "kv":
            continue
        c = cand.get(e.key)
        n += 1
        if c is None or (c.dtype, c.shape) != (e.dtype, e.shape):
            differing += 1
            first = first or e.key.label()
            max_abs = math.inf
            continue
        ta, tb = reference.tensor(e.key), candidate.tensor(e.key)
        if ta is None or tb is None:
            raise ValueError("per-chunk drift needs keep=True ledgers")
        a = ta.double()
        den += float((a * a).sum())
        if e.digest != c.digest:
            d = a - tb.double()
            differing += 1
            first = first or e.key.label()
            num += float((d * d).sum())
            max_abs = max(max_abs, float(d.abs().max()))
    return {
        "chunk": chunk,
        "entries": n,
        "entries_differing": differing,
        "max_abs": max_abs,
        "rel_l2": 0.0 if num == 0.0 else math.sqrt(num / den) if den else math.inf,
        "first_differing_entry": first,
        "bitwise_equal": differing == 0,
    }


# ----------------------------------------------------------------------------- window sweep


def tile_windows(num_chunks: int, size: int) -> list[tuple[int, int]]:
    """Windows ``[a, b]`` tiling body chunks ``1..num_chunks-1``, ``size`` chunks each."""
    if size < 1:
        raise ValueError("window size must be >= 1")
    return [(a, min(a + size - 1, num_chunks - 1)) for a in range(1, num_chunks, size)]


@dataclass
class SweepResult:
    per_chunk: list[dict]  # one row per body chunk, from the window that replayed it
    prefix_kv: list[dict]  # worst recomputed-prefix-KV drift per chunk over all windows
    windows: list[dict]
    first_differing_chunk: int | None
    max_abs: float
    max_rel_l2: float
    replay_digest: str  # over every replay ledger, in window order


def sweep(
    fx: S.AvatarFixture,
    inputs: S.AvatarInputs,
    ro: S.RolloutResult,
    windows: Sequence[tuple[int, int]],
    make_kernels: Callable[[], Kernels],
    *,
    replay_fx: S.AvatarFixture | None = None,
    replay_inputs: S.AvatarInputs | None = None,
    grad: bool = True,
) -> SweepResult:
    """Replay every window and pool per-chunk drift against the (``keep=True``) rollout.

    ``replay_fx`` / ``replay_inputs`` let a report-only arm change something the
    rollout did not have (another cache window, other conditioning).
    """
    per_chunk: list[dict] = []
    prefix_worst: dict[int, dict] = {}
    wins: list[dict] = []
    h = hashlib.sha256()
    for window in windows:
        base = replay_fx or fx
        rfx = base.trainable() if grad else base
        rp = S.replay(
            rfx,
            replay_inputs or inputs,
            ro.trace,
            window,
            kernels=make_kernels(),
            keep=True,
            grad=grad,
        )
        a, b = window
        rows = chunk_drift(ro.ledger, rp.ledger, range(a, b + 1), prefix_kv_below=a)
        body = [r for r in rows if r.get("stream") != "prefix_kv"]
        per_chunk += body
        for r in rows:
            if r.get("stream") == "prefix_kv":
                w = prefix_worst.get(r["chunk"])
                if w is None or r["max_abs"] > w["max_abs"]:
                    prefix_worst[r["chunk"]] = r
        report = S.parity_report(ro.ledger, rp.ledger, window)
        wins.append(
            {
                "window": [a, b],
                "pass": report["pass"],
                "compared_entries": report["compared_entries"],
                "first_drift": report["first_drift"],
                "noise_drift": report["noise_drift"],
            }
        )
        h.update(ledger_digest(rp.ledger).encode())
    differing = [r["chunk"] for r in per_chunk if not r["bitwise_equal"]]
    prefix_differing = [c for c, r in prefix_worst.items() if not r["bitwise_equal"]]
    firsts = differing + prefix_differing
    return SweepResult(
        per_chunk,
        [prefix_worst[c] for c in sorted(prefix_worst)],
        wins,
        min(firsts) if firsts else None,
        max([r["max_abs"] for r in (*per_chunk, *prefix_worst.values())], default=0.0),
        max([r["rel_l2"] for r in (*per_chunk, *prefix_worst.values())], default=0.0),
        h.hexdigest(),
    )


# ----------------------------------------------------------------------------- cache bookkeeping


def expected_evicted(cfg: ViduS3Config, num_chunks: int) -> list[int]:
    """Chunks the rolling window must have dropped after ``num_chunks`` commits.

    The head, the sink chunks and the newest window chunks stay; everything in
    between is evicted in commit order (whole chunks, Mini and Pro agree).
    """
    n = cfg.numerics
    sink = 1 + (n.sink_frames - 1) // n.chunk_frames
    window = (n.cache_frames - n.sink_frames) // n.chunk_frames
    keep = set(range(sink)) | set(range(max(num_chunks - window, 0), num_chunks))
    out = [c for c in range(num_chunks) if c not in keep]
    return out


# ----------------------------------------------------------------------------- non-strict arms


def reordered_attention(q, k, v):
    """Same math, other fp32 summation order: the key/value sequence is reversed."""
    return ops.attention(q, k.flip(0), v.flip(0))


def with_cache_frames(fx: S.AvatarFixture, cache_frames: int) -> S.AvatarFixture:
    """The same weights with a different rolling-window length (a different window)."""
    numerics = replace(fx.cfg.numerics, cache_frames=cache_frames)
    return replace(fx, cfg=replace(fx.cfg, numerics=numerics))


# ----------------------------------------------------------------------------- condition probe


@dataclass(frozen=True)
class CondEvent:
    chunk: int
    step: int
    kind: str  # "caption" | "reference"
    hit: bool
    none: bool = False  # a reference lookup with no references object


@contextlib.contextmanager
def probe_conditions() -> Iterator[list[CondEvent]]:
    """Record every Avatar Pro caption / reference KV cache lookup of the sessions run inside.

    Avatar Mini has no condition cache (it recomputes caption, audio and
    references once per chunk), so it produces no events.
    """
    events: list[CondEvent] = []
    where = {"chunk": -1, "step": -1}

    class Probe(ConditionCache):
        def caption_kv(self, prompt_key):  # type: ignore[no-untyped-def]
            out = super().caption_kv(prompt_key)
            events.append(CondEvent(where["chunk"], where["step"], "caption", out is not None))
            return out

        def reference_kv(self, references, cache):  # type: ignore[no-untyped-def]
            out = super().reference_kv(references, cache)
            events.append(
                CondEvent(
                    where["chunk"], where["step"], "reference", out is not None, references is None
                )
            )
            return out

    orig_cache, orig_forward = S.ConditionCache, S._Session.pro_forward

    def forward(self, video, chunk, step):  # type: ignore[no-untyped-def]
        where["chunk"], where["step"] = chunk, step
        return orig_forward(self, video, chunk, step)

    S.ConditionCache = Probe  # type: ignore[misc]
    S._Session.pro_forward = forward  # type: ignore[method-assign]
    try:
        yield events
    finally:
        S.ConditionCache = orig_cache  # type: ignore[misc]
        S._Session.pro_forward = orig_forward  # type: ignore[method-assign]


def rebuild_chunks(events: Sequence[CondEvent], kind: str) -> list[int]:
    """Chunks with at least one cache miss of ``kind`` (reference lookups without refs excluded)."""
    return sorted({e.chunk for e in events if e.kind == kind and not e.hit and not e.none})


def first_eval_only(events: Sequence[CondEvent], kind: str, chunk: int) -> bool:
    """True when a chunk's misses of ``kind`` are exactly its first evaluation."""
    evs = [e for e in events if e.kind == kind and e.chunk == chunk and not e.none]
    return bool(evs) and not evs[0].hit and all(e.hit for e in evs[1:])


def tensors_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a, b))
