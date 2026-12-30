# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Long-horizon streaming drift gate for Vidu S3 (RFC #1015 row 45).

Row 14 (:mod:`.streaming`) proves a streaming rollout equals a windowed replay
on a short session. This module scales the same comparison to >= 100 chunks
with the sink + rolling window cycling the whole time, and adds what a long run
needs on top, for the Avatar and the Editing backbones:

* **ledgers for long runs**: :class:`HostLedger` keeps the rollout's tensors in host
  memory, :class:`DriftLedger` compares a replay entry by entry while it runs and
  keeps none, so device memory does not grow with the stream length;
* **per-chunk drift** (:func:`chunk_drift`): max abs and relative L2 of every
  window chunk against the rollout, and the first chunk whose bytes differ;
* **window sweep** (:func:`sweep`): the stream is tiled by replay windows, each
  with its prefix KV recomputed from the committed latents (never copied);
* **cache bookkeeping** (:func:`expected_evicted`): the rolling window must
  keep exactly the head, the sink chunks and the newest window chunks, so the
  compacted positions never grow with the stream length;
* **condition probe** (:func:`probe_conditions`): records per chunk when the caption /
  reference / source streams are computed or read from a cache, for the rebuild checks.

What an update can change differs by task. An Avatar session takes a new prompt or new
references at any chunk (:func:`without_update` removes one, for the counterfactual). An
Editing session computes its caption and references once, before frame 0, and only its source
frame changes from chunk to chunk; the released server replaces the caption or the references by
a session switch that resets every cache, the noise generator and the frame index
(:func:`switch_session`).

Everything here is a comparison harness: the numerics under test stay in
:mod:`.streaming`, :mod:`.kv_cache` and the kernels the caller passes in.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any

from torch import Tensor

from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.config import ViduS3Config
from rl_engine.models.vidu_s3.joint_attention import Segment, concat_segments, fa4_attention
from rl_engine.models.vidu_s3.kv_cache import ConditionCache
from rl_engine.reference.vidu_s3 import ops
from rl_engine.reference.vidu_s3.block import Kernels
from rl_engine.validation.models.vidu_s3_trajectory import Entry, EntryKey, Ledger, tensor_digest

# ----------------------------------------------------------------------------- digests


def ledger_digest(ledger: Ledger) -> str:
    """One sha256 over every entry (key, dtype, shape, digest) and noise draw, in order."""
    h = hashlib.sha256()
    for e in (*ledger.entries, *ledger.noise):
        h.update(f"{e.key.label()}|{e.dtype}|{e.shape}|{e.digest}\n".encode())
    return h.hexdigest()


# ----------------------------------------------------------------------------- ledgers


class HostLedger(Ledger):
    """A ``keep=True`` ledger whose copies live in host memory."""

    def __init__(self, label: str = "rollout"):
        super().__init__(label, keep=True)

    def record(
        self, t: Tensor, *, chunk: int, step: int = -1, layer: int = -1, stream: str = "", name: str
    ) -> None:
        key = EntryKey(chunk, step, layer, stream, name)
        host = t.detach().contiguous().to("cpu", copy=True)
        self.entries.append(Entry(key, str(t.dtype), tuple(t.shape), tensor_digest(host)))
        self._tensors[key] = host


class DriftLedger(Ledger):
    """A replay ledger that measures each entry against ``reference`` and keeps no tensor.

    ``diffs`` maps every key whose bytes (or layout) differ to ``(sum of squared differences,
    largest absolute difference)``; an entry the reference does not hold is ignored here and
    reported by the parity check.
    """

    def __init__(self, reference: Ledger, label: str = "replay"):
        super().__init__(label)
        self.reference = reference
        self._index = {e.key: e for e in reference.entries}
        self.diffs: dict[EntryKey, tuple[float, float]] = {}

    def record(
        self, t: Tensor, *, chunk: int, step: int = -1, layer: int = -1, stream: str = "", name: str
    ) -> None:
        super().record(t, chunk=chunk, step=step, layer=layer, stream=stream, name=name)
        mine = self.entries[-1]
        ref = self._index.get(mine.key)
        if ref is not None and _layout(ref) != _layout(mine):
            self.diffs[mine.key] = _difference(self.reference, ref, t)


def _layout(e: Entry) -> tuple:
    """What two equal entries share: the digest covers the bytes only, not their layout."""
    return e.dtype, e.shape, e.digest


def _difference(reference: Ledger, entry: Entry, t: Tensor | None) -> tuple[float, float]:
    """(sum of squares, max abs) of ``reference - t``; infinite on a layout or NaN mismatch."""
    if t is None or (str(t.dtype), tuple(t.shape)) != (entry.dtype, entry.shape):
        return math.inf, math.inf
    kept = reference.tensor(entry.key)
    if kept is None:
        raise ValueError("per-chunk drift needs a reference ledger that keeps its tensors")
    d = kept.to(t.device).double() - t.detach().double()
    total, largest = float((d * d).sum()), float(d.abs().max())
    return (total, largest) if math.isfinite(total) else (math.inf, math.inf)


# ----------------------------------------------------------------------------- per-chunk drift


def chunk_drift(
    reference: Ledger,
    candidate: Ledger,
    chunks: Sequence[int],
    *,
    prefix_kv_below: int | None = None,
) -> list[dict]:
    """Drift of ``candidate`` against ``reference`` for each chunk in ``chunks``.

    ``reference`` must keep its tensors; ``candidate`` is a :class:`DriftLedger` of it or
    another ledger that keeps them. All entries of a chunk (hidden states, velocities,
    latents, committed KV) are pooled: ``max_abs`` is their largest absolute difference,
    ``rel_l2`` is ``||diff|| / ||reference||`` over the pooled entries, ``entries_differing``
    counts entries whose bytes differ, and ``latent_rel_l2`` is the relative drift of the chunk's
    final latent alone (``None`` without one, as for the clean head). ``prefix_kv_below``
    additionally appends one row (``stream == "prefix_kv"``) per earlier chunk that pools only its
    committed-KV entries (the replay's recomputed prefix; chunk -1 is the prefilled condition KV
    of an Editing session).
    """
    cand = {e.key: e for e in candidate.entries}
    by_chunk: dict[int, list[Entry]] = {}
    for e in reference.entries:
        by_chunk.setdefault(e.key.chunk, []).append(e)
    rows = [_pool(reference, candidate, cand, c, by_chunk.get(c, [])) for c in chunks]
    if prefix_kv_below is not None:
        for c in sorted(c for c in by_chunk if c < prefix_kv_below):
            kv = [e for e in by_chunk[c] if e.key.stream == "kv"]
            if kv:
                row = _pool(reference, candidate, cand, c, kv)
                rows.append({**row, "stream": "prefix_kv"})
    return rows


def _pool(
    reference: Ledger,
    candidate: Ledger,
    cand: dict[EntryKey, Entry],
    chunk: int,
    entries: Sequence[Entry],
) -> dict:
    num = max_abs = 0.0
    differing = 0
    first: str | None = None
    final = min(
        (e for e in entries if e.key.name == "latent"), key=lambda e: e.key.step, default=None
    )
    latent = None if final is None else 0.0
    for e in entries:
        c = cand.get(e.key)
        if c is not None and _layout(c) == _layout(e):
            continue
        if c is None:
            total, largest = math.inf, math.inf
        elif isinstance(candidate, DriftLedger) and candidate.reference is reference:
            total, largest = candidate.diffs[e.key]
        else:
            mine = candidate.tensor(e.key)
            if mine is None:
                raise ValueError("per-chunk drift needs a DriftLedger or a keep=True candidate")
            total, largest = _difference(reference, e, mine)
        differing += 1
        first = first or e.key.label()
        num += total
        max_abs = max(max_abs, largest)
        if e is final:
            latent = _relative(total, _norm2(reference, e))
    rel = _relative(num, sum(_norm2(reference, e) for e in entries)) if num > 0.0 else 0.0
    return {
        "chunk": chunk,
        "entries": len(entries),
        "entries_differing": differing,
        "max_abs": max_abs,
        "rel_l2": rel,
        "latent_rel_l2": latent,
        "first_differing_entry": first,
        "bitwise_equal": differing == 0,
    }


def _relative(num: float, den: float) -> float:
    if num == 0.0:
        return 0.0
    return math.sqrt(num / den) if den else math.inf


def layer_drift(candidate: DriftLedger, chunk: int) -> list[float]:
    """Relative L2 of the video hidden states after each block, first evaluation of ``chunk``."""
    ref = candidate.reference
    hidden = [
        e
        for e in ref.entries
        if e.key.chunk == chunk and (e.key.stream, e.key.name) == ("video", "hidden")
    ]
    step = max(e.key.step for e in hidden)
    return [
        _relative(candidate.diffs.get(e.key, (0.0, 0.0))[0], _norm2(ref, e))
        for e in hidden
        if e.key.step == step
    ]


def _norm2(reference: Ledger, entry: Entry) -> float:
    t = reference.tensor(entry.key)
    if t is None:
        raise ValueError("per-chunk drift needs a reference ledger that keeps its tensors")
    t = t.double()
    return float((t * t).sum())


# ----------------------------------------------------------------------------- window sweep


def tile_windows(num_chunks: int, size: int, *, first: int = 1) -> list[tuple[int, int]]:
    """Windows ``[a, b]`` of ``size`` chunks tiling ``first..num_chunks-1`` (Editing: first=0)."""
    if size < 1:
        raise ValueError("window size must be >= 1")
    return [(a, min(a + size - 1, num_chunks - 1)) for a in range(first, num_chunks, size)]


@dataclass
class Stream:
    """What a sweep needs of a generated stream: its ledger and its committed latents."""

    ledger: Ledger
    trace: list[S.ChunkTrace]


@dataclass
class SweepResult:
    per_chunk: list[dict]  # one row per body chunk, from the window that replayed it
    prefix_kv: list[dict]  # worst recomputed-prefix-KV drift per chunk over all windows
    windows: list[dict]
    first_differing_chunk: int | None
    max_abs: float
    max_rel_l2: float
    replay_digest: str  # over every replay ledger, in window order
    last: DriftLedger  # the last window's ledger (digests and differences, no tensors)

    @property
    def equal(self) -> bool:
        return self.first_differing_chunk is None and all(w["pass"] for w in self.windows)


def sweep_with(
    ro: Stream | S.RolloutResult,
    windows: Sequence[tuple[int, int]],
    run: Callable[[tuple[int, int], Ledger], Any],
) -> SweepResult:
    """``run(window, ledger)`` replays each window; pool its drift against the rollout ``ro``."""
    per_chunk: list[dict] = []
    prefix_worst: dict[int, dict] = {}
    wins: list[dict] = []
    h = hashlib.sha256()
    if not windows:
        raise ValueError("a sweep needs at least one window")
    for window in windows:
        a, b = window
        ledger = last = DriftLedger(ro.ledger)
        run(window, ledger)
        for r in chunk_drift(ro.ledger, ledger, range(a, b + 1), prefix_kv_below=a):
            if r.get("stream") != "prefix_kv":
                per_chunk.append(r)
                continue
            w = prefix_worst.get(r["chunk"])
            if w is None or (r["entries_differing"], r["max_abs"]) > (
                w["entries_differing"],
                w["max_abs"],
            ):
                prefix_worst[r["chunk"]] = r
        report = S.parity_report(ro.ledger, ledger, window)
        wins.append(
            {
                "window": [a, b],
                "pass": report["pass"],
                "compared_entries": report["compared_entries"],
                "first_drift": report["first_drift"],
                "noise_drift": report["noise_drift"],
            }
        )
        h.update(ledger_digest(ledger).encode())
    rows = [*per_chunk, *prefix_worst.values()]
    return SweepResult(
        per_chunk,
        [prefix_worst[c] for c in sorted(prefix_worst)],
        wins,
        min((r["chunk"] for r in rows if not r["bitwise_equal"]), default=None),
        max((r["max_abs"] for r in rows), default=0.0),
        max((r["rel_l2"] for r in rows), default=0.0),
        h.hexdigest(),
        last,
    )


def sweep(
    fx: S.AvatarFixture,
    inputs: S.AvatarInputs | S.EditingInputs,
    ro: Stream | S.RolloutResult,
    windows: Sequence[tuple[int, int]],
    make_kernels: Callable[[], Kernels],
    *,
    replay_fx: S.AvatarFixture | None = None,
    replay_inputs: S.AvatarInputs | S.EditingInputs | None = None,
    grad: bool = True,
) -> SweepResult:
    """Replay every window and pool per-chunk drift against a rollout that kept its tensors.

    ``replay_fx`` / ``replay_inputs`` let a control arm change something the
    rollout did not have (another cache window, other conditioning).
    """

    def run(window: tuple[int, int], ledger: Ledger) -> None:
        base = replay_fx or fx
        S.replay(
            base.trainable() if grad else base,
            replay_inputs or inputs,
            ro.trace,
            window,
            kernels=make_kernels(),
            grad=grad,
            ledger=ledger,
        )

    return sweep_with(ro, windows, run)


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
    return [c for c in range(num_chunks) if c not in keep]


def cache_chunks(cfg: ViduS3Config) -> int:
    """Chunks a full cache holds (head, sink and window); chunk ``cache_chunks`` sees it full."""
    n = cfg.numerics
    return 1 + (n.cache_frames - 1) // n.chunk_frames


# ----------------------------------------------------------------------------- non-strict arms


def reordered_attention(q, k, v):
    """Same math, other fp32 summation order: the key/value sequence is reversed."""
    return ops.attention(q, k.flip(0), v.flip(0))


def reordered_fa4(q: Tensor, segments: Sequence[Segment]) -> Tensor:
    """:func:`reordered_attention` on the strict FA4 core, so only the order differs."""
    k, v = concat_segments(segments)
    return fa4_attention(q, k.flip(0), v.flip(0))


def with_cache_frames(fx: S.AvatarFixture, cache_frames: int) -> S.AvatarFixture:
    """The same weights with a different rolling-window length (a different window)."""
    numerics = replace(fx.cfg.numerics, cache_frames=cache_frames)
    return replace(fx, cfg=replace(fx.cfg, numerics=numerics))


# ----------------------------------------------------------------------------- updates


def without_update(inputs: S.AvatarInputs, kind: str, chunk: int) -> S.AvatarInputs:
    """The same Avatar session without the prompt / reference update at ``chunk``."""
    if kind == "prompt":
        if chunk < 1 or inputs.prompts[chunk] is None:
            raise ValueError(f"no prompt update at chunk {chunk}")
        prompts = list(inputs.prompts)
        prompts[chunk] = None
        return replace(inputs, prompts=tuple(prompts))
    if kind != "reference":
        raise ValueError(f"unknown update kind {kind!r}")
    refs = list(inputs.references)
    new, old = refs[chunk], refs[chunk - 1]
    if chunk < 1 or new is old:
        raise ValueError(f"no reference update at chunk {chunk}")
    for i in range(chunk, len(refs)):
        if refs[i] is not new:
            break
        refs[i] = old
    return replace(inputs, references=tuple(refs))


def switch_session(
    inputs: S.EditingInputs,
    start: int,
    *,
    caption: Tensor | None = None,
    references: S.References | None = None,
) -> S.EditingInputs:
    """The session an Editing switch before source frame ``start`` opens (released behaviour).

    The new session starts from nothing: frame index 0, empty KV cache, conditions prefilled again,
    noise generator reseeded. Only the source frames go on where the old session stopped.
    """
    if not 0 <= start < inputs.num_chunks:
        raise ValueError(f"start {start} outside the {inputs.num_chunks} source frames")
    return replace(
        inputs,
        source=inputs.source[start:],
        caption=inputs.caption if caption is None else caption,
        references=inputs.references if references is None else references,
    )


def with_source_frame(inputs: S.EditingInputs, chunk: int, frame: Tensor) -> S.EditingInputs:
    """The same Editing session with another source frame at ``chunk``."""
    source = list(inputs.source)
    source[chunk] = frame
    return replace(inputs, source=tuple(source))


def condition_kv_differing(a: Ledger, b: Ledger) -> dict[str, int]:
    """First layer where each prefilled Editing condition KV (``ref_k`` ...) differs, if any."""
    other = {e.key: e.digest for e in b.entries if e.key.chunk == -1}
    mine = [e for e in a.entries if e.key.chunk == -1]
    if not mine or {e.key for e in mine} != set(other):
        raise ValueError("both ledgers must hold the same prefilled condition KV")
    first: dict[str, int] = {}
    for e in mine:
        if e.digest != other[e.key]:
            first[e.key.name] = min(e.key.layer, first.get(e.key.name, e.key.layer))
    return first


# ----------------------------------------------------------------------------- condition probe


@dataclass(frozen=True)
class CondEvent:
    chunk: int  # -1: before the first chunk
    step: int  # -1: once per chunk or per session, before its evaluations
    kind: str  # "caption" | "reference" (Avatar Pro caches) | "conditions" | "source"
    hit: bool = False  # read from a cache instead of computed
    none: bool = False  # a reference lookup with no references object


@contextlib.contextmanager
def probe_conditions() -> Iterator[list[CondEvent]]:
    """Record when the sessions run inside compute or reuse their conditions.

    * Avatar Pro: every caption / reference KV cache lookup, hit or miss;
    * Avatar Mini: ``conditions`` whenever caption, audio and references are computed (the released
      runtime has no condition cache and does it once per chunk);
    * Editing: ``conditions`` for the caption / reference prefill of a session, and on Pro
      ``source`` for the once-per-chunk source stream.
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

    cls: Any = S._Session
    names = ("pro_forward", "mini_prepare", "prefill_editing", "prepare_editing_source")
    orig_cache = S.ConditionCache
    orig = {n: getattr(cls, n) for n in names}

    def pro_forward(self, video, chunk, step):  # type: ignore[no-untyped-def]
        where["chunk"], where["step"] = chunk, step
        return orig["pro_forward"](self, video, chunk, step)

    def mini_prepare(self, chunk):  # type: ignore[no-untyped-def]
        events.append(CondEvent(chunk, -1, "conditions"))
        return orig["mini_prepare"](self, chunk)

    def prefill_editing(self):  # type: ignore[no-untyped-def]
        events.append(CondEvent(-1, -1, "conditions"))
        return orig["prefill_editing"](self)

    def prepare_editing_source(self, chunk):  # type: ignore[no-untyped-def]
        events.append(CondEvent(chunk, -1, "source"))
        return orig["prepare_editing_source"](self, chunk)

    S.ConditionCache = Probe  # type: ignore[misc]
    for n, fn in zip(names, (pro_forward, mini_prepare, prefill_editing, prepare_editing_source)):
        setattr(cls, n, fn)
    try:
        yield events
    finally:
        S.ConditionCache = orig_cache  # type: ignore[misc]
        for n, fn in orig.items():
            setattr(cls, n, fn)


def computed_chunks(events: Sequence[CondEvent], kind: str) -> list[int]:
    """Chunk of every computation of ``kind``, in order and with repeats."""
    return [e.chunk for e in events if e.kind == kind and not e.hit and not e.none]


def rebuild_chunks(events: Sequence[CondEvent], kind: str) -> list[int]:
    """Chunks with at least one cache miss of ``kind`` (reference lookups without refs excluded)."""
    return sorted(set(computed_chunks(events, kind)))


def first_eval_only(events: Sequence[CondEvent], kind: str, chunk: int) -> bool:
    """True when a chunk's misses of ``kind`` are exactly its first evaluation."""
    evs = [e for e in events if e.kind == kind and e.chunk == chunk and not e.none]
    return bool(evs) and not evs[0].hit and all(e.hit for e in evs[1:])
