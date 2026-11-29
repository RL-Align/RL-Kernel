# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Which image requests a TP / CP grid runs, and which rows each rank holds (RFC #738
``ws2_image_arbitrary_geometry``).

An H3-Image request packs ``[text | reference 0 | ... | target]``: the text length, the number of
references and every canvas (references and target) set the row count, and none of them is a
power of two in general (the released examples have 4,383 to 18,867 rows, all odd). The H3 grid
(``h3_tp.Grid``) splits those rows into contiguous CP shards that differ by at most one row
(``h3-parallel-v2`` ``SeqShard``, ``cp_arbitrary_length``) and, with sequence parallelism, each
CP shard into equal TP shares.

:func:`plan` decides, from the layout and the topology alone, before any process group or
collective is used:

* **Accepted**: :class:`GeometryPlan` lists every rank's rows and splits them into
  :class:`Piece` s: text, reference ``i`` or target, each with its patch range in that source.
  A shard boundary may fall inside a reference or the target; the piece says where.
* **Refused**: every rule the request breaks, as :class:`Refusal` codes (``REFUSAL_CODES``).
  The plan is a pure function of its inputs, so every rank refuses alike and no rank is left
  waiting in a collective.

``ParallelImageTransformer`` (``h3_image_parallel``) checks the plan first and runs the spans it
lists; ``spans`` equals ``h3_parallel_model.rank_spans`` for every accepted plan.

Sequence parallelism stays refused when a CP shard does not split into equal TP shares: the
deterministic TP collective reduce-scatters equal chunks (``h3-parallel-v2``). Uneven SP shares
would change the H3 core and are not part of this row.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.models.minimax_h3_image import packed_layout as pl

CONTRACT = "h3-image-geometry-v1"
RFC_ROW = "ws2_image_arbitrary_geometry"
HIDDEN = 5376
BYTES_PER_ROW = HIDDEN * 4  # one FP32 row of the row-parallel partial (O, FFN-down)

REFUSAL_CODES = {
    "batch": "the parallel block takes one request per call",
    "tp_size": f"tp must be one of {par.TP_SIZES}",
    "cp_size": "cp must be at least 1",
    "cp_mode": "cp_mode must be 'ulysses' or 'ring'",
    "ring_attention": "the ring continues the H3 kernels' dK/dV chain: use attention='h3_full'",
    "ulysses_heads": "Ulysses gives each rank 56 / tp / cp heads, which the attention must take",
    "rows_per_rank": "every rank needs at least one row",
    "sp_split": "sequence parallelism needs every CP shard's rows divisible by tp",
    "collective_capacity": "one TP reduction of a CP shard exceeds the collective's buffer",
}
KINDS = {pl.SOURCE_TEXT: "text", pl.SOURCE_REFERENCE: "reference", pl.SOURCE_TARGET: "target"}


@dataclass(frozen=True)
class Topology:
    """A grid's shape as the plan needs it (no process group)."""

    tp: int
    cp: int
    cp_mode: str = "ulysses"
    sp: bool = False
    attention: str = "h3_full"
    collective_bytes: int | None = None  # the TP collective's buffer; ``None``: not checked

    @property
    def world(self) -> int:
        return self.tp * self.cp

    @classmethod
    def of(cls, grid: Any, *, sp: bool = False) -> Topology:
        """The topology of an ``h3_tp.Grid`` (its collective's buffer when it has one)."""

        return cls(
            grid.tp,
            grid.cp,
            grid.cp_mode,
            sp and grid.tp > 1,
            grid.attention,
            collective_capacity(grid.tp_collective),
        )


def collective_capacity(collective: Any) -> int | None:
    """The largest reduction ``collective`` holds, in bytes; ``None``: no buffer bounds it.

    ``DeterministicCollective`` has ``max_size_bytes``. The cross-node ``HierarchicalCollective``
    first reduces inside the node through its own ``DeterministicCollective`` (``_local``, unused
    with one rank per node), then all-gathers over NCCL, so its bound is that stage's buffer.
    """

    size = getattr(collective, "max_size_bytes", None)
    if isinstance(size, int):
        return size
    local = getattr(collective, "_local", None)
    if local is None or getattr(collective, "local_size", 1) <= 1:
        return None
    size = getattr(local, "max_size_bytes", None)
    return size if isinstance(size, int) else None


@dataclass(frozen=True)
class Refusal:
    code: str  # a key of REFUSAL_CODES
    detail: str


@dataclass(frozen=True)
class Piece:
    """Contiguous packed rows ``[lo, hi)`` of one source.

    ``index`` is the reference index (``-1`` for text and target); ``first`` / ``last`` are the
    flat patch indices of the first and last row within that source (row-major over its patch
    grid), so a piece cut by a shard boundary says which patches it holds.
    """

    kind: str  # "text" | "reference" | "target"
    index: int
    lo: int
    hi: int
    first: int
    last: int


@dataclass(frozen=True)
class RankRows:
    """The packed rows rank ``rank`` holds between blocks (``rank = cp_rank * tp + tp_rank``)."""

    rank: int
    cp_rank: int
    tp_rank: int
    lo: int
    hi: int
    pieces: tuple[Piece, ...]


@dataclass(frozen=True)
class GeometryPlan:
    topology: Topology
    sequence_length: int
    num_text: int
    reference_grids: tuple[tuple[int, int], ...]
    target_grid: tuple[int, int]
    batch: int
    refusals: tuple[Refusal, ...] = ()
    ranks: tuple[RankRows, ...] = field(default=())

    @property
    def accepted(self) -> bool:
        return not self.refusals

    @property
    def codes(self) -> list[str]:
        return [r.code for r in self.refusals]

    def spans(self) -> list[tuple[int, int]]:
        """Per global rank, ``(lo, hi)`` of its rows (``h3_parallel_model.rank_spans``)."""

        return [(r.lo, r.hi) for r in self.ranks]

    def owners(self, row: int) -> list[int]:
        """The ranks that hold packed row ``row`` (several without SP: the TP ranks)."""

        return [r.rank for r in self.ranks if r.lo <= row < r.hi]

    def raise_if_refused(self, error: type[Exception] = ValueError) -> None:
        if self.refusals:
            reasons = "; ".join(f"{r.code}: {r.detail}" for r in self.refusals)
            raise error(f"refused before any collective ({self.sequence_length} rows): {reasons}")

    def artifact(self) -> dict[str, Any]:
        """JSON-ready plan with its own digest (no tensors, no paths)."""

        body = {
            "contract": CONTRACT,
            "topology": asdict(self.topology),
            "sequence_length": self.sequence_length,
            "num_text": self.num_text,
            "reference_grids": [list(g) for g in self.reference_grids],
            "target_grid": list(self.target_grid),
            "batch": self.batch,
            "accepted": self.accepted,
            "refusals": [asdict(r) for r in self.refusals],
            "ranks": [
                {
                    **{k: v for k, v in asdict(r).items() if k != "pieces"},
                    "pieces": [asdict(p) for p in r.pieces],
                }
                for r in self.ranks
            ],
        }
        body["sha256"] = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return body


def reduction_bytes(cp: int, length: int) -> int:
    """Bytes of the largest TP reduction: the FP32 partial of the largest CP shard's rows."""

    rows = max(par.SeqShard(length, cp, 0).sizes) if cp >= 1 and length >= 1 else 0
    return rows * BYTES_PER_ROW


def _sources(layout: pl.PackedLayout) -> list[tuple[str, int, int, int]]:
    """``(kind, index, start, stop)`` of every source, in packed order."""

    kind, ref = layout.source_kind.tolist(), layout.reference_index.tolist()
    out: list[tuple[str, int, int, int]] = []
    start = 0
    for row in range(1, len(kind) + 1):
        if row == len(kind) or (kind[row], ref[row]) != (kind[start], ref[start]):
            out.append((KINDS[kind[start]], int(ref[start]), start, row))
            start = row
    return out


def _pieces(sources: list[tuple[str, int, int, int]], lo: int, hi: int) -> tuple[Piece, ...]:
    out = []
    for kind, index, start, stop in sources:
        a, b = max(lo, start), min(hi, stop)
        if a < b:
            out.append(Piece(kind, index, a, b, a - start, b - 1 - start))
    return tuple(out)


def _ulysses_refusal(topology: Topology) -> Refusal | None:
    from rl_engine.validation.models import h3_tp

    try:
        h3_tp.check_ulysses_heads(
            topology.tp, topology.cp, attention=topology.attention, cp_mode=topology.cp_mode
        )
    except ValueError as exc:
        return Refusal("ulysses_heads", str(exc))
    return None


def plan(layout: pl.PackedLayout, topology: Topology, *, batch: int = 1) -> GeometryPlan:
    """Accept or refuse ``layout`` on ``topology``; every rule broken is listed."""

    pl.validate(layout)
    t = topology
    length = layout.sequence_length
    refusals: list[Refusal] = []
    if batch != 1:
        refusals.append(Refusal("batch", f"got a batch of {batch}"))
    if t.tp not in par.TP_SIZES:
        refusals.append(Refusal("tp_size", f"got tp={t.tp}"))
    if t.cp < 1:
        refusals.append(Refusal("cp_size", f"got cp={t.cp}"))
    if t.cp_mode not in ("ulysses", "ring"):
        refusals.append(Refusal("cp_mode", f"got {t.cp_mode!r}"))
    elif t.cp_mode == "ring" and t.attention != "h3_full" and t.cp > 1:
        refusals.append(Refusal("ring_attention", f"got attention={t.attention!r}"))
    shape_ok = not refusals or all(r.code == "batch" for r in refusals)
    if shape_ok:
        heads = _ulysses_refusal(t)
        if heads is not None:
            refusals.append(heads)
        sp = t.sp and t.tp > 1
        sizes = par.SeqShard(length, t.cp, 0).sizes
        if min(sizes) < 1:
            refusals.append(
                Refusal("rows_per_rank", f"{length} rows over cp={t.cp}: a CP rank gets none")
            )
        elif sp:
            bad = [(c, n) for c, n in enumerate(sizes) if n % t.tp]
            if bad:
                c, n = bad[0]
                refusals.append(
                    Refusal(
                        "sp_split",
                        f"CP rank {c} holds {n} rows, not divisible by tp={t.tp} "
                        f"({len(bad)} of {t.cp} CP ranks)",
                    )
                )
        if t.tp > 1 and t.collective_bytes is not None and min(sizes) >= 1:
            need = reduction_bytes(t.cp, length)
            if need > t.collective_bytes:
                refusals.append(
                    Refusal(
                        "collective_capacity",
                        f"{need} bytes per reduction, the collective holds {t.collective_bytes}",
                    )
                )
    base = GeometryPlan(
        t,
        length,
        layout.num_text_tokens,
        tuple(layout.reference_grids),
        tuple(layout.target_grid),  # type: ignore[arg-type]
        batch,
        tuple(refusals),
    )
    if refusals:
        return base
    sources = _sources(layout)
    ranks = []
    for r in range(t.world):
        cp_rank, tp_rank = divmod(r, t.tp)
        shard = par.SeqShard(length, t.cp, cp_rank)
        lo, hi = shard.lo, shard.hi
        if t.sp and t.tp > 1:
            share = (hi - lo) // t.tp
            lo, hi = lo + tp_rank * share, lo + (tp_rank + 1) * share
        ranks.append(RankRows(r, cp_rank, tp_rank, lo, hi, _pieces(sources, lo, hi)))
    return GeometryPlan(
        t,
        length,
        layout.num_text_tokens,
        tuple(layout.reference_grids),
        tuple(layout.target_grid),  # type: ignore[arg-type]
        batch,
        (),
        tuple(ranks),
    )
