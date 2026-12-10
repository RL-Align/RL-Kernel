# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #738 ``ws2_image_arbitrary_geometry``: which requests a TP / CP grid accepts, and who holds
which rows.

A sweep of image geometries (text lengths, 0 to 5 references of different shapes, target grids
from the released canvas rule at sizes that are not powers of two, and the four released
layouts' lengths) over every topology of up to 64 ranks: the plan is checked against an
independent statement of the rules, and every accepted plan's rows against the layout. The GPU
runs of these geometries are in ``test_h3_image_parallel.py`` (``EDGE_LAYOUTS``).
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest
import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.models.minimax_h3_image import canvas as cv
from rl_engine.models.minimax_h3_image import packed_layout as pl
from rl_engine.validation.models import h3_image_geometry as geo
from rl_engine.validation.models import h3_parallel_model as pm

LEGAL_HEADS = (56, 28, 14, 7)
REFERENCE_SETS = [
    [],
    [(4, 4)],
    [(2, 6), (8, 4)],
    [(6, 6), (4, 10), (2, 2)],
    [(2, 2), (6, 4), (4, 10), (2, 14), (8, 6)],
    [(128, 128), (160, 128), (64, 96)],  # release-size references: up to 16,159 rows
]
REQUESTED = [(1000, 1528), (1080, 1920), (37, 4096)]
TEXT = [1, 7, 1311]


def _canvas_target(size):
    plan = cv.resolve_canvas(*size)
    patch = 2
    return (plan.latent[0] // patch * patch, plan.latent[1] // patch * patch)


def _layouts():
    targets = [(2, 6), (4, 6)] + [_canvas_target(s) for s in REQUESTED]
    for num_text, refs, target in itertools.product(TEXT, REFERENCE_SETS, targets):
        yield pl.build_layout(torch.ones(num_text, dtype=torch.long), refs, target)


LAYOUTS = list(_layouts())
TOPOLOGIES = [
    geo.Topology(tp, cp, mode, sp)
    for tp in (1, 2, 3, 4, 8)
    for cp in (1, 2, 3, 5, 7, 8)
    for mode in ("ulysses", "ring")
    for sp in (False, True)
]


def _expected_codes(layout, t: geo.Topology) -> set[str]:
    """The rules, written out independently of the module."""

    length = layout.sequence_length
    if t.tp not in (1, 2, 4, 8):
        return {"tp_size"}
    codes = set()
    if t.cp_mode == "ulysses" and t.cp > 1:
        local = 56 // t.tp
        if local % t.cp or local // t.cp not in LEGAL_HEADS:
            codes.add("ulysses_heads")
    base, extra = divmod(length, t.cp)
    sizes = [base + (c < extra) for c in range(t.cp)]
    if min(sizes) == 0:
        codes.add("rows_per_rank")
    elif t.sp and t.tp > 1 and any(n % t.tp for n in sizes):
        codes.add("sp_split")
    return codes


def test_the_sweep_is_wide():
    lengths = {lay.sequence_length for lay in LAYOUTS}
    assert len(LAYOUTS) == len(TEXT) * len(REFERENCE_SETS) * (len(REQUESTED) + 2)
    assert sum(n % 2 for n in lengths) > 0 and any(n & (n - 1) for n in lengths)
    assert max(lengths) > 16_000 and min(lengths) < 10


CODES = {"text": pl.SOURCE_TEXT, "reference": pl.SOURCE_REFERENCE, "target": pl.SOURCE_TARGET}


@pytest.fixture
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # thousands of small plans: no thread pool spinning
    yield
    torch.set_num_threads(threads)


def test_every_plan_follows_the_rules_and_holds_the_layouts_rows(one_thread):
    accepted = refused = 0
    arrays = {id(lay): (lay.source_kind.numpy(), lay.reference_index.numpy()) for lay in LAYOUTS}
    for layout, t in itertools.product(LAYOUTS, TOPOLOGIES):
        kind_of, ref_of = arrays[id(layout)]
        p = geo.plan(layout, t)
        assert set(p.codes) == _expected_codes(layout, t), (layout.sequence_length, t)
        if not p.accepted:
            refused += 1
            assert p.ranks == ()
            with pytest.raises(ValueError, match="refused before any collective"):
                p.raise_if_refused()
            continue
        accepted += 1
        n = layout.sequence_length
        assert p.spans() == pm.rank_spans(t.tp, t.cp, n, t.sp and t.tp > 1)
        sp = t.sp and t.tp > 1
        holders = np.zeros(n, dtype=np.int64)
        for r in p.ranks:
            assert (r.cp_rank, r.tp_rank) == divmod(r.rank, t.tp)
            assert r.hi > r.lo  # every rank holds rows
            holders[r.lo : r.hi] += 1
            # the pieces tile the span, in order, and name the layout's own rows
            assert [p_.lo for p_ in r.pieces][0] == r.lo and r.pieces[-1].hi == r.hi
            for a, b in zip(r.pieces, r.pieces[1:]):
                assert a.hi == b.lo
            for piece in r.pieces:
                assert (kind_of[piece.lo : piece.hi] == CODES[piece.kind]).all()
                assert (ref_of[piece.lo : piece.hi] == piece.index).all()
                assert piece.last - piece.first == piece.hi - piece.lo - 1
        # without SP the TP ranks of a CP rank hold the same rows; with SP each row has one owner
        assert (holders == (1 if sp else t.tp)).all()
    assert accepted > 2000 and refused > 2000


def test_a_shard_boundary_inside_a_reference_names_the_patches_on_each_side():
    layout = pl.build_layout(torch.ones(5, dtype=torch.long), [(6, 10), (4, 4)], (2, 6))
    p = geo.plan(layout, geo.Topology(1, 3, "ring"))
    pieces = [[(x.kind, x.index, x.first, x.last) for x in r.pieces] for r in p.ranks]
    assert pieces == [
        [("text", -1, 0, 4), ("reference", 0, 0, 3)],
        [("reference", 0, 4, 12)],
        [("reference", 0, 13, 14), ("reference", 1, 0, 3), ("target", -1, 0, 2)],
    ]
    assert p.owners(13) == [1]


def test_every_broken_rule_is_listed():
    layout = pl.build_layout(torch.ones(1, dtype=torch.long), [], (2, 2))  # 2 rows
    p = geo.plan(layout, geo.Topology(2, 3, "ulysses", sp=True), batch=2)
    assert set(p.codes) == {"batch", "ulysses_heads", "rows_per_rank"}
    assert set(geo.plan(layout, geo.Topology(3, 1)).codes) == {"tp_size"}
    ring = geo.plan(layout, geo.Topology(1, 2, "ring", attention="interim"))
    assert ring.codes == ["ring_attention"]


def test_the_collective_capacity_rule():
    """Pure TP on the released two-reference edit (17,203 rows) needs 353 MiB per reduction."""
    layout = pl.build_layout(torch.ones(1, dtype=torch.long), [], (2, 2))
    small = geo.Topology(2, 1, collective_bytes=8 * geo.BYTES_PER_ROW)
    assert geo.plan(layout, small).accepted
    assert geo.reduction_bytes(1, 17203) == 17203 * 5376 * 4
    assert geo.reduction_bytes(2, 17203) == 8602 * 5376 * 4
    tight = geo.Topology(2, 1, collective_bytes=geo.BYTES_PER_ROW)
    assert geo.plan(layout, tight).codes == ["collective_capacity"]
    assert geo.plan(layout, geo.Topology(1, 2, collective_bytes=1)).accepted  # no TP collective


def test_the_capacity_of_each_tp_collective():
    """Cross-node TP (``HierarchicalCollective``) is bounded by its in-node stage's buffer."""

    class Flat:
        max_size_bytes = 3 * geo.BYTES_PER_ROW

    class Hierarchical:
        def __init__(self, local_size):
            self.local_size, self._local = local_size, Flat()

    class Grid:
        tp, cp, cp_mode, attention = 8, 1, "ulysses", "h3_full"

        def __init__(self, collective):
            self.tp_collective = collective

    assert geo.collective_capacity(Flat()) == 3 * geo.BYTES_PER_ROW
    assert geo.collective_capacity(Hierarchical(4)) == 3 * geo.BYTES_PER_ROW
    assert geo.collective_capacity(Hierarchical(1)) is None  # NCCL all-gather only
    assert geo.collective_capacity(None) is None
    layout = pl.build_layout(torch.ones(4, dtype=torch.long), [], (2, 2))  # 5 rows
    topology = geo.Topology.of(Grid(Hierarchical(4)))
    assert topology.collective_bytes == 3 * geo.BYTES_PER_ROW
    assert geo.plan(layout, topology).codes == ["collective_capacity"]


def test_the_plan_is_a_pure_function_with_a_digest():
    layout = LAYOUTS[37]
    t = geo.Topology(2, 3, "ring")
    a, b = geo.plan(layout, t).artifact(), geo.plan(layout, t).artifact()
    assert a == b and len(a["sha256"]) == 64
    assert json.loads(json.dumps(a)) == a
    assert a["contract"] == geo.CONTRACT and a["accepted"]
    other = geo.plan(layout, geo.Topology(1, 3, "ring")).artifact()
    assert other["sha256"] != a["sha256"]


@pytest.mark.parametrize("length", [4383, 16741, 17203, 18867])
def test_the_released_lengths(length):
    """The four released requests' lengths (all odd): CP and TP accepted, SP refused."""
    layout = pl.build_layout(torch.ones(length - 4, dtype=torch.long), [], (2, 8))
    assert layout.sequence_length == length
    for tp, cp in [(1, 2), (1, 3), (1, 5), (1, 7), (2, 3), (4, 2), (8, 1)]:
        assert geo.plan(layout, geo.Topology(tp, cp, "ring")).accepted
    sp = geo.plan(layout, geo.Topology(2, 2, "ring", sp=True))
    assert sp.codes == ["sp_split"]
    assert any(n % 2 for n in par.SeqShard(length, 2, 0).sizes)
