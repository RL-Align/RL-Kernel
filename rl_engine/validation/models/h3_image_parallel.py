# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""MiniMax-H3-Image under TP / CP (RFC #738 ``ws2_image_pdd_cp``).

:class:`ParallelImageTransformer` runs the strict image transformer with its 50 blocks on an H3
grid (``h3_tp.Grid``: TP, Ulysses or ring CP, optional sequence parallelism) and the step's PDD
head on the rows each rank holds:

1. **Boundary, replicated.** Time embedding, ``proj_in``, the text projection and refiner and the
   packing run on every rank on the full packed stream (``StrictImageTransformer.stream``), as in
   the H3 parallel model.
2. **Rows sharded once.** Each rank slices its rows (``h3_parallel_model.rank_spans``: its CP rows,
   or its TP share of them with SP) together with their AdaLN indices, rotary tables and timestep
   indices (``h3-parallel-v2`` ``coshard``). The rows stay sharded through all 50 blocks
   (``h3_tp.run_tp_block_rows``, the H3 parallel block) and through ``norm_out``.
3. **Head, then gather.** The step's PDD head runs on the held rows (``output_gather.run_head``,
   rows keyed by their sequence-wide positions); every rank first checks that all ranks bound the
   same head (``pdd_head.check_ranks``). ``output_gather.gather`` then selects the image rows by
   their **sequence-wide** indices across the ranks that split the sequence (the CP group, or the
   whole grid with SP), references first. The scheduler gets the same velocity on every rank.

**What is equal to what.** As in RFC #420 WS2, the canonical run is the same transformer on
``Grid(1, 1, 0, 0)`` (one GPU): every accepted grid must equal it bit for bit, velocity and every
block, at every step of the six-step trajectory. The canonical grid is not the WS1 strict
transformer byte for byte: the H3 parallel block computes O and FFN-down as the 8-unit
balanced tree of ``h3-parallel-v2`` (so that TP 1/2/4/8 add the same numbers), where the WS1 block
runs each row's single K sweep. The runner reports that distance next to the grid checks.

Scope: one request per call (the parallel block takes batch 1), forward only (the six-step
rollout). Gradients under TP/CP through the PDD head belong to ``h3_image_lora_gradient_gate``;
every request first goes through ``h3_image_geometry.plan``
(``ws2_image_arbitrary_geometry``), which accepts it with every rank's rows or refuses it, with
every broken rule, before any collective (e.g. SP needs every CP rank's rows divisible by ``tp``).

**One strict transformer per attention.** :func:`strict_transformer_for` is what a one-GPU run
(``final_e2e_h3_image_cuda``: every strict arm, the R bundle and every replay) binds for a named
attention: the WS1 strict transformer itself for ``h3_full``, its bytes unchanged, and this
module's transformer on :func:`canonical_grid` for any other (``fa4``). :func:`attention_record`
is what such a run writes down of it.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.models.minimax_h3_image import output_gather as og
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.validation.models import h3_image_geometry as geo
from rl_engine.validation.models import h3_image_step as hs
from rl_engine.validation.models import h3_parallel_model as pm
from rl_engine.validation.models import h3_tp

CONTRACT = "h3-image-parallel-v1"
RFC_ROW = "ws2_image_pdd_cp"


class TopologyError(ValueError):
    """The grid cannot run this request (batch, length or group), refused on every rank alike."""


HIDDEN = 5376
DEFAULT_COLLECTIVE_BYTES = 256 << 20  # h3_tp.make_grid's default


# The attention of the WS1 strict transformer on its own (``require_attention_row``): #553.
STRICT_ATTENTION = "h3_full"


def canonical_grid(attention: str = "h3_full") -> h3_tp.Grid:
    return h3_tp.Grid(1, 1, 0, 0, attention=attention)


def reduction_bytes(cp: int, length: int) -> int:
    """Bytes of the largest TP reduction for one request: the FP32 row-parallel partial
    (O, FFN-down) of the rows a CP rank holds, ``[1, rows, 5376]`` (with SP the reduce-scatter
    input is the same block). ``h3_image_geometry.reduction_bytes``."""

    return geo.reduction_bytes(cp, length)


def collective_bytes(cp: int, lengths: list[int]) -> int:
    """``max_size_bytes`` for ``h3_tp.make_grid`` that holds every length in ``lengths``.

    At least the default (256 MiB), rounded up to whole MiB. Pure TP on a released edit request
    (17,203 rows) needs 353 MiB per reduction, more than the default.
    """

    need = max([reduction_bytes(cp, n) for n in lengths] or [0])
    return max(DEFAULT_COLLECTIVE_BYTES, -(-need // (1 << 20)) << 20)


def _rank(grid: h3_tp.Grid) -> int:
    return dist.get_rank() if grid.tp * grid.cp > 1 else 0


def ownership(grid: h3_tp.Grid, length: int, sp: bool) -> og.RowOwnership:
    """The rows this rank holds after the blocks, and the group the image gather runs over.

    Without SP the TP ranks of a CP rank hold the same rows: the gather runs over this rank's CP
    group (``grid.cp_group``). With SP every rank holds its own share and the shares are the
    world's ``SeqShard`` of the sequence (equal shares: the CP rows split evenly into ``tp``).
    """

    spans = pm.rank_spans(grid.tp, grid.cp, length, sp)  # raises on an SP split that fails
    rank = _rank(grid)
    if sp and grid.tp > 1:
        world = grid.tp * grid.cp
        shard = par.SeqShard(length, world, rank)
        if (shard.lo, shard.hi) != spans[rank]:
            raise TopologyError(
                f"rank {rank}: SP rows {spans[rank]} are not the world shard "
                f"({shard.lo}, {shard.hi}) of {length} rows"
            )
        return og.RowOwnership(shard, None)
    shard = grid.seq_shard(length)
    return og.RowOwnership(shard, grid.cp_group if grid.cp > 1 else None)


def _assemble(rows: torch.Tensor, held: og.RowOwnership) -> torch.Tensor:
    """The full packed tensor from every holder's rows (trace snapshots only; data movement)."""

    return par.gather_packed(rows, held.shard, held.group, dim=1)


class ParallelImageTransformer:
    """The strict image transformer with its blocks on ``grid`` and the head on held rows.

    It has the strict transformer's call interface (``StepInputs`` -> velocity
    ``(1, N_image, 96)``), so ``h3_image_trajectory.run_loop`` runs it as is.
    """

    def __init__(self, strict: hs.StrictImageTransformer, grid: h3_tp.Grid, *, sp: bool = False):
        if grid.tp * grid.cp > 1 and not dist.is_initialized():
            raise TopologyError("a grid of more than one rank needs an initialized process group")
        if sp and grid.tp == 1:
            sp = False  # one TP rank: its share is the CP rows themselves
        self.strict, self.grid, self.sp = strict, grid, sp
        self.device = strict.device
        # read off the transformer a runtime binds, as off the strict one: its PDD heads (the
        # SGLang binding compares them with the engine's) and its name in an adapter's report
        self.heads = strict.heads
        self.backend_id = (
            f"rl-kernel:ParallelImageTransformer(tp={grid.tp}, cp={grid.cp}, "
            f"attention={grid.attention})"
        )
        self.calls = 0
        self.plan: geo.GeometryPlan | None = None  # the last request's geometry plan
        self.bindings = self._bindings()

    def _bindings(self) -> dict[str, dict[str, str]]:
        out = dict(self.strict.bindings)
        backend = f"h3_tp.run_tp_block_rows ({par.CONTRACT}, attention {self.grid.attention})"
        for name in list(out):
            if name.startswith("block."):
                out[name] = {**out[name], "grid": backend}
        out["velocity"] = {**og.binding(), "grid": f"{CONTRACT} sequence-wide gather"}
        return out

    def readback(self) -> dict[str, Any]:
        """Topology, rank order, collectives and kernels of this rank (``grid_readback``)."""

        info = pm.grid_readback(self.grid, sp=self.sp, ops=self.strict.ops)
        info["image_contract"] = CONTRACT
        info["output_gather"] = og.CONTRACT
        info["geometry"] = geo.CONTRACT
        return info

    def forward(self, inputs: hs.StepInputs, *, trace: hs.StepTrace | None = None) -> torch.Tensor:
        """Velocity ``(1, N_image, 96)`` of the image rows, FP32, the same on every rank."""

        grid, sp, strict = self.grid, self.sp, self.strict
        # every rule, from the layout and the grid alone: every rank refuses alike (no collective)
        plan = geo.plan(inputs.layout, geo.Topology.of(grid, sp=sp), batch=inputs.batch)
        plan.raise_if_refused(TopologyError)
        self.plan = plan
        s = strict.stream(inputs, trace)
        length = s.sequence_length
        spans = plan.spans()
        rank = _rank(grid)
        shard = grid.seq_shard(length)
        par.require_rows_on_every_rank(shard)
        held = ownership(grid, length, sp)
        lo, hi = spans[rank]
        cos, sin = par.coshard(shard, s.rope[0], s.rope[1], dim=0)
        idx = par.coshard(shard, s.adaln, dim=0)[0][lo - shard.lo : hi - shard.lo].contiguous()
        hidden = s.hidden[:, lo:hi].contiguous()
        for index in range(strict.num_layers):
            hidden = h3_tp.run_tp_block_rows(
                strict._block_weights[index],
                hidden,
                idx,
                cos,
                sin,
                s.temb,
                strict.ops,
                grid,
                sp=sp,
                shard=shard,
            )
            if trace is not None:
                trace.add(f"block.{index}", _assemble(hidden, held))

        timestep_indices = s.timestep_indices[lo:hi].contiguous()
        out, bound = strict.head_rows(hidden, s.temb, timestep_indices, inputs.step, held)
        ph.check_ranks(bound.selection)  # every rank of the grid runs the same head
        if trace is not None:
            trace.add("pdd_proj_out", _assemble(out, held))
        velocity = og.gather(out, s.selection(), held)
        if trace is not None:
            trace.add("velocity", velocity)
            trace.bindings = self.bindings
            trace.head = bound.artifact()
        self.calls += 1
        return velocity

    __call__ = forward


def strict_transformer_for(
    strict: hs.StrictImageTransformer, attention: str = STRICT_ATTENTION
) -> hs.StrictImageTransformer | ParallelImageTransformer:
    """The one-GPU strict transformer that runs ``attention``.

    ``h3_full`` is ``strict`` itself (the WS1 graph, #553 attention), not the grid block: the
    canonical grid differs from it in bytes (the 8-unit tree of O and FFN-down, see the module
    docstring). Any other grid attention (``fa4``) is ``strict`` on :func:`canonical_grid`, with
    the strict transformer's call interface, ``device``, ``heads`` and ``bindings``. Runs that
    are compared bit for bit must name the same attention.
    """

    if attention == STRICT_ATTENTION:
        return strict
    if attention not in h3_tp.ATTENTIONS:
        raise ValueError(f"unknown attention {attention!r}; one of {h3_tp.ATTENTIONS}")
    return ParallelImageTransformer(strict, canonical_grid(attention))


def attention_record(transformer: Any) -> dict[str, Any]:
    """What a run records of its strict transformer's attention.

    ``{"attention": name}``: the grid's for a :class:`ParallelImageTransformer`, ``h3_full`` for
    the strict transformer on its own. With ``fa4`` also ``attention_readback``, the FA4 build
    that runs (API source, package version, fixed knobs; ``h3_parallel_model.grid_readback``'s
    field), which raises when FA4 is unavailable.
    """

    grid = getattr(transformer, "grid", None)
    attention = STRICT_ATTENTION if grid is None else str(grid.attention)
    out: dict[str, Any] = {"attention": attention}
    readback = pm._attention_readback(attention)
    if readback is not None:
        out["attention_readback"] = readback
    return out


def block_first_drift(
    reference: hs.StepTrace, observed: hs.StepTrace, grid: h3_tp.Grid, length: int, sp: bool
) -> dict[str, Any] | None:
    """First of the blocks, the head output and the velocity that differs between two traces.

    Nodes are compared by digest; when both traces kept tensors, the report also names the first
    differing packed row and the ranks of ``grid`` that hold it (``h3_parallel_model.first_drift``).
    """

    names = [n for n in reference.order if n.startswith("block.")] + ["pdd_proj_out", "velocity"]
    missing = [n for n in names if n not in observed.digests]
    if missing:
        raise ValueError(f"the observed trace lacks {missing[:3]}")
    for name in names:
        if reference.digests[name] == observed.digests[name]:
            continue
        report: dict[str, Any] = {"node": name}
        a, b = reference.tensors.get(name), observed.tensors.get(name)
        if name != "velocity" and a is not None and b is not None:
            spans = pm.rank_spans(grid.tp, grid.cp, length, sp)
            detail = pm.first_drift({name: a}, {name: b}, spans)
            if detail is not None:
                report.update(detail)
        return report
    return None
