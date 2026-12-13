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

Scope: one request per call (the parallel block takes batch 1). The rollout forward is above;
``forward(..., training=GridTraining(...))`` is the differentiable forward of
``h3_image_lora_gradient_gate`` (LoRA, block projection shards, the PDD head, the boundary and
the inputs, every gradient equal to ``Grid(1, 1)``; see ``h3_image_lora_gate``). Every request
first goes through ``h3_image_geometry.plan`` (``ws2_image_arbitrary_geometry``), which accepts
it with every rank's rows or refuses it, with every broken rule, before any collective (e.g. SP
needs every CP rank's rows divisible by ``tp``).

**LoRA products.** ``grid.lora_gemm`` (``parallel_lora.GEMMS``) picks the arithmetic of the LoRA
products whose operands are both BF16: ``"ieee"`` (the default, ``h3-parallel-lora-v2``) or
``"fast"`` (``h3-parallel-lora-fast-v1``, the base GEMM program). The two give different bytes,
so a grid is compared with the canonical grid of the same ``lora_gemm`` (``canonical_grid``), and
an actor's ``old_log_prob`` and update must run the same one. A call without a LoRA does not
depend on it.

**AdaLN tables.** A block's AdaLN table depends only on the timesteps and on frozen weights (the
time embedder and the block's ``adaln_proj.linear``), and every sample and every call of one
denoising step shares them. On a grid with one TP rank the transformer keeps the 50 tables of
the last few timestep sets (:class:`_AdaLNMemo`) and hands them to the blocks: the same tensors
a block would compute, so no byte changes.
"""

from __future__ import annotations

import dataclasses
import weakref
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel_lora as pl
from rl_engine.models.minimax_h3_image import output_gather as og
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.validation.models import h3_block as hb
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


@dataclass
class GridTraining:
    """What a training forward on the grid carries (``h3_image_lora_gradient_gate``).

    ``lora[i]`` is block ``i``'s LoRA as this TP rank holds it, ``{"tensors": {target: {part:
    tensor}}, "scale": float}`` (``h3_lora.shard_block_lora``), or ``None`` for no LoRA on that
    block. The blocks in ``train_blocks`` also train their seven projection shards (Q, K, V, O,
    FFN hidden / gate / down). Every gradient of a block leaf is handed to
    ``grad_sink(block, name, grad)`` once it is accumulated (names as ``h3_tp.run_tp_block_rows``
    records them: ``attn.to_q.weight``, ``ff.hidden``, ``lora.attn.to_q.A``, ...) and not kept
    on the leaf. ``checkpoint_blocks`` recomputes each block in the backward.
    """

    lora: list[dict[str, Any] | None] | None = None
    train_blocks: frozenset[int] = field(default_factory=frozenset)
    grad_sink: Callable[[int, str, torch.Tensor], None] | None = None
    checkpoint_blocks: bool = False


TIME_EMBEDDER = tuple(
    f"time_embedder.linear_{i}.{part}" for i in (1, 2) for part in ("weight", "bias")
)
ADALN_MEMO_ENTRIES = 8  # timestep sets kept: a six-step trajectory and two to spare


class _AdaLNMemo:
    """The blocks' AdaLN tables of the last ``ADALN_MEMO_ENTRIES`` timestep sets.

    An entry is valid for the same timestep bytes, the same autograd mode and the very tensors
    it was computed from, at the versions they had: an in-place update or a replaced weight is a
    miss. It is not used when a gradient could flow into a table (a time embedder or an AdaLN
    projection that requires one), when a weight is an inference tensor (no version counter),
    or with more than one TP rank (there the table is a collective and every rank must take the
    same branch). The tables are read-only constants of the blocks.
    """

    def __init__(self, strict: hs.StrictImageTransformer, grid: h3_tp.Grid) -> None:
        self.strict, self.grid = strict, grid
        self.entries: OrderedDict[tuple, tuple[tuple, tuple, list]] = OrderedDict()
        self.hits = self.misses = self.bypassed = 0

    def _sources(self) -> list[torch.Tensor]:
        strict = self.strict
        out = [strict.weights[name] for name in TIME_EMBEDDER]
        for block in strict._block_weights:
            out.append(block[f"{hb.BLOCK}.{h3_tp.ADALN_WEIGHT}"])
            out.append(block[f"{hb.BLOCK}.{h3_tp.ADALN_BIAS}"])
        return out

    def tables(self, inputs: hs.StepInputs, temb: torch.Tensor) -> list | None:
        """The 50 tables of this call's timesteps, or ``None`` when the blocks compute them."""

        sources = self._sources()
        grad = torch.is_grad_enabled()
        if (
            self.grid.tp != 1
            or any(t.is_inference() for t in sources)
            or (grad and (temb.requires_grad or any(t.requires_grad for t in sources)))
        ):
            self.bypassed += 1
            return None
        steps = inputs.unique_timesteps.detach().to("cpu", torch.float32).contiguous()
        key = (steps.numpy().tobytes(), tuple(steps.shape), torch.is_inference_mode_enabled())
        versions = tuple(t._version for t in sources)
        entry = self.entries.get(key)
        if entry is not None:
            refs, seen, tables = entry
            if seen == versions and all(r() is t for r, t in zip(refs, sources)):
                self.entries.move_to_end(key)
                self.hits += 1
                return tables
        strict = self.strict
        with torch.no_grad():
            tables = [
                h3_tp.block_adaln_table(block, temb, strict.ops, self.grid)
                for block in strict._block_weights
            ]
        self.entries[key] = (tuple(weakref.ref(t) for t in sources), versions, tables)
        self.entries.move_to_end(key)
        while len(self.entries) > ADALN_MEMO_ENTRIES:
            self.entries.popitem(last=False)
        self.misses += 1
        return tables

    def readback(self) -> dict[str, int]:
        return {
            "entries": len(self.entries),
            "hits": self.hits,
            "misses": self.misses,
            "bypassed": self.bypassed,
        }


def _same_layout(a: Any, b: Any) -> bool:
    """Whether two packed layouts are the same object or equal field by field (tensors bitwise)."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    for f in dataclasses.fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, torch.Tensor) or isinstance(y, torch.Tensor):
            if not (
                isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor) and torch.equal(x, y)
            ):
                return False
        elif x != y:
            return False
    return True


def _lora_leaf(name: str) -> bool:
    """``run_tp_block_rows(trainable=)`` of a block outside ``train_blocks``: its base is frozen.

    Only the LoRA tensors become gradient leaves; the projection shards stay constants, so the
    H3 backward does not compute their weight gradients at all.
    """

    return name.startswith("lora.")


def _index_checked_once(index: torch.Tensor) -> Callable[[int], bool]:
    """``run_tp_block_rows(index_checked=)`` for a pass: check ``index`` once per table size.

    Every block of a pass (and its checkpoint recomputation) reads the same AdaLN index, and each
    norm's and gate's own check is a host sync. The first block checks the whole index against
    its table, ``IndexError`` as the operators raise it; the other blocks skip it. The kernels
    still stop on a row outside the table.
    """

    checked: set[int] = set()

    def index_checked(table_rows: int) -> bool:
        if table_rows not in checked:
            if bool(((index < 0) | (index >= table_rows)).any()):
                raise IndexError(f"index must lie in [0, {table_rows})")
            checked.add(table_rows)
        return True

    return index_checked


def _sink_on_grad(sink: Callable[[int, str, torch.Tensor], None], block: int, name: str, leaf):
    """Hand ``leaf``'s gradient to ``sink`` once accumulated, then free it on the leaf."""

    def hook(param: torch.Tensor) -> None:
        grad = param.grad
        assert grad is not None
        param.grad = None
        sink(block, name, grad)

    leaf.register_post_accumulate_grad_hook(hook)


def canonical_grid(attention: str = "h3_full", lora_gemm: str = "ieee") -> h3_tp.Grid:
    """``Grid(1, 1, 0, 0)`` (one GPU) for ``attention`` and ``lora_gemm``.

    Both are part of what a grid is equal to: a grid run is compared with the canonical grid of
    the same attention and the same ``lora_gemm`` (``parallel_lora.GEMMS``; refused otherwise).
    """

    pl.check_gemm(lora_gemm)
    return h3_tp.Grid(1, 1, 0, 0, attention=attention, lora_gemm=lora_gemm)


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
        self.calls = 0
        self.plan: geo.GeometryPlan | None = None  # the last request's geometry plan
        self.adaln_memo = _AdaLNMemo(strict, grid)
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
        info["lora_contract"] = pl.GEMMS[self.grid.lora_gemm]
        info["adaln_memo"] = self.adaln_memo.readback()
        return info

    def forward(
        self,
        inputs: hs.StepInputs,
        *,
        trace: hs.StepTrace | None = None,
        training: GridTraining | None = None,
    ) -> torch.Tensor:
        """Velocity ``(1, N_image, 96)`` of the image rows, FP32, the same on every rank.

        With ``training`` the forward carries a LoRA and is differentiable on the grid
        (``h3_image_lora_gradient_gate``); under ``torch.no_grad`` it is the rollout of the same
        LoRA (the sink is not needed then):

        * the rows are cut from the packed stream with ``h3_parallel_model._RowsSlice``, whose
          backward all-gathers every rank's row gradients, so the replicated boundary
          (``proj_in``, text projection and refiner, the inputs) gets the whole sequence's
          gradient on every rank;
        * the blocks carry ``training.lora`` and train the projection shards of
          ``training.train_blocks`` (``h3-parallel-lora-v2`` / ``h3-parallel-v2``: every
          gradient that crosses ranks is the canonical tree);
        * after the last block the rows are gathered (``_RowsGather``) and ``norm_out`` and the
          PDD head run on all of them, as on one GPU. Both are per-row, so the velocity has the
          same bytes as on the held rows, and the head's weight gradient sums every row in one
          call on every rank instead of a rank's share.
        """

        if training is not None:
            return self._train_forward(inputs, training, trace)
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
        tables = self.adaln_memo.tables(inputs, s.temb)
        index_checked = _index_checked_once(idx)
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
                table=None if tables is None else tables[index],
                index_checked=index_checked,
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

    def _train_forward(
        self, inputs: hs.StepInputs, training: GridTraining, trace: hs.StepTrace | None
    ) -> torch.Tensor:
        grid, sp, strict = self.grid, self.sp, self.strict
        if training.lora is not None and len(training.lora) != strict.num_layers:
            raise ValueError(
                f"{len(training.lora)} block LoRAs for {strict.num_layers} blocks (None for none)"
            )
        has_lora = training.lora is not None and any(b is not None for b in training.lora)
        needs_sink = torch.is_grad_enabled() and (training.train_blocks or has_lora)
        if needs_sink and training.grad_sink is None:
            raise ValueError("block shards and LoRA tensors hand their gradients to a grad_sink")
        plan = geo.plan(inputs.layout, geo.Topology.of(grid, sp=sp), batch=inputs.batch)
        plan.raise_if_refused(TopologyError)
        self.plan = plan
        s = strict.stream(inputs, trace)
        length = s.sequence_length
        spans = plan.spans()
        rank = _rank(grid)
        shard = grid.seq_shard(length)
        par.require_rows_on_every_rank(shard)
        lo, hi = spans[rank]
        cos, sin = par.coshard(shard, s.rope[0], s.rope[1], dim=0)
        idx = par.coshard(shard, s.adaln, dim=0)[0][lo - shard.lo : hi - shard.lo].contiguous()
        hidden = pm._RowsSlice.apply(s.hidden, spans, rank)
        tables = self.adaln_memo.tables(inputs, s.temb)
        index_checked = _index_checked_once(idx)

        def block(index: int, h: torch.Tensor) -> torch.Tensor:
            lora = training.lora[index] if training.lora is not None else None
            leaves: dict[str, torch.Tensor] = {}
            out = h3_tp.run_tp_block_rows(
                strict._block_weights[index],
                h,
                idx,
                cos,
                sin,
                s.temb,
                strict.ops,
                grid,
                sp=sp,
                shard=shard,
                leaves=leaves,
                lora=None if lora is None else lora["tensors"],
                lora_scale=2.0 if lora is None else float(lora["scale"]),
                trainable=None if index in training.train_blocks else _lora_leaf,
                table=None if tables is None else tables[index],
                index_checked=index_checked,
            )
            if training.grad_sink is not None:
                # a recomputation under checkpointing registers its own leaves too; the sink
                # refuses a second gradient of one tensor
                for name, leaf in leaves.items():
                    _sink_on_grad(training.grad_sink, index, name, leaf)
            return out

        for index in range(strict.num_layers):
            if training.checkpoint_blocks:
                from torch.utils.checkpoint import checkpoint

                hidden = checkpoint(block, index, hidden, use_reentrant=False)
            else:
                hidden = block(index, hidden)

        full = pm._RowsGather.apply(hidden, spans, rank, length)
        single = og.RowOwnership.single(length)
        out, bound = strict.head_rows(full, s.temb, s.timestep_indices, inputs.step, single)
        ph.check_ranks(bound.selection)  # every rank of the grid runs the same head
        velocity = og.gather(out, s.selection(), single)
        if trace is not None:
            trace.add("velocity", velocity)
            trace.bindings = self.bindings
            trace.head = bound.artifact()
        self.calls += 1
        return velocity

    def _block_shards(self, index: int) -> dict[str, torch.Tensor] | None:
        """Block ``index``'s stored weight shards for :meth:`forward_batch`; ``None``: cut them from
        the full weights (``h3_tp.run_tp_block_rows``). A model that loads only its shards returns
        them here."""
        del index
        return None

    def forward_batch(
        self, inputs_list: list[hs.StepInputs], training: GridTraining | None = None
    ) -> list[torch.Tensor]:
        """The velocities of several requests of one layout and one step, through the blocks in
        one pass (``h3_tp.run_tp_block_rows(batch=B)``); the boundary (``stream``) and the head run
        per request.

        Each velocity has the bytes of ``forward(inputs, training=training)`` for that request
        alone: every block op but attention is per row, and attention runs per request. With a
        ``training`` that needs gradients, a leaf's gradient sums every request's rows in one
        reduction, so its bytes differ from the sum of per-request gradients (it is deterministic).
        TP grids only (``cp == 1``, no ``sp``): the batch amortises the per-block launches and
        TP collectives of one request over ``B``.
        """

        if not inputs_list:
            raise ValueError("forward_batch needs at least one request")
        grid, sp, strict = self.grid, self.sp, self.strict
        if grid.cp != 1 or sp:
            raise TopologyError("forward_batch runs on TP grids only (cp=1, no sp)")
        first = inputs_list[0]
        for other in inputs_list[1:]:
            if other.step != first.step:
                raise ValueError("forward_batch takes requests of one step")
            if not _same_layout(other.layout, first.layout):
                raise ValueError("forward_batch takes requests of one layout")
            if not (
                torch.equal(other.unique_timesteps, first.unique_timesteps)
                and torch.equal(other.timestep_indices, first.timestep_indices)
            ):
                raise ValueError("forward_batch takes requests of one row-timestep plan")
        if len(inputs_list) == 1:
            return [self.forward(first, training=training)]
        lora = training.lora if training is not None else None
        if lora is not None and len(lora) != strict.num_layers:
            raise ValueError(
                f"{len(lora)} block LoRAs for {strict.num_layers} blocks (None for none)"
            )
        train_blocks = training.train_blocks if training is not None else frozenset()
        has_lora = lora is not None and any(b is not None for b in lora)
        sink = training.grad_sink if training is not None else None
        if torch.is_grad_enabled() and (train_blocks or has_lora) and sink is None:
            raise ValueError("block shards and LoRA tensors hand their gradients to a grad_sink")
        plan = geo.plan(first.layout, geo.Topology.of(grid, sp=sp), batch=first.batch)
        plan.raise_if_refused(TopologyError)
        count = len(inputs_list)
        capacity = geo.collective_capacity(grid.tp_collective)
        need = reduction_bytes(1, first.layout.sequence_length * count)
        if grid.tp > 1 and capacity is not None and need > capacity:
            # every rank refuses alike, before any collective
            raise TopologyError(
                f"collective_capacity: a batch of {count} needs {need} bytes per reduction, "
                f"the collective holds {capacity}"
            )
        self.plan = plan
        streams = [strict.stream(inp, None) for inp in inputs_list]
        s = streams[0]
        length = s.sequence_length
        spans = plan.spans()
        rank = _rank(grid)
        shard = grid.seq_shard(length)
        par.require_rows_on_every_rank(shard)
        lo, hi = spans[rank]
        cos, sin = par.coshard(shard, s.rope[0], s.rope[1], dim=0)
        idx = par.coshard(shard, s.adaln, dim=0)[0][lo - shard.lo : hi - shard.lo].contiguous()
        cos, sin, idx = (torch.cat([t] * count, 0) for t in (cos, sin, idx))
        hidden = torch.cat([pm._RowsSlice.apply(t.hidden, spans, rank) for t in streams], 1)
        batch_shard = grid.seq_shard(length * count)
        tables = self.adaln_memo.tables(first, s.temb)
        index_checked = _index_checked_once(idx)

        def block(index: int, h: torch.Tensor) -> torch.Tensor:
            block_lora = lora[index] if lora is not None else None
            leaves: dict[str, torch.Tensor] = {}
            out = h3_tp.run_tp_block_rows(
                strict._block_weights[index],
                h,
                idx,
                cos,
                sin,
                s.temb,
                strict.ops,
                grid,
                sp=sp,
                shard=batch_shard,
                shards=self._block_shards(index),
                leaves=leaves if training is not None else None,
                lora=None if block_lora is None else block_lora["tensors"],
                lora_scale=2.0 if block_lora is None else float(block_lora["scale"]),
                trainable=None if index in train_blocks else _lora_leaf,
                table=None if tables is None else tables[index],
                index_checked=index_checked,
                batch=count,
            )
            if sink is not None:
                for name, leaf in leaves.items():
                    _sink_on_grad(sink, index, name, leaf)
            return out

        checkpoint_blocks = training is not None and training.checkpoint_blocks
        for index in range(strict.num_layers):
            if checkpoint_blocks:
                from torch.utils.checkpoint import checkpoint

                hidden = checkpoint(block, index, hidden, use_reentrant=False)
            else:
                hidden = block(index, hidden)

        velocities = []
        single = og.RowOwnership.single(length)
        for part, t, inp in zip(hidden.split(hi - lo, 1), streams, inputs_list, strict=True):
            full = pm._RowsGather.apply(part, spans, rank, length)
            out, bound = strict.head_rows(full, t.temb, t.timestep_indices, inp.step, single)
            ph.check_ranks(bound.selection)  # every rank of the grid runs the same head
            velocities.append(og.gather(out, t.selection(), single))
        self.calls += 1
        return velocities

    __call__ = forward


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
