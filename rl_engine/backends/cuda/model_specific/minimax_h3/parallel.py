# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""MiniMax-H3 tensor-, sequence- and context-parallel building blocks (contract ``h3-parallel-v2``).

Rows: ``tp_attention_7168``, ``tp_ffn_14336``, ``cp_full_attention`` (Ulysses here, the ring in
``ring_attention.py``), ``cp_metadata_coshard``, ``cp_arbitrary_length``, ``distributed_packed_io``
(``scatter_from_root``, ``gather_selected``, ``check_row_identity``).

Every reduction that crosses ranks is defined on **8 canonical units** so TP 1/2/4/8 add the
same numbers in the same order:

* *row-parallel* (O and FFN-down, ``K`` = 7168 / 14336): the reduction axis is cut into 8
  equal K-units; a unit is one fixed-order FP32 GEMM on the rows' own launch
  (``fixed_fp32_gemm``, the kernel of ``h3_attention_o_gemm`` / ``h3_ffn_down_gemm``, ``K``
  swept ascending). A rank holding ``8/tp`` consecutive units adds them in balanced-tree
  order and the collective adds the ranks' partials in the same tree: the result is the
  balanced tree over the 8 units for every TP size, rounded to BF16 once.
* *column-parallel backward* (``dX`` of Q/K/V and gate/up, reduction over the output axis):
  the same 8 units, where unit ``j`` is output block ``j`` of every weight of the fused
  projection, added in the order given (q, k, v / hidden, gate).

The forward of a column-parallel projection and the backward of a row-parallel one reduce
over axes that do not depend on the sharding, so they are bitwise the unsharded result without
any collective. Q/K/V run ``h3-projection-gemm-v1`` (the kernel of their row ``h3_qkv_gemm``);
gate/up, O and down run the kernel of their rows (``fixed_fp32_gemm``), so a gate/up forward, a
row-parallel ``dX`` and every ``dW`` of those three are bitwise the rows' TP=1 operators on the same
rows in the same order. The row-parallel forward and the column-parallel ``dX`` are the 8-unit tree
above, not the rows' single K sweep.

v1 -> v2: gate/up, O and down moved from ``h3-projection-gemm-v1`` to the rows' kernel.

Context parallelism (Ulysses) moves data only: sequence <-> head all-to-alls are exact, so
attention (per head, full sequence) is the unsharded attention. Weight gradients under
sequence sharding are computed from the gathered rows, so they equal the unsharded GEMM.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist

from rl_engine.backends.cuda.model_specific.minimax_h3 import base_gemm as bg
from rl_engine.backends.cuda.model_specific.minimax_h3 import fixed_fp32_gemm as fx
from rl_engine.backends.cuda.model_specific.minimax_h3.ws2_comm import (
    all_gather,
    by_columns,
    reduce_scatter,
    sp_gather,
    sp_scatter,
    sp_span,
)
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.backends.shared.triton.gemm import h3_projection as g
from rl_engine.distributed.algorithms.collectives import DeterministicCollective
from rl_engine.distributed.algorithms.hierarchical import tree_add

CONTRACT = "h3-parallel-v2"
# Column-parallel kernels: Q/K/V keep their row's ``h3-projection-gemm-v1``; gate/up runs its row's.
# Both run on quack where it gives the same bytes (``base_gemm``, ``h3-base-gemm-v1``).
KERNELS = {"projection": bg.projection, "fixed": bg.gemm}


def kernel_of(name: str):
    """The column-parallel kernel ``name`` (``KERNELS``); an unknown name raises."""

    if name not in KERNELS:
        raise ValueError(f"unknown kernel {name!r}; expected one of {sorted(KERNELS)}")
    return KERNELS[name]


UNITS = 8  # canonical reduction units; TP sizes are the divisors 1, 2, 4, 8
TP_SIZES = (1, 2, 4, 8)
HEADS, HEAD_DIM = 56, 128
INNER = HEADS * HEAD_DIM  # 7168
FFN = 14336


# --- Sharding helpers ---------------------------------------------------------------------------


def check_tp_size(tp: int) -> None:
    """``tp`` must divide the ``UNITS`` canonical units (a TP size of ``TP_SIZES``)."""

    if tp not in TP_SIZES:
        raise ValueError(f"tp must be one of {TP_SIZES}, got {tp}")


def check_tp(tp: int, rank: int) -> None:
    if tp not in TP_SIZES or not 0 <= rank < tp:
        raise ValueError(
            f"tp must be one of {TP_SIZES} and rank in [0, tp); got tp={tp} rank={rank}"
        )


def shard_rows(weight: torch.Tensor, tp: int, rank: int) -> torch.Tensor:
    """Output-axis shard of a column-parallel weight ``(N, K)``: rows ``[r*N/tp, (r+1)*N/tp)``."""

    check_tp(tp, rank)
    n = weight.shape[0]
    if n % UNITS:
        raise ValueError(f"{n} output rows do not split into {UNITS} units")
    return weight.narrow(0, rank * n // tp, n // tp).contiguous()


def shard_cols(weight: torch.Tensor, tp: int, rank: int) -> torch.Tensor:
    """Reduction-axis shard of a row-parallel weight ``(N, K)``: columns of ``8/tp`` K-units."""

    check_tp(tp, rank)
    k = weight.shape[1]
    unit = k // UNITS
    if unit * UNITS != k or unit % fx.BLOCK_K:
        raise ValueError(f"K={k} must split into {UNITS} units of a multiple of the GEMM K tile")
    return weight.narrow(1, rank * k // tp, k // tp).contiguous()


def shard_heads(x: torch.Tensor, tp: int, rank: int, dim: int = -1) -> torch.Tensor:
    """Head shard of a ``(..., 7168)`` activation or weight axis (whole 128-wide heads)."""

    check_tp(tp, rank)
    return x.narrow(dim, rank * x.shape[dim] // tp, x.shape[dim] // tp).contiguous()


def shard_gate_up(weight: torch.Tensor, tp: int, rank: int) -> torch.Tensor:
    """Shard of the fused ``(2*FFN, K)`` gate/up weight keeping ``[hidden; gate]`` halves.

    Each half is sharded on its own, so local rows are ``[hidden shard; gate shard]`` and
    ``chunk(2)`` still splits them.
    """

    half = weight.shape[0] // 2
    return torch.cat(
        [shard_rows(weight[:half], tp, rank), shard_rows(weight[half:], tp, rank)]
    ).contiguous()


# --- The TP all-reduce --------------------------------------------------------------------------

# From this size on a fixed-tree all-reduce runs as reduce-scatter + all-gather (below it the
# one-kernel all-reduce's latency wins).
SPLIT_ALL_REDUCE_BYTES = 4 << 20


# Capacity of an H3 grid's DeterministicCollective (the actor's and the rollout's): the largest
# tensor one collective call moves.
GRID_COLLECTIVE_BYTES = 256 << 20


def all_reduce(collective, t: torch.Tensor) -> torch.Tensor:
    """The fixed-tree all-reduce of ``t`` over the TP ranks.

    On the single-node CUDA collective a large tensor whose rows split evenly over the ranks runs
    as ``reduce_scatter`` then ``all_gather``: every element is reduced by the same tree (the
    reduce-scatter's element ``i`` is the all-reduce's), the all-gather is an exact copy, so the
    bytes are the all-reduce's, with each rank reading ``1 / tp`` of the peers' data instead of
    all of it. Other collectives, and small or unevenly split tensors, call ``all_reduce``.
    """

    world = getattr(collective, "world_size", 1)
    if (
        isinstance(collective, DeterministicCollective)
        and collective.device.type == "cuda"
        and t.dim() > 0
        and t.shape[0] % world == 0
        and t.numel() * t.element_size() >= SPLIT_ALL_REDUCE_BYTES
    ):
        return all_gather(collective, reduce_scatter(collective, t.contiguous()))
    return by_columns(collective, t, collective.all_reduce)


# --- FP32 passes around the GEMMs, one kernel each ------------------------------------------------

_FUSED_UNIT_WIDTH = 4  # pieces per unit the fused kernel takes (csrc/cuda/h3/fp32_fused.cu)


def _fused(*tensors: torch.Tensor) -> bool:
    """Whether the fused FP32 kernels take these: contiguous FP32 CUDA tensors of one shape."""

    first = tensors[0]
    return (
        _EXT_AVAILABLE
        and hasattr(_C, "h3_fp32_unit_sum")
        and first.is_cuda
        and all(
            t.dtype == torch.float32 and t.is_contiguous() and t.shape == first.shape
            for t in tensors
        )
    )


def unit_sum(units: Sequence[Sequence[torch.Tensor]]) -> torch.Tensor:
    """The canonical-unit sum of FP32 pieces: each unit's pieces added in order, then the units by
    the balanced tree (``tree_add``).

    On CUDA one kernel with exactly those additions (``h3_fp32_unit_sum``), so the bytes are the
    eager sum's; it reads every piece once, so all pieces of a call are alive together."""

    width = len(units[0]) if units else 0
    if any(len(unit) != width for unit in units) or not width:
        raise ValueError("every unit needs the same, non-zero number of pieces")
    flat = [piece for unit in units for piece in unit]
    if len(flat) == 1:
        return flat[0]
    if len(units) in (1, 2, 4, 8) and width <= _FUSED_UNIT_WIDTH and _fused(*flat):
        return _C.h3_fp32_unit_sum(flat, len(units))
    sums = []
    for unit in units:
        acc = unit[0]
        for piece in unit[1:]:
            acc = acc + piece
        sums.append(acc)
    return tree_add(sums)


# --- Reductions of a canonical-unit sum that never materialize it --------------------------------

# reserve_staging takes payloads above the collective's single-block size; a smaller chunk goes
# through a plain tensor and ``reduce_scatter`` (its fast path), with the same bytes.
_RESERVE_MIN_BYTES = 256 * 1024


def _units_shape(units: Sequence[Sequence[torch.Tensor]]) -> list[torch.Tensor] | None:
    """The pieces of ``units``, group-major, when ``h3_fp32_unit_sum_blocks`` takes them: 1, 2,
    4 or 8 units of the same 1-4 contiguous 2-D FP32 CUDA pieces of one shape; else ``None``."""

    width = len(units[0]) if units else 0
    if not 0 < width <= _FUSED_UNIT_WIDTH or any(len(unit) != width for unit in units):
        return None
    flat = [piece for unit in units for piece in unit]
    if (
        len(units) not in (1, 2, 4, 8)
        or not _fused(*flat)
        or flat[0].dim() != 2
        or not hasattr(_C, "h3_fp32_unit_sum_blocks")
    ):
        return None
    return flat


def _stages(collective) -> bool:
    """Whether ``collective`` lets the caller fill its staging payload (the CUDA IPC one)."""

    return (
        isinstance(collective, DeterministicCollective) and collective.supports_reserved_staging()
    )


def scatter_units(collective, units: Sequence[Sequence[torch.Tensor]]) -> torch.Tensor:
    """``sp_scatter(collective, unit_sum(units))``, bitwise, without materializing the sum.

    The sum is written chunk by chunk straight into the collective's staging payload, each chunk
    holding the next rows of every rank's ``sp_span`` share in rank order (and zero pad rows past
    the end), and reduce-scattered into this rank's next rows. Each element is the same unit sum
    reduced by the same fixed tree over the ranks as in ``sp_scatter``; only where it sits in the
    staging payload differs. This drops the sum's allocation, the copies ``by_columns`` makes to
    stay within the capacity (pad, column slices, the join) and the staging copy of ``stage``.
    A collective or pieces this does not apply to take ``sp_scatter(unit_sum(units))``.
    """

    flat = _units_shape(units)
    if flat is None or not _stages(collective):
        return sp_scatter(collective, unit_sum(units))
    rows, columns = flat[0].shape
    world = collective.world_size
    share = -(-rows // world)
    row_bytes = columns * flat[0].element_size()
    per_chunk = collective.max_size_bytes // max(1, world * row_bytes)
    if per_chunk < 1 or share == 0:
        return sp_scatter(collective, unit_sum(units))
    step = -(-share // -(-share // per_chunk))  # the chunks as even as the rows allow
    out = flat[0].new_empty((share, columns))
    for first in range(0, share, step):
        count = min(step, share - first)
        shape = (world * count, columns)
        reserved = world * count * row_bytes > _RESERVE_MIN_BYTES
        staged = (
            collective.reserve_staging(shape, torch.float32) if reserved else out.new_empty(shape)
        )
        _C.h3_fp32_unit_sum_blocks(flat, len(units), staged, world, count, first, share, rows)
        target = out[first : first + count]
        if reserved:
            collective.reduce_scatter_reserved(staged, out=target)
        else:
            collective.reduce_scatter(staged, out=target)
    lo, hi = sp_span(rows, world, collective.rank)
    return out if hi - lo == share else out[: hi - lo]


def all_reduce_units(collective, units: Sequence[Sequence[torch.Tensor]]) -> torch.Tensor:
    """``all_reduce(collective, unit_sum(units))``, bitwise.

    Where ``all_reduce`` would run its reduce-scatter then all-gather (a large sum whose rows
    split evenly, on the CUDA IPC collective), the reduce-scatter is ``scatter_units``: the same
    elements reduced by the same tree, without the sum or its staging copy."""

    flat = _units_shape(units)
    world = getattr(collective, "world_size", 1)
    if (
        flat is not None
        and _stages(collective)
        and flat[0].shape[0] % world == 0
        and flat[0].numel() * flat[0].element_size() >= SPLIT_ALL_REDUCE_BYTES
    ):
        return all_gather(collective, scatter_units(collective, units))
    return all_reduce(collective, unit_sum(units))


def scaled_add_cast(
    base: torch.Tensor, low: torch.Tensor, scale: float, dtype: torch.dtype
) -> torch.Tensor:
    """``(base + scale * low).to(dtype)`` for FP32 ``base`` and ``low``.

    On CUDA one kernel with the same product, sum and cast (``h3_fp32_scaled_add_cast``), so the
    bytes are the eager ones. ``scale=1.0`` is the plain ``(base + low).to(dtype)`` (the product
    by one is exact)."""

    if dtype in (torch.float32, torch.bfloat16, torch.float16) and _fused(base, low):
        return _C.h3_fp32_scaled_add_cast(base, low, float(scale), dtype)
    if scale == 1.0:
        return (base + low).to(dtype)
    return (base + scale * low).to(dtype)


# --- Row-parallel linear (reduction over the sharded axis) ---------------------------------------


def _unit_parts(
    x: torch.Tensor, w: torch.Tensor, tp: int, kernel=bg.gemm
) -> list[list[torch.Tensor]]:
    """This rank's ``8/tp`` K-units of ``x @ w.T`` in FP32, one piece each (``unit_sum`` adds
    them by the balanced tree).

    ``kernel`` is the base GEMM (``base_gemm.gemm``) for the O / down base; the LoRA
    ``z = x A^T`` of those targets passes ``parallel_lora._bf16_product`` with its ``gemm``.
    """

    check_tp_size(tp)
    local = UNITS // tp
    unit = x.shape[1] // local
    return [
        [
            kernel(
                x[:, i * unit : (i + 1) * unit],
                w[:, i * unit : (i + 1) * unit],
                b_t=True,
                out_dtype=torch.float32,
            )
        ]
        for i in range(local)
    ]


def _units_partial(x: torch.Tensor, w: torch.Tensor, tp: int, kernel=bg.gemm) -> torch.Tensor:
    """FP32 balanced-tree sum of this rank's ``8/tp`` K-units of ``x @ w.T`` (``_unit_parts``)."""

    return unit_sum(_unit_parts(x, w, tp, kernel))


def reduce_units(collective, units, tp: int, scatter: bool) -> torch.Tensor:
    """The cross-rank sum of this rank's canonical-unit partial ``unit_sum(units)``: this rank's
    sequence-parallel rows with ``scatter``, all rows without; the partial itself at ``tp=1``."""

    if tp == 1:
        return unit_sum(units)
    return scatter_units(collective, units) if scatter else all_reduce_units(collective, units)


def _cp_rows(t: torch.Tensor, cp_shard: SeqShard | None, cp_group) -> torch.Tensor:
    """All CP ranks' rows of a per-row tensor (exact); ``t`` itself without context parallelism."""

    return t if cp_shard is None else gather_packed(t, cp_shard, cp_group)


class _RowParallel(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, collective, tp, scatter, cp_shard, cp_group):
        """Canonical-unit partial GEMM, then the fixed-tree all-reduce (reduce-scatter with SP)."""
        ctx.save_for_backward(x, w)
        ctx.scatter, ctx.collective = scatter, collective
        ctx.cp_shard, ctx.cp_group = cp_shard, cp_group
        partial = reduce_units(collective, _unit_parts(x, w, tp), tp, scatter)
        return partial.to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        """``dX`` from this rank's weight shard; ``dW`` sweeps every CP rank's rows.

        A gradient autograd does not ask for (a frozen weight) is not computed, nor are the
        rows gathered for it; the gradients it asks for are unchanged."""
        x, w = ctx.saved_tensors
        need_x, need_w = ctx.needs_input_grad[:2]
        if ctx.scatter:  # sequence-parallel: the rows of dY are sharded; gather them (exact)
            grad = sp_gather(ctx.collective, grad.contiguous(), x.shape[0])
        grad = grad.contiguous()
        dx = bg.gemm(grad, w) if need_x else None  # reduction over N: independent of the shard
        # reduction over tokens: with CP the rows of every CP rank, so the token sweep is the
        # unsharded one (each CP rank computes the same dW; no partial sums are merged)
        dw = (
            bg.gemm(
                _cp_rows(grad, ctx.cp_shard, ctx.cp_group),
                _cp_rows(x, ctx.cp_shard, ctx.cp_group),
                a_t=True,
            )
            if need_w
            else None
        )
        return dx, dw, None, None, None, None, None


def row_parallel_linear(
    x, w_shard, collective=None, tp: int = 1, scatter: bool = False, cp_shard=None, cp_group=None
):
    """``y = x @ W.T`` with ``x (T, K/tp)`` and ``w_shard (N, K/tp)``; ``y`` bitwise TP-invariant.

    ``scatter`` gives this rank's rows of ``y`` (sequence parallel, ``ws2_comm.sp_span``: ``T/tp``
    when ``T`` splits evenly) instead of all of it.
    With context parallelism ``x`` holds this rank's rows only; passing ``cp_shard`` / ``cp_group``
    makes ``dW`` the sweep over all CP ranks' rows (bitwise the unsharded gradient).
    """

    if x.dim() != 2 or w_shard.dim() != 2 or x.shape[1] != w_shard.shape[1]:
        raise ValueError("row_parallel_linear needs x (T, K/tp) and w (N, K/tp)")
    if tp > 1 and collective is None:
        raise ValueError("tp > 1 needs a collective")
    scatter = scatter and tp > 1  # one rank holds every row already
    return _RowParallel.apply(x.contiguous(), w_shard, collective, tp, scatter, cp_shard, cp_group)


# --- Column-parallel linear (backward reduces over the sharded axis) ------------------------------


def column_dx_pieces(
    grads: Sequence[torch.Tensor], weights: Sequence[torch.Tensor], local: int, product
) -> list[list[torch.Tensor]]:
    """The FP32 pieces of a column-parallel ``dX``: for each of this rank's ``local`` canonical
    units, ``product(dY block j, W block j)`` of every weight in order (``unit_sum`` adds them)."""

    units = []
    for j in range(local):
        pieces = []
        for grad, w in zip(grads, weights):
            width = grad.shape[1] // local
            pieces.append(
                product(grad[:, j * width : (j + 1) * width], w[j * width : (j + 1) * width])
            )
        units.append(pieces)
    return units


class _ColumnParallel(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, collective, tp, gather, cp_shard, cp_group, kernel, *weights):
        """Gather the rows if asked (SP: ``gather`` is the row count to gather, 0 for none),
        then one GEMM per weight shard."""
        ctx.save_for_backward(x, *weights)
        ctx.collective, ctx.tp, ctx.gather = collective, tp, gather
        ctx.cp_shard, ctx.cp_group, ctx.kernel = cp_shard, cp_group, kernel
        full_x = sp_gather(collective, x, gather) if gather else x
        ctx.full_x = full_x if gather else None
        return tuple(kernel(full_x, w, b_t=True) for w in weights)

    @staticmethod
    def backward(ctx, *grads):
        """``dX`` reduced unit by unit in the canonical order; ``dW`` over every CP rank's rows."""
        x, *weights = ctx.saved_tensors
        full_x = ctx.full_x if ctx.gather else x
        local = UNITS // ctx.tp
        grads = [t.contiguous() for t in grads]
        product = functools.partial(ctx.kernel, out_dtype=torch.float32)
        units = column_dx_pieces(grads, weights, local, product)
        dx = reduce_units(ctx.collective, units, ctx.tp, bool(ctx.gather)).to(x.dtype)
        need_w = ctx.needs_input_grad[7:]  # frozen weights: no dW, no row gathers for it
        rows_x = _cp_rows(full_x, ctx.cp_shard, ctx.cp_group) if any(need_w) else None
        dws = tuple(
            (
                ctx.kernel(_cp_rows(grad, ctx.cp_shard, ctx.cp_group), rows_x, a_t=True)
                if need
                else None
            )
            for grad, need in zip(grads, need_w)
        )
        return (dx, None, None, None, None, None, None, *dws)


def check_column_widths(weights: Sequence[torch.Tensor], tp: int) -> None:
    """Each column shard's output width must split into this rank's ``8 / tp`` canonical units.

    The ``dX`` of a column-parallel projection sums ``8 / tp`` equal slices of each output; a
    width that does not divide would leave its last columns out of every slice.
    """

    check_tp_size(tp)
    local = UNITS // tp
    for i, w in enumerate(weights):
        if w.shape[0] <= 0 or w.shape[0] % local:
            raise ValueError(
                f"column shard {i} has {w.shape[0]} outputs, not a positive multiple of the "
                f"{local} canonical units of a TP{tp} rank"
            )


def column_parallel_linear(
    x,
    weights: Sequence[torch.Tensor],
    collective=None,
    tp: int = 1,
    gather: bool = False,
    cp_shard=None,
    cp_group=None,
    kernel: str = "projection",
    gather_rows: int | None = None,
):
    """``[x @ w.T for w in weights]`` with each ``w`` a row shard ``(N/tp, K)``.

    ``kernel`` is ``"projection"`` (Q/K/V, ``h3-projection-gemm-v1``) or ``"fixed"`` (gate/up, the
    kernel of ``h3_ffn_gate_up_gemm``).

    The forward is the unsharded projection's columns (no collective). With ``gather``, ``x`` is
    this rank's rows of a sequence-parallel activation, gathered first (exact), and ``dX`` is
    reduce-scattered back to rows; ``gather_rows`` is the row count of the gathered activation
    (``ws2_comm.sp_span`` splits it; ``None``: ``tp`` times this rank's rows, an even split).
    ``dX`` is the canonical 8-unit tree for every ``tp``. With
    context parallelism, ``cp_shard`` / ``cp_group`` make each ``dW`` the sweep over all CP ranks'
    rows (bitwise the unsharded gradient).
    """

    if tp > 1 and collective is None:
        raise ValueError("tp > 1 needs a collective")
    check_column_widths(weights, tp)
    rows = sp_rows(x, tp, gather_rows) if gather and tp > 1 else 0  # one rank holds every row
    return _ColumnParallel.apply(
        x.contiguous(), collective, tp, rows, cp_shard, cp_group, kernel_of(kernel), *weights
    )


def sp_rows(x: torch.Tensor, tp: int, rows: int | None) -> int:
    """The row count a sequence-parallel gather of ``x`` (this rank's rows) produces: ``rows``,
    or ``tp`` times ``x``'s rows when it is ``None`` (an even split)."""

    return x.shape[0] * tp if rows is None else rows


# --- Context parallelism (Ulysses) ---------------------------------------------------------------


@dataclass(frozen=True)
class SeqShard:
    """This rank's contiguous slice of a packed sequence of ``length`` rows over ``cp`` ranks.

    Slices differ by at most one row (first ``length % cp`` ranks get the extra row). For data
    movement (scatter / gather / all-to-all) any length is legal, including ``length < cp`` (some
    ranks hold nothing). The compute paths (``seq_sharded_linear``, the parallel block) need a row
    on every rank and refuse a shorter sequence on every rank alike
    (``require_rows_on_every_rank``), so no rank is left waiting in a collective.
    """

    length: int
    cp: int
    rank: int

    @property
    def sizes(self) -> list[int]:
        base, extra = divmod(self.length, self.cp)
        return [base + (r < extra) for r in range(self.cp)]

    @property
    def lo(self) -> int:
        return sum(self.sizes[: self.rank])

    @property
    def hi(self) -> int:
        return self.lo + self.sizes[self.rank]


def require_rows_on_every_rank(shard: SeqShard) -> None:
    """Raise, identically on every rank, when some rank's slice of the sequence is empty."""

    if min(shard.sizes) == 0:
        raise ValueError(
            f"{shard.length} rows over cp={shard.cp}: the sequence-sharded compute paths need at "
            "least one row per rank (data movement alone accepts fewer)"
        )


def coshard(shard: SeqShard, *tensors: torch.Tensor, dim: int = 0) -> list[torch.Tensor]:
    """Slice every per-row tensor (hidden, timestep_indices, token_tags, position_ids, ...) alike.

    The metadata that selects AdaLN rows and rotary angles must follow the rows it describes;
    slicing them in one call with one ``SeqShard`` is what keeps them aligned.
    """

    out = []
    for t in tensors:
        if t.shape[dim] != shard.length:
            raise ValueError(
                f"tensor has {t.shape[dim]} rows along dim {dim}, expected {shard.length}"
            )
        out.append(t.narrow(dim, shard.lo, shard.hi - shard.lo).contiguous())
    return out


def scatter_packed(packed: torch.Tensor, shard: SeqShard, dim: int = 0) -> torch.Tensor:
    """This rank's rows of a packed tensor that every rank holds in full."""

    return coshard(shard, packed, dim=dim)[0]


def gather_packed(local: torch.Tensor, shard: SeqShard, group=None, dim: int = 0) -> torch.Tensor:
    """Reassemble the packed tensor from every rank's rows (exact, any length)."""

    if shard.cp == 1:
        return local
    sizes = shard.sizes
    widest = max(sizes)
    moved = local.movedim(dim, 0).contiguous()
    pad = moved.new_zeros((widest - moved.shape[0], *moved.shape[1:]))
    chunks = [torch.empty_like(torch.cat([moved, pad])) for _ in range(shard.cp)]
    dist.all_gather(chunks, torch.cat([moved, pad]), group=group)
    return torch.cat([c[:n] for c, n in zip(chunks, sizes)]).movedim(0, dim)


def group_peer(group, index: int) -> int:
    """Global rank of member ``index`` of ``group`` (``None`` is the world group)."""

    return index if group is None else dist.get_global_rank(group, index)


def _check_group(shard: SeqShard, group) -> None:
    """Refuse a process group whose size is not the shard's CP size (``None`` is the world group).

    The shard splits the rows over ``shard.cp`` ranks; a collective over another number of ranks
    would fail on mismatched buffers or hang, e.g. the default world group of a TP x CP grid.
    """

    size = dist.get_world_size(group)
    if size != shard.cp:
        raise ValueError(f"the group has {size} ranks, but the rows are split over {shard.cp}")


def scatter_from_root(
    packed: torch.Tensor | None,
    shard: SeqShard,
    *,
    tail_shape: Sequence[int],
    dtype: torch.dtype,
    root: int = 0,
    group=None,
    dim: int = 0,
) -> torch.Tensor:
    """Distributed packed-input scatter: only ``root`` holds ``packed``; every rank gets its rows.

    ``packed`` has ``shard.length`` rows along ``dim`` on the root and is ``None`` elsewhere;
    ``tail_shape`` are the sizes of the other axes (with ``dim`` moved to the front) so the
    receivers can allocate. Point-to-point copies of contiguous row ranges: exact, any length,
    ranks that own no rows send and receive nothing. ``group`` is the CP group (``shard.cp``
    ranks) and ``packed`` lives on the root's current CUDA device; anything else is refused.

    Precondition: the group's communicator is already connected on every member. Ranks without
    rows skip the batched point-to-point call, and NCCL requires every member to take part when
    that call is a group's first collective. Binding ``device_id`` in ``init_process_group``, as
    ``run_world`` and the H3 runners do, connects the world group and every ``new_group`` eagerly.
    """

    cp, rank, sizes = shard.cp, shard.rank, shard.sizes
    if not 0 <= root < cp:
        raise ValueError(f"root {root} is not a member of the {cp}-rank group")
    device = torch.device("cuda", torch.cuda.current_device())
    if rank == root:
        if packed is None or packed.shape[dim] != shard.length:
            raise ValueError("the root must hold the full packed tensor")
        if cp > 1 and packed.device != device:
            # the receivers allocate on their current device; NCCL sends from the root's own
            raise ValueError(f"the root's packed tensor is on {packed.device}, not on {device}")
        if cp > 1:
            _check_group(shard, group)
        full = packed.movedim(dim, 0).contiguous()
        ops = []
        for peer in range(cp):
            if peer != root and sizes[peer]:
                lo = sum(sizes[:peer])
                ops.append(
                    dist.P2POp(
                        dist.isend,
                        full[lo : lo + sizes[peer]].contiguous(),
                        group_peer(group, peer),
                        group,
                    )
                )
        if ops:
            for work in dist.batch_isend_irecv(ops):
                work.wait()
        lo = shard.lo
        return full[lo : lo + sizes[rank]].contiguous().movedim(0, dim)
    if packed is not None:
        raise ValueError("only the root holds the packed tensor")
    _check_group(shard, group)  # a non-root rank exists only if cp > 1
    mine = torch.empty((sizes[rank], *tail_shape), device=device, dtype=dtype)
    if sizes[rank]:
        for work in dist.batch_isend_irecv(
            [dist.P2POp(dist.irecv, mine, group_peer(group, root), group)]
        ):
            work.wait()
    return mine.movedim(0, dim)


def _selected_counts(selected: torch.Tensor, shard: SeqShard) -> list[list[int]]:
    """Per rank, the positions in ``selected`` whose row that rank owns (replicated metadata)."""

    owner = torch.zeros(shard.length, dtype=torch.long, device=selected.device)
    for r in range(shard.cp):
        lo = sum(shard.sizes[:r])
        owner[lo : lo + shard.sizes[r]] = r
    who = owner[selected]
    return [(who == r).nonzero().flatten().tolist() for r in range(shard.cp)]


def _check_selection(selected: torch.Tensor, shard: SeqShard) -> None:
    """Refuse a selection that is not a 1-D integer tensor of unique rows in ``[0, length)``."""
    if selected.dim() != 1 or selected.dtype not in (torch.int32, torch.int64):
        raise ValueError("selected rows must be a 1-D integer tensor")
    if selected.numel():
        if int(selected.min()) < 0 or int(selected.max()) >= shard.length:
            raise ValueError(f"selected rows must lie in [0, {shard.length})")
        if int(torch.unique(selected).numel()) != selected.numel():
            raise ValueError("selected rows must be unique (a repeated row has no fixed order)")


class _GatherSelected(torch.autograd.Function):
    @staticmethod
    def forward(ctx, local, shard, selected, group, dim):
        """Gather the selected rows from the ranks that own them, in selection order."""
        owned = _selected_counts(selected, shard)
        mine = owned[shard.rank]
        rows = torch.tensor(mine, dtype=torch.long, device=local.device)
        moved = local.movedim(dim, 0).contiguous()
        local_ids = (selected[rows] - shard.lo).to(torch.long)
        piece = moved.index_select(0, local_ids)
        widest = max((len(o) for o in owned), default=0)
        pad = piece.new_zeros((widest - piece.shape[0], *piece.shape[1:]))
        pieces = [torch.empty_like(torch.cat([piece, pad])) for _ in range(shard.cp)]
        dist.all_gather(pieces, torch.cat([piece, pad]), group=group)
        out = piece.new_empty((selected.numel(), *piece.shape[1:]))
        for r in range(shard.cp):
            if owned[r]:
                where = torch.tensor(owned[r], dtype=torch.long, device=local.device)
                out.index_copy_(0, where, pieces[r][: len(owned[r])])
        ctx.keep = (local_ids, rows, local.shape, dim)
        return out.movedim(0, dim)

    @staticmethod
    def backward(ctx, grad):
        """Scatter the selected rows' gradient back to this rank's local rows (zeros elsewhere)."""
        local_ids, rows, shape, dim = ctx.keep
        moved_shape = (shape[dim], *[s for i, s in enumerate(shape) if i != dim])
        back = grad.new_zeros(moved_shape)
        back.index_copy_(0, local_ids, grad.movedim(dim, 0).index_select(0, rows))
        return back.movedim(0, dim), None, None, None, None


def gather_selected(local, shard: SeqShard, selected, group=None, dim: int = 0) -> torch.Tensor:
    """Rows ``selected`` (global ids, in order) of a sequence-sharded tensor, on every rank.

    This is the final video / audio gather: ``selected`` is e.g. ``video_indices``. The result is
    ``full.index_select(dim, selected)`` bit for bit for any shard sizes and any (unique) order;
    only the selected rows travel. The backward gives each rank the rows of the (replicated)
    output gradient that it owns and zero elsewhere, so no collective and no summation.
    ``group`` is the CP group (``shard.cp`` ranks); another size is refused.
    """

    _check_selection(selected, shard)
    if not -local.dim() <= dim < local.dim():
        raise ValueError(f"dim {dim} is out of range for a {local.dim()}-D tensor")
    dim %= local.dim()  # the backward rebuilds the shape by axis index
    if local.shape[dim] != shard.sizes[shard.rank]:
        raise ValueError(
            f"expected {shard.sizes[shard.rank]} local rows, got {local.shape[dim]} along dim {dim}"
        )
    if shard.cp == 1:
        return local.index_select(dim, selected.to(local.device).to(torch.long))
    _check_group(shard, group)
    return _GatherSelected.apply(local, shard, selected.to(local.device), group, dim)


def check_row_identity(local_ids: torch.Tensor, shard: SeqShard, group=None) -> None:
    """Fail unless the ranks' declared row ids concatenate to ``0 .. length - 1`` in order.

    ``local_ids`` are the global ids that travel with this rank's rows (any tensor that was
    sliced with the rows). It catches a rank that received the wrong rows or metadata sliced
    with a different ``SeqShard``, and a rank that holds another number of rows than its share:
    the counts are compared on every rank before the gather, whose padding would otherwise
    stand in for a missing row. ``group`` is the CP group (``shard.cp`` ranks); another size is
    refused.
    """

    if shard.cp > 1:
        _check_group(shard, group)
        count = torch.tensor([local_ids.numel()], dtype=torch.long, device=local_ids.device)
        counts = [torch.empty_like(count) for _ in range(shard.cp)]
        dist.all_gather(counts, count, group=group)
        held = [int(c) for c in counts]
        if held != shard.sizes:
            raise ValueError(
                f"row identity drift: the ranks hold {held} rows, the shard splits {shard.sizes}"
            )
    ids = gather_packed(local_ids.to(torch.long), shard, group)
    expected = torch.arange(shard.length, device=ids.device)
    if ids.shape != expected.shape or not torch.equal(ids, expected):
        raise ValueError("row identity drift: the ranks' rows are not the packed sequence in order")


class _AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, in_sizes, out_sizes, group):
        ctx.sizes, ctx.group = (in_sizes, out_sizes), group
        out = x.new_empty((sum(out_sizes), *x.shape[1:]))
        dist.all_to_all_single(out, x.contiguous(), out_sizes, in_sizes, group=group)
        return out

    @staticmethod
    def backward(ctx, grad):
        in_sizes, out_sizes = ctx.sizes
        back = grad.new_empty((sum(in_sizes), *grad.shape[1:]))
        dist.all_to_all_single(back, grad.contiguous(), in_sizes, out_sizes, group=ctx.group)
        return back, None, None, None


def ulysses_attention(q, k, v, attention, shard: SeqShard, group=None):
    """Full attention of a sequence-sharded ``q, k, v (B, S_local, H, D)`` by head scatter.

    All-to-all makes each rank hold ``H/cp`` heads for the whole sequence, ``attention(q, k, v)``
    (``(B, H', S, D)`` layout, per-head independent) runs, and the result goes back. Both moves
    are exact, so the output rows equal the unsharded attention's rows bitwise as long as
    ``attention`` is batch/head invariant.
    """

    cp = shard.cp
    if cp == 1:
        return attention(q, k, v)
    batch, local_rows, heads, dim = q.shape
    if heads % cp:
        raise ValueError(f"{heads} heads do not divide over cp={cp}")
    sizes, hp = shard.sizes, heads // cp
    if local_rows != sizes[shard.rank]:
        raise ValueError(f"expected {sizes[shard.rank]} local rows, got {local_rows}")

    def to_heads(t):
        # peer r receives head block r of my rows; I receive every peer's rows of my head block
        send = t.reshape(batch, local_rows, cp, hp, dim).permute(2, 1, 0, 3, 4)
        send = send.reshape(cp * local_rows, batch, hp, dim)
        got = _AllToAll.apply(send, [local_rows] * cp, sizes, group)
        return got.permute(1, 0, 2, 3)  # (B, S, hp, D), sequence in rank order

    out = attention(to_heads(q), to_heads(k), to_heads(v))  # (B, S, hp, D)
    send = out.permute(1, 0, 2, 3).contiguous()
    got = _AllToAll.apply(send, sizes, [local_rows] * cp, group)
    got = got.reshape(cp, local_rows, batch, hp, dim)
    return got.permute(2, 1, 0, 3, 4).reshape(batch, local_rows, heads, dim)


# --- Weight gradients under sequence sharding ----------------------------------------------------


class _SeqLinear(torch.autograd.Function):
    """Row-local linear on a sequence shard whose ``dW`` is computed from gathered rows."""

    @staticmethod
    def forward(ctx, x, w, shard, group):
        ctx.save_for_backward(x, w)
        ctx.shard, ctx.group = shard, group
        return bg.projection(x, w, b_t=True)

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        grad = grad.contiguous()
        dx = bg.projection(grad, w)
        full_x = gather_packed(x, ctx.shard, ctx.group)
        full_g = gather_packed(grad, ctx.shard, ctx.group)
        return dx, bg.projection(full_g, full_x, a_t=True), None, None


def seq_sharded_linear(x, w, shard: SeqShard, group=None):
    """``x @ W.T`` for this rank's rows; ``dW`` equals the unsharded GEMM (token sweep)."""

    if shard.cp > 1:
        require_rows_on_every_rank(shard)
    return (
        _SeqLinear.apply(x.contiguous(), w, shard, group)
        if shard.cp > 1
        else g.linear_forward(x, w, None)
    )
