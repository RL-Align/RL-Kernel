# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Collective wrappers shared by the H3 WS2 ops: the rank-ordered row gather (a copy, no
arithmetic), calls split by columns to stay within a collective's capacity (``by_columns``) and
the sequence-parallel row split (``sp_span``, ``sp_gather``, ``sp_scatter``)."""

from __future__ import annotations

import math

import torch

# DeterministicCollective sends all-gathers whose output is at most this many bytes
# through a single-block byte-copy kernel (csrc/cuda/distributed/
# deterministic_collective.cu, kSingleBlockFastPathMaxBytes) that costs about 4 us per
# KiB; larger outputs take the multi-block path, which costs a flat 55-65 us for 2 and 4 ranks
# (about 90 us for 8) at any output size. Padding a shard past the threshold therefore pays for
# outputs above the crossover and costs time below it. Measured on 8 x B200 (this kernel, 2, 4 and
# 8 ranks, outputs from 2 KiB to 512 KiB): the crossover is about 8 KiB of output (2 ranks:
# plain 54 us against padded 59 us at 8 KiB, 63 against 59 at 10 KiB; 8 ranks: padded is already
# faster at 8 KiB, the smallest output they can produce); at 256 KiB the plain gather takes
# 1.1-1.7 ms against 60-95 us padded. A tiny gather (an rstd or partial exchange of a handful of
# rows) is up to ~25 us slower when padded, so only outputs above this size are padded.
_SINGLE_BLOCK_GATHER_MAX_BYTES = 256 * 1024
_PAD_ABOVE_BYTES = 8 * 1024


def by_columns(collective, t: torch.Tensor, op, pad_rows: int = 0) -> torch.Tensor:
    """``op(t)`` for a collective ``op`` that works along dimension 0 and treats every element
    alone (``all_gather``, ``reduce_scatter``, ``all_reduce``), within the collective's capacity.

    A tensor above ``collective.max_size_bytes`` goes through ``op`` in slices of its last
    dimension, each within the capacity, and the results are joined: the same bytes, since no
    element's result depends on another column. A tensor within the capacity, a one-dimensional
    one and a collective without a capacity take the one call.

    ``pad_rows`` zero rows are appended to ``t`` before ``op`` (in the copy a slice makes
    anyway): the rows a sequence-parallel call needs to split evenly (``sp_gather``,
    ``sp_scatter``). They are zeros and every element is reduced alone, so no other row changes.
    """

    if pad_rows < 0 or (pad_rows and t.dim() < 2):
        raise ValueError(f"pad_rows must be non-negative, on a 2-D or wider tensor: {pad_rows}")
    rows = t.shape[0] if t.dim() else 0

    def padded(piece: torch.Tensor) -> torch.Tensor:
        """``piece`` with the pad rows below it, one contiguous tensor."""
        if not pad_rows:
            return piece.contiguous()
        out = piece.new_empty((rows + pad_rows, *piece.shape[1:]))
        out[:rows] = piece
        out[rows:].zero_()
        return out

    limit = getattr(collective, "max_size_bytes", None)
    # every rank computes the same size for the same padded shape, an empty shard included
    size = (rows + pad_rows) * math.prod(t.shape[1:]) * t.element_size() if t.dim() else 0
    if limit is None or size <= limit or t.dim() < 2:
        return op(padded(t)) if pad_rows else op(t)
    columns = t.shape[-1]
    step = columns * limit // size
    if step < 1:
        raise ValueError(
            f"one column of a {tuple(t.shape)} {t.dtype} tensor exceeds the collective's "
            f"{limit} bytes"
        )
    pieces = [op(padded(t[..., lo : lo + step])) for lo in range(0, columns, step)]
    return torch.cat(pieces, dim=-1)


def all_gather(collective, t: torch.Tensor, pad_rows: int = 0) -> torch.Tensor:
    """``collective.all_gather(t)`` within its capacity (``by_columns``)."""

    return by_columns(collective, t, collective.all_gather, pad_rows)


def reduce_scatter(collective, t: torch.Tensor, pad_rows: int = 0) -> torch.Tensor:
    """``collective.reduce_scatter(t)`` within its capacity (``by_columns``)."""

    return by_columns(collective, t, collective.reduce_scatter, pad_rows)


def sp_span(rows: int, world: int, rank: int) -> tuple[int, int]:
    """The rows ``[lo, hi)`` of ``rows`` that sequence-parallel rank ``rank`` of ``world`` holds.

    Each rank takes ``ceil(rows / world)`` rows in rank order, so only the last ranks can hold
    fewer (``rows / world`` each when they split evenly, the split ``reduce_scatter`` makes)."""

    share = -(-rows // world)
    lo = min(rank * share, rows)
    return lo, min(lo + share, rows)


def sp_fits(rows: int, world: int) -> bool:
    """Whether every rank of ``world`` holds at least one of ``rows`` under ``sp_span``."""

    return world >= 1 and rows > (world - 1) * -(-rows // world)


def sp_gather(collective, shard: torch.Tensor, rows: int | None = None) -> torch.Tensor:
    """The ``rows`` rows of a sequence-parallel tensor from every rank's ``shard`` (its
    ``sp_span``), in rank order: an exact copy. ``rows=None``: ``world * len(shard)``.

    A rank short of the full share pads its rows with zeros, so every rank sends the same shape,
    and the pad rows are dropped from the result."""

    world = collective.world_size
    total = shard.shape[0] * world if rows is None else rows
    share = -(-total // world)
    lo, hi = sp_span(total, world, collective.rank)
    if shard.shape[0] != hi - lo:
        raise ValueError(
            f"rank {collective.rank} holds {shard.shape[0]} rows, its span is {hi - lo}"
        )
    out = all_gather(collective, shard, share - shard.shape[0])
    return out if out.shape[0] == total else out[:total]


def sp_scatter(collective, t: torch.Tensor) -> torch.Tensor:
    """This rank's ``sp_span`` rows of the fixed-tree sum of ``t`` over the ranks.

    ``t`` gets zero rows up to a multiple of the ranks (``by_columns``), so each element is
    reduced by the tree an even split gives it; the pad rows' sums are dropped."""

    rows, world = t.shape[0], collective.world_size
    share = -(-rows // world)
    lo, hi = sp_span(rows, world, collective.rank)
    out = reduce_scatter(collective, t, share * world - rows)
    return out if out.shape[0] == hi - lo else out[: hi - lo]


def gather_rows(collective, shard: torch.Tensor) -> torch.Tensor:
    """``(world * rows, ...)``: every rank's ``(rows, ...)`` shard, in rank order."""

    shard = shard.contiguous()
    rows, world = shard.shape[0], collective.world_size
    row_bytes = shard[0].numel() * shard.element_size() if rows else 0
    if world == 1:
        return shard
    if row_bytes == 0 or world * rows * row_bytes <= _PAD_ABOVE_BYTES:
        return collective.all_gather(shard)
    padded = max(rows, _SINGLE_BLOCK_GATHER_MAX_BYTES // (world * row_bytes) + 1)
    if padded == rows:  # a large shard: no padding, and split if it exceeds the capacity
        return all_gather(collective, shard)
    staged = torch.cat([shard, shard.new_zeros((padded - rows, *shard.shape[1:]))])
    out = collective.all_gather(staged).view(world, padded, *shard.shape[1:])
    return out[:, :rows].reshape(world * rows, *shard.shape[1:])
