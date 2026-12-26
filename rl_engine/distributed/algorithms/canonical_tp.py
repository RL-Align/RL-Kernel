# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Canonical TP reductions over a fixed global axis, independent of rank placement."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F

from rl_engine.reference.reduction import ReductionOrdering, ordered


@dataclass(frozen=True)
class TPShard:
    """Contiguous storage owned by one process-group rank."""

    start: int
    """Inclusive global coordinate of the first lane."""

    end: int
    """Exclusive global coordinate, including any padded lanes."""

    @property
    def width(self) -> int:
        """Physical width of the rank's tensor along the partitioned axis."""
        return self.end - self.start


@dataclass(frozen=True)
class VocabStats:
    """Replicated FP32 statistics for stable normalization."""

    maximum: torch.Tensor
    """Largest real logit in each row."""

    sum_exp: torch.Tensor
    """Sum of exp(logit - maximum) over the real vocabulary."""


def _tree_sum(values: torch.Tensor) -> torch.Tensor:
    """Append positive zeros only after all logical tiles are in place."""
    width = values.size(-1)
    padded = 1 << (width - 1).bit_length()
    if padded != width:
        values = F.pad(values, (0, padded - width))
    return ordered.sum(values, axis=-1, reduction_ordering=ReductionOrdering.INNER_TREE)


@dataclass(frozen=True)
class CanonicalTP:
    """Assign complete logical tiles to ranks without changing their arithmetic.

    The group transports tile results. Every rank merges them locally in
    increasing global order. Ranks must agree on the layout and all leading
    dimensions. Methods are forward primitives for explicit autograd wrappers.
    """

    shards: tuple[TPShard, ...]
    """Physical ranges indexed by process-group rank, in any placement order."""

    real_size: int
    """Length of the logical axis. Coordinates at or above this bound are padding."""

    tile_size: int
    """Power-of-two tile width fixed across the TP layouts being compared."""

    group: dist.ProcessGroup | None = None
    """An explicit TP group. None always means local execution."""

    def __post_init__(self) -> None:
        world = 1 if self.group is None else dist.get_world_size(self.group)
        if not isinstance(self.shards, tuple) or len(self.shards) != world or world < 1:
            raise ValueError(f"expected one TP shard per rank, got {self.shards=}, {world=}")
        tile = self.tile_size
        if type(tile) is not int or tile < 1 or tile & (tile - 1):
            raise ValueError(f"tile_size must be a positive power of two, got {tile!r}")
        cursor = 0
        for rank in self._rank_order:
            shard = self.shards[rank]
            if (
                type(shard.start) is not int
                or type(shard.end) is not int
                or shard.start != cursor
                or shard.width <= 0
                or shard.start % tile
            ):
                raise ValueError(
                    f"expected contiguous, tile-aligned shards at {cursor}, "
                    f"got {rank=}, {shard=}, tile_size={tile}"
                )
            cursor = shard.end
        if type(self.real_size) is not int or not 0 < self.real_size <= cursor:
            raise ValueError(f"real_size must be in [1, {cursor}], got {self.real_size!r}")

    @property
    def _rank_order(self) -> list[int]:
        """Transport order need not match vocabulary order."""
        return sorted(range(len(self.shards)), key=lambda rank: self.shards[rank].start)

    @property
    def local(self) -> TPShard:
        """Range held by this caller, using the group-relative rank."""
        rank = 0 if self.group is None else dist.get_rank(self.group)
        return self.shards[rank]

    @property
    def valid_width(self) -> int:
        """Count of real lanes in local storage, possibly zero."""
        return max(0, min(self.local.end, self.real_size) - self.local.start)

    def _count(self, shard: TPShard) -> int:
        """Include the last physical tile even when it is only partially stored."""
        return (shard.width + self.tile_size - 1) // self.tile_size

    def _tiles(self, values: torch.Tensor, fill: float) -> torch.Tensor:
        """Replace padding before arithmetic. Unused storage can contain NaNs."""
        if values.ndim == 0 or values.size(-1) != self.local.width:
            raise ValueError(f"expected last axis of width {self.local.width}, got {values.shape}")
        if values.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError(f"expected FP16, BF16 or FP32, got {values.dtype}")
        count = self._count(self.local)
        real = values[..., : self.valid_width].float()
        pad = count * self.tile_size - real.size(-1)
        prepared = F.pad(real, (0, pad), value=fill) if pad else real.contiguous()
        return prepared.reshape(*values.shape[:-1], count, self.tile_size)

    def _gather_tiles(self, partials: torch.Tensor) -> torch.Tensor:
        """Gather equal-size payloads, discarding transport-only padding before the tree."""
        counts = [self._count(shard) for shard in self.shards]
        if partials.ndim == 0 or partials.size(-1) != self._count(self.local):
            raise ValueError(f"expected {self._count(self.local)} partials, got {partials.shape}")
        if partials.dtype != torch.float32:
            raise TypeError(f"expected FP32 tile partials, got {partials.dtype}")
        if len(counts) == 1:
            return partials
        if not partials.numel():
            return partials.new_empty((*partials.shape[:-1], sum(counts)))
        payload = F.pad(partials, (0, max(counts) - partials.size(-1))).contiguous()
        received = [torch.empty_like(payload) for _ in counts]
        dist.all_gather(received, payload, group=self.group)
        parts = [received[rank][..., : counts[rank]] for rank in self._rank_order]
        return torch.cat(parts, dim=-1)

    @property
    def _real_tiles(self) -> int:
        """Extra whole padding tiles must not change the global tree width."""
        return (self.real_size + self.tile_size - 1) // self.tile_size

    @torch.no_grad()
    def sum_tiles(self, partials: torch.Tensor) -> torch.Tensor:
        """Merge one FP32 contribution per local tile, e.g. tiled dHidden products."""
        ordered_tiles = self._gather_tiles(partials)
        return _tree_sum(ordered_tiles[..., : self._real_tiles])

    @torch.no_grad()
    def sum(self, values: torch.Tensor) -> torch.Tensor:
        """Reduce the last sharded axis in FP32 and replicate the result."""
        tiles = self._tiles(values, 0.0)
        return self.sum_tiles(_tree_sum(tiles))

    @torch.no_grad()
    def vocab_stats(self, logits: torch.Tensor) -> VocabStats:
        """Compute the global maximum before exponentiation on every rank.

        Real logits must be finite. A padding-only tile has maximum -inf
        and contributes exactly zero to the denominator.
        """
        tiles = self._tiles(logits, -torch.inf)
        maxima = self._gather_tiles(tiles.amax(dim=-1))
        maximum = maxima[..., : self._real_tiles].amax(dim=-1)
        # Keep the shape of each exp call fixed across TP degrees. A different
        # vectorized tail can change the last bit on some CPU builds.
        partials = torch.stack(
            [
                _tree_sum((tile.contiguous() - maximum[..., None]).exp())
                for tile in tiles.unbind(dim=-2)
            ],
            dim=-1,
        )
        return VocabStats(maximum, self.sum_tiles(partials))
