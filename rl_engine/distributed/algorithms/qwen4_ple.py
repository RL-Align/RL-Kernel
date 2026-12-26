# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-35: route frozen Qwen4 PLE requests over the flattened VeOmni mesh."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor


def _round_up(n: int, divisor: int) -> int:
    return (n + divisor - 1) // divisor * divisor


@dataclass(frozen=True)
class PLELayout:
    """Checkpoint geometry and group-local ranks indexed by [column][row]."""

    ple_parallel_size: int
    ple_fsdp_size: int = 1
    rank_table: tuple[tuple[int, ...], ...] | None = None
    logical_rows: int = 160_003_086
    split_ngram_parts: int = 128
    divisor: int = 512
    head_dim: int = 128

    def __post_init__(self) -> None:
        for name in (
            "ple_parallel_size",
            "ple_fsdp_size",
            "logical_rows",
            "split_ngram_parts",
            "divisor",
            "head_dim",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.checkpoint_rows % self.split_ngram_parts:
            raise ValueError("padded vocabulary must divide evenly across checkpoint shards")
        if self.ple_parallel_size == 1 and self.ple_fsdp_size != 1:
            raise ValueError("VeOmni uses local lookup when ple_parallel_size is one")
        if (
            self.padded_rows_per_shard % self.ple_parallel_size
            or self.head_dim % self.ple_fsdp_size
        ):
            raise ValueError("row and column partitions must divide the padded shard and head")
        if self.rank_table is not None:
            object.__setattr__(self, "rank_table", tuple(tuple(row) for row in self.rank_table))
            if len(self.rank_table) != self.ple_fsdp_size or any(
                len(row) != self.ple_parallel_size for row in self.rank_table
            ):
                raise ValueError("rank_table must be [ple_fsdp_size, ple_parallel_size]")
            ranks = [r for row in self.rank_table for r in row]
            if any(type(r) is not int for r in ranks) or sorted(ranks) != list(range(self.size)):
                raise ValueError("rank_table must be a permutation of group ranks")

    @property
    def size(self) -> int:
        return self.ple_parallel_size * self.ple_fsdp_size

    @property
    def checkpoint_rows(self) -> int:
        return _round_up(self.logical_rows, self.divisor)

    @property
    def rows_per_shard(self) -> int:
        return self.checkpoint_rows // self.split_ngram_parts

    @property
    def padded_rows_per_shard(self) -> int:
        return _round_up(self.rows_per_shard, self.divisor)

    @property
    def local_shape(self) -> tuple[int, int]:
        return (
            self.padded_rows_per_shard // self.ple_parallel_size,
            self.head_dim // self.ple_fsdp_size,
        )

    @property
    def ranks(self) -> tuple[int, ...]:
        if self.rank_table is None:
            return tuple(range(self.size))
        return tuple(r for row in self.rank_table for r in row)

    def checkpoint_slice(self, rank: int) -> tuple[slice, slice]:
        """The rank's checkpoint rectangle within *each* shard, excluding runtime padding."""
        col, row = divmod(self.ranks.index(rank), self.ple_parallel_size)
        height, width = self.local_shape
        start = min(row * height, self.rows_per_shard)
        stop = min((row + 1) * height, self.rows_per_shard)
        return slice(start, stop), slice(col * width, (col + 1) * width)


class PLEParallelTable:
    """Frozen local weights in numeric shard order, with optional column striping.

    Pass the flattened PLE group explicitly for distributed lookup. Every member
    must construct the table and call lookup in the same order, even with T=0.
    Only requests and their corresponding slices cross ranks.
    """

    def __init__(
        self,
        layout: PLELayout,
        shards: tuple[Tensor, ...],
        *,
        group: dist.ProcessGroup | None = None,
    ) -> None:
        self.layout = layout
        self.shards = tuple(shards)
        self.group = group
        self.rank = dist.get_rank(group) if group is not None else 0
        size = dist.get_world_size(group) if group is not None else 1
        self.device = torch.device("cpu")
        if self.shards and isinstance(self.shards[0], Tensor):
            self.device = self.shards[0].device
        if group is not None:
            if dist.get_backend(group) == "nccl":
                self.device = torch.device("cuda", torch.cuda.current_device())
            elif dist.get_backend(group) == "gloo":
                self.device = torch.device("cpu")

        valid = layout.size == size and self.has_frozen_shards()
        if size > 1:
            # Fail together before an inconsistent mesh can change collective sizes.
            spec = (
                [
                    layout.logical_rows,
                    layout.split_ngram_parts,
                    layout.divisor,
                    layout.head_dim,
                    layout.ple_parallel_size,
                    layout.ple_fsdp_size,
                    *layout.ranks,
                ]
                if valid
                else [-1] * (6 + size)
            )
            local = torch.tensor(spec, device=self.device, dtype=torch.long)
            peers = [torch.empty_like(local) for _ in range(size)]
            dist.all_gather(peers, local, group=group)
            valid = valid and all(torch.equal(local, peer) for peer in peers)
        if not valid:
            # Diagnose local placement only after every rank has joined the layout check.
            for index, shard in enumerate(self.shards):
                if isinstance(shard, Tensor) and shard.device != self.device:
                    raise ValueError(
                        f"PLE group rank {self.rank}: shard {index} is on {shard.device}, "
                        f"expected {self.device}"
                    )
            raise ValueError(
                "inconsistent PLE group, layout or local shards: expected "
                f"{layout.size} ranks and {layout.split_ngram_parts} frozen BF16 "
                f"shards of shape {layout.local_shape} on {self.device}"
            )
        self._ranks = torch.tensor(layout.ranks, device=self.device).view(
            layout.ple_fsdp_size, layout.ple_parallel_size
        )

    def has_frozen_shards(self) -> bool:
        """Check live local weights at construction and again after refits."""
        return len(self.shards) == self.layout.split_ngram_parts and all(
            isinstance(shard, Tensor)
            and shard.layout == torch.strided
            and shard.device.type in ("cpu", "cuda")
            and shard.shape == self.layout.local_shape
            and shard.dtype == torch.bfloat16
            and shard.device == self.device
            and not shard.requires_grad
            for shard in self.shards
        )

    def _local_lookup(self, keys: Tensor) -> Tensor:
        """A key packs (shard, local row). Avoid concatenating the resident weights."""
        height, width = self.layout.local_shape
        out = self.shards[0].new_empty((keys.numel(), width))
        if not keys.numel():
            return out
        shard_ids = keys // height
        order = shard_ids.argsort(stable=True)
        counts = torch.bincount(shard_ids, minlength=len(self.shards)).tolist()
        rows = keys[order] % height
        start = 0
        for weight, count in zip(self.shards, counts, strict=True):
            if count:
                stop = start + count
                values = weight.index_select(0, rows[start:stop])
                out.index_copy_(0, order[start:stop], values)
                start = stop
        return out

    @torch.no_grad()
    def lookup(self, indices: Tensor) -> Tensor:
        """Globally offset [tokens, heads] IDs to [tokens, heads * head_dim] BF16."""
        layout = self.layout
        valid = (
            isinstance(indices, Tensor)
            and indices.ndim == 2
            and indices.shape[1] > 0
            and indices.dtype in (torch.int32, torch.int64)
            and indices.layout == torch.strided
            and indices.device == self.device
        )
        # A bad rank must still participate in the counts exchange. Never route
        # an out-of-range ID to a weight, even if it would fit physical padding.
        ids = indices.reshape(-1).long() if valid else self._ranks.new_empty(0)
        invalid = ((ids < 0) | (ids >= layout.logical_rows)).any() | (not valid)
        error = "expected valid global PLE indices [tokens, heads>0] on every rank"
        height, _ = layout.local_shape
        shard = ids // layout.rows_per_shard
        row = ids % layout.rows_per_shard
        keys = shard * height + row % height
        width = indices.shape[1] * layout.head_dim if valid else 0
        if layout.size == 1:
            if invalid:
                raise ValueError(error)
            return self._local_lookup(keys).view(indices.shape[0], width)

        # Each ID requests column 0..F-1 in that order. The sort groups requests
        # by destination rank, independently of the mesh's physical rank order.
        dest = self._ranks[:, row // height].t().reshape(-1)
        counts = torch.bincount(dest, minlength=layout.size)
        counts.masked_fill_(invalid, -1)
        received = torch.empty_like(counts)
        dist.all_to_all_single(received, counts, group=self.group)
        recv = received.tolist()
        if min(recv) < 0:
            raise ValueError(error)
        send = counts.tolist()
        order = dest.argsort(stable=True)
        requests = keys[order // layout.ple_fsdp_size]
        incoming = keys.new_empty(sum(recv))
        dist.all_to_all_single(incoming, requests, recv, send, group=self.group)
        values = self._local_lookup(incoming)
        returned = values.new_empty((order.numel(), values.shape[1]))
        # Exchange bytes without floating-point reductions, casts or autograd.
        dist.all_to_all_single(
            returned.view(torch.uint8), values.view(torch.uint8), send, recv, group=self.group
        )
        output = torch.empty_like(returned)
        output.index_copy_(0, order, returned)
        return output.view(indices.shape[0], width)
