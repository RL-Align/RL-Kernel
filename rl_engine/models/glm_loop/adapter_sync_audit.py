# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Audit a GLM-5.4 LoRA refresh at the Miles weight-update boundary (RFC #1388, 09).

Capture the actor export in destination shard layout and the resident rollout weights
independently, before and after the update. Gather only the snapshots. Verify while
generation is paused, after cache invalidation and before admitting a new request.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from heapq import merge
from itertools import pairwise
from typing import Literal, NamedTuple, Protocol

import torch

from rl_engine.moe.contract import tensor_sha256

_Side = Literal["actor", "rollout"]
_DTYPES = ("torch.bfloat16", "torch.float16", "torch.float32", "torch.float64")
# Physical layer count -> loop region in the released and reduced PP1 recipes.
_CORES = {78: range(26, 54), 15: range(7, 11)}


class _Slot(Protocol):
    # Structural subset of row 03's SlotRecord.
    @property
    def layer(self) -> int: ...

    @property
    def visit(self) -> int: ...


class _Weight(NamedTuple):
    name: str
    shape: tuple[int, ...]
    dtype: str
    sha256: str


class AdapterShard(NamedTuple):
    """Small, immutable evidence from one destination rank. Never holds live tensors."""

    side: _Side
    rank: int
    policy_version: int
    layers: tuple[int, ...]
    weights: tuple[_Weight, ...]
    cached_tokens: tuple[int, ...] | None
    effective_sha256: str | None


def _index(value: int, field: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {field}: {value!r}")


def _shared_binding(side: _Side, current: torch.Tensor, original: torch.Tensor) -> bool:
    if side == "actor":
        return isinstance(current, torch.nn.Parameter) and current is original
    return (
        isinstance(current, torch.Tensor)
        and current.dtype == original.dtype
        and current.is_set_to(original)
    )


def _valid_digest(value: str | None) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _fingerprint(name: str, tensor: torch.Tensor, location: str) -> _Weight:
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.layout != torch.strided
        or tensor.is_meta
        or tensor.ndim != 2
        or not tensor.numel()
        or str(tensor.dtype) not in _DTYPES
    ):
        raise ValueError(f"{location}: invalid adapter matrix {name}")
    cpu = tensor.detach().cpu()
    if not torch.isfinite(cpu).all():
        raise ValueError(f"{location}: non-finite {name}")
    return _Weight(name, tuple(cpu.shape), str(cpu.dtype), tensor_sha256(cpu))


_Span = tuple[int, int, str]


def _byte_ranges(tensor: torch.Tensor, name: str) -> Iterable[_Span]:
    """Half-open byte ranges of a matrix. Skip gaps in packed or transposed views."""
    start = tensor.data_ptr()
    size = tensor.element_size()
    if tensor.is_contiguous() or tensor.T.is_contiguous():
        yield start, start + size * tensor.numel(), name
        return
    if tensor.stride(0) < tensor.stride(1):
        tensor = tensor.T
    rows, cols = tensor.shape
    outer, inner = tensor.stride()
    if outer == 0 or inner == 0:
        raise ValueError(f"broadcast adapter matrix {name}")
    starts = range(start, start + size * outer * rows, size * outer)
    if inner == 1:
        for row in starts:
            yield row, row + size * cols, name
    else:
        # Interleaved columns need an exact check. Stream sorted addresses rather
        # than holding one Python tuple per element of every adapter in the model.
        lines = (range(row, row + size * inner * cols, size * inner) for row in starts)
        for cell in merge(*lines):
            yield cell, cell + size, name


def _effective_digest(pairs: Iterable[tuple[torch.Tensor, torch.Tensor]]) -> str:
    """Hash the actor's B @ A at fixed LoRA scale, in bounded CPU FP64 row tiles.

    The recipe holds alpha/rank fixed. Factor rescaling can change both raw hashes
    without changing the applied update. Canonicalize signed zeros before hashing.
    """
    digest = hashlib.sha256()
    for a, b in pairs:
        left = b.detach().to(device="cpu", dtype=torch.float64)
        right = a.detach().to(device="cpu", dtype=torch.float64)
        rows = max(1, (1 << 18) // right.shape[1])  # ~2 MiB of product per tile
        for block in left.split(rows):
            product = block @ right
            if not torch.isfinite(product).all():
                raise ValueError("non-finite effective adapter")
            product.masked_fill_(product == 0, 0.0)
            digest.update(memoryview(product.numpy()))
    return digest.hexdigest()


class AdapterSyncAudit:
    """Build from row 03's slot records and the recipe's target names per physical layer.

    Use the complete PP1 layout. A target is a local (LoRA A, LoRA B) matrix pair.
    Targets may differ between dense and MoE layers. Do not infer them from a dump.
    For other fixtures pass core_layers from the prelude length and loop length.
    """

    def __init__(
        self,
        slots: Sequence[_Slot],
        targets: Mapping[int, Sequence[str]],
        *,
        core_layers: range | None = None,
    ):
        # Derive coverage from the recipe, never from the visits present in the trace.
        n = len(targets)
        if any(type(k) is not int for k in targets) or targets.keys() != set(range(n)):
            raise ValueError("target inventory must cover all physical layers")
        core = _CORES.get(n, core_layers)
        if core_layers is not None and core_layers != core:
            raise ValueError("loop region disagrees with the PP1 recipe")
        if not isinstance(core, range) or core.step != 1 or not 0 <= core.start < core.stop <= n:
            raise ValueError("provide the loop region from the model configuration")
        self.layers = (*range(core.stop), *core, *range(core.stop, n))
        if len(slots) != len(self.layers):
            raise ValueError(f"expected {len(self.layers)} execution slots, got {len(slots)}")
        self.first: dict[int, int] = {}
        for i, (slot, layer) in enumerate(zip(slots, self.layers, strict=True)):
            _index(slot.layer, "layer")
            _index(slot.visit, "visit")
            if slot.layer != layer or slot.visit != int(layer in self.first):
                raise ValueError(f"invalid layer or visit at slot {i}")
            self.first.setdefault(layer, i)
        self.targets = {}
        for layer, names in targets.items():
            if (
                not names
                or isinstance(names, str)
                or any(not isinstance(n, str) or not n.strip() for n in names)
                or len(set(names)) != len(names)
            ):
                raise ValueError(f"invalid targets for layer {layer}")
            self.targets[layer] = tuple(sorted(names))
        self.names = tuple(
            f"layers.{layer}.{target}.lora_{factor}"
            for layer in self.first
            for target in self.targets[layer]
            for factor in ("A", "B")
        )

    def capture(
        self,
        adapters: Sequence[Mapping[str, tuple[torch.Tensor, torch.Tensor]]],
        *,
        side: _Side,
        rank: int,
        policy_version: int,
        cached_tokens: Sequence[int] | None = None,
    ) -> AdapterShard:
        """Read live per-slot bindings before copying. Pass KV occupancy on post-sync rollout.

        Resolve both visits independently. Pass the actor's live nn.Parameter objects
        for the loop. Detached exports cannot prove shared parameter identity. On
        rollout an equivalent view of the installed storage is sufficient.
        """
        if side not in ("actor", "rollout"):
            raise ValueError(f"invalid side: {side!r}")
        _index(rank, "rank")
        _index(policy_version, "policy version")
        if len(adapters) != len(self.layers):
            raise ValueError(f"rank {rank}: expected {len(self.layers)} slot bindings")
        weights: list[_Weight] = []
        pairs = []
        regions: dict[torch.device, list[Iterable[_Span]]] = {}
        for slot, (layer, bindings) in enumerate(zip(self.layers, adapters, strict=True)):
            location = f"rank {rank}, slot {slot}, layer {layer}"
            if not isinstance(bindings, Mapping) or bindings.keys() != set(self.targets[layer]):
                raise ValueError(f"{location}: adapter target mismatch")
            first = self.first[layer]
            for target in self.targets[layer]:
                pair = bindings[target]
                if not isinstance(pair, tuple) or len(pair) != 2:
                    raise ValueError(f"{location}: missing LoRA pair for {target}")
                if slot != first:
                    for current, original in zip(pair, adapters[first][target], strict=True):
                        if not _shared_binding(side, current, original):
                            raise ValueError(f"{location}: {target} not shared with slot {first}")
                    continue
                for tensor in pair:
                    name = self.names[len(weights)]
                    weights.append(_fingerprint(name, tensor, location))
                    regions.setdefault(tensor.device, []).append(_byte_ranges(tensor, name))
                if pair[0].shape[0] != pair[1].shape[1]:
                    raise ValueError(f"{location}: incompatible LoRA rank for {target}")
                pairs.append(pair)
        for spans in regions.values():
            for prev, cur in pairwise(merge(*spans)):
                if cur[0] < prev[1]:
                    raise ValueError(f"rank {rank}: {cur[2]} overlaps {prev[2]}")
        effective = _effective_digest(pairs) if side == "actor" else None
        cache = None if cached_tokens is None else tuple(cached_tokens)
        return AdapterShard(
            side, rank, policy_version, self.layers, tuple(weights), cache, effective
        )

    def _by_rank(
        self, shards: Iterable[AdapterShard], world_size: int, side: _Side, when: str
    ) -> dict[int, AdapterShard]:
        phase = f"{side} {when}"
        result = {}
        for shard in shards:
            rank = shard.rank
            _index(rank, "rank")
            _index(shard.policy_version, "policy version")
            if rank >= world_size or rank in result:
                raise ValueError(f"{phase}: unexpected or duplicate rank {rank}")
            if (
                shard.side != side
                or shard.layers != self.layers
                or any(type(layer) is not int for layer in shard.layers)
            ):
                raise ValueError(f"{phase}, rank {rank}: wrong source or slot map")
            if tuple(w.name for w in shard.weights) != self.names:
                raise ValueError(f"{phase}, rank {rank}: incomplete adapter inventory")
            if side == "actor" and not _valid_digest(shard.effective_sha256):
                raise ValueError(f"{phase}, rank {rank}: invalid effective adapter checksum")
            for i, weight in enumerate(shard.weights):
                if (
                    not isinstance(weight.dtype, str)
                    or weight.dtype not in _DTYPES
                    or not isinstance(weight.shape, tuple)
                    or len(weight.shape) != 2
                    or any(type(dim) is not int or dim <= 0 for dim in weight.shape)
                    or (i % 2 == 1 and weight.shape[1] != shard.weights[i - 1].shape[0])
                ):
                    raise ValueError(
                        f"{phase}, rank {rank}: invalid adapter metadata for {weight.name}"
                    )
                if not _valid_digest(weight.sha256):
                    raise ValueError(f"{phase}, rank {rank}: invalid checksum for {weight.name}")
            result[rank] = shard
        if len(result) != world_size:
            raise ValueError(
                f"{phase}: missing ranks {sorted(set(range(world_size)) - result.keys())}"
            )
        return result

    def verify(
        self,
        *,
        world_size: int,
        actor_before: Iterable[AdapterShard],
        rollout_before: Iterable[AdapterShard],
        actor_after: Iterable[AdapterShard],
        rollout_after: Iterable[AdapterShard],
    ) -> None:
        """Raise ValueError on the first mismatch. Unchanged individual shards are legal."""
        _index(world_size, "world size")
        if not world_size:
            raise ValueError("empty rank group")
        before = self._by_rank(actor_before, world_size, "actor", "before")
        old = self._by_rank(rollout_before, world_size, "rollout", "before")
        after = self._by_rank(actor_after, world_size, "actor", "after")
        new = self._by_rank(rollout_after, world_size, "rollout", "after")
        v0, v1 = before[0].policy_version, after[0].policy_version
        if v1 <= v0:
            raise ValueError(f"policy version did not advance: {v0} -> {v1}")

        changed = False
        for rank in range(world_size):
            for phase, expected, actual, version in (
                ("before", before[rank], old[rank], v0),
                ("after", after[rank], new[rank], v1),
            ):
                if expected.policy_version != version or actual.policy_version != version:
                    raise ValueError(f"{phase}, rank {rank}: expected policy version {version}")
                for i, (want, got) in enumerate(zip(expected.weights, actual.weights, strict=True)):
                    if want != got:
                        stale = phase == "after" and got == old[rank].weights[i]
                        reason = "stale shard" if stale else "adapter mismatch"
                        raise ValueError(f"{phase}, rank {rank}: {reason} for {want.name}")

            raw_changed = False
            for prev, current in zip(before[rank].weights, after[rank].weights, strict=True):
                if (prev.shape, prev.dtype) != (current.shape, current.dtype):
                    raise ValueError(f"rank {rank}: adapter layout changed for {prev.name}")
                raw_changed |= prev.sha256 != current.sha256
            changed |= raw_changed and before[rank].effective_sha256 != after[rank].effective_sha256

            cache = new[rank].cached_tokens
            if cache is None or len(cache) != len(self.layers):
                raise ValueError(f"rank {rank}: missing post-sync KV occupancy")
            for slot, count in enumerate(cache):
                if type(count) is not int or count != 0:
                    raise ValueError(f"rank {rank}, slot {slot}: expected empty KV, got {count!r}")
        if not changed:
            raise ValueError("policy version advanced without an effective adapter weight change")
