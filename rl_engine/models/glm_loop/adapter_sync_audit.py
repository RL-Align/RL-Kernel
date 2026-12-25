# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Audit a GLM-5.4 LoRA refresh at the Miles weight-update boundary (RFC #1388, 09).

Capture the actor export in destination shard layout and the resident rollout weights
independently, before and after the update. Gather only the snapshots. Verify while
generation is paused, after cache invalidation and before admitting a new request.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal, NamedTuple, Protocol

import torch

from rl_engine.moe.contract import tensor_sha256

_Side = Literal["actor", "rollout"]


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


def _index(value: int, field: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {field}: {value!r}")


def _fingerprint(name: str, tensor: torch.Tensor, location: str) -> _Weight:
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.layout != torch.strided
        or tensor.is_meta
        or tensor.ndim != 2
        or not tensor.numel()
        or not tensor.is_floating_point()
    ):
        raise ValueError(f"{location}: invalid adapter matrix {name}")
    cpu = tensor.detach().cpu()
    if not torch.isfinite(cpu).all():
        raise ValueError(f"{location}: non-finite {name}")
    return _Weight(name, tuple(cpu.shape), str(cpu.dtype), tensor_sha256(cpu))


class AdapterSyncAudit:
    """Build from row 03's slot records and the recipe's target names per physical layer.

    Use the complete PP1 layout. A target is a local (LoRA A, LoRA B) matrix pair.
    Targets may differ between dense and MoE layers. Do not infer them from a dump.
    """

    def __init__(self, slots: Sequence[_Slot], targets: Mapping[int, Sequence[str]]):
        self.layers = tuple(slot.layer for slot in slots)
        self.first: dict[int, int] = {}
        shared = set()
        for i, slot in enumerate(slots):
            layer = slot.layer
            _index(layer, "layer")
            _index(slot.visit, "visit")
            if slot.visit == 0 and layer not in self.first:
                self.first[layer] = i
            elif slot.visit == 1 and layer in self.first and layer not in shared:
                shared.add(layer)
            else:
                raise ValueError(f"invalid visit at slot {i}, layer {layer}")
        if not shared:
            raise ValueError("missing shared layers")
        if any(type(k) is not int for k in targets) or targets.keys() != self.first.keys():
            raise ValueError("target inventory must cover all physical layers")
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

        Resolve each visit independently. A second view of the same parameter is fine;
        an equal-valued clone has independent storage and would miss in-place updates.
        """
        _index(rank, "rank")
        _index(policy_version, "policy version")
        if len(adapters) != len(self.layers):
            raise ValueError(f"rank {rank}: expected {len(self.layers)} slot bindings")
        weights: list[_Weight] = []
        owners: dict[tuple[torch.device, int], int] = {}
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
                        if (
                            not isinstance(current, torch.Tensor)
                            or current.dtype != original.dtype
                            or not current.is_set_to(original)
                        ):
                            raise ValueError(f"{location}: {target} not shared with slot {first}")
                    continue
                for tensor in pair:
                    name = self.names[len(weights)]
                    weights.append(_fingerprint(name, tensor, location))
                    # Packed shards may share a storage, but distinct layers cannot
                    # start at the same address. Include the device for multi-GPU captures.
                    key = (tensor.device, tensor.data_ptr())
                    owner = owners.setdefault(key, layer)
                    if owner != layer:
                        raise ValueError(f"{location}: {name} also bound to layer {owner}")
                if pair[0].shape[0] != pair[1].shape[1]:
                    raise ValueError(f"{location}: incompatible LoRA rank for {target}")
        cache = None if cached_tokens is None else tuple(cached_tokens)
        return AdapterShard(side, rank, policy_version, self.layers, tuple(weights), cache)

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
            for weight in shard.weights:
                if not isinstance(weight.sha256, str) or not re.fullmatch(
                    "[0-9a-f]{64}", weight.sha256
                ):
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

            for prev, current in zip(before[rank].weights, after[rank].weights, strict=True):
                if (prev.shape, prev.dtype) != (current.shape, current.dtype):
                    raise ValueError(f"rank {rank}: adapter layout changed for {prev.name}")
                changed |= prev.sha256 != current.sha256

            cache = new[rank].cached_tokens
            if cache is None or len(cache) != len(self.layers):
                raise ValueError(f"rank {rank}: missing post-sync KV occupancy")
            for slot, count in enumerate(cache):
                if type(count) is not int or count != 0:
                    raise ValueError(f"rank {rank}, slot {slot}: expected empty KV, got {count!r}")
        if not changed:
            raise ValueError("policy version advanced without an adapter weight change")
