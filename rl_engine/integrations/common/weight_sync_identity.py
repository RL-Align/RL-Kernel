# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict, transport-independent identity for logical weights and unmerged adapters."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast

import torch
import torch.distributed as dist

from rl_engine.integrations.common.weights import (
    WEIGHT_SYNC_IDENTITY_KEY,
    WeightConsumer,
    WeightInstallAdapter,
    WeightLayout,
    WeightManifestValidationError,
    WeightPublisher,
    WeightUpdateManifest,
    WeightUpdateRejectedError,
)
from rl_engine.utils.logger import logger

_TP_SIZES = (1, 2, 4, 8)
_HEX = frozenset("0123456789abcdef")


def tensor_logical_bytes_view(tensor: torch.Tensor) -> memoryview:
    """View exactly the logical elements in contiguous CPU order."""
    flat = tensor.detach().cpu().contiguous().reshape(-1)
    return flat.view(torch.uint8).numpy().data


def tensor_logical_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor_logical_bytes_view(tensor)).hexdigest()


def _json_hash(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _is_digest(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX


def _check_tp(tp: int) -> None:
    if type(tp) is not int or tp not in _TP_SIZES:
        raise WeightManifestValidationError(f"unsupported tensor parallel size {tp!r}")


@dataclass(frozen=True)
class ShardSpec:
    """Logical shape, dtype and physical TP placement for one tensor."""

    shape: tuple[int, ...]
    kind: Literal["replicated", "column", "row", "vocab_parallel", "kv_replicated"]
    dtype: torch.dtype = torch.bfloat16
    padded_vocab: int | None = None
    num_kv_heads: int | None = None

    @property
    def dim(self) -> int:
        return 1 if self.kind == "row" else 0

    def parts(self, tp: int) -> int:
        """Number of distinct logical shards (before replication)."""
        _check_tp(tp)
        if self.kind == "replicated":
            return 1
        if self.kind == "kv_replicated":
            heads = self.num_kv_heads
            if not heads or self.shape[0] % heads or max(tp, heads) % min(tp, heads):
                raise WeightManifestValidationError(f"cannot place {heads} KV heads at TP{tp}")
            return min(tp, heads)
        return tp

    def local_shape(self, tp: int) -> tuple[int, ...]:
        parts = self.parts(tp)
        if self.kind == "replicated":
            return self.shape
        shape = list(self.shape)
        if self.kind == "vocab_parallel":
            if self.padded_vocab is None or self.padded_vocab < shape[0]:
                raise WeightManifestValidationError("invalid padded vocabulary size")
            shape[0] = self.padded_vocab
        if shape[self.dim] % parts:
            raise WeightManifestValidationError(f"{self.shape} cannot be split for TP{tp}")
        shape[self.dim] //= parts
        return tuple(shape)

    def check(
        self, name: str, tensor: torch.Tensor, rank: int, tp: int, *, trainer: bool = False
    ) -> None:
        shape = self.local_shape(tp)
        if trainer and tp == 1 and self.kind == "vocab_parallel" and tensor.shape == self.shape:
            shape = self.shape
        if tensor.shape != shape or tensor.dtype != self.dtype:
            raise WeightManifestValidationError(
                f"rank {rank} tensor {name}: expected {shape} {self.dtype}, "
                f"got {tuple(tensor.shape)} {tensor.dtype}"
            )
        if self.kind == "vocab_parallel":
            real_rows = max(0, min(shape[0], self.shape[0] - rank * shape[0]))
            if real_rows < shape[0] and any(tensor_logical_bytes_view(tensor[real_rows:])):
                raise WeightManifestValidationError(f"non-zero vocabulary padding in {name}")

    def shard(self, logical: torch.Tensor, rank: int, tp: int) -> torch.Tensor:
        """Take a target shard from one unpadded logical tensor."""
        shape = self.local_shape(tp)
        if self.kind == "replicated":
            return logical
        part = rank // (tp // self.parts(tp))
        size = shape[self.dim]
        start = part * size
        if self.kind != "vocab_parallel" or start + size <= logical.shape[0]:
            return logical.narrow(self.dim, start, size)
        result = logical.new_zeros(shape)
        rows = logical[start : start + size]
        result[: len(rows)].copy_(rows)
        return result


@dataclass(frozen=True)
class WeightSyncPolicy:
    """Schema and optional model-specific guards and trust provenance."""

    shard_specs: Mapping[str, ShardSpec]
    canonical_tp: int
    name_guard: Callable[[Sequence[str]], None] | None = None
    tensor_guard: Callable[[str, torch.Tensor], None] | None = None
    workload_id: str | None = None
    final_norm_source: str = "verified_exact"
    final_norm_shard_sha256: str | None = None

    def check_names(self, names: Sequence[str], specs: Mapping[str, Any]) -> None:
        if self.name_guard is not None:
            self.name_guard(names)
        missing = sorted(set(specs) - set(names))
        extra = sorted(set(names) - set(specs))
        if missing or extra:
            raise WeightManifestValidationError(f"weight schema mismatch: {missing=} {extra=}")

    def specs(
        self, mode: str, adapters: Sequence[Mapping[str, Any]], *, merged_lora: bool = False
    ) -> tuple[dict[str, ShardSpec], list[dict[str, Any]]]:
        return _with_lora(self.shard_specs, mode, adapters, merged_lora=merged_lora)


def _with_lora(
    base: Mapping[str, ShardSpec],
    mode: str,
    adapters: Sequence[Mapping[str, Any]],
    *,
    merged_lora: bool,
) -> tuple[dict[str, ShardSpec], list[dict[str, Any]]]:
    if merged_lora or mode not in ("none", "unmerged"):
        raise WeightUpdateRejectedError(f"unsupported LoRA mode {mode!r} or merged weights")
    if not isinstance(adapters, (tuple, list)) or bool(adapters) != (mode == "unmerged"):
        raise WeightManifestValidationError("LoRA mode and adapter metadata disagree")

    specs = dict(base)
    canonical = {}
    for adapter in adapters:
        if not isinstance(adapter, Mapping) or set(adapter) != {
            "target",
            "rank",
            "alpha_ieee754_le_hex",
        }:
            raise WeightManifestValidationError("invalid LoRA adapter metadata")
        target, rank, alpha = (adapter[k] for k in ("target", "rank", "alpha_ieee754_le_hex"))
        if not isinstance(target, str) or target in canonical or type(rank) is not int or rank < 1:
            raise WeightManifestValidationError("invalid or duplicate LoRA target/rank")
        if not isinstance(alpha, str) or len(alpha) != 16 or not set(alpha) <= _HEX:
            raise WeightManifestValidationError("LoRA alpha must be little-endian float64 hex")
        if not math.isfinite(struct.unpack("<d", bytes.fromhex(alpha))[0]):
            raise WeightManifestValidationError("LoRA alpha must be finite")
        spec = base.get(f"{target}.weight")
        if spec is None or len(spec.shape) != 2 or spec.kind == "vocab_parallel":
            raise WeightManifestValidationError(f"unsupported LoRA target {target!r}")
        out_features, in_features = spec.shape
        specs[f"{target}.lora_A.weight"] = ShardSpec(
            (rank, in_features), "row" if spec.kind == "row" else "replicated", spec.dtype
        )
        specs[f"{target}.lora_B.weight"] = ShardSpec(
            (out_features, rank),
            spec.kind if spec.kind in ("column", "kv_replicated") else "replicated",
            spec.dtype,
            num_kv_heads=spec.num_kv_heads,
        )
        canonical[target] = dict(adapter)
    return specs, [canonical[target] for target in sorted(canonical)]


@dataclass(frozen=True)
class WeightSyncHashes:
    base_weight_hash: str
    lora_weight_hash: str | None
    weight_sync_hash: str


def _hashes(
    records: list[dict[str, Any]],
    base: Mapping[str, ShardSpec],
    mode: str,
    adapters: list[dict[str, Any]],
) -> WeightSyncHashes:
    base_hash = _json_hash([record for record in records if record["name"] in base])
    lora_hash = None
    if mode == "unmerged":
        lora_hash = _json_hash(
            {
                "tensors": [record for record in records if record["name"] not in base],
                "adapters": adapters,
            }
        )
    return WeightSyncHashes(
        base_hash,
        lora_hash,
        _json_hash(
            {
                "version": "weight-sync-identity-v1",
                "base_weight_hash": base_hash,
                "lora_mode": mode,
                "lora_weight_hash": lora_hash,
            }
        ),
    )


def _replica_ranks(spec: ShardSpec, tp: int) -> range:
    return range(0, tp, tp // spec.parts(tp))


def _check_replicas(name: str, digests: Sequence[str], unique: range) -> None:
    for first in unique:
        if any(digest != digests[first] for digest in digests[first : first + unique.step]):
            raise WeightManifestValidationError(
                f"replica digest mismatch for {name} at rank {first}"
            )


def _logical_parts(spec: ShardSpec, tensors: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    if spec.kind != "vocab_parallel":
        return list(tensors)
    rows = tensors[0].shape[0]
    return [tensor[: max(0, spec.shape[0] - rank * rows)] for rank, tensor in enumerate(tensors)]


def _record(name: str, spec: ShardSpec, digest: str) -> dict[str, Any]:
    return {
        "name": name,
        "dtype": str(spec.dtype).removeprefix("torch."),
        "shape": list(spec.shape),
        "sha256": digest,
    }


def _sharded_digest(spec: ShardSpec, unique: Sequence[torch.Tensor]) -> str:
    views = [tensor_logical_bytes_view(t) for t in _logical_parts(spec, unique)]
    digest = hashlib.sha256()
    if spec.kind == "row":
        rows = spec.shape[0]
        if rows:
            for row in range(rows):
                for view in views:
                    step = len(view) // rows
                    digest.update(view[row * step : (row + 1) * step])
    else:
        for view in views:
            digest.update(view)
    return digest.hexdigest()


def _check_tensor(
    policy: WeightSyncPolicy,
    name: str,
    spec: ShardSpec,
    tensor: torch.Tensor,
    rank: int,
    tp: int,
    *,
    trainer: bool,
) -> None:
    spec.check(name, tensor, rank, tp, trainer=trainer)
    if policy.tensor_guard is not None:
        policy.tensor_guard(name, tensor)


def _local_parts(
    policy: WeightSyncPolicy,
    name: str,
    spec: ShardSpec,
    ranks: Mapping[int, Mapping[str, torch.Tensor]],
) -> tuple[list[torch.Tensor], str]:
    tp = len(ranks)
    tensors = [ranks[rank][name] for rank in range(tp)]
    for rank, tensor in enumerate(tensors):
        _check_tensor(policy, name, spec, tensor, rank, tp, trainer=True)
    unique = _replica_ranks(spec, tp)
    parts = [tensors[rank].detach().cpu() for rank in unique]
    if spec.kind in ("replicated", "kv_replicated"):
        digests = [tensor_logical_sha256(tensor) for tensor in tensors]
        _check_replicas(name, digests, unique)
        if spec.kind == "replicated":
            return parts, digests[0]
    return parts, _sharded_digest(spec, parts)


def _check_local_ranks(
    policy: WeightSyncPolicy,
    specs: Mapping[str, ShardSpec],
    ranks: Mapping[int, Mapping[str, torch.Tensor]],
) -> None:
    _check_tp(len(ranks))
    if set(ranks) != set(range(len(ranks))):
        raise WeightManifestValidationError("missing or invalid trainer ranks")
    for tensors in ranks.values():
        policy.check_names(tuple(tensors), specs)


def _local_records(
    policy: WeightSyncPolicy,
    specs: Mapping[str, ShardSpec],
    ranks: Mapping[int, Mapping[str, torch.Tensor]],
) -> list[dict[str, Any]]:
    _check_local_ranks(policy, specs, ranks)
    return [
        _record(name, spec, _local_parts(policy, name, spec, ranks)[1])
        for name, spec in sorted(specs.items())
    ]


def logical_weight_hashes(
    policy: WeightSyncPolicy,
    ranks: Mapping[int, Mapping[str, torch.Tensor]],
    *,
    lora_mode: str = "none",
    lora_adapters: Sequence[Mapping[str, Any]] = (),
    merged_lora: bool = False,
) -> WeightSyncHashes:
    specs, adapters = policy.specs(lora_mode, lora_adapters, merged_lora=merged_lora)
    return _hashes(_local_records(policy, specs, ranks), policy.shard_specs, lora_mode, adapters)


class _RankGroup:
    """A rank-ordered Gloo group. Only its leader receives raw tensor shards."""

    def __init__(self, group: dist.ProcessGroup | None, *, tp: int | None = None):
        self.group = group
        if group is None and (tp == 1 or not dist.is_initialized()):
            self.rank, self.size = 0, 1
        else:
            if dist.get_backend(group) != "gloo":
                raise WeightUpdateRejectedError("weight sync requires a Gloo process group")
            self.rank, self.size = dist.get_rank(group), dist.get_world_size(group)
            if self.rank < 0:
                raise WeightUpdateRejectedError("worker is not in the weight-sync process group")
        # Point-to-point calls take global ranks: torch 2.4 has no group_src/group_dst.
        self.global_ranks = [self._global_rank(rank) for rank in range(self.size)]

    def _global_rank(self, rank: int) -> int:
        if self.size == 1 or self.group is None or self.group is dist.GroupMember.WORLD:
            return rank
        return dist.get_global_rank(self.group, rank)

    def reports(self, value: Any) -> list[Any]:
        if self.size == 1:
            return [value]
        reports = [None] * self.size
        try:
            dist.all_gather_object(reports, value, group=self.group)
        except RuntimeError as exc:
            raise WeightUpdateRejectedError(f"weight-sync rank reports failed: {exc}") from exc
        return reports

    @contextmanager
    def phase(self, name: str):
        """Report rank-local failures before any rank can advance to the next phase."""
        error = None
        try:
            yield
        except Exception as exc:
            error = exc
        failures = self.reports(None if error is None else f"{type(error).__name__}: {error}")
        if any(failures):
            if self.size == 1 and error is not None:
                raise error
            reason = "; ".join(f"rank {rank}: {e}" for rank, e in enumerate(failures) if e)
            raise WeightUpdateRejectedError(f"{name} failed ({reason})") from error

    def gather(self, tensor: torch.Tensor | None, unique: range) -> list[torch.Tensor]:
        parts = []
        with self.phase("prepare tensor gather"):
            if self.rank == 0:
                assert tensor is not None
                parts = [tensor if rank == 0 else torch.empty_like(tensor) for rank in unique]
        if self.rank == 0:
            for rank, part in zip(unique, parts, strict=True):
                if rank != 0 and part.numel():
                    raw = part.reshape(-1).view(torch.uint8)
                    dist.recv(raw, src=self.global_ranks[rank], group=self.group)
        elif self.rank in unique:
            assert tensor is not None
            if tensor.numel():
                raw = tensor.reshape(-1).view(torch.uint8)
                dist.send(raw, dst=self.global_ranks[0], group=self.group)
        return parts


def _distributed_tensor(
    group: _RankGroup,
    policy: WeightSyncPolicy,
    name: str,
    spec: ShardSpec,
    tensor: torch.Tensor,
    *,
    trainer: bool,
    hash_only: bool,
) -> tuple[list[torch.Tensor], str | None]:
    unique = _replica_ranks(spec, group.size)
    compare = spec.kind in ("replicated", "kv_replicated")
    cpu, digest = None, None
    with group.phase(f"read tensor {name}"):
        _check_tensor(policy, name, spec, tensor, group.rank, group.size, trainer=trainer)
        if compare or group.rank in unique:
            cpu = tensor.detach().cpu().contiguous()
        assert cpu is not None
        digest = tensor_logical_sha256(cpu)
    digests = group.reports(digest)
    if compare:
        _check_replicas(name, digests, unique)
    if spec.kind == "replicated":
        assert cpu is not None
        return [cpu] if group.rank == 0 and not hash_only else [], digest
    parts = group.gather(cpu, unique)
    digest = None
    with group.phase(f"hash tensor {name}"):
        if group.rank == 0:
            for rank, part in zip(unique, parts, strict=True):
                if tensor_logical_sha256(part) != digests[rank]:
                    raise WeightManifestValidationError(
                        f"rank {rank} tensor {name} gather mismatch"
                    )
            digest = _sharded_digest(spec, parts)
    return parts, digest


def _distributed_records(
    group: _RankGroup,
    policy: WeightSyncPolicy,
    specs: Mapping[str, ShardSpec],
    tensors: Mapping[str, torch.Tensor],
    *,
    trainer: bool,
) -> list[dict[str, Any]]:
    records = []
    for name, spec in sorted(specs.items()):
        _, digest = _distributed_tensor(
            group,
            policy,
            name,
            spec,
            tensors[name],
            trainer=trainer,
            hash_only=True,
        )
        if group.rank == 0:
            assert digest is not None
            records.append(_record(name, spec, digest))
    return records


def _check_base(
    hashes: WeightSyncHashes,
    mode: str,
    pinned: str | None,
    expect_frozen: bool,
) -> None:
    if mode == "unmerged" and expect_frozen and hashes.base_weight_hash != pinned:
        raise WeightUpdateRejectedError(
            "unmerged LoRA requires the verified pinned base weight hash"
        )


class _ShardBundle(torch.nn.Module):
    def __init__(self, tensors: Mapping[str, torch.Tensor]):
        super().__init__()
        self.tensors = tensors

    def state_dict(self, *args, **kwargs):
        return self.tensors


class CrossTPWeightSyncCoordinator:
    """Publish one #60 handle per target rank, with a shared logical identity.

    Publication reads each trainer tensor once: it gathers one logical tensor,
    hashes it, and cuts every rollout rank's shard from those same bytes
    before moving to the next tensor. The bridge accepts a complete
    per-consumer state dict, so the group leader holds all target bundles
    (one logical copy of the model, on the target devices) until each is
    published. The published identity therefore covers exactly the bytes
    handed to the bridges.
    """

    def __init__(
        self,
        policy: WeightSyncPolicy,
        *,
        pinned_base_weight_hash: str | None = None,
        expect_frozen_base: bool = True,
    ):
        self.policy = policy
        if pinned_base_weight_hash is not None and not _is_digest(pinned_base_weight_hash):
            raise WeightManifestValidationError("invalid pinned base weight hash")
        self.pinned_base_weight_hash = pinned_base_weight_hash
        self.expect_frozen_base = expect_frozen_base

    def publish(
        self,
        trainer_shards: Mapping[int, Mapping[str, torch.Tensor]],
        publishers: Mapping[int, WeightPublisher],
        *,
        weight_version: int,
        rollout_tp: int,
        lora_mode: str = "none",
        lora_adapters: Sequence[Mapping[str, Any]] = (),
        merged_lora: bool = False,
        target_devices: Mapping[int, torch.device | str] | None = None,
    ) -> dict[int, WeightUpdateManifest]:
        specs, adapters = self.policy.specs(lora_mode, lora_adapters, merged_lora=merged_lora)
        _check_local_ranks(self.policy, specs, trainer_shards)
        return self._publish(
            specs,
            lambda name, spec: _local_parts(self.policy, name, spec, trainer_shards),
            publishers,
            _RankGroup(None, tp=1),
            trainer_tp=len(trainer_shards),
            rollout_tp=rollout_tp,
            weight_version=weight_version,
            mode=lora_mode,
            adapters=adapters,
            target_devices=target_devices,
        )

    def publish_distributed(
        self,
        local_shards: Mapping[str, torch.Tensor],
        publishers: Mapping[int, WeightPublisher] | None,
        *,
        weight_version: int,
        rollout_tp: int,
        group: dist.ProcessGroup | None = None,
        lora_mode: str = "none",
        lora_adapters: Sequence[Mapping[str, Any]] = (),
        merged_lora: bool = False,
        target_devices: Mapping[int, torch.device | str] | None = None,
    ) -> dict[int, WeightUpdateManifest]:
        """Publish collectively, returning transport handles on trainer group rank zero."""
        ranks = _RankGroup(group)
        with ranks.phase("validate trainer schema"):
            _check_tp(ranks.size)
            specs, adapters = self.policy.specs(lora_mode, lora_adapters, merged_lora=merged_lora)
            self.policy.check_names(tuple(local_shards), specs)
        reports = ranks.reports((weight_version, rollout_tp, lora_mode, adapters, specs))
        if any(report != reports[0] for report in reports):
            raise WeightUpdateRejectedError("trainer ranks disagree on weight sync metadata")
        return self._publish(
            specs,
            lambda name, spec: _distributed_tensor(
                ranks,
                self.policy,
                name,
                spec,
                local_shards[name],
                trainer=True,
                hash_only=False,
            ),
            publishers,
            ranks,
            trainer_tp=ranks.size,
            rollout_tp=rollout_tp,
            weight_version=weight_version,
            mode=lora_mode,
            adapters=adapters,
            target_devices=target_devices,
        )

    def _publish(
        self,
        specs,
        read_parts,
        publishers,
        ranks,
        *,
        trainer_tp,
        rollout_tp,
        weight_version,
        mode,
        adapters,
        target_devices,
    ) -> dict[int, WeightUpdateManifest]:
        leader = ranks.rank == 0
        with ranks.phase("prepare weight publication"):
            _check_tp(rollout_tp)
            _check_tp(self.policy.canonical_tp)
            if type(weight_version) is not int or weight_version < 0:
                raise WeightManifestValidationError("invalid weight version")
            for spec in specs.values():
                spec.local_shape(rollout_tp)
            if leader and (publishers is None or set(publishers) != set(range(rollout_tp))):
                raise WeightManifestValidationError("one publisher is required per rollout rank")

        # One pass over the trainer weights: gather, hash and cut every target shard.
        records = []
        bundles: dict[int, dict[str, torch.Tensor]] = (
            {target: {} for target in range(rollout_tp)} if leader else {}
        )
        devices = target_devices or {}
        for name, spec in sorted(specs.items()):
            parts, digest = read_parts(name, spec)
            with ranks.phase(f"reshard tensor {name}"):
                if leader:
                    records.append(_record(name, spec, digest))
                    logical = _logical_tensor(name, spec, parts)
                    for target, bundle in bundles.items():
                        bundle[name] = spec.shard(logical, target, rollout_tp).to(
                            device=devices.get(target, "cpu"),
                            copy=True,
                            memory_format=torch.contiguous_format,
                        )
                    del logical
            del parts

        with ranks.phase("check logical weight identity"):
            if leader:
                hashes = _hashes(records, self.policy.shard_specs, mode, adapters)
                _check_base(hashes, mode, self.pinned_base_weight_hash, self.expect_frozen_base)
                logical_sync_id = str(uuid.uuid4())

        manifests = {}
        try:
            for target in range(rollout_tp):
                with ranks.phase(f"publish for rollout rank {target}"):
                    if leader:
                        manifests[target] = publishers[target].publish(
                            _ShardBundle(bundles.pop(target)),
                            weight_version=weight_version,
                            metadata={
                                WEIGHT_SYNC_IDENTITY_KEY: {
                                    "logical_sync_id": logical_sync_id,
                                    "weight_version": weight_version,
                                    "trainer_tp": trainer_tp,
                                    "rollout_tp": rollout_tp,
                                    "target_tp_rank": target,
                                    "canonical_tp": self.policy.canonical_tp,
                                    "lora_mode": mode,
                                    "lora_adapters": adapters,
                                    "expected_base_weight_hash": hashes.base_weight_hash,
                                    "expected_lora_weight_hash": hashes.lora_weight_hash,
                                    "expected_weight_sync_hash": hashes.weight_sync_hash,
                                    "final_norm_source": self.policy.final_norm_source,
                                },
                                "layout": WeightLayout(
                                    kind="tp-sharded",
                                    world_size=rollout_tp,
                                    rank=target,
                                    tensor_parallel_size=rollout_tp,
                                ).to_metadata(),
                                "workload_id": self.policy.workload_id,
                                "final_norm_shard_sha256": self.policy.final_norm_shard_sha256,
                            },
                        )
        except Exception:
            bundles.clear()
            for target, manifest in manifests.items():
                _retract(publishers[target], manifest.update_id)
            raise
        if leader and mode == "none" and self.pinned_base_weight_hash is None:
            self.pinned_base_weight_hash = hashes.base_weight_hash
        return manifests


def _logical_tensor(name: str, spec: ShardSpec, parts: Sequence[torch.Tensor]) -> torch.Tensor:
    parts = _logical_parts(spec, parts)
    logical = parts[0] if len(parts) == 1 else torch.cat(parts, dim=spec.dim)
    if logical.shape != spec.shape:
        raise WeightManifestValidationError(f"incomplete logical tensor {name}")
    return logical


def _retract(publisher: WeightPublisher, update_id: str) -> None:
    """Withdraw an undelivered handle so the same logical update can be retried."""
    try:
        retract = getattr(publisher, "retract_publication", None)
        if callable(retract):
            retract(update_id)
        else:
            publisher.release(update_id)
    except Exception:
        logger.exception("Failed to retract unpublished update %s", update_id)


class StrictWeightInstallAdapter(WeightInstallAdapter, Protocol):
    """Must read the inference parameters, or the candidate parameters during staging.

    `readback_installed_lora_adapters()` reports the unmerged LoRA adapters the
    inference path applies, one mapping per adapter with exactly `target`,
    `rank` and `scaling` (the multiplier applied to `B @ A`, a float or a
    one-element tensor). It is required for `lora_mode="unmerged"`. When it is
    present for a base-only update, it must report no adapters.
    """

    supports_atomic_staging: bool

    def readback_installed_tensors(
        self,
        names: Sequence[str] | None = None,
    ) -> Mapping[str, torch.Tensor]: ...

    def readback_installed_lora_adapters(self) -> Sequence[Mapping[str, Any]]: ...


class StrictWeightConsumer(WeightConsumer, Protocol):
    """A bridge whose acknowledgement can be checked first and undone collectively."""

    def prepare_acknowledgement(self, update_id: str) -> None: ...

    def revoke_acknowledgement(self, update_id: str, reason: str) -> None: ...


class AtomicWeightInstallAdapter(StrictWeightInstallAdapter, Protocol):
    def stage_install(
        self,
        manifest: WeightUpdateManifest,
        tensors: Mapping[str, torch.Tensor],
    ) -> None: ...

    def commit_staged(self, update_id: str) -> None: ...

    def abort_staged(self, update_id: str) -> None: ...


def lora_scaling(adapter: Mapping[str, Any]) -> float:
    """Standard LoRA scale `alpha / rank` from strict adapter metadata."""
    alpha = struct.unpack("<d", bytes.fromhex(adapter["alpha_ieee754_le_hex"]))[0]
    return alpha / adapter["rank"]


def _float64_bits(value: float) -> bytes:
    return struct.pack("<d", value)


def _check_installed_lora(
    expected: Sequence[Mapping[str, Any]],
    installed: Sequence[Mapping[str, Any]] | None,
) -> None:
    """Compare the adapter configuration inference applies with the trainer's."""
    want = {adapter["target"]: (adapter["rank"], lora_scaling(adapter)) for adapter in expected}
    if installed is None:
        if want:
            raise WeightUpdateRejectedError(
                "unmerged LoRA requires readback of the installed adapter configuration"
            )
        return
    if not isinstance(installed, (list, tuple)):
        raise WeightManifestValidationError("installed LoRA readback must be a sequence")
    got = {}
    for entry in installed:
        if not isinstance(entry, Mapping) or set(entry) != {"target", "rank", "scaling"}:
            raise WeightManifestValidationError("invalid installed LoRA adapter readback")
        target, rank, scaling = entry["target"], entry["rank"], entry["scaling"]
        if isinstance(scaling, torch.Tensor):
            if scaling.numel() != 1:
                raise WeightManifestValidationError(f"LoRA scaling for {target!r} is not a scalar")
            scaling = scaling.item()
        if (
            not isinstance(target, str)
            or target in got
            or type(rank) is not int
            or type(scaling) not in (int, float)
        ):
            raise WeightManifestValidationError("invalid installed LoRA target, rank or scaling")
        got[target] = (rank, float(scaling))
    if set(got) != set(want):
        raise WeightUpdateRejectedError(
            f"installed LoRA targets {sorted(got)} differ from trainer targets {sorted(want)}"
        )
    for target, (rank, scaling) in sorted(want.items()):
        actual_rank, actual_scaling = got[target]
        if actual_rank != rank or _float64_bits(actual_scaling) != _float64_bits(scaling):
            raise WeightUpdateRejectedError(
                f"installed LoRA {target} uses rank {actual_rank} scaling {actual_scaling!r}, "
                f"trainer identity requires rank {rank} scaling {scaling!r}"
            )


class WeightSyncIdentityVerifier:
    """Verify the installed tensors collectively against trainer and local trust anchors."""

    def __init__(
        self,
        policy: WeightSyncPolicy,
        *,
        rollout_tp: int = 1,
        group: dist.ProcessGroup | None = None,
        pinned_base_weight_hash: str | None = None,
        expect_frozen_base: bool = True,
    ):
        _check_tp(rollout_tp)
        _check_tp(policy.canonical_tp)
        self.policy = policy
        self._ranks = _RankGroup(group, tp=rollout_tp)
        if rollout_tp != self._ranks.size:
            raise WeightUpdateRejectedError(f"expected {rollout_tp} rollout rank reports")
        if pinned_base_weight_hash is not None and not _is_digest(pinned_base_weight_hash):
            raise WeightManifestValidationError("invalid pinned base weight hash")
        self.pinned_base_weight_hash = pinned_base_weight_hash
        self.expect_frozen_base = expect_frozen_base

    @contextmanager
    def all_ranks(self, phase: str):
        try:
            with self._ranks.phase(phase):
                yield
        except Exception as exc:
            if isinstance(exc, WeightUpdateRejectedError):
                raise
            raise WeightUpdateRejectedError(f"{phase} failed: {exc}") from exc

    def validate_manifest(
        self,
        manifest: WeightUpdateManifest,
        *,
        atomic_staging: bool | None = None,
    ) -> dict[str, Any]:
        """Validate metadata and names before installation, then agree on the logical update."""
        with self.all_ranks("validate strict weight manifest"):
            identity = manifest.metadata.get(WEIGHT_SYNC_IDENTITY_KEY)
            if not isinstance(identity, Mapping):
                raise WeightManifestValidationError("missing strict weight-sync identity metadata")
            identity = dict(identity)
            rank, tp = self._ranks.rank, self._ranks.size
            layout = WeightLayout.from_metadata(manifest.metadata)
            layout.validate_supported(allow_tp_sharded=True)
            if layout != WeightLayout(
                kind="tp-sharded",
                world_size=tp,
                rank=rank,
                tensor_parallel_size=tp,
            ):
                raise WeightManifestValidationError("manifest does not address this rollout rank")
            _check_tp(identity["trainer_tp"])
            if (
                not isinstance(identity["logical_sync_id"], str)
                or not identity["logical_sync_id"]
                or type(identity["weight_version"]) is not int
                or identity["weight_version"] != manifest.weight_version
                or identity["rollout_tp"] != tp
                or identity["target_tp_rank"] != rank
                or identity["canonical_tp"] != self.policy.canonical_tp
                or identity["final_norm_source"] != self.policy.final_norm_source
                or manifest.metadata.get("workload_id") != self.policy.workload_id
                or manifest.metadata.get("final_norm_shard_sha256")
                != self.policy.final_norm_shard_sha256
            ):
                raise WeightManifestValidationError("inconsistent strict weight-sync metadata")
            mode = identity["lora_mode"]
            specs, adapters = self.policy.specs(
                mode,
                identity["lora_adapters"],
                merged_lora=bool(
                    identity.get("merged_lora") or manifest.metadata.get("merged_lora")
                ),
            )
            self.policy.check_names(tuple(manifest.tensors), specs)
            if adapters != identity["lora_adapters"] or not all(
                _is_digest(identity[key])
                for key in ("expected_base_weight_hash", "expected_weight_sync_hash")
            ):
                raise WeightManifestValidationError("invalid adapter ordering or expected hashes")
            lora_hash = identity["expected_lora_weight_hash"]
            if (mode == "none" and lora_hash is not None) or (
                mode == "unmerged" and not _is_digest(lora_hash)
            ):
                raise WeightManifestValidationError("invalid expected LoRA hash")
            identity.pop("target_tp_rank")
        expected = (identity, manifest.transport, specs, atomic_staging)
        reports = self._ranks.reports((manifest.update_id, expected))
        if (
            any(report != expected for _, report in reports)
            or len({handle for handle, _ in reports}) != self._ranks.size
        ):
            raise WeightUpdateRejectedError("rollout ranks disagree on logical weight update")
        return identity

    def verify(
        self,
        manifest: WeightUpdateManifest,
        identity: Mapping[str, Any],
        installed: Mapping[str, torch.Tensor],
        installed_lora_adapters: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Readback collective. All ranks get the verified logical hashes or all reject.

        `installed_lora_adapters` is the adapter configuration read back from
        inference (see `StrictWeightInstallAdapter`); tensor bytes alone do not
        determine an unmerged LoRA's contribution.
        """
        with self.all_ranks("validate installed tensors and adapters"):
            mode = identity["lora_mode"]
            specs, adapters = self.policy.specs(mode, identity["lora_adapters"])
            self.policy.check_names(tuple(installed), specs)
            _check_installed_lora(adapters, installed_lora_adapters)

        with self.all_ranks("verify installed weights"):
            records = _distributed_records(
                self._ranks, self.policy, specs, installed, trainer=False
            )
            hashes = None
            if self._ranks.rank == 0:
                hashes = _hashes(records, self.policy.shard_specs, mode, adapters)
        hashes = cast(WeightSyncHashes, self._ranks.reports(hashes)[0])
        with self.all_ranks("compare installed weight identity"):
            for key in ("base_weight_hash", "lora_weight_hash", "weight_sync_hash"):
                if getattr(hashes, key) != identity[f"expected_{key}"]:
                    raise WeightUpdateRejectedError(
                        f"installed {key} differs from trainer identity"
                    )
            _check_base(hashes, mode, self.pinned_base_weight_hash, self.expect_frozen_base)
        return {
            "workload_id": self.policy.workload_id,
            "logical_sync_id": identity["logical_sync_id"],
            "update_id": manifest.update_id,
            "weight_version": manifest.weight_version,
            "weight_sync_hash": hashes.weight_sync_hash,
            "base_weight_hash": hashes.base_weight_hash,
            "lora_mode": mode,
            "lora_weight_hash": hashes.lora_weight_hash,
            "trainer_tp": identity["trainer_tp"],
            "rollout_tp": self._ranks.size,
            "canonical_tp": self.policy.canonical_tp,
            "rank": self._ranks.rank,
            "transport": manifest.transport,
            "readback_verified": True,
            "per_rank_verified": True,
            "all_ranks_agreed": True,
            "final_norm_source": self.policy.final_norm_source,
            "final_norm_shard_sha256": self.policy.final_norm_shard_sha256,
            "fallback": False,
        }

    def record_activation(self, provenance: Mapping[str, Any]) -> None:
        if provenance["lora_mode"] == "none" and self.pinned_base_weight_hash is None:
            self.pinned_base_weight_hash = provenance["base_weight_hash"]


def install_verified_weights(
    verifier: WeightSyncIdentityVerifier,
    bridge: WeightConsumer,
    adapter: StrictWeightInstallAdapter,
    manifest: WeightUpdateManifest,
    *,
    active_version: int | None,
    before_mutation: Callable[[], None],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Install and verify a candidate collectively before acknowledging it.

    Acknowledgement is two-step: every rank first runs the bridge's
    acknowledgement checks, and only then do ranks acknowledge. If any rank's
    acknowledgement still fails, every rank that attempted it asks its bridge
    to revoke it. All bridges keep the previous version and reject the candidate.
    """
    atomic = bool(getattr(adapter, "supports_atomic_staging", False))
    staged = cast(AtomicWeightInstallAdapter, adapter)
    strict_bridge = cast(StrictWeightConsumer, bridge)
    update_id = manifest.update_id
    staging_started = False
    acknowledge_attempted = False
    try:
        identity = verifier.validate_manifest(manifest, atomic_staging=atomic)
        with verifier.all_ranks("import strict weight update"):
            if not callable(getattr(adapter, "readback_installed_tensors", None)):
                raise WeightUpdateRejectedError(
                    "strict update requires an installed-weight adapter"
                )
            if not all(
                callable(getattr(bridge, method, None))
                for method in ("prepare_acknowledgement", "revoke_acknowledgement")
            ):
                raise WeightUpdateRejectedError(
                    "strict update requires a bridge that can prepare and revoke acknowledgements"
                )
            if active_version is not None and manifest.weight_version <= active_version:
                raise WeightUpdateRejectedError("strict weight version must increase")
            imported = dict(bridge.import_update(manifest))
            verifier.policy.check_names(tuple(imported), manifest.tensors)
        with verifier.all_ranks("install and read back weights"):
            if atomic:
                staging_started = True
                staged.stage_install(manifest, imported)
            else:
                before_mutation()
                adapter.install(manifest, imported)
            installed = dict(adapter.readback_installed_tensors())
            read_lora = getattr(adapter, "readback_installed_lora_adapters", None)
            installed_lora = list(read_lora()) if callable(read_lora) else None
        provenance = verifier.verify(manifest, identity, installed, installed_lora)
        with verifier.all_ranks("prepare weight acknowledgement"):
            strict_bridge.prepare_acknowledgement(update_id)
        with verifier.all_ranks("commit verified weights"):
            if atomic:
                before_mutation()
                staged.commit_staged(update_id)
                staging_started = False
        with verifier.all_ranks("acknowledge verified weights"):
            acknowledge_attempted = True
            strict_bridge.acknowledge(update_id)
    except WeightUpdateRejectedError as exc:
        if staging_started:
            try:
                staged.abort_staged(update_id)
            except Exception:
                logger.exception("Failed to abort staged weight update %s", update_id)
        try:
            if acknowledge_attempted:
                strict_bridge.revoke_acknowledgement(update_id, str(exc))
            else:
                bridge.reject(update_id, str(exc))
        except Exception:
            logger.exception("Failed to reject weight update %s", update_id)
        raise
    verifier.record_activation(provenance)
    return imported, provenance
