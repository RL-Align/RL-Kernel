# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU-side contracts for Miles memory residency, sharding and buffer ownership."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from threading import RLock
from time import monotonic
from types import MappingProxyType
from typing import Any
from weakref import WeakKeyDictionary


class MemoryLifecycleError(RuntimeError):
    pass


class InvalidPhaseTransitionError(MemoryLifecycleError):
    pass


class InvalidResidencyTransitionError(MemoryLifecycleError):
    pass


class PrematureBufferReuseError(MemoryLifecycleError):
    pass


class ShardingConsistencyError(MemoryLifecycleError):
    pass


class EnvGuardError(MemoryLifecycleError):
    pass


class EngineRole(str, Enum):
    TRAINING = "training"
    ROLLOUT = "rollout"


class ResidencyState(str, Enum):
    RESIDENT = "resident"
    PAUSED = "paused"
    OFFLOADED_CPU = "offloaded_cpu"
    OFFLOADED_DISK = "offloaded_disk"
    FREED = "freed"


class PhaseName(str, Enum):
    INIT = "init"
    ROLLOUT_ACTIVE = "rollout_active"
    ROLLOUT_TO_TRAIN_SWAP = "rollout_to_train_swap"
    TRAIN_FORWARD_BACKWARD = "train_forward_backward"
    TRAIN_OPTIMIZER_STEP = "train_optimizer_step"
    TRAIN_TO_UPDATE_SWAP = "train_to_update_swap"
    WEIGHT_UPDATE = "weight_update"
    UPDATE_TO_ROLLOUT_SWAP = "update_to_rollout_swap"
    CHECKPOINT_SAVE = "checkpoint_save"
    ERRORED = "errored"


class BufferKind(str, Enum):
    PARAM_BUFFER = "param_buffer"
    GRAD_BUFFER = "grad_buffer"
    OPT_STATE_GPU = "opt_state_gpu"
    OPT_STATE_CPU = "opt_state_cpu"
    ACTIVATION = "activation"
    COMM_WORKSPACE = "comm_workspace"
    WEIGHT_STAGING = "weight_staging"
    IPC_SHARED = "ipc_shared"
    ROLLOUT_WEIGHTS = "rollout_weights"
    ROLLOUT_KV_CACHE = "rollout_kv_cache"
    ROLLOUT_GDN_STATE = "rollout_gdn_state"
    ROLLOUT_CUDA_GRAPH = "rollout_cuda_graph"


class AccessMode(str, Enum):
    READ = "read"
    WRITE = "write"
    READ_WRITE = "read_write"


class LeaseState(str, Enum):
    ACTIVE = "active"
    SYNC_PENDING = "sync_pending"
    RELEASED = "released"
    RETIRED = "retired"


@dataclass(frozen=True)
class ShardingLayoutSpec:
    role: EngineRole
    world_size: int
    tp: int
    pp: int
    cp: int
    dp: int
    ep: int
    etp: int
    sp_enabled: bool
    num_experts: int
    num_attention_kv_heads: int
    num_gdn_value_heads: int
    kv_shard_source: str = "attention_tp"
    gdn_shard_source: str = "attention_tp"

    def __post_init__(self) -> None:
        dimensions = (
            "world_size",
            "tp",
            "pp",
            "cp",
            "dp",
            "ep",
            "etp",
            "num_experts",
            "num_attention_kv_heads",
            "num_gdn_value_heads",
        )
        for name in dimensions:
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ShardingConsistencyError(f"{name} must be a positive integer")
        if not isinstance(self.role, EngineRole) or type(self.sp_enabled) is not bool:
            raise ShardingConsistencyError("invalid engine role or sequence parallel flag")
        if self.tp * self.pp * self.cp * self.dp != self.world_size:
            raise ShardingConsistencyError("tp * pp * cp * dp must equal world_size")
        if self.world_size % (self.ep * self.etp * self.pp):
            raise ShardingConsistencyError("ep * etp * pp must divide world_size")
        if self.num_experts % self.ep:
            raise ShardingConsistencyError("ep must divide num_experts")
        if self.role == EngineRole.TRAINING and self.num_experts > 1 and self.tp > 1:
            if not self.sp_enabled:
                raise ShardingConsistencyError(
                    "MoE training with tp > 1 needs sequence parallelism"
                )
        for name, source, heads in (
            ("KV", self.kv_shard_source, self.num_attention_kv_heads),
            ("GDN", self.gdn_shard_source, self.num_gdn_value_heads),
        ):
            if source not in ("attention_tp", "replicated", "explicit_per_rank"):
                raise ShardingConsistencyError(f"{name} cannot use shard source {source!r}")
            if source == "attention_tp" and heads % self.tp:
                raise ShardingConsistencyError(f"tp must divide {name} heads")


@dataclass(frozen=True)
class OffloadPolicy:
    placement_mode: str = "colocated_time_multiplexed"
    offload_train: bool = False
    offload_train_target: str = "cpu"
    offload_rollout: bool = False
    offload_rollout_level: tuple[str, ...] = ("weight", "kv_cache")
    colocate_memory_peak_device: str = "cpu"
    optimizer_cpu_offload: bool = False
    overlap_cpu_optimizer_d2h_h2d: bool = False
    use_precision_aware_optimizer: bool = False
    chunked_optimizer_state_offload: bool = False
    rematerialize_param_from_master_weight: bool = False
    lora_enabled: bool = False
    cuda_graph_enabled: bool = False
    async_ckpt_save: bool = False
    needs_rollout_offload: bool = False

    def __post_init__(self) -> None:
        for name, definition in self.__dataclass_fields__.items():
            if type(definition.default) is bool and type(getattr(self, name)) is not bool:
                raise EnvGuardError(f"{name} must be a boolean")
        if self.placement_mode not in (
            "colocated_time_multiplexed",
            "colocated_concurrent",
            "disaggregated",
        ):
            raise EnvGuardError("unknown placement_mode")
        if self.offload_train_target not in ("cpu", "disk"):
            raise EnvGuardError("unknown offload_train_target")
        if self.colocate_memory_peak_device not in ("cpu", "gpu"):
            raise EnvGuardError("unknown colocate_memory_peak_device")
        levels = self.offload_rollout_level
        if (
            not isinstance(levels, tuple)
            or any(level not in ("weight", "kv_cache") for level in levels)
            or len(set(levels)) != len(levels)
        ):
            raise EnvGuardError("invalid rollout offload level")
        if self.colocate_memory_peak_device == "gpu" and (
            not (self.offload_train and self.offload_rollout)
            or self.offload_train_target != "cpu"
            or set(levels) != {"weight", "kv_cache"}
        ):
            raise EnvGuardError(
                "GPU peak mode requires CPU train offload and rollout weight and KV offload"
            )
        if self.chunked_optimizer_state_offload and self.async_ckpt_save:
            raise EnvGuardError("chunked optimizer offload conflicts with async checkpoints")
        if self.overlap_cpu_optimizer_d2h_h2d and not self.optimizer_cpu_offload:
            raise EnvGuardError("overlapping optimizer transfers requires optimizer CPU offload")
        if self.rematerialize_param_from_master_weight:
            if not self.offload_train or self.offload_train_target != "cpu":
                raise EnvGuardError("rematerialization requires CPU training offload")
            if self.lora_enabled:
                raise EnvGuardError("rematerialization does not support LoRA")
            if self.use_precision_aware_optimizer and not self.optimizer_cpu_offload:
                raise EnvGuardError(
                    "precision-aware rematerialization requires optimizer CPU offload"
                )
        if self.needs_rollout_offload and (
            not self.offload_rollout or self.placement_mode == "disaggregated" or not levels
        ):
            raise EnvGuardError("rollout offload requires a colocated engine and nonempty levels")


@dataclass(frozen=True)
class EngineOffloadPolicy:
    engine_id: str
    rank_device_ids: tuple[str, ...]
    train_device_ids: tuple[str, ...]
    offload_rollout: bool

    def __post_init__(self) -> None:
        if (
            not isinstance(self.engine_id, str)
            or not self.engine_id.strip()
            or not self.rank_device_ids
            or type(self.offload_rollout) is not bool
        ):
            raise EnvGuardError("an engine needs an identity, device IDs and a boolean flag")
        for devices in (self.rank_device_ids, self.train_device_ids):
            if not isinstance(devices, tuple) or any(
                not isinstance(device, str) or not device.strip() for device in devices
            ):
                raise EnvGuardError("device IDs must be nonempty physical identities")

    @property
    def needs_rollout_offload(self) -> bool:
        return self.offload_rollout and bool(set(self.rank_device_ids) & set(self.train_device_ids))

    @property
    def enable_memory_saver(self) -> bool:
        return self.needs_rollout_offload


@dataclass(frozen=True)
class RematerializeCoverageItem:
    name: str
    dtype: str
    requires_grad: bool
    in_ddp_buffer: bool
    in_ep_buffer: bool
    in_extras_backup: bool


def validate_rematerialize_coverage(
    items: Iterable[RematerializeCoverageItem],
    use_precision_aware_optimizer: bool,
    *,
    expected_names: Iterable[str] | None = None,
) -> str:
    seen: set[str] = set()
    for item in items:
        if not isinstance(item.name, str) or not item.name.strip() or item.name in seen:
            raise ShardingConsistencyError(f"invalid or duplicate parameter name: {item.name!r}")
        seen.add(item.name)
        flags = (item.requires_grad, item.in_ddp_buffer, item.in_ep_buffer, item.in_extras_backup)
        if not isinstance(item.dtype, str) or not all(type(flag) is bool for flag in flags):
            raise ShardingConsistencyError(f"{item.name}: invalid parameter metadata")
        dtype = item.dtype.strip().lower().removeprefix("torch.").strip()
        if not dtype:
            raise ShardingConsistencyError(f"{item.name}: invalid parameter metadata")
        if not (item.in_ddp_buffer or item.in_ep_buffer or item.in_extras_backup):
            raise ShardingConsistencyError(f"{item.name}: missing rematerialization coverage")
        if (
            dtype in {"float32", "fp32", "f32"}
            or not item.requires_grad
            or "expert_bias" in item.name
        ):
            if not item.in_extras_backup:
                raise ShardingConsistencyError(f"{item.name}: requires an extras backup")
    if not seen:
        raise ShardingConsistencyError("rematerialization requires a parameter inventory")
    if expected_names is not None:
        expected: set[str] = set()
        for name in expected_names:
            if not isinstance(name, str) or not name.strip() or name in expected:
                raise ShardingConsistencyError(
                    f"invalid or duplicate expected parameter name: {name!r}"
                )
            expected.add(name)
        if seen != expected:
            raise ShardingConsistencyError(
                f"inventory mismatch: missing {sorted(expected - seen)}, "
                f"extra {sorted(seen - expected)}"
            )
    if type(use_precision_aware_optimizer) is not bool:
        raise ShardingConsistencyError("precision-aware optimizer flag must be a boolean")
    return "hdo_replay" if use_precision_aware_optimizer else "mcore_main_to_model"


@dataclass(frozen=True)
class BufferDescriptor:
    buffer_id: str
    kind: BufferKind
    owner_role: EngineRole
    device_id: str | int
    size_bytes: int
    dtype: str
    sharding_key: str
    generation_init: int = 0
    reusable_across_phases: bool = False
    requires_group_barrier: bool = False
    barrier_ranks: tuple[int, ...] = ()
    policy_version: int | None = None
    exclusive: bool = False

    def __post_init__(self) -> None:
        if not self.buffer_id or not isinstance(self.kind, BufferKind):
            raise ValueError("a buffer needs an ID and known kind")
        if any(
            type(value) is not int or value < 0
            for value in (self.size_bytes, self.generation_init, *self.barrier_ranks)
        ):
            raise ValueError("buffer size, generation and ranks must be nonnegative integers")
        if self.policy_version is not None and (
            type(self.policy_version) is not int or self.policy_version < 0
        ):
            raise ValueError("buffer policy version must be a nonnegative integer")
        if (
            not isinstance(self.barrier_ranks, tuple)
            or len(set(self.barrier_ranks)) != len(self.barrier_ranks)
            or bool(self.barrier_ranks) != self.requires_group_barrier
        ):
            raise ValueError("barrier-gated buffers need a nonempty set of unique ranks")
        if self.kind == BufferKind.IPC_SHARED and not self.requires_group_barrier:
            raise ValueError("IPC_SHARED buffers require a consumer barrier")


@dataclass(frozen=True, eq=False)
class BufferLease:
    buffer_id: str
    holder: str
    phase: PhaseName
    mode: AccessMode
    generation: int
    policy_version: int | None
    event_token: str | None


@dataclass
class _LiveLease:
    acked_ranks: set[int] = field(default_factory=set)
    barrier_id: str | None = None
    event_complete: bool = False


@dataclass
class _Slot:
    descriptor: BufferDescriptor
    generation: int
    policy_version: int | None
    residency: ResidencyState = ResidencyState.RESIDENT
    phase: PhaseName | None = None
    retired_reason: str | None = None
    leases: dict[BufferLease, _LiveLease] = field(default_factory=dict)


class PhaseBufferPool:
    """Track leases over physical allocations named by stable, unique buffer IDs."""

    def __init__(self, descriptors: Iterable[BufferDescriptor] = ()) -> None:
        self._slots: dict[str, _Slot] = {}
        self._states: WeakKeyDictionary[BufferLease, LeaseState] = WeakKeyDictionary()
        self._lock = RLock()
        self._active_async_ckpt = False
        self._sealed_reason: str | None = None
        self._live = 0
        self._stats = dict.fromkeys(
            (
                "total_acquires",
                "total_releases",
                "rejected_premature_reuses",
                "barrier_gated_releases",
                "max_concurrent_leases",
            ),
            0,
        )
        for desc in descriptors:
            if desc.buffer_id in self._slots:
                raise ValueError(f"duplicate buffer: {desc.buffer_id}")
            self._slots[desc.buffer_id] = _Slot(desc, desc.generation_init, desc.policy_version)

    def _slot(self, buffer_id: str) -> _Slot:
        slot = self._slots.get(buffer_id)
        if slot is None:
            raise MemoryLifecycleError(f"unknown buffer ID: {buffer_id!r}")
        return slot

    def descriptor(self, buffer_id: str) -> BufferDescriptor:
        return self._slot(buffer_id).descriptor

    def generation(self, buffer_id: str) -> int:
        with self._lock:
            return self._slot(buffer_id).generation

    def lease_state(self, lease: BufferLease) -> LeaseState:
        with self._lock:
            state = self._states.get(lease)
            if state is None:
                raise self._reject(f"{lease.buffer_id}: foreign lease")
            return state

    def reuse_checks(self) -> dict[str, int]:
        with self._lock:
            return dict(self._stats)

    def _reject(self, reason: str) -> PrematureBufferReuseError:
        self._stats["rejected_premature_reuses"] += 1
        return PrematureBufferReuseError(reason)

    @property
    def active_async_ckpt(self) -> bool:
        with self._lock:
            return self._active_async_ckpt

    @active_async_ckpt.setter
    def active_async_ckpt(self, active: bool) -> None:
        with self._lock:
            if type(active) is not bool:
                raise ValueError("async checkpoint state must be boolean")
            if active and any(
                lease.mode != AccessMode.READ
                for slot in self._slots.values()
                if slot.descriptor.kind == BufferKind.OPT_STATE_CPU
                for lease in slot.leases
            ):
                raise self._reject("cannot start a checkpoint over writable CPU optimizer state")
            self._active_async_ckpt = active

    def acquire(
        self,
        buffer_id: str,
        *,
        holder: str,
        phase: PhaseName,
        mode: AccessMode,
        policy_version: int | None = None,
        event_token: str | None = None,
        expected_generation: int | None = None,
    ) -> BufferLease:
        with self._lock:
            slot = self._slot(buffer_id)
            desc = slot.descriptor
            if not holder or not isinstance(mode, AccessMode) or not isinstance(phase, PhaseName):
                raise ValueError("acquire requires a holder, phase and access mode")
            if slot.retired_reason is not None:
                raise self._reject(f"{buffer_id}: retired after {slot.retired_reason}")
            if self._sealed_reason is not None:
                raise self._reject(f"{buffer_id}: lifecycle failed: {self._sealed_reason}")
            if slot.residency != ResidencyState.RESIDENT:
                raise InvalidResidencyTransitionError(f"{buffer_id}: {slot.residency.value}")
            if self._active_async_ckpt and desc.kind == BufferKind.OPT_STATE_CPU:
                raise self._reject(f"{buffer_id}: async checkpoint owns CPU optimizer state")
            if expected_generation is not None and (
                type(expected_generation) is not int or expected_generation != slot.generation
            ):
                raise self._reject(f"{buffer_id}: generation mismatch")
            version = slot.policy_version if policy_version is None else policy_version
            if version is not None and (
                type(version) is not int
                or version < 0
                or (slot.policy_version is not None and version < slot.policy_version)
            ):
                raise self._reject(f"{buffer_id}: invalid or stale policy version")
            if slot.phase is not None and slot.phase != phase and not desc.reusable_across_phases:
                raise self._reject(f"{buffer_id}: allocation is bound to {slot.phase.value}")
            if slot.leases and (
                desc.exclusive
                or desc.requires_group_barrier
                or phase != slot.phase
                or version != slot.policy_version
                or mode != AccessMode.READ
                or any(lease.mode != AccessMode.READ for lease in slot.leases)
            ):
                raise self._reject(f"{buffer_id}: conflicting live lease")
            lease = BufferLease(
                buffer_id, holder, phase, mode, slot.generation, version, event_token
            )
            slot.leases[lease] = _LiveLease()
            slot.phase = phase
            slot.policy_version = version
            self._states[lease] = LeaseState.ACTIVE
            self._live += 1
            self._stats["total_acquires"] += 1
            self._stats["max_concurrent_leases"] = max(
                self._stats["max_concurrent_leases"], self._live
            )
            return lease

    def _live_lease(self, lease: BufferLease) -> tuple[_Slot, _LiveLease]:
        slot = self._slots.get(lease.buffer_id)
        if slot is None or lease.generation != slot.generation or lease not in slot.leases:
            raise self._reject(f"{lease.buffer_id}: stale, foreign or finished lease")
        return slot, slot.leases[lease]

    def record_consumer_ack(self, lease: BufferLease, rank: int) -> None:
        with self._lock:
            slot, live = self._live_lease(lease)
            if type(rank) is not int or rank not in slot.descriptor.barrier_ranks:
                raise self._reject(f"{lease.buffer_id}: unexpected consumer rank {rank!r}")
            live.acked_ranks.add(rank)

    def require_consumer_acks(self, lease: BufferLease) -> None:
        with self._lock:
            slot, live = self._live_lease(lease)
            missing = set(slot.descriptor.barrier_ranks) - live.acked_ranks
            if missing:
                raise self._reject(f"{lease.buffer_id}: missing consumer acks {sorted(missing)}")

    def record_barrier(self, lease: BufferLease, barrier_id: str, ranks: Iterable[int]) -> None:
        with self._lock:
            slot, live = self._live_lease(lease)
            group = tuple(ranks)
            expected = slot.descriptor.barrier_ranks
            if (
                not expected
                or not isinstance(barrier_id, str)
                or not barrier_id.strip()
                or any(type(rank) is not int for rank in group)
                or len(group) != len(expected)
                or set(group) != set(expected)
                or (live.barrier_id is not None and live.barrier_id != barrier_id)
            ):
                raise self._reject(f"{lease.buffer_id}: barrier does not match the consumer group")
            self.require_consumer_acks(lease)
            live.barrier_id = barrier_id

    def record_event_complete(self, lease: BufferLease, event_token: str) -> None:
        with self._lock:
            _, live = self._live_lease(lease)
            if lease.event_token is None or lease.event_token != event_token:
                raise self._reject(f"{lease.buffer_id}: event token mismatch")
            live.event_complete = True

    def release(self, lease: BufferLease) -> None:
        with self._lock:
            slot, live = self._live_lease(lease)
            if (slot.descriptor.requires_group_barrier and live.barrier_id is None) or (
                lease.event_token is not None and not live.event_complete
            ):
                self._states[lease] = LeaseState.SYNC_PENDING
                raise self._reject(f"{lease.buffer_id}: synchronization incomplete")
            del slot.leases[lease]
            if not slot.leases:
                slot.generation += 1
            self._states[lease] = LeaseState.RELEASED
            self._live -= 1
            self._stats["total_releases"] += 1
            self._stats["barrier_gated_releases"] += int(slot.descriptor.requires_group_barrier)

    def invalidate_and_reclaim(
        self,
        reason: str,
        *,
        buffer_ids: Iterable[str] = (),
        seal: bool = False,
    ) -> None:
        """Quarantine affected allocations. The backend still owns their physical cleanup."""
        with self._lock:
            if seal and self._sealed_reason is None:
                self._sealed_reason = reason
            selected = set(buffer_ids)
            for name, slot in self._slots.items():
                if slot.retired_reason is not None or (not slot.leases and name not in selected):
                    continue
                for lease in slot.leases:
                    self._states[lease] = LeaseState.RETIRED
                self._live -= len(slot.leases)
                slot.leases.clear()
                slot.generation += 1
                slot.retired_reason = reason

    def require_drained(self, kinds: Iterable[BufferKind]) -> None:
        with self._lock:
            selected = set(kinds)
            for slot in self._slots.values():
                if slot.descriptor.kind in selected and slot.leases:
                    raise self._reject(f"{slot.descriptor.buffer_id}: outstanding leases")

    def set_residency(self, buffer_id: str, residency: ResidencyState) -> None:
        with self._lock:
            slot = self._slot(buffer_id)
            if slot.leases:
                raise self._reject(f"{buffer_id}: cannot change residency under a live lease")
            if slot.residency == residency or slot.retired_reason is not None:
                raise InvalidResidencyTransitionError(f"{buffer_id}: invalid residency change")
            slot.residency = residency
            if residency != ResidencyState.RESIDENT:
                slot.generation += 1

    def set_kind_residency(self, kinds: Iterable[BufferKind], residency: ResidencyState) -> None:
        selected = set(kinds)
        with self._lock:
            matches = [slot for slot in self._slots.values() if slot.descriptor.kind in selected]
            self.require_drained(selected)
            if any(slot.retired_reason is not None for slot in matches):
                raise InvalidResidencyTransitionError("cannot change residency of a retired buffer")
            for slot in matches:
                if slot.residency != residency:
                    self.set_residency(slot.descriptor.buffer_id, residency)


_ALLOWED_PHASE_TRANSITIONS: Mapping[PhaseName, tuple[PhaseName, ...]] = {
    PhaseName.INIT: (PhaseName.ROLLOUT_ACTIVE,),
    PhaseName.ROLLOUT_ACTIVE: (PhaseName.ROLLOUT_TO_TRAIN_SWAP,),
    PhaseName.ROLLOUT_TO_TRAIN_SWAP: (PhaseName.TRAIN_FORWARD_BACKWARD,),
    PhaseName.TRAIN_FORWARD_BACKWARD: (PhaseName.TRAIN_OPTIMIZER_STEP,),
    PhaseName.TRAIN_OPTIMIZER_STEP: (PhaseName.TRAIN_TO_UPDATE_SWAP, PhaseName.CHECKPOINT_SAVE),
    PhaseName.CHECKPOINT_SAVE: (PhaseName.TRAIN_TO_UPDATE_SWAP,),
    PhaseName.TRAIN_TO_UPDATE_SWAP: (PhaseName.WEIGHT_UPDATE,),
    PhaseName.WEIGHT_UPDATE: (PhaseName.UPDATE_TO_ROLLOUT_SWAP,),
    PhaseName.UPDATE_TO_ROLLOUT_SWAP: (PhaseName.ROLLOUT_ACTIVE,),
    PhaseName.ERRORED: (),
}
_TRAIN_TAG_KINDS = {
    "param_buffer": (BufferKind.PARAM_BUFFER,),
    "grad_buffer": (BufferKind.GRAD_BUFFER,),
    "default": (BufferKind.ACTIVATION, BufferKind.OPT_STATE_GPU, BufferKind.COMM_WORKSPACE),
}
_ROLLOUT_TAG_KINDS = {
    "weights": (BufferKind.ROLLOUT_WEIGHTS,),
    "kv_cache": (BufferKind.ROLLOUT_KV_CACHE, BufferKind.ROLLOUT_GDN_STATE),
    "cuda_graph": (BufferKind.ROLLOUT_CUDA_GRAPH,),
}
DEVICE_MEMORY_COMPONENTS = (
    "train_weights_bytes",
    "rollout_weights_bytes",
    "gradients_bytes",
    "master_params_bytes",
    "optimizer_states_bytes",
    "kv_cache_bytes",
    "gdn_recurrent_state_bytes",
    "gdn_conv_state_bytes",
    "activations_bytes",
    "comm_buffers_bytes",
    "graph_capture_buffers_bytes",
    "phase_temp_buffers_bytes",
)
HOST_MEMORY_COMPONENTS = (
    "cpu_optimizer_offload_bytes",
    "host_resident_weights_bytes",
    "transfer_staging_buffers_bytes",
    "process_overhead_bytes",
)
_PEAK_KEYS = ("device_allocated_peak_bytes", "device_reserved_peak_bytes", "host_peak_bytes")
_TIME_KEYS = ("transfer_d2h_ms", "transfer_h2d_ms", "offload_ms", "onload_ms", "sync_wait_ms")
_OPTIMIZER_KINDS = (BufferKind.OPT_STATE_CPU, BufferKind.OPT_STATE_GPU, BufferKind.GRAD_BUFFER)
_STAGING_KINDS = (BufferKind.WEIGHT_STAGING, BufferKind.IPC_SHARED)
_CAPACITY_WINDOWS = {
    PhaseName.ROLLOUT_ACTIVE: "rollout_phase",
    PhaseName.TRAIN_FORWARD_BACKWARD: "train_phase",
    PhaseName.TRAIN_OPTIMIZER_STEP: "train_phase",
}
_TagSnapshot = tuple[tuple[str, str], ...]
_EventValue = str | int | float | bool | None


@dataclass(frozen=True)
class LifecycleEvent:
    seq: int
    phase: PhaseName
    action: str
    details: tuple[tuple[str, _EventValue], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "phase": self.phase.value,
            "action": self.action,
            **dict(self.details),
        }


@dataclass(frozen=True)
class PhaseTransition:
    seq: int
    from_phase: PhaseName
    to_phase: PhaseName
    duration_ms: float
    policy_version: int
    tags_before: _TagSnapshot
    tags_after: _TagSnapshot

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "from_phase": self.from_phase.value,
            "to_phase": self.to_phase.value,
            "duration_ms": self.duration_ms,
            "policy_version": self.policy_version,
            "tags_before": dict(self.tags_before),
            "tags_after": dict(self.tags_after),
        }


@dataclass(frozen=True)
class LifecycleEvidenceReport:
    phase_transitions: tuple[PhaseTransition, ...]
    events: tuple[LifecycleEvent, ...]
    peak_bytes_by_window: Mapping[str, Mapping[str, Any]]
    buffer_reuse_checks: Mapping[str, int]
    env_guards: Mapping[str, _EventValue]
    rematerialize_coverage: Mapping[str, _EventValue]
    engine_offload: Mapping[str, Mapping[str, bool]]
    first_failure: Mapping[str, str] | None
    measurement_status: str = field(default="simulated", init=False)

    def to_dict(self) -> dict[str, Any]:
        windows = {
            name: {**window, "device": dict(window["device"]), "host": dict(window["host"])}
            for name, window in self.peak_bytes_by_window.items()
        }
        return {
            "schema_version": 1,
            "measurement_status": self.measurement_status,
            "phase_transitions": [transition.to_dict() for transition in self.phase_transitions],
            "events": [event.to_dict() for event in self.events],
            "peak_bytes_by_window": windows,
            "buffer_reuse_checks": dict(self.buffer_reuse_checks),
            "env_guards": dict(self.env_guards),
            "rematerialize_coverage": dict(self.rematerialize_coverage),
            "engine_offload": {name: dict(value) for name, value in self.engine_offload.items()},
            "first_failure": None if self.first_failure is None else dict(self.first_failure),
        }


class MemoryLifecycleStateMachine:
    """One serialized Miles control stream, with a thread-safe lease pool for consumers."""

    def __init__(self, policy: OffloadPolicy, pool: PhaseBufferPool | None = None) -> None:
        self.policy = policy
        self.pool = PhaseBufferPool() if pool is None else pool
        self._phase = PhaseName.INIT
        self._train_tags = dict.fromkeys(_TRAIN_TAG_KINDS, ResidencyState.RESIDENT)
        self._rollout_tags = dict.fromkeys(_ROLLOUT_TAG_KINDS, ResidencyState.RESIDENT)
        self.asleep = False
        self.process_groups_alive = True
        self.temporary_process_groups = False
        self.tms_disabled_depth = 0
        self.sglang_idle = False
        self.grad_sync_in_flight = False
        self.has_unconsumed_grads = False
        self._policy_version = 0
        self.first_failure: BaseException | None = None
        self.env_guards: dict[str, _EventValue] = {
            "nccl_graph_register": None,
            "sglang_flush_before_pause_enforced": False,
            "tms_disable_during_update": False,
        }
        self.rematerialize_coverage: dict[str, _EventValue] = {}
        self.engine_offload: dict[str, dict[str, bool]] = {}
        self._events: list[LifecycleEvent] = []
        self._transitions: list[PhaseTransition] = []
        self._metrics: dict[PhaseName, dict[str, int | float]] = {}
        self._phase_entered_ms: float | None = None
        self._phase_entry_tags = self._tags()
        self._train_woken_in_swap = False

    @property
    def phase(self) -> PhaseName:
        return self._phase

    @property
    def train_tags(self) -> Mapping[str, ResidencyState]:
        return MappingProxyType(self._train_tags)

    @property
    def rollout_tags(self) -> Mapping[str, ResidencyState]:
        return MappingProxyType(self._rollout_tags)

    @property
    def events(self) -> tuple[LifecycleEvent, ...]:
        return tuple(self._events)

    @property
    def active_async_ckpt(self) -> bool:
        return self.pool.active_async_ckpt

    @active_async_ckpt.setter
    def active_async_ckpt(self, active: bool) -> None:
        if active and self.phase == PhaseName.TRAIN_OPTIMIZER_STEP:
            raise InvalidPhaseTransitionError("cannot start async checkpoint during optimizer step")
        self.pool.active_async_ckpt = active

    @property
    def policy_version(self) -> int:
        return self._policy_version

    def require_usable(self) -> None:
        if self.phase == PhaseName.ERRORED:
            raise InvalidPhaseTransitionError("the lifecycle is errored") from self.first_failure

    def require_policy_version(self, version: int) -> None:
        if type(version) is not int or version < self.policy_version:
            raise InvalidPhaseTransitionError("policy version must be a nondecreasing integer")

    def publish_policy_version(self, version: int) -> None:
        self.require_usable()
        if self.phase != PhaseName.WEIGHT_UPDATE or self.tms_disabled_depth:
            raise InvalidPhaseTransitionError("can only publish after the protected update")
        self.require_policy_version(version)
        self.pool.require_drained(_STAGING_KINDS)
        self._policy_version = version

    def record_event(self, action: str, **details: _EventValue) -> None:
        seq = len(self._events) + len(self._transitions) + 1
        self._events.append(LifecycleEvent(seq, self.phase, action, tuple(details.items())))

    def _tags(self) -> _TagSnapshot:
        return tuple(
            (f"{side}.{tag}", state.value)
            for side, tags in (("train", self._train_tags), ("rollout", self._rollout_tags))
            for tag, state in tags.items()
        )

    def _move(self, target: PhaseName, now_ms: float) -> None:
        before = self._phase_entered_ms
        if not isfinite(now_ms) or (before is not None and now_ms < before):
            raise InvalidPhaseTransitionError("phase timestamps must be finite and monotonic")
        seq = len(self._events) + len(self._transitions) + 1
        self._transitions.append(
            PhaseTransition(
                seq,
                self.phase,
                target,
                0.0 if before is None else now_ms - before,
                self.policy_version,
                self._phase_entry_tags,
                self._tags(),
            )
        )
        self._phase = target
        self._phase_entered_ms = now_ms
        self._phase_entry_tags = self._tags()

    @property
    def interleaved_swap(self) -> bool:
        return (
            self.policy.colocate_memory_peak_device == "gpu" and self.policy.needs_rollout_offload
        )

    def check_train_wake(self) -> None:
        if (
            self.phase == PhaseName.ROLLOUT_TO_TRAIN_SWAP
            and self.interleaved_swap
            and (
                self._rollout_tags["kv_cache"] != ResidencyState.PAUSED
                or self._rollout_tags["cuda_graph"] != ResidencyState.PAUSED
                or self._rollout_tags["weights"] != ResidencyState.RESIDENT
            )
        ):
            raise InvalidPhaseTransitionError("GPU peak mode must offload KV and graph before wake")

    def note_train_wake(self) -> None:
        self.check_train_wake()
        if self.phase == PhaseName.ROLLOUT_TO_TRAIN_SWAP:
            self._train_woken_in_swap = True

    def transition(self, target: PhaseName, *, now_ms: float | None = None) -> None:
        self.require_usable()
        if target not in _ALLOWED_PHASE_TRANSITIONS[self.phase]:
            raise InvalidPhaseTransitionError(
                f"illegal transition: {self.phase.value} to {target.value}"
            )
        if target == PhaseName.ROLLOUT_TO_TRAIN_SWAP and not self.sglang_idle:
            raise InvalidPhaseTransitionError("rollout must drain before swapping to training")
        if target in (PhaseName.TRAIN_FORWARD_BACKWARD, PhaseName.TRAIN_OPTIMIZER_STEP):
            if (
                self.asleep
                or not self.process_groups_alive
                or any(state != ResidencyState.RESIDENT for state in self._train_tags.values())
            ):
                raise InvalidResidencyTransitionError(
                    "training requires resident tags and live groups"
                )
        if target == PhaseName.TRAIN_FORWARD_BACKWARD and self.policy.needs_rollout_offload:
            required = rollout_offload_tags(self.policy)
            if any(self._rollout_tags[tag] != ResidencyState.PAUSED for tag in required) or (
                self.interleaved_swap and not self._train_woken_in_swap
            ):
                raise InvalidPhaseTransitionError("required rollout eviction is incomplete")
        if target == PhaseName.TRAIN_OPTIMIZER_STEP and (
            self.grad_sync_in_flight or self.active_async_ckpt
        ):
            raise InvalidPhaseTransitionError("gradient sync or async checkpoint still in flight")
        if target in (PhaseName.TRAIN_TO_UPDATE_SWAP, PhaseName.CHECKPOINT_SAVE):
            if self.grad_sync_in_flight or self.has_unconsumed_grads:
                raise InvalidPhaseTransitionError(
                    "optimizer must consume and synchronize gradients"
                )
            self._require_drained(_OPTIMIZER_KINDS)
        if target == PhaseName.WEIGHT_UPDATE:
            if (
                not self.tms_disabled_depth
                or not self.process_groups_alive
                or (self.asleep and not self.temporary_process_groups)
            ):
                raise InvalidPhaseTransitionError(
                    "weight export requires TMS disable and live groups"
                )
            if (
                self._train_tags["param_buffer"] != ResidencyState.RESIDENT
                or self._rollout_tags["weights"] != ResidencyState.RESIDENT
                or (
                    not self.policy.rematerialize_param_from_master_weight
                    and self._train_tags["default"] != ResidencyState.RESIDENT
                )
            ):
                raise InvalidResidencyTransitionError("weight update requires resident weights")
        if target == PhaseName.UPDATE_TO_ROLLOUT_SWAP:
            self._require_drained(_STAGING_KINDS)
            if self.policy.rematerialize_param_from_master_weight and (
                self._train_tags["param_buffer"] != ResidencyState.PAUSED
            ):
                raise InvalidResidencyTransitionError("weight update must finish by pausing params")
            if self.temporary_process_groups or self.tms_disabled_depth:
                raise InvalidPhaseTransitionError("temporary update controls are still active")
        if target == PhaseName.ROLLOUT_ACTIVE:
            if any(state != ResidencyState.RESIDENT for state in self._rollout_tags.values()):
                raise InvalidResidencyTransitionError("rollout requires resident tags")
        self._move(target, monotonic() * 1000 if now_ms is None else now_ms)
        if target == PhaseName.ROLLOUT_TO_TRAIN_SWAP:
            self._train_woken_in_swap = False
        if target == PhaseName.ROLLOUT_ACTIVE:
            self.sglang_idle = False

    def _require_drained(self, kinds: tuple[BufferKind, ...]) -> None:
        try:
            self.pool.require_drained(kinds)
        except PrematureBufferReuseError as error:
            raise InvalidPhaseTransitionError(str(error)) from error

    def check_train_pause(self, tags: Iterable[str], *, discard_grads: bool) -> None:
        self.require_usable()
        selected = tuple(tags)
        if selected and self.phase in (
            PhaseName.TRAIN_FORWARD_BACKWARD,
            PhaseName.TRAIN_OPTIMIZER_STEP,
        ):
            raise InvalidPhaseTransitionError("training is still using resident memory")
        if any(self._train_tags.get(tag) != ResidencyState.RESIDENT for tag in selected):
            raise InvalidResidencyTransitionError("training tag is not resident")
        if "grad_buffer" in selected and (
            self.grad_sync_in_flight or (self.has_unconsumed_grads and discard_grads is not True)
        ):
            raise InvalidPhaseTransitionError(
                "gradients must be synchronized and consumed or discarded"
            )
        self.pool.require_drained(kind for tag in selected for kind in _TRAIN_TAG_KINDS[tag])

    def pause_train_tag(
        self, tag: str, *, discard_grads: bool = False, freed: bool = False
    ) -> None:
        self.check_train_pause((tag,), discard_grads=discard_grads)
        if freed and tag != "grad_buffer":
            raise InvalidResidencyTransitionError(
                "only DDP gradient reload can restore freed storage"
            )
        if (
            self.policy.lora_enabled
            and tag == "default"
            and self._train_tags["grad_buffer"] == ResidencyState.RESIDENT
        ):
            raise InvalidResidencyTransitionError("LoRA must pause gradients before default")
        state = ResidencyState.FREED if freed else ResidencyState.PAUSED
        self.pool.set_kind_residency(_TRAIN_TAG_KINDS[tag], state)
        self._train_tags[tag] = state
        discarded = tag == "grad_buffer" and self.has_unconsumed_grads
        if discarded:
            self.has_unconsumed_grads = False
        self.record_event("train_pause", tag=tag, residency=state.value, discarded_grads=discarded)

    def check_train_resume(self, tag: str) -> None:
        self.require_usable()
        if self._train_tags.get(tag) not in (ResidencyState.PAUSED, ResidencyState.FREED):
            raise InvalidResidencyTransitionError(f"{tag}: training tag is not paused or freed")
        if (
            self.policy.lora_enabled
            and tag == "grad_buffer"
            and self._train_tags["default"] != ResidencyState.RESIDENT
        ):
            raise InvalidResidencyTransitionError("LoRA must resume default before gradients")

    def resume_train_tag(self, tag: str) -> None:
        self.check_train_resume(tag)
        zeroed = self._train_tags[tag] == ResidencyState.FREED
        self.pool.set_kind_residency(_TRAIN_TAG_KINDS[tag], ResidencyState.RESIDENT)
        self._train_tags[tag] = ResidencyState.RESIDENT
        self.record_event("train_resume", tag=tag, zeroed_on_reload=zeroed)

    def check_rollout_tags(self, tags: tuple[str, ...], *, pause: bool) -> None:
        self.require_usable()
        source = ResidencyState.RESIDENT if pause else ResidencyState.PAUSED
        if (
            not tags
            or len(tags) != len(set(tags))
            or any(self._rollout_tags.get(tag) != source for tag in tags)
        ):
            raise InvalidResidencyTransitionError("invalid rollout tags or residency")
        if pause and self.interleaved_swap and self.phase == PhaseName.ROLLOUT_TO_TRAIN_SWAP:
            if ("weights" in tags) != self._train_woken_in_swap:
                raise InvalidPhaseTransitionError("GPU peak mode requires KV, wake, then weights")
            if "weights" in tags and len(tags) != 1:
                raise InvalidPhaseTransitionError(
                    "weights must offload separately after train wake"
                )
        if (
            pause
            and self.policy.cuda_graph_enabled
            and "kv_cache" in tags
            and self._rollout_tags["cuda_graph"] == ResidencyState.RESIDENT
            and "cuda_graph" not in tags
        ):
            raise InvalidResidencyTransitionError("KV eviction requires graph eviction")
        self.pool.require_drained(kind for tag in tags for kind in _ROLLOUT_TAG_KINDS[tag])

    def change_rollout_tags(self, tags: tuple[str, ...], *, pause: bool) -> None:
        self.check_rollout_tags(tags, pause=pause)
        state = ResidencyState.PAUSED if pause else ResidencyState.RESIDENT
        self.pool.set_kind_residency(
            (kind for tag in tags for kind in _ROLLOUT_TAG_KINDS[tag]), state
        )
        self._rollout_tags.update(dict.fromkeys(tags, state))
        for tag in tags:
            self.record_event("rollout_pause" if pause else "rollout_resume", tag=tag)

    def fail(self, error: BaseException, *, buffer_ids: Iterable[str] = ()) -> None:
        self.record_event("failure", error_type=type(error).__name__, message=str(error))
        self.pool.invalidate_and_reclaim(str(error), buffer_ids=buffer_ids, seal=True)
        if self.first_failure is None:
            self.first_failure = error
            timestamp = max(monotonic() * 1000, self._phase_entered_ms or 0.0)
            self._move(PhaseName.ERRORED, timestamp)

    def record_window_metrics(self, phase: PhaseName, **metrics: int | float) -> None:
        """Supply synthetic bytes or milliseconds. A window retains maxima across visits."""
        for key, value in metrics.items():
            if key in (*_PEAK_KEYS, *DEVICE_MEMORY_COMPONENTS, *HOST_MEMORY_COMPONENTS):
                valid = type(value) is int and value >= 0
            else:
                valid = key in _TIME_KEYS and type(value) in (int, float) and isfinite(value)
                valid = valid and value >= 0
            if not valid:
                raise ValueError(f"invalid synthetic metric: {key}={value!r}")
        window = self._metrics.setdefault(phase, {})
        for key, value in metrics.items():
            if type(value) is float and value == 0.0:
                value = 0.0
            window[key] = max(window.get(key, value), value)

    def evidence(self) -> LifecycleEvidenceReport:
        windows = {}
        for phase in dict.fromkeys((PhaseName.INIT, *(t.to_phase for t in self._transitions))):
            metrics = self._metrics.get(phase, {})
            windows[phase.value] = {
                "lifecycle_window": _CAPACITY_WINDOWS.get(phase, phase.value),
                "device": {k: metrics.get(k) for k in DEVICE_MEMORY_COMPONENTS},
                "host": {k: metrics.get(k) for k in HOST_MEMORY_COMPONENTS},
                **{k: metrics.get(k) for k in (*_PEAK_KEYS, *_TIME_KEYS)},
            }
        failure = self.first_failure
        return LifecycleEvidenceReport(
            tuple(self._transitions),
            self.events,
            windows,
            self.pool.reuse_checks(),
            dict(self.env_guards),
            dict(self.rematerialize_coverage),
            {name: dict(value) for name, value in self.engine_offload.items()},
            None if failure is None else {"type": type(failure).__name__, "message": str(failure)},
        )


def rollout_offload_tags(policy: OffloadPolicy) -> tuple[str, ...]:
    levels = policy.offload_rollout_level
    return tuple(
        tag
        for tag, requested in (
            ("weights", "weight" in levels),
            ("kv_cache", "kv_cache" in levels),
            ("cuda_graph", policy.cuda_graph_enabled or "kv_cache" in levels),
        )
        if requested
    )
