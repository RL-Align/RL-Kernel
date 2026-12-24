# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Training-engine parameter/optimizer sharding and offload lifecycle adapter.

RL-Kernel delegates actual sharding/offload mechanics to the selected training
engine (Megatron, DeepSpeed, or PyTorch FSDP) rather than implementing a custom
ZeRO/FSDP engine. This module provides fail-closed config validation, explicit
parameter/optimizer residency state machines, stream-synchronized NPU/CUDA/CPU
transfers, Task 40 full-weight gather/publish handoff, and per-rank accounting.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, TypeVar

import torch

from rl_engine.integrations.common.weights import WeightPublisher, WeightUpdateManifest

_T = TypeVar("_T")
_SUPPORTED_DEVICE_TYPES = frozenset({"npu", "cuda", "cpu"})


class OffloadError(RuntimeError):
    """Base error for sharding/offload lifecycle failures."""


class OffloadConfigError(ValueError):
    """Raised when sharding/offload configuration fails fail-closed validation."""


class OffloadStateError(OffloadError):
    """Raised on an illegal residency transition or step guard violation."""


class OffloadQuarantineError(OffloadStateError):
    """Raised when the controller is quarantined after a failed/corrupted transition."""


class OffloadIntegrityError(OffloadError):
    """Raised when restored parameter or optimizer metadata/checksums diverge."""


class EngineShardingStrategy(str, Enum):
    """Engine-owned sharding strategy delegated by RL-Kernel."""

    NONE = "none"
    MEGATRON_DISTRIBUTED_OPTIMIZER = "megatron_distributed_optimizer"
    DEEPSPEED_ZERO1 = "deepspeed_zero1"
    DEEPSPEED_ZERO2 = "deepspeed_zero2"
    DEEPSPEED_ZERO3 = "deepspeed_zero3"
    FSDP_SHARD_GRAD_OP = "fsdp_shard_grad_op"
    FSDP_FULL_SHARD = "fsdp_full_shard"


class OffloadScope(str, Enum):
    """Which training states participate in device <-> host offload."""

    NONE = "none"
    OPTIMIZER_ONLY = "optimizer_only"
    PARAMETERS_ONLY = "parameters_only"
    PARAMETERS_AND_OPTIMIZER = "parameters_and_optimizer"


class StateResidency(str, Enum):
    """Explicit lifecycle state for parameters and optimizer state."""

    RESIDENT_DEVICE = "resident_device"
    OFFLOADED_HOST = "offloaded_host"
    TRANSITIONING = "transitioning"
    QUARANTINED = "quarantined"


@dataclass(frozen=True)
class _StrategySpec:
    engine_family: str
    default_mechanism: str
    shards_parameters: bool
    shards_optimizer: bool
    zero_stage: int


_DS_Z12 = "deepspeed.runtime.zero.stage_1_and_2.DeepSpeedZeroOptimizer"
_STRATEGY_SPECS: Mapping[EngineShardingStrategy, _StrategySpec] = {
    EngineShardingStrategy.NONE: _StrategySpec(
        "pytorch", "pytorch.native_resident", False, False, 0
    ),
    EngineShardingStrategy.MEGATRON_DISTRIBUTED_OPTIMIZER: _StrategySpec(
        "megatron", "megatron.core.optimizer.distrib_optimizer.DistributedOptimizer", False, True, 1
    ),
    EngineShardingStrategy.DEEPSPEED_ZERO1: _StrategySpec(
        "deepspeed", f"{_DS_Z12}(1)", False, True, 1
    ),
    EngineShardingStrategy.DEEPSPEED_ZERO2: _StrategySpec(
        "deepspeed", f"{_DS_Z12}(2)", False, True, 2
    ),
    EngineShardingStrategy.DEEPSPEED_ZERO3: _StrategySpec(
        "deepspeed", "deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3", True, True, 3
    ),
    EngineShardingStrategy.FSDP_SHARD_GRAD_OP: _StrategySpec(
        "fsdp", "torch.distributed.fsdp.FullyShardedDataParallel(SHARD_GRAD_OP)", False, True, 2
    ),
    EngineShardingStrategy.FSDP_FULL_SHARD: _StrategySpec(
        "fsdp", "torch.distributed.fsdp.FullyShardedDataParallel(FULL_SHARD)", True, True, 3
    ),
}


@dataclass(frozen=True)
class DeviceSpec:
    """Backend-agnostic device spec supporting 'npu:N' even without torch_npu."""

    type: str
    index: Optional[int] = None

    def __str__(self) -> str:
        return f"{self.type}:{self.index}" if self.index is not None else self.type


def _require_strict_int(value: Any, name: str, *, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise OffloadConfigError(f"{name} must be int (not bool), got {type(value).__name__}")
    if value < min_value:
        raise OffloadConfigError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise OffloadConfigError(f"{name} must be bool, got {type(value).__name__}")
    return value


def _require_non_negative_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OffloadConfigError(f"{name} must be a real number, got {type(value).__name__}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise OffloadConfigError(f"{name} must be finite and >= 0.0, got {value!r}")
    return numeric


def _coerce_enum(value: Any, enum_cls: type[Enum], name: str) -> Any:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            return enum_cls(value)
        except ValueError as exc:
            valid = ", ".join(m.value for m in enum_cls)
            raise OffloadConfigError(f"unknown {name} {value!r}; expected: {valid}") from exc
    raise OffloadConfigError(f"{name} must be {enum_cls.__name__} or str, got {type(value)}")


def _parse_device_spec(raw: Any, name: str) -> DeviceSpec:
    if isinstance(raw, DeviceSpec):
        if raw.type not in _SUPPORTED_DEVICE_TYPES:
            raise OffloadConfigError(
                f"unsupported {name} {raw!r}; supported: {sorted(_SUPPORTED_DEVICE_TYPES)}"
            )
        if raw.type == "cpu" and raw.index is not None:
            raise OffloadConfigError(
                f"invalid {name} {raw!r}: CPU device must not specify an index"
            )
        return raw
    if isinstance(raw, torch.device):
        raw = str(raw)
    if not isinstance(raw, str) or not raw.strip():
        raise OffloadConfigError(f"{name} must be a non-empty device string, got {raw!r}")
    text = raw.strip().lower()
    if ":" in text:
        parts = text.split(":")
        if len(parts) != 2 or not parts[1].isdigit():
            raise OffloadConfigError(f"invalid {name} {raw!r}: expected '<type>' or '<type>:<idx>'")
        dev_type, index = parts[0], int(parts[1])
    else:
        dev_type, index = text, None
    if dev_type not in _SUPPORTED_DEVICE_TYPES:
        raise OffloadConfigError(
            f"unsupported {name} {raw!r}; supported: {sorted(_SUPPORTED_DEVICE_TYPES)}"
        )
    if dev_type == "cpu" and index is not None:
        raise OffloadConfigError(f"invalid {name} {raw!r}: CPU device must not specify an index")
    return DeviceSpec(type=dev_type, index=index)


@dataclass(frozen=True)
class ShardingOffloadConfig:
    """Validated, immutable configuration for engine-delegated sharding and offload."""

    strategy: EngineShardingStrategy = EngineShardingStrategy.NONE
    scope: OffloadScope = OffloadScope.NONE
    rank: int = 0
    world_size: int = 1
    data_parallel_size: int = 1
    tensor_parallel_size: int = 1
    pipeline_model_parallel_size: int = 1
    device: str = "cpu"
    host_device: str = "cpu"
    pin_memory: bool = False
    verify_checksum_on_restore: bool = False
    release_device_cache_on_offload: bool = True
    require_stream_sync: bool = True
    engine_mechanism: str = ""

    def __post_init__(self) -> None:
        strategy = _coerce_enum(self.strategy, EngineShardingStrategy, "strategy")
        scope = _coerce_enum(self.scope, OffloadScope, "scope")
        object.__setattr__(self, "strategy", strategy)
        object.__setattr__(self, "scope", scope)
        rank = _require_strict_int(self.rank, "rank", min_value=0)
        world_size = _require_strict_int(self.world_size, "world_size", min_value=1)
        dp_size = _require_strict_int(self.data_parallel_size, "data_parallel_size", min_value=1)
        tp_size = _require_strict_int(
            self.tensor_parallel_size, "tensor_parallel_size", min_value=1
        )
        pp_size = _require_strict_int(
            self.pipeline_model_parallel_size, "pipeline_model_parallel_size", min_value=1
        )
        if rank >= world_size:
            raise OffloadConfigError(f"rank ({rank}) must be < world_size ({world_size})")
        prod = dp_size * tp_size * pp_size
        if prod > world_size or world_size % prod != 0:
            raise OffloadConfigError(
                "dp*tp*pp must divide world_size "
                f"(dp={dp_size}, tp={tp_size}, pp={pp_size}, world={world_size})"
            )
        pin_memory = _require_strict_bool(self.pin_memory, "pin_memory")
        _require_strict_bool(self.verify_checksum_on_restore, "verify_checksum_on_restore")
        _require_strict_bool(
            self.release_device_cache_on_offload, "release_device_cache_on_offload"
        )
        _require_strict_bool(self.require_stream_sync, "require_stream_sync")
        dev_spec = _parse_device_spec(self.device, "device")
        host_spec = _parse_device_spec(self.host_device, "host_device")
        if host_spec.type != "cpu" or host_spec.index is not None:
            raise OffloadConfigError(f"host_device must be 'cpu', got {self.host_device!r}")
        if pin_memory and dev_spec.type == "cpu":
            raise OffloadConfigError("pin_memory=True is incompatible with CPU training device")
        if pin_memory and scope is OffloadScope.NONE:
            raise OffloadConfigError("pin_memory=True is incompatible with scope='none'")
        object.__setattr__(self, "device", str(dev_spec))
        object.__setattr__(self, "host_device", str(host_spec))
        if not isinstance(self.engine_mechanism, str):
            raise OffloadConfigError(
                f"engine_mechanism must be str, got {type(self.engine_mechanism).__name__}"
            )
        mechanism = self.engine_mechanism.strip() or _STRATEGY_SPECS[strategy].default_mechanism
        object.__setattr__(self, "engine_mechanism", mechanism)

    @property
    def _spec(self) -> _StrategySpec:
        return _STRATEGY_SPECS[self.strategy]

    @property
    def engine_family(self) -> str:
        return self._spec.engine_family

    @property
    def shards_parameters(self) -> bool:
        return self._spec.shards_parameters

    @property
    def shards_optimizer(self) -> bool:
        return self._spec.shards_optimizer

    @property
    def zero_stage(self) -> int:
        return self._spec.zero_stage

    @property
    def offloads_parameters(self) -> bool:
        return self.scope in (OffloadScope.PARAMETERS_ONLY, OffloadScope.PARAMETERS_AND_OPTIMIZER)

    @property
    def offloads_optimizer(self) -> bool:
        return self.scope in (OffloadScope.OPTIMIZER_ONLY, OffloadScope.PARAMETERS_AND_OPTIMIZER)

    @property
    def device_spec(self) -> DeviceSpec:
        return _parse_device_spec(self.device, "device")

    @property
    def host_device_spec(self) -> DeviceSpec:
        return _parse_device_spec(self.host_device, "host_device")

    @property
    def provenance(self) -> dict[str, Any]:
        fields = (
            "engine_family", "engine_mechanism", "shards_parameters", "shards_optimizer",
            "rank", "world_size", "data_parallel_size", "tensor_parallel_size",
            "pipeline_model_parallel_size", "device", "host_device", "pin_memory",
        )
        return {
            "delegated_to_engine": True,
            "custom_sharding_engine": False,
            "sharding_strategy": self.strategy.value,
            "offload_scope": self.scope.value,
            **{k: getattr(self, k) for k in fields},
        }

    def to_dict(self) -> dict[str, Any]:
        keys = (
            "rank", "world_size", "data_parallel_size", "tensor_parallel_size",
            "pipeline_model_parallel_size", "device", "host_device", "pin_memory",
            "verify_checksum_on_restore", "release_device_cache_on_offload",
            "require_stream_sync", "engine_mechanism",
        )
        return {
            **{k: getattr(self, k) for k in keys},
            "strategy": self.strategy.value,
            "scope": self.scope.value,
            "provenance": self.provenance,
        }


def _accel_module(device_type: str) -> Any | None:
    if device_type == "npu":
        mod = getattr(torch, "npu", None)
        is_avail = getattr(mod, "is_available", None)
        return mod if (mod is not None and callable(is_avail) and is_avail()) else None
    if device_type == "cuda" and torch.cuda.is_available():
        return torch.cuda
    return None


def _default_synchronize(device: DeviceSpec) -> None:
    mod = _accel_module(device.type)
    if mod is not None and hasattr(mod, "synchronize"):
        mod.synchronize(str(device))


def _default_empty_cache(device: DeviceSpec) -> None:
    mod = _accel_module(device.type)
    if mod is not None and hasattr(mod, "empty_cache"):
        mod.empty_cache()


def _default_mem_query(device: DeviceSpec, attr: str) -> int:
    mod = _accel_module(device.type)
    fn = getattr(mod, attr, None) if mod is not None else None
    return int(fn(str(device))) if callable(fn) else 0


def _default_memory_allocated(device: DeviceSpec) -> int:
    return _default_mem_query(device, "memory_allocated")


def _default_max_memory_allocated(device: DeviceSpec) -> int:
    return _default_mem_query(device, "max_memory_allocated")


def _default_transfer_tensor(
    tensor: torch.Tensor, target_device: DeviceSpec, *, pin_memory: bool = False
) -> torch.Tensor:
    detached = tensor.detach()
    if target_device.type == "cpu":
        if pin_memory:
            host = torch.empty(detached.shape, dtype=detached.dtype, device="cpu", pin_memory=True)
            host.copy_(detached, non_blocking=False)
            return host
        return detached.to(device="cpu", copy=True)
    return detached.to(device=str(target_device), copy=True)


@dataclass(frozen=True)
class DeviceRuntimeAdapter:
    """Device runtime hooks for stream sync, cache release, memory queries, and transfers."""

    synchronize: Callable[[DeviceSpec], None] = _default_synchronize
    empty_cache: Callable[[DeviceSpec], None] = _default_empty_cache
    memory_allocated: Callable[[DeviceSpec], int] = _default_memory_allocated
    max_memory_allocated: Callable[[DeviceSpec], int] = _default_max_memory_allocated
    transfer_tensor: Callable[..., torch.Tensor] = _default_transfer_tensor
    hardware_executed: Optional[bool] = None
    virtual_device_emulation: bool = False

    def is_hardware_executed(self, device: DeviceSpec) -> bool:
        if self.hardware_executed is not None:
            return bool(self.hardware_executed)
        if self.virtual_device_emulation:
            return False
        return _accel_module(device.type) is not None


def default_device_runtime() -> DeviceRuntimeAdapter:
    return DeviceRuntimeAdapter()


@dataclass(frozen=True)
class OffloadAccountingRecord:
    """Per-rank memory reduction and transfer/step timing accounting record.

    Memory reduction metrics are explicitly separated from transfer/step
    timings: memory savings alone never assert throughput speedup.
    """

    rank: int
    world_size: int
    step_index: int
    sharding_strategy: str
    offload_scope: str
    engine_mechanism: str
    device: str
    hardware_executed: bool
    device_memory_before_offload_bytes: int
    device_memory_after_offload_bytes: int
    device_memory_before_restore_bytes: int
    device_memory_after_restore_bytes: int
    peak_device_memory_bytes: int
    host_bytes_offloaded: int
    d2h_offload_time_ms: float
    h2d_restore_time_ms: float
    full_step_time_ms: float
    schema_version: str = "rlkernel.train_offload_accounting.v1"

    def __post_init__(self) -> None:
        rank = _require_strict_int(self.rank, "rank", min_value=0)
        world_size = _require_strict_int(self.world_size, "world_size", min_value=1)
        if rank >= world_size:
            raise OffloadConfigError(f"rank ({rank}) must be < world_size ({world_size})")
        _require_strict_int(self.step_index, "step_index", min_value=0)
        _require_strict_bool(self.hardware_executed, "hardware_executed")
        for field_name in (
            "device_memory_before_offload_bytes",
            "device_memory_after_offload_bytes",
            "device_memory_before_restore_bytes",
            "device_memory_after_restore_bytes",
            "peak_device_memory_bytes",
            "host_bytes_offloaded",
        ):
            _require_strict_int(getattr(self, field_name), field_name, min_value=0)
        for field_name in ("d2h_offload_time_ms", "h2d_restore_time_ms", "full_step_time_ms"):
            object.__setattr__(
                self, field_name, _require_non_negative_float(getattr(self, field_name), field_name)
            )

    @property
    def device_memory_freed_bytes(self) -> int:
        return self.device_memory_before_offload_bytes - self.device_memory_after_offload_bytes

    @property
    def device_memory_restored_delta_bytes(self) -> int:
        return self.device_memory_after_restore_bytes - self.device_memory_before_restore_bytes

    @property
    def total_transfer_overhead_ms(self) -> float:
        return self.d2h_offload_time_ms + self.h2d_restore_time_ms

    def to_dict(self) -> dict[str, Any]:
        top = (
            "schema_version", "rank", "world_size", "step_index", "sharding_strategy",
            "offload_scope", "engine_mechanism", "device", "hardware_executed",
        )
        mem = (
            "device_memory_before_offload_bytes", "device_memory_after_offload_bytes",
            "device_memory_freed_bytes", "device_memory_before_restore_bytes",
            "device_memory_after_restore_bytes", "device_memory_restored_delta_bytes",
            "peak_device_memory_bytes", "host_bytes_offloaded",
        )
        timing = (
            "d2h_offload_time_ms", "h2d_restore_time_ms",
            "total_transfer_overhead_ms", "full_step_time_ms",
        )
        mem_dict: dict[str, Any] = {k: getattr(self, k) for k in mem}
        mem_dict["claims_throughput_speedup"] = False
        return {
            **{k: getattr(self, k) for k in top},
            "memory_metrics": mem_dict,
            "timing_metrics": {k: getattr(self, k) for k in timing},
            "semantics": {"memory_reduction_implies_speedup": False},
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)


@dataclass(frozen=True)
class _TensorFingerprint:
    shape: tuple[int, ...]
    dtype: str
    numel: int
    nbytes: int
    origin_device_type: str
    sha256: Optional[str] = None


@dataclass(frozen=True)
class _TensorSlot:
    key: str
    get_tensor: Callable[[], torch.Tensor]
    set_tensor: Callable[[torch.Tensor], None]
    preserve_cpu_origin: bool = False


@dataclass(frozen=True)
class _AliasMember:
    key: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def _tensor_sha256(tensor: torch.Tensor) -> str:
    snap = tensor.detach()
    if snap.device.type != "cpu":
        snap = snap.cpu()
    nbytes = _tensor_nbytes(snap)
    if nbytes == 0:
        return hashlib.sha256(b"").hexdigest()
    if not snap.is_contiguous():
        snap = snap.contiguous()
    start = int(snap.storage_offset()) * int(snap.element_size())
    raw = torch.empty(0, dtype=torch.uint8, device="cpu").set_(
        snap.untyped_storage(), start, (nbytes,), (1,)
    )
    try:
        return hashlib.sha256(memoryview(raw.numpy())).hexdigest()
    except RuntimeError:
        return hashlib.sha256(bytes(raw.tolist())).hexdigest()


def _group_slots_by_storage(slots: list[_TensorSlot]) -> list[list[_TensorSlot]]:
    groups: list[list[_TensorSlot]] = []
    by_key: dict[tuple[str, int, int], list[_TensorSlot]] = {}
    for slot in slots:
        t = slot.get_tensor()
        st = t.untyped_storage()
        nbytes, ptr = int(st.nbytes()), int(st.data_ptr())
        if nbytes > 0 and ptr != 0:
            bucket = by_key.setdefault((str(t.device), ptr, nbytes), [])
            if not bucket:
                groups.append(bucket)
            bucket.append(slot)
        else:
            groups.append([slot])
    return groups


def _matches_device(actual: torch.device, expected: DeviceSpec) -> bool:
    if actual.type != expected.type:
        return False
    return expected.index is None or actual.index == expected.index


def _is_grad_slot_key(key: str) -> bool:
    return key.startswith(("grad:", "opt_grad:"))


def _expected_slot_device(
    slot: _TensorSlot,
    dest: DeviceSpec,
    *,
    fingerprint: Optional[_TensorFingerprint],
    tensor: Optional[torch.Tensor] = None,
) -> DeviceSpec:
    if slot.preserve_cpu_origin and dest.type != "cpu":
        if fingerprint is not None:
            if fingerprint.origin_device_type == "cpu" and fingerprint.shape == ():
                return DeviceSpec("cpu")
        elif tensor is not None and tensor.ndim == 0 and tensor.device.type == "cpu":
            return DeviceSpec("cpu")
    return dest


def _transfer_shared_storage_group(
    group: list[_TensorSlot],
    transfer_fn: Callable[..., torch.Tensor],
    target_device: DeviceSpec,
    *,
    pin_memory: bool,
) -> tuple[dict[str, torch.Tensor], int]:
    tensors = [(s.key, s.get_tensor()) for s in group]
    ref = tensors[0][1]
    st = ref.untyped_storage()
    nbytes = int(st.nbytes())
    raw = torch.empty(0, dtype=torch.uint8, device=ref.device).set_(st, 0, (nbytes,), (1,))
    moved = transfer_fn(raw, target_device, pin_memory=pin_memory)
    if (
        not isinstance(moved, torch.Tensor)
        or moved.dtype is not torch.uint8
        or not moved.is_contiguous()
        or int(moved.numel()) != nbytes
        or int(moved.storage_offset()) != 0
        or int(moved.untyped_storage().nbytes()) < nbytes
    ):
        detail = (
            f"dtype={moved.dtype}, contiguous={moved.is_contiguous()}, "
            f"numel={int(moved.numel())}, storage_offset={int(moved.storage_offset())}, "
            f"storage_nbytes={int(moved.untyped_storage().nbytes())}"
            if isinstance(moved, torch.Tensor)
            else type(moved).__name__
        )
        raise OffloadIntegrityError(
            "transfer_tensor returned invalid backing-storage layout: expected contiguous uint8 "
            f"tensor with numel={nbytes} and storage_offset=0, got ({detail})"
        )
    new_st = moved.untyped_storage()
    views = {
        k: torch.empty(0, dtype=t.dtype, device=moved.device).set_(
            new_st, t.storage_offset(), t.size(), t.stride()
        )
        for k, t in tensors
    }
    return views, nbytes


def _fingerprint_tensor(tensor: torch.Tensor, *, include_checksum: bool) -> _TensorFingerprint:
    return _TensorFingerprint(
        shape=tuple(int(d) for d in tensor.shape),
        dtype=str(tensor.dtype),
        numel=int(tensor.numel()),
        nbytes=_tensor_nbytes(tensor),
        origin_device_type=str(tensor.device.type),
        sha256=_tensor_sha256(tensor) if include_checksum else None,
    )


def _verify_fingerprint(
    label: str,
    tensor: torch.Tensor,
    expected: _TensorFingerprint,
    *,
    verify_checksum: bool,
    expected_device: Optional[DeviceSpec] = None,
) -> None:
    if expected_device is not None and not _matches_device(tensor.device, expected_device):
        raise OffloadIntegrityError(
            f"restored {label!r} device mismatch: expected {expected_device}, got {tensor.device}"
        )
    if tuple(int(d) for d in tensor.shape) != expected.shape:
        raise OffloadIntegrityError(
            f"restored {label!r} shape mismatch: expected {expected.shape}, "
            f"got {tuple(tensor.shape)}"
        )
    if str(tensor.dtype) != expected.dtype:
        raise OffloadIntegrityError(
            f"restored {label!r} dtype mismatch: expected {expected.dtype}, got {tensor.dtype}"
        )
    if int(tensor.numel()) != expected.numel or _tensor_nbytes(tensor) != expected.nbytes:
        raise OffloadIntegrityError(
            f"restored {label!r} size mismatch: expected {expected.nbytes}B, "
            f"got {_tensor_nbytes(tensor)}B"
        )
    if verify_checksum and expected.sha256 is not None:
        actual = _tensor_sha256(tensor)
        if actual != expected.sha256:
            raise OffloadIntegrityError(
                f"restored {label!r} checksum mismatch: expected {expected.sha256}, got {actual}"
            )


class _SnapshotStateModule(torch.nn.Module):
    def __init__(self, state: Mapping[str, torch.Tensor]) -> None:
        super().__init__()
        self._snapshot = dict(state)

    def state_dict(
        self,
        *args: Any,
        destination: Optional[dict[str, Any]] = None,
        prefix: str = "",
        keep_vars: bool = False,
    ) -> dict[str, Any]:
        del args
        target = destination if destination is not None else {}
        for name, tensor in self._snapshot.items():
            target[f"{prefix}{name}"] = tensor if keep_vars else tensor.detach()
        return target


class TrainStateOffloadController:
    """Independent parameter & optimizer offload lifecycle manager for training adapters."""

    def __init__(
        self,
        model: torch.nn.Module,
        config: ShardingOffloadConfig,
        *,
        optimizer: Optional[torch.optim.Optimizer] = None,
        runtime: Optional[DeviceRuntimeAdapter] = None,
        engine_offload_parameters_hook: Optional[Callable[[torch.nn.Module], None]] = None,
        engine_restore_parameters_hook: Optional[
            Callable[[torch.nn.Module, DeviceSpec], None]
        ] = None,
        engine_offload_optimizer_hook: Optional[Callable[[torch.optim.Optimizer], None]] = None,
        engine_restore_optimizer_hook: Optional[
            Callable[[torch.optim.Optimizer, DeviceSpec], None]
        ] = None,
        gather_full_parameters_hook: Optional[
            Callable[[torch.nn.Module], Mapping[str, torch.Tensor]]
        ] = None,
    ) -> None:
        if not isinstance(model, torch.nn.Module):
            raise TypeError(f"model must be torch.nn.Module, got {type(model).__name__}")
        if not isinstance(config, ShardingOffloadConfig):
            raise TypeError(f"config must be ShardingOffloadConfig, got {type(config).__name__}")
        if (engine_offload_parameters_hook is None) != (engine_restore_parameters_hook is None):
            raise OffloadConfigError(
                "engine_offload_parameters_hook and engine_restore_parameters_hook must be paired"
            )
        if (engine_offload_optimizer_hook is None) != (engine_restore_optimizer_hook is None):
            raise OffloadConfigError(
                "engine_offload_optimizer_hook and engine_restore_optimizer_hook must be paired"
            )
        self.model = model
        self.config = config
        self.optimizer = optimizer
        self.runtime = runtime or default_device_runtime()
        self._engine_offload_parameters_hook = engine_offload_parameters_hook
        self._engine_restore_parameters_hook = engine_restore_parameters_hook
        self._engine_offload_optimizer_hook = engine_offload_optimizer_hook
        self._engine_restore_optimizer_hook = engine_restore_optimizer_hook
        self._gather_full_parameters_hook = gather_full_parameters_hook
        self._states = {
            "parameters": StateResidency.RESIDENT_DEVICE,
            "optimizer": StateResidency.RESIDENT_DEVICE,
        }
        self._fingerprints: dict[str, dict[str, _TensorFingerprint]] = {
            "parameters": {},
            "optimizer": {},
        }
        self._tracked_opt_params: list[tuple[str, torch.Tensor]] = []
        self._alias_groups: dict[str, list[tuple[_AliasMember, ...]]] = {
            "parameters": [],
            "optimizer": [],
        }
        self._persistent_param_alias_groups: list[tuple[_AliasMember, ...]] = []
        self._quarantine_reason: Optional[str] = None
        self._accounting_history: list[OffloadAccountingRecord] = []
        self._step_counter = 0
        self._reset_step_acc()

    def _reset_step_acc(self) -> None:
        self._step_mem_before_offload = self._step_mem_after_offload = None
        self._step_mem_before_restore = self._step_mem_after_restore = None
        self._step_peak_mem = self._step_host_bytes_offloaded = 0
        self._step_d2h_ms = self._step_h2d_ms = self._step_full_step_ms = 0.0

    @property
    def parameter_state(self) -> StateResidency:
        return self._states["parameters"]

    @property
    def optimizer_state(self) -> StateResidency:
        return self._states["optimizer"]

    @property
    def quarantine_reason(self) -> Optional[str]:
        return self._quarantine_reason

    @property
    def accounting_history(self) -> tuple[OffloadAccountingRecord, ...]:
        return tuple(self._accounting_history)

    def _quarantine(self, target: str, reason: str) -> None:
        self._quarantine_reason = f"{target}: {reason}"
        self._states[target] = StateResidency.QUARANTINED

    def _check_not_quarantined(self) -> None:
        if StateResidency.QUARANTINED in self._states.values():
            raise OffloadQuarantineError(
                f"offload controller is QUARANTINED (parameters={self.parameter_state.value}, "
                f"optimizer={self.optimizer_state.value}, reason={self._quarantine_reason!r})"
            )

    def _resolve_device(self, device: Optional[DeviceSpec | torch.device | str]) -> DeviceSpec:
        return self.config.device_spec if device is None else _parse_device_spec(device, "device")

    def _sync_if_required(self, device: DeviceSpec) -> None:
        if self.config.require_stream_sync:
            self.runtime.synchronize(device)

    def _record_peak(self, device: DeviceSpec, *samples: int) -> None:
        self._step_peak_mem = max(
            self._step_peak_mem, self.runtime.max_memory_allocated(device), *samples
        )

    def _collect_parameter_slots(
        self, *, discover_opt_aliases: bool = False
    ) -> tuple[list[_TensorSlot], list[tuple[str, torch.Tensor]]]:
        slots: list[_TensorSlot] = []
        model_ids: set[int] = set()
        model_ptrs: set[int] = set()

        def _add(pkey: str, gkey: str, param: torch.Tensor, record: bool) -> None:
            if record:
                for t in (param.data, param.grad):
                    if t is not None and t.untyped_storage().nbytes() > 0:
                        if ptr := int(t.untyped_storage().data_ptr()):
                            model_ptrs.add(ptr)
            slots.append(
                _TensorSlot(pkey, lambda p=param: p.data, lambda t, p=param: setattr(p, "data", t))
            )
            if param.grad is not None:
                slots.append(
                    _TensorSlot(
                        gkey,
                        lambda p=param: p.grad,  # type: ignore[return-value]
                        lambda t, p=param: setattr(p, "grad", t),
                    )
                )

        for name, param in self.model.named_parameters(remove_duplicate=True):
            model_ids.add(id(param))
            _add(f"param:{name}", f"grad:{name}", param, True)
        if discover_opt_aliases and self.optimizer is not None:
            tracked: list[tuple[str, torch.Tensor]] = []
            seen = set(model_ids)
            for gi, group in enumerate(self.optimizer.param_groups):
                for pi, param in enumerate(group.get("params", ())):
                    if not isinstance(param, torch.Tensor) or id(param) in seen:
                        continue
                    seen.add(id(param))
                    if any(
                        t is not None
                        and t.untyped_storage().nbytes() > 0
                        and int(t.untyped_storage().data_ptr()) in model_ptrs
                        for t in (param.data, param.grad)
                    ):
                        tracked.append((f"opt_param:{gi}:{pi}", param))
        else:
            tracked = [] if discover_opt_aliases else list(self._tracked_opt_params)
        for key, param in tracked:
            _add(key, key.replace("opt_param:", "opt_grad:", 1), param, False)
        return slots, tracked

    def _inspect_slot_layout(
        self, target: str, slots: list[_TensorSlot], *, has_engine_hook: bool
    ) -> list[tuple[_AliasMember, ...]]:
        alias_groups: list[tuple[_AliasMember, ...]] = []
        for group in _group_slots_by_storage(slots):
            tensors = [(s.key, s.get_tensor()) for s in group]
            st_nbytes = int(tensors[0][1].untyped_storage().nbytes())
            has_full = any(
                t.storage_offset() == 0 and t.is_contiguous() and _tensor_nbytes(t) == st_nbytes
                for _, t in tensors
            )
            has_slice = any(
                t.storage_offset() != 0 or _tensor_nbytes(t) < st_nbytes for _, t in tensors
            )
            if (
                not has_engine_hook
                and self.config.strategy is not EngineShardingStrategy.NONE
                and has_slice
                and not has_full
            ):
                keys = ", ".join(k for k, _ in tensors)
                raise OffloadStateError(
                    f"refusing to offload slice/view {target} tensor(s) [{keys}] into unowned "
                    f"backing storage ({st_nbytes}B) under strategy={self.config.strategy.value!r} "
                    "without paired engine hooks or a tracked full-buffer owner"
                )
            if len(group) > 1:
                alias_groups.append(
                    tuple(
                        _AliasMember(
                            k,
                            t.dtype,
                            tuple(int(d) for d in t.shape),
                            tuple(int(s) for s in t.stride()),
                            int(t.storage_offset()),
                        )
                        for k, t in tensors
                    )
                )
        return alias_groups

    def _verify_aliases(
        self, alias_groups: list[tuple[_AliasMember, ...]], slots: list[_TensorSlot]
    ) -> None:
        if not alias_groups:
            return
        slot_map = {s.key: s for s in slots}
        for group in alias_groups:
            ptrs: set[int] = set()
            for m in group:
                slot = slot_map.get(m.key)
                if slot is None:
                    raise OffloadIntegrityError(f"shared-storage alias tensor {m.key!r} is missing")
                t = slot.get_tensor()
                st = t.untyped_storage()
                if st.nbytes() == 0 or st.data_ptr() == 0:
                    raise OffloadIntegrityError(f"alias tensor {m.key!r} has empty backing storage")
                ptrs.add(int(st.data_ptr()))
                if (
                    t.dtype != m.dtype
                    or tuple(int(d) for d in t.shape) != m.shape
                    or tuple(int(s) for s in t.stride()) != m.stride
                    or int(t.storage_offset()) != m.storage_offset
                ):
                    raise OffloadIntegrityError(f"alias view layout diverged for {m.key!r}")
            if len(ptrs) != 1:
                keys = ", ".join(m.key for m in group)
                raise OffloadIntegrityError(f"shared backing storage broken across [{keys}]")

    def _optimizer_slots(self) -> list[_TensorSlot]:
        if self.optimizer is None:
            return []
        slots: list[_TensorSlot] = []
        seen: set[int] = set()
        idx = 0
        for group in self.optimizer.param_groups:
            for param in group.get("params", ()):
                if id(param) in seen:
                    continue
                seen.add(id(param))
                pstate = self.optimizer.state.get(param)
                if isinstance(pstate, dict):
                    for key, val in pstate.items():
                        if isinstance(val, torch.Tensor):
                            slots.append(
                                _TensorSlot(
                                    f"opt[{idx}]:{key}",
                                    lambda st=pstate, k=key: st[k],
                                    lambda t, st=pstate, k=key: st.__setitem__(k, t),
                                    preserve_cpu_origin=True,
                                )
                            )
                idx += 1
        return slots

    def _offload_target(
        self, target: str, slots: list[_TensorSlot], engine_hook: Optional[Callable[[], None]]
    ) -> dict[str, Any]:
        device, host = self.config.device_spec, self.config.host_device_spec
        mem_before = self.runtime.memory_allocated(device)
        fingerprints = {
            s.key: _fingerprint_tensor(
                s.get_tensor(), include_checksum=self.config.verify_checksum_on_restore
            )
            for s in slots
        }
        self._states[target] = StateResidency.TRANSITIONING
        t0 = time.perf_counter()
        mutated, host_bytes = False, 0
        try:
            if engine_hook is not None:
                self._sync_if_required(device)
                mutated = True
                engine_hook()
                self._sync_if_required(device)
                host_bytes = sum(fp.nbytes for fp in fingerprints.values())
            else:
                staged: dict[str, torch.Tensor] = {}
                for group in _group_slots_by_storage(slots):
                    use_pin = self.config.pin_memory and any(
                        not s.preserve_cpu_origin
                        or s.get_tensor().device.type != "cpu"
                        or self.runtime.virtual_device_emulation
                        for s in group
                    )
                    if len(group) > 1:
                        views, nbytes = _transfer_shared_storage_group(
                            group, self.runtime.transfer_tensor, host, pin_memory=use_pin
                        )
                        staged.update(views)
                        host_bytes += nbytes
                    else:
                        slot = group[0]
                        staged[slot.key] = self.runtime.transfer_tensor(
                            slot.get_tensor(), host, pin_memory=use_pin
                        )
                        host_bytes += _tensor_nbytes(staged[slot.key])
                # Synchronize device stream BEFORE releasing device storage.
                self._sync_if_required(device)
                with torch.no_grad():
                    for slot in slots:
                        mutated = True
                        slot.set_tensor(staged[slot.key])
            if self.config.release_device_cache_on_offload:
                self.runtime.empty_cache(device)
        except Exception as exc:
            if mutated:
                self._quarantine(target, f"offload failed mid-transition: {exc}")
            else:
                self._states[target] = StateResidency.RESIDENT_DEVICE
            raise
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        mem_after = self.runtime.memory_allocated(device)
        self._fingerprints[target] = fingerprints
        self._states[target] = StateResidency.OFFLOADED_HOST
        if self._step_mem_before_offload is None:
            self._step_mem_before_offload = mem_before
        self._step_mem_after_offload = mem_after
        self._step_host_bytes_offloaded += host_bytes
        self._step_d2h_ms += elapsed_ms
        self._record_peak(device, mem_before, mem_after)
        return {
            "state": self._states[target].value, "tensor_count": len(fingerprints),
            "host_bytes_offloaded": host_bytes, "d2h_offload_time_ms": elapsed_ms,
            "device_memory_before_bytes": mem_before, "device_memory_after_bytes": mem_after,
        }

    def _restore_target(
        self,
        target: str,
        slots: list[_TensorSlot],
        device: Optional[DeviceSpec | torch.device | str],
        engine_hook: Optional[Callable[[DeviceSpec], None]],
    ) -> dict[str, Any]:
        dest = self._resolve_device(device)
        mem_before = self.runtime.memory_allocated(dest)
        expected = self._fingerprints[target]
        if len(slots) != len(expected) or {s.key for s in slots} != set(expected):
            self._quarantine(
                target, f"{target} tensor set mismatch: expected {len(expected)}, got {len(slots)}"
            )
            raise OffloadIntegrityError(self._quarantine_reason)
        self._states[target] = StateResidency.TRANSITIONING
        t0 = time.perf_counter()
        mutated_count = 0
        try:
            if engine_hook is not None:
                mutated_count = 1
                engine_hook(dest)
            else:
                with torch.no_grad():
                    for group in _group_slots_by_storage(slots):
                        keep_cpu = all(
                            s.preserve_cpu_origin
                            and expected[s.key].origin_device_type == "cpu"
                            and expected[s.key].shape == ()
                            and dest.type != "cpu"
                            and not self.runtime.virtual_device_emulation
                            for s in group
                        )
                        tensor_dest = DeviceSpec("cpu") if keep_cpu else dest
                        if len(group) > 1:
                            views, _ = _transfer_shared_storage_group(
                                group, self.runtime.transfer_tensor, tensor_dest, pin_memory=False
                            )
                            for slot in group:
                                slot.set_tensor(views[slot.key])
                                mutated_count += 1
                        else:
                            slot = group[0]
                            slot.set_tensor(
                                self.runtime.transfer_tensor(
                                    slot.get_tensor(), tensor_dest, pin_memory=False
                                )
                            )
                            mutated_count += 1
            # Synchronize device stream AFTER restore before verification/compute.
            self._sync_if_required(dest)
            for slot in slots:
                expected_dev = (
                    None
                    if self.runtime.virtual_device_emulation
                    else _expected_slot_device(slot, dest, fingerprint=expected[slot.key])
                )
                _verify_fingerprint(
                    slot.key,
                    slot.get_tensor(),
                    expected[slot.key],
                    verify_checksum=self.config.verify_checksum_on_restore,
                    expected_device=expected_dev,
                )
            self._verify_aliases(self._alias_groups[target], slots)
        except Exception as exc:
            if mutated_count > 0 or isinstance(exc, OffloadIntegrityError):
                self._quarantine(target, f"restore failed: {exc}")
            else:
                self._states[target] = StateResidency.OFFLOADED_HOST
            raise
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        mem_after = self.runtime.memory_allocated(dest)
        self._states[target] = StateResidency.RESIDENT_DEVICE
        if self._step_mem_before_restore is None:
            self._step_mem_before_restore = mem_before
        self._step_mem_after_restore = mem_after
        self._step_h2d_ms += elapsed_ms
        self._record_peak(dest, mem_before, mem_after)
        return {
            "state": self._states[target].value, "tensor_count": len(slots),
            "h2d_restore_time_ms": elapsed_ms,
            "device_memory_before_bytes": mem_before, "device_memory_after_bytes": mem_after,
        }

    def _require_state(self, target: str, expected: StateResidency, verb: str) -> None:
        if self._states[target] is not expected:
            raise OffloadStateError(
                f"cannot {verb} {target} from state {self._states[target].value!r}"
            )

    def offload_parameters(self) -> dict[str, Any]:
        """Offload model parameters from training device to host memory."""
        self._check_not_quarantined()
        if not self.config.offloads_parameters:
            raise OffloadStateError(
                f"parameter offload is disabled by scope={self.config.scope.value!r}"
            )
        self._require_state("parameters", StateResidency.RESIDENT_DEVICE, "offload")
        fn = self._engine_offload_parameters_hook
        hook = (lambda: fn(self.model)) if fn is not None else None
        slots, tracked_opt_params = self._collect_parameter_slots(discover_opt_aliases=True)
        alias_groups = self._inspect_slot_layout(
            "parameters", slots, has_engine_hook=hook is not None
        )
        result = self._offload_target("parameters", slots, hook)
        self._tracked_opt_params = tracked_opt_params
        self._alias_groups["parameters"] = alias_groups
        self._persistent_param_alias_groups = [
            data_group
            for group in alias_groups
            if len(data_group := tuple(m for m in group if not _is_grad_slot_key(m.key))) > 1
        ]
        return result

    def restore_parameters(
        self, device: Optional[DeviceSpec | torch.device | str] = None
    ) -> dict[str, Any]:
        """Restore offloaded model parameters back to the training device."""
        self._check_not_quarantined()
        self._require_state("parameters", StateResidency.OFFLOADED_HOST, "restore")
        fn = self._engine_restore_parameters_hook
        hook = (lambda d: fn(self.model, d)) if fn is not None else None
        slots, _ = self._collect_parameter_slots()
        return self._restore_target("parameters", slots, device, hook)

    def offload_optimizer(self) -> dict[str, Any]:
        """Offload optimizer state tensors from training device to host memory."""
        self._check_not_quarantined()
        if not self.config.offloads_optimizer:
            raise OffloadStateError(
                f"optimizer offload is disabled by scope={self.config.scope.value!r}"
            )
        if self.optimizer is None:
            raise OffloadStateError("cannot offload optimizer: no optimizer attached")
        self._require_state("optimizer", StateResidency.RESIDENT_DEVICE, "offload")
        opt, fn = self.optimizer, self._engine_offload_optimizer_hook
        hook = (lambda: fn(opt)) if fn is not None else None
        slots = self._optimizer_slots()
        alias_groups = self._inspect_slot_layout(
            "optimizer", slots, has_engine_hook=hook is not None
        )
        result = self._offload_target("optimizer", slots, hook)
        self._alias_groups["optimizer"] = alias_groups
        return result

    def restore_optimizer(
        self, device: Optional[DeviceSpec | torch.device | str] = None
    ) -> dict[str, Any]:
        """Restore offloaded optimizer state tensors back to the training device."""
        self._check_not_quarantined()
        if self.optimizer is None:
            raise OffloadStateError("cannot restore optimizer: no optimizer attached")
        self._require_state("optimizer", StateResidency.OFFLOADED_HOST, "restore")
        opt, fn = self.optimizer, self._engine_restore_optimizer_hook
        hook = (lambda d: fn(opt, d)) if fn is not None else None
        return self._restore_target("optimizer", self._optimizer_slots(), device, hook)

    def release_transient_buffers(
        self, device: Optional[DeviceSpec | torch.device | str] = None
    ) -> dict[str, Any]:
        """Synchronize device streams and release transient allocator caches."""
        self._check_not_quarantined()
        target = self._resolve_device(device)
        mem_before = self.runtime.memory_allocated(target)
        self._sync_if_required(target)
        self.runtime.empty_cache(target)
        mem_after = self.runtime.memory_allocated(target)
        self._record_peak(target, mem_before, mem_after)
        return {
            "device": str(target), "synchronized": self.config.require_stream_sync,
            "device_memory_before_bytes": mem_before, "device_memory_after_bytes": mem_after,
            "freed_bytes": mem_before - mem_after,
        }

    def assert_ready_for_step(self) -> None:
        """Fail closed if parameters or optimizer state are not resident on device."""
        self._check_not_quarantined()
        if self.parameter_state is not StateResidency.RESIDENT_DEVICE:
            raise OffloadStateError(
                f"training/optimizer step rejected: parameters are in state "
                f"{self.parameter_state.value!r}, expected 'resident_device'"
            )
        if (
            self.optimizer is not None
            and self.optimizer_state is not StateResidency.RESIDENT_DEVICE
        ):
            raise OffloadStateError(
                f"training/optimizer step rejected: optimizer state is in state "
                f"{self.optimizer_state.value!r}, expected 'resident_device'"
            )
        opt_slots = self._optimizer_slots() if self.optimizer is not None else []
        if not self.runtime.virtual_device_emulation:
            expected_dev = self.config.device_spec
            for name, param in self.model.named_parameters(remove_duplicate=True):
                if not _matches_device(param.device, expected_dev):
                    raise OffloadStateError(
                        f"parameter {name!r} resides on {param.device}, expected {expected_dev}"
                    )
                if param.grad is not None and not _matches_device(param.grad.device, expected_dev):
                    raise OffloadStateError(
                        f"gradient for {name!r} resides on {param.grad.device}, "
                        f"expected {expected_dev}"
                    )
            for key, param in self._tracked_opt_params:
                if not _matches_device(param.device, expected_dev):
                    raise OffloadStateError(
                        f"parameter {key!r} resides on {param.device}, expected {expected_dev}"
                    )
                if param.grad is not None and not _matches_device(param.grad.device, expected_dev):
                    raise OffloadStateError(
                        f"gradient for {key!r} resides on {param.grad.device}, "
                        f"expected {expected_dev}"
                    )
            opt_fps = self._fingerprints["optimizer"]
            for slot in opt_slots:
                tensor = slot.get_tensor()
                slot_expected = _expected_slot_device(
                    slot, expected_dev, fingerprint=opt_fps.get(slot.key), tensor=tensor
                )
                if not _matches_device(tensor.device, slot_expected):
                    raise OffloadStateError(
                        f"optimizer state {slot.key!r} resides on {tensor.device}, "
                        f"expected {slot_expected}"
                    )
        if self._persistent_param_alias_groups:
            self._verify_aliases(
                self._persistent_param_alias_groups, self._collect_parameter_slots()[0]
            )
        if opt_slots and self._alias_groups["optimizer"]:
            self._verify_aliases(self._alias_groups["optimizer"], opt_slots)

    def guarded_step(self, step_fn: Optional[Callable[[], _T]] = None) -> _T:
        """Execute a training or optimizer step only when all required states are resident."""
        self.assert_ready_for_step()
        t0 = time.perf_counter()
        if step_fn is not None:
            result = step_fn()
        elif self.optimizer is not None:
            result = self.optimizer.step()  # type: ignore[assignment]
        else:
            raise OffloadStateError("guarded_step requires step_fn when no optimizer is attached")
        self._step_full_step_ms += (time.perf_counter() - t0) * 1000.0
        dev = self.config.device_spec
        self._record_peak(dev, self.runtime.memory_allocated(dev))
        return result

    def record_step_time_ms(self, duration_ms: float) -> None:
        self._step_full_step_ms += _require_non_negative_float(duration_ms, "duration_ms")

    def finalize_step_accounting(
        self, *, step_index: Optional[int] = None
    ) -> OffloadAccountingRecord:
        """Finalize and append a per-rank accounting record for the current step."""
        resolved = (
            self._step_counter
            if step_index is None
            else _require_strict_int(step_index, "step_index", min_value=0)
        )
        dev = self.config.device_spec
        cur = self.runtime.memory_allocated(dev)
        b_off = cur if self._step_mem_before_offload is None else self._step_mem_before_offload
        a_off = b_off if self._step_mem_after_offload is None else self._step_mem_after_offload
        b_res = cur if self._step_mem_before_restore is None else self._step_mem_before_restore
        a_res = b_res if self._step_mem_after_restore is None else self._step_mem_after_restore
        peak = max(
            self._step_peak_mem,
            self.runtime.max_memory_allocated(dev),
            b_off,
            a_off,
            b_res,
            a_res,
            cur,
        )
        record = OffloadAccountingRecord(
            rank=self.config.rank, world_size=self.config.world_size, step_index=resolved,
            sharding_strategy=self.config.strategy.value, offload_scope=self.config.scope.value,
            engine_mechanism=self.config.engine_mechanism, device=self.config.device,
            hardware_executed=self.runtime.is_hardware_executed(dev),
            device_memory_before_offload_bytes=b_off, device_memory_after_offload_bytes=a_off,
            device_memory_before_restore_bytes=b_res, device_memory_after_restore_bytes=a_res,
            peak_device_memory_bytes=peak, host_bytes_offloaded=self._step_host_bytes_offloaded,
            d2h_offload_time_ms=self._step_d2h_ms, h2d_restore_time_ms=self._step_h2d_ms,
            full_step_time_ms=self._step_full_step_ms,
        )
        self._accounting_history.append(record)
        self._step_counter = resolved + 1
        self._reset_step_acc()
        return record

    def export_full_weight_snapshot(
        self,
        *,
        target_device: Optional[DeviceSpec | torch.device | str] = None,
        preserve_residency: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Export a clean full-weight parameter snapshot without mutating optimizer state."""
        self._check_not_quarantined()
        if StateResidency.TRANSITIONING in self._states.values():
            raise OffloadStateError("cannot export weights during an active state transition")
        dest = None if target_device is None else _parse_device_spec(target_device, "target_device")
        needs_gather = (
            (self.config.shards_parameters and self.config.world_size > 1)
            or self.config.tensor_parallel_size > 1
            or self.config.pipeline_model_parallel_size > 1
        )
        if needs_gather and self._gather_full_parameters_hook is None:
            raise OffloadStateError(
                f"strategy={self.config.strategy.value!r} (world_size={self.config.world_size}, "
                f"tp={self.config.tensor_parallel_size}, "
                f"pp={self.config.pipeline_model_parallel_size}) requires an engine-supplied "
                "gather_full_parameters_hook to export a full-weight snapshot"
            )
        was_offloaded = self.parameter_state is StateResidency.OFFLOADED_HOST
        restored_for_gather = False
        try:
            if self._gather_full_parameters_hook is not None:
                if was_offloaded:
                    self.restore_parameters()
                    restored_for_gather = True
                raw_state = self._gather_full_parameters_hook(self.model)
                if not isinstance(raw_state, Mapping) or not raw_state:
                    raise OffloadStateError(
                        "gather_full_parameters_hook must return a non-empty tensor mapping"
                    )
            else:
                raw_state = self.model.state_dict()
                if not raw_state:
                    raise OffloadStateError("model state_dict produced no tensors for snapshot")
            snapshot: dict[str, torch.Tensor] = {}
            for name, value in raw_state.items():
                if not isinstance(value, torch.Tensor):
                    raise OffloadStateError(
                        f"snapshot entry {name!r} is {type(value).__name__}, expected torch.Tensor"
                    )
                cloned = value.detach().clone(memory_format=torch.preserve_format)
                if dest is not None and str(cloned.device) != str(dest):
                    cloned = cloned.to(device=str(dest), copy=True)
                snapshot[str(name)] = cloned
            return snapshot
        finally:
            if (
                restored_for_gather
                and preserve_residency
                and self.parameter_state is StateResidency.RESIDENT_DEVICE
                and self.config.offloads_parameters
            ):
                self.offload_parameters()

    def prepare_weight_publish(
        self,
        weight_bridge: WeightPublisher,
        *,
        weight_version: int,
        metadata: Optional[Mapping[str, Any]] = None,
        target_device: Optional[DeviceSpec | torch.device | str] = None,
        preserve_residency: bool = True,
    ) -> WeightUpdateManifest:
        """Gather/snapshot full weights and publish through the Task 40 weight bridge."""
        version = _require_strict_int(weight_version, "weight_version", min_value=0)
        snapshot = self.export_full_weight_snapshot(
            target_device=target_device, preserve_residency=preserve_residency
        )
        manifest_metadata = dict(metadata or {})
        layout = {
            "kind": "full-state", "world_size": self.config.world_size, "rank": self.config.rank,
            "tensor_parallel_size": 1, "data_parallel_size": self.config.data_parallel_size,
            "zero_stage": self.config.zero_stage,
        }
        if isinstance(manifest_metadata.get("layout"), Mapping):
            layout.update(dict(manifest_metadata["layout"]))
        manifest_metadata["layout"] = layout
        export_method = (
            "engine_gather_hook"
            if self._gather_full_parameters_hook is not None
            else "model_state_dict"
        )
        manifest_metadata["sharding_offload"] = {
            **self.config.provenance, "export_method": export_method,
            "tensor_count": len(snapshot),
            "parameter_state_after_export": self.parameter_state.value,
            "optimizer_state_after_export": self.optimizer_state.value,
        }
        return weight_bridge.publish(
            _SnapshotStateModule(snapshot), weight_version=version, metadata=manifest_metadata
        )


def build_deepspeed_offload_controller(
    model: torch.nn.Module,
    *,
    zero_stage: int,
    scope: OffloadScope = OffloadScope.OPTIMIZER_ONLY,
    optimizer: Optional[torch.optim.Optimizer] = None,
    rank: int = 0,
    world_size: int = 1,
    device: str = "cpu",
    pin_memory: bool = False,
    verify_checksum_on_restore: bool = False,
    **controller_kwargs: Any,
) -> TrainStateOffloadController:
    """Build a controller wired to DeepSpeed ZeRO stage 0/1/2/3."""
    stage = _require_strict_int(zero_stage, "zero_stage", min_value=0)
    by_stage = (
        EngineShardingStrategy.NONE, EngineShardingStrategy.DEEPSPEED_ZERO1,
        EngineShardingStrategy.DEEPSPEED_ZERO2, EngineShardingStrategy.DEEPSPEED_ZERO3,
    )
    if stage >= len(by_stage):
        raise OffloadConfigError(f"unsupported DeepSpeed zero_stage: {stage}; expected 0..3")
    cfg = ShardingOffloadConfig(
        strategy=by_stage[stage], scope=scope, rank=rank, world_size=world_size,
        data_parallel_size=world_size, tensor_parallel_size=1, device=device,
        pin_memory=pin_memory, verify_checksum_on_restore=verify_checksum_on_restore,
    )
    return TrainStateOffloadController(model, cfg, optimizer=optimizer, **controller_kwargs)


def build_fsdp_offload_controller(
    model: torch.nn.Module,
    *,
    full_shard: bool = True,
    scope: OffloadScope = OffloadScope.PARAMETERS_AND_OPTIMIZER,
    optimizer: Optional[torch.optim.Optimizer] = None,
    rank: int = 0,
    world_size: int = 1,
    device: str = "cpu",
    pin_memory: bool = False,
    verify_checksum_on_restore: bool = False,
    **controller_kwargs: Any,
) -> TrainStateOffloadController:
    """Build a controller wired to PyTorch FSDP sharding/offload hooks."""
    strategy = (
        EngineShardingStrategy.FSDP_FULL_SHARD
        if _require_strict_bool(full_shard, "full_shard")
        else EngineShardingStrategy.FSDP_SHARD_GRAD_OP
    )
    cfg = ShardingOffloadConfig(
        strategy=strategy, scope=scope, rank=rank, world_size=world_size,
        data_parallel_size=world_size, tensor_parallel_size=1, device=device,
        pin_memory=pin_memory, verify_checksum_on_restore=verify_checksum_on_restore,
    )
    return TrainStateOffloadController(model, cfg, optimizer=optimizer, **controller_kwargs)


__all__ = [
    "DeviceRuntimeAdapter",
    "DeviceSpec",
    "EngineShardingStrategy",
    "OffloadAccountingRecord",
    "OffloadConfigError",
    "OffloadError",
    "OffloadIntegrityError",
    "OffloadQuarantineError",
    "OffloadScope",
    "OffloadStateError",
    "ShardingOffloadConfig",
    "StateResidency",
    "TrainStateOffloadController",
    "build_deepspeed_offload_controller",
    "build_fsdp_offload_controller",
    "default_device_runtime",
]
