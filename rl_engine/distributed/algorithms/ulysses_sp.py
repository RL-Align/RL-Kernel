# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Ulysses sequence-parallel token/head all-to-all exchange and autograd."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch

from rl_engine.validation.common.tensor_comparison import dtype_name, json_safe

_SUPPORTED_ACT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_CANONICAL_RECORD_KEYS = {
    "op",
    "direction",
    "validation_ok",
    "general_errors",
    "topology",
    "sp_rank",
    "layout_meta",
    "device_type",
    "roles",
    "input_split_sizes",
    "output_split_sizes",
    "transport",
}
_ROLE_KEYS = {
    "name",
    "global_heads",
    "head_dim",
    "dtype",
    "observed_shape",
    "original_shape",
    "error",
}
_TRANSPORT_OBSERVE_KEYS = {
    "backend",
    "backend_supported",
    "backend_device_type",
    "api_available",
    "group_rank",
    "group_world_size",
    "configured_device",
    "current_cuda_device",
    "observe_error",
}


class UlyssesSPError(Exception):
    """Base error for invalid Ulysses SP usage or unsupported configuration."""


class UlyssesSPPreflightError(UlyssesSPError, ValueError):
    """Synchronized observation/preflight validation failure."""


class UlyssesSPUnavailable(UlyssesSPError, RuntimeError):
    """Local distributed/transport runtime failure."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nested_tensor(tensor: torch.Tensor) -> bool:
    """Detect nested tensors without touching shape metadata."""
    return bool(getattr(tensor, "is_nested", False))


@dataclass(frozen=True)
class UlyssesSPTopology:
    """Immutable Ulysses topology: rank-order token shards and head divisibility."""

    sp_size: int
    sp_rank: int
    shard_lengths: tuple[int, ...]

    def __post_init__(self) -> None:
        if not _is_int(self.sp_size) or self.sp_size <= 0:
            raise UlyssesSPError("sp_size must be a positive int")
        if not _is_int(self.sp_rank) or not (0 <= self.sp_rank < self.sp_size):
            raise UlyssesSPError("sp_rank must satisfy 0 <= sp_rank < sp_size")
        if isinstance(self.shard_lengths, (str, bytes)) or not isinstance(
            self.shard_lengths, (list, tuple)
        ):
            raise UlyssesSPError("shard_lengths must be a list/tuple of ints")
        shards = tuple(self.shard_lengths)
        if len(shards) != self.sp_size:
            raise UlyssesSPError("shard_lengths length must equal sp_size")
        for value in shards:
            if not _is_int(value) or value < 0:
                raise UlyssesSPError("shard_lengths entries must be nonnegative ints")
        if sum(shards) <= 0:
            raise UlyssesSPError("global token count must be positive")
        object.__setattr__(self, "shard_lengths", shards)

    @classmethod
    def equal(cls, sp_size: int, total_tokens: int, sp_rank: int = 0) -> "UlyssesSPTopology":
        if not _is_int(sp_size) or sp_size <= 0:
            raise UlyssesSPError("sp_size must be a positive int")
        if not _is_int(total_tokens) or total_tokens <= 0 or total_tokens % sp_size:
            raise UlyssesSPError("total_tokens must be a positive multiple of sp_size")
        per = total_tokens // sp_size
        return cls(sp_size=sp_size, sp_rank=sp_rank, shard_lengths=tuple([per] * sp_size))

    @property
    def total_tokens(self) -> int:
        return sum(self.shard_lengths)

    @property
    def local_tokens(self) -> int:
        return self.shard_lengths[self.sp_rank]

    def token_range(self, rank: int | None = None) -> tuple[int, int]:
        r = self.sp_rank if rank is None else rank
        if not _is_int(r) or not (0 <= r < self.sp_size):
            raise UlyssesSPError("rank must satisfy 0 <= rank < sp_size")
        start = sum(self.shard_lengths[:r])
        return start, start + self.shard_lengths[r]

    def local_heads(self, num_heads: int, *, name: str = "num_heads") -> int:
        if not _is_int(num_heads) or num_heads <= 0:
            raise UlyssesSPError(f"{name} must be a positive int")
        if num_heads % self.sp_size:
            raise UlyssesSPError(f"{name} must be divisible by sp_size")
        return num_heads // self.sp_size

    def head_range(
        self, num_heads: int, rank: int | None = None, *, name: str = "num_heads"
    ) -> tuple[int, int]:
        local = self.local_heads(num_heads, name=name)
        r = self.sp_rank if rank is None else rank
        if not _is_int(r) or not (0 <= r < self.sp_size):
            raise UlyssesSPError("rank must satisfy 0 <= rank < sp_size")
        return r * local, local

    def to_dict(self) -> dict[str, Any]:
        start, end = self.token_range()
        return {
            "sp_size": self.sp_size,
            "sp_rank": self.sp_rank,
            "shard_lengths": list(self.shard_lengths),
            "total_tokens": self.total_tokens,
            "local_tokens": self.local_tokens,
            "token_range": [start, end],
        }

    def cross_rank_dict(self) -> dict[str, Any]:
        return {
            "sp_size": self.sp_size,
            "shard_lengths": list(self.shard_lengths),
            "total_tokens": self.total_tokens,
        }


@runtime_checkable
class UlyssesSPTransport(Protocol):
    """Transport protocol for Ulysses exchanges."""

    rank: int
    world_size: int

    def observe(self) -> dict[str, Any]: ...

    def preflight(self, local_record: dict[str, Any]) -> Sequence[dict[str, Any]]: ...

    def all_to_all_single(
        self,
        input: torch.Tensor,
        *,
        input_split_sizes: Sequence[int],
        output_split_sizes: Sequence[int],
    ) -> torch.Tensor: ...


@dataclass(frozen=True)
class UlyssesRoleObservation:
    """One wire-format exchange role observation."""

    name: str
    tensor: torch.Tensor | None
    expected_global_heads: int | None = None
    expected_head_dim: int | None = None
    original_shape: tuple[int, ...] | None = None
    error: str | None = None


def _canonical_layout_meta(layout_meta: Any, errors: list[str]) -> dict[str, Any]:
    if layout_meta is None:
        return {}
    if not isinstance(layout_meta, Mapping):
        errors.append("layout_meta must be a mapping or None")
        return {}
    try:
        normalized = json_safe(dict(layout_meta))
    except (TypeError, ValueError) as exc:
        errors.append(f"layout_meta is not JSON-safe: {exc}")
        return {}
    if not isinstance(normalized, dict):
        errors.append("layout_meta must normalize to a dict")
        return {}
    return normalized


def _validate_transport_capability(transport: Any) -> None:
    for method in ("observe", "preflight", "all_to_all_single"):
        if not callable(getattr(transport, method, None)):
            raise UlyssesSPUnavailable(f"supplied transport is missing callable {method}()")
    for attr in ("rank", "world_size"):
        if not hasattr(transport, attr):
            raise UlyssesSPUnavailable(f"supplied transport is missing {attr}")


def _resolve_transport(group: Any, transport: Any) -> Any:
    if transport is not None:
        _validate_transport_capability(transport)
        return transport
    from rl_engine.distributed.transports.ulysses import TorchDistributedUlyssesTransport

    return TorchDistributedUlyssesTransport(group=group)


def _validate_transport_snapshot(
    snapshot: Any,
    topology: UlyssesSPTopology,
    transport: Any,
    device_type: str | None,
    errors: list[str],
    *,
    group_supplied: bool,
    common_device: torch.device | None = None,
) -> tuple[str | None, str | None]:
    """Validate an observe() snapshot; return (canonical_backend, canonical_configured_device)."""
    if not isinstance(snapshot, Mapping):
        errors.append("transport.observe() must return a dict")
        return None, None
    missing = sorted(_TRANSPORT_OBSERVE_KEYS - set(snapshot.keys()))
    if missing:
        errors.append(f"transport observation missing keys: {missing}")
        return None, None
    if snapshot["observe_error"] not in (None, ""):
        errors.append(f"transport observe_error: {snapshot['observe_error']}")
    backend = snapshot["backend"]
    if not isinstance(backend, str):
        errors.append("transport backend must be a string")
        return None, None
    canonical_backend = backend.lower()
    if torch.version.hip is not None and canonical_backend == "nccl":
        canonical_backend = "rccl"
    if backend != canonical_backend:
        errors.append("transport backend must already be canonical lowercase/HIP-normalized")
    supported = canonical_backend in {"gloo", "nccl"}
    expected_device_type = {"gloo": "cpu", "nccl": "cuda", "rccl": "cuda"}.get(canonical_backend)
    if (
        not isinstance(snapshot["backend_supported"], bool)
        or snapshot["backend_supported"] != supported
    ):
        errors.append("transport backend_supported does not match backend")
    if snapshot["backend_device_type"] != expected_device_type:
        errors.append("transport backend_device_type does not match backend")
    if not supported:
        errors.append(f"unsupported transport backend {canonical_backend!r}")
    if snapshot["backend_supported"] is not True:
        errors.append("transport backend_supported must be true")
    if snapshot["api_available"] is not True:
        errors.append("transport api_available must be true")
    group_rank = snapshot["group_rank"]
    group_world = snapshot["group_world_size"]
    if not _is_int(group_rank) or not _is_int(group_world):
        errors.append("transport group_rank/group_world_size must be ints")
    else:
        if group_rank != topology.sp_rank:
            errors.append("transport group_rank must equal topology.sp_rank")
        if group_world != topology.sp_size:
            errors.append("transport group_world_size must equal topology.sp_size")
        if not _is_int(getattr(transport, "rank", None)) or transport.rank != topology.sp_rank:
            errors.append("transport.rank must equal topology.sp_rank")
        if (
            not _is_int(getattr(transport, "world_size", None))
            or transport.world_size != topology.sp_size
        ):
            errors.append("transport.world_size must equal topology.sp_size")
    if snapshot["backend_device_type"] != device_type:
        errors.append("transport backend_device_type must match role tensor device type")
    configured = snapshot["configured_device"]
    if configured is not None:
        if (
            not isinstance(configured, str)
            or configured not in {"cpu"}
            and not (configured.startswith("cuda:") and configured[5:].isdigit())
        ):
            errors.append("configured_device must be None, 'cpu', or 'cuda:<idx>'")
    current = snapshot["current_cuda_device"]
    if expected_device_type == "cuda":
        if not _is_int(current) or current < 0:
            errors.append("CUDA transport requires nonnegative int current_cuda_device")
        if configured is not None and configured != f"cuda:{current}":
            errors.append("CUDA configured_device must match current_cuda_device")
        if device_type != "cuda":
            errors.append("CUDA backend requires CUDA role tensors")
        if common_device is not None and common_device.type == "cuda" and _is_int(current):
            if common_device.index != current:
                errors.append("role tensor device index must equal current_cuda_device")
    elif expected_device_type == "cpu":
        if configured not in (None, "cpu"):
            errors.append("Gloo requires configured_device None or 'cpu'")
        if device_type != "cpu":
            errors.append("Gloo backend requires CPU role tensors")
    if current is not None and (not _is_int(current) or current < 0):
        errors.append("current_cuda_device must be None or nonnegative int")
    if group_supplied:
        errors.append("group and transport must not both be supplied")
    return canonical_backend, configured


def _split_arrays(direction: str, topology: UlyssesSPTopology) -> tuple[list[int], list[int]]:
    if direction == "seq_to_head":
        return [topology.local_tokens] * topology.sp_size, list(topology.shard_lengths)
    return list(topology.shard_lengths), [topology.local_tokens] * topology.sp_size


def _build_local_record(
    observations: Sequence[UlyssesRoleObservation],
    topology: UlyssesSPTopology,
    *,
    direction: str,
    op: Any,
    general_errors: Sequence[str],
    layout_meta: Any,
    transport: Any,
    group_supplied: bool,
    validate_transport: bool,
) -> tuple[dict[str, Any], list[torch.Tensor | None]]:
    errors: list[str] = []
    if not isinstance(op, str) or not op:
        errors.append("op must be a nonempty str")
    if isinstance(general_errors, (str, bytes)) or not isinstance(general_errors, Sequence):
        errors.append("general_errors must be a sequence of strings")
        base_errors: list[str] = []
    else:
        base_errors = list(general_errors)
        if any(not isinstance(item, str) for item in base_errors):
            errors.append("general_errors entries must be strings")
            base_errors = [str(item) for item in base_errors]
    errors.extend(base_errors)
    canonical_meta = _canonical_layout_meta(layout_meta, errors)
    if (
        isinstance(observations, (str, bytes))
        or not isinstance(observations, Sequence)
        or not observations
    ):
        errors.append("observations must be a nonempty sequence of UlyssesRoleObservation")
        observations = []
    role_entries: list[dict[str, Any]] = []
    role_tensors: list[torch.Tensor | None] = []
    seen_names: set[str] = set()
    tensors_for_device: list[torch.Tensor] = []
    for index, obs in enumerate(observations):
        if not isinstance(obs, UlyssesRoleObservation):
            errors.append(f"observation[{index}] is not a UlyssesRoleObservation")
            continue
        role_errors: list[str] = []
        if not isinstance(obs.name, str) or not obs.name:
            role_errors.append("role name must be a nonempty str")
        elif obs.name in seen_names:
            role_errors.append(f"duplicate role name {obs.name!r}")
        else:
            seen_names.add(obs.name)
        if obs.error is not None:
            if not isinstance(obs.error, str):
                role_errors.append("role error must be a string or None")
            else:
                role_errors.append(obs.error)
        expected_heads_valid = (
            obs.expected_global_heads is not None
            and _is_int(obs.expected_global_heads)
            and obs.expected_global_heads > 0
        )
        if obs.expected_global_heads is not None and not expected_heads_valid:
            role_errors.append("expected_global_heads must be a positive int or None")
        expected_dim_valid = (
            obs.expected_head_dim is not None
            and _is_int(obs.expected_head_dim)
            and obs.expected_head_dim > 0
        )
        if obs.expected_head_dim is not None and not expected_dim_valid:
            role_errors.append("expected_head_dim must be a positive int or None")
        original_shape_norm: tuple[int, ...] | None = None
        if obs.original_shape is not None:
            if isinstance(obs.original_shape, (str, bytes)) or not isinstance(
                obs.original_shape, (tuple, list)
            ):
                role_errors.append("original_shape must be a tuple of nonnegative ints")
            else:
                shape = tuple(obs.original_shape)
                if any(not _is_int(v) or v < 0 for v in shape):
                    role_errors.append("original_shape must contain nonnegative ints")
                else:
                    original_shape_norm = shape
        tensor = obs.tensor
        dtype_str: str | None = None
        observed_shape: list[int] | None = None
        resolved_heads: int | None = None
        resolved_dim: int | None = None
        if not isinstance(tensor, torch.Tensor):
            role_errors.append("role tensor must be a torch.Tensor")
            tensor = None
        elif _is_nested_tensor(tensor):
            role_errors.append("role tensor must be a dense tensor, not a nested tensor")
            if tensor.dtype in _SUPPORTED_ACT_DTYPES:
                dtype_str = dtype_name(tensor.dtype)
            if expected_heads_valid:
                resolved_heads = obs.expected_global_heads
            if expected_dim_valid:
                resolved_dim = obs.expected_head_dim
            tensors_for_device.append(tensor)
        else:
            observed_shape = list(tensor.shape)
            if tensor.layout != torch.strided:
                role_errors.append("role tensor must be strided")
            if tensor.dtype not in _SUPPORTED_ACT_DTYPES:
                role_errors.append("role tensor dtype must be FP32/BF16/FP16")
            else:
                dtype_str = dtype_name(tensor.dtype)
            if tensor.ndim != 3:
                role_errors.append("wire role tensor must be 3-D")
            else:
                tokens, heads, head_dim = tensor.shape
                if tokens < 0 or heads <= 0 or head_dim <= 0:
                    role_errors.append(
                        "role tensor must have nonnegative tokens and positive heads/dim"
                    )
                expected_tokens = (
                    topology.local_tokens if direction == "seq_to_head" else topology.total_tokens
                )
                if tokens != expected_tokens:
                    role_errors.append(
                        f"expected {expected_tokens} tokens for {direction}, got {tokens}"
                    )
                if expected_heads_valid:
                    if obs.expected_global_heads % topology.sp_size:
                        role_errors.append("expected_global_heads must be divisible by sp_size")
                    expected_heads = (
                        obs.expected_global_heads
                        if direction == "seq_to_head"
                        else obs.expected_global_heads // topology.sp_size
                    )
                    if heads != expected_heads:
                        role_errors.append("unexpected local/global head count")
                    resolved_heads = obs.expected_global_heads
                elif obs.expected_global_heads is None:
                    if direction == "seq_to_head":
                        if heads % topology.sp_size:
                            role_errors.append("inferred global heads must be divisible by sp_size")
                        resolved_heads = heads
                    else:
                        resolved_heads = heads * topology.sp_size
                if expected_dim_valid and head_dim != obs.expected_head_dim:
                    role_errors.append("unexpected head_dim")
                if obs.expected_head_dim is None:
                    resolved_dim = head_dim
                elif expected_dim_valid:
                    resolved_dim = obs.expected_head_dim
            tensors_for_device.append(tensor)
        role_entries.append(
            {
                "name": obs.name if isinstance(obs.name, str) else str(obs.name),
                "global_heads": resolved_heads,
                "head_dim": resolved_dim,
                "dtype": dtype_str,
                "observed_shape": observed_shape,
                "original_shape": (
                    list(original_shape_norm) if original_shape_norm is not None else None
                ),
                "error": "; ".join(role_errors) if role_errors else None,
            }
        )
        if role_errors:
            errors.extend(f"role {obs.name!r}: {e}" for e in role_errors)
        role_tensors.append(tensor if tensor is not None else None)
    device_type: str | None = None
    common_device: torch.device | None = None
    if tensors_for_device:
        devices = {t.device for t in tensors_for_device}
        if len(devices) != 1:
            errors.append("all role tensors must share one exact device")
        else:
            device = next(iter(devices))
            if device.type not in {"cpu", "cuda"}:
                errors.append(f"unsupported role device type {device.type!r}")
            else:
                device_type = device.type
                common_device = device
    input_splits, output_splits = _split_arrays(direction, topology)
    transport_snapshot: Any = None
    if validate_transport:
        try:
            transport_snapshot = transport.observe()
        except Exception as exc:  # custom transport contract boundary
            transport_snapshot = {"observe_error": f"{type(exc).__name__}: {exc}"}
        _validate_transport_snapshot(
            transport_snapshot,
            topology,
            transport,
            device_type,
            errors,
            group_supplied=group_supplied,
            common_device=common_device,
        )
    record = {
        "op": op if isinstance(op, str) else "",
        "direction": direction,
        "validation_ok": not errors,
        "general_errors": errors,
        "topology": topology.cross_rank_dict(),
        "sp_rank": topology.sp_rank,
        "layout_meta": canonical_meta,
        "device_type": device_type,
        "roles": role_entries,
        "input_split_sizes": input_splits,
        "output_split_sizes": output_splits,
        "transport": transport_snapshot,
    }
    return record, role_tensors


def _validate_record_fields(
    record: dict[str, Any], index: int
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    if set(record.keys()) != _CANONICAL_RECORD_KEYS:
        return None, [f"rank index {index}: record keys do not match schema"]
    op = record["op"]
    if not isinstance(op, str) or not op:
        errors.append(f"rank {index}: op must be a nonempty str")
    direction = record["direction"]
    if not isinstance(direction, str) or direction not in {"seq_to_head", "head_to_seq"}:
        errors.append(f"rank {index}: invalid direction")
    validation_ok = record["validation_ok"]
    if not isinstance(validation_ok, bool):
        errors.append(f"rank {index}: validation_ok must be bool")
    elif not validation_ok:
        errors.append(f"rank {index}: validation_ok false: {record['general_errors']}")
    general_errors = record["general_errors"]
    if not isinstance(general_errors, list) or any(not isinstance(e, str) for e in general_errors):
        errors.append(f"rank {index}: general_errors must be a list of strings")
    elif validation_ok is True and general_errors:
        errors.append(f"rank {index}: validation_ok true with nonempty general_errors")
    topology = record["topology"]
    topo_norm: dict[str, Any] | None = None
    sp_size_value: int | None = None
    if not isinstance(topology, Mapping) or set(topology.keys()) != {
        "sp_size",
        "shard_lengths",
        "total_tokens",
    }:
        errors.append(f"rank {index}: malformed topology")
    else:
        sp_size = topology["sp_size"]
        shards = topology["shard_lengths"]
        total = topology["total_tokens"]
        topo_ok = True
        if not _is_int(sp_size) or sp_size <= 0:
            errors.append(f"rank {index}: topology.sp_size must be a positive int")
            topo_ok = False
        else:
            sp_size_value = sp_size
        shards_list: list[int] = []
        shards_valid = False
        if isinstance(shards, (str, bytes)) or not isinstance(shards, (list, tuple)):
            errors.append(f"rank {index}: topology.shard_lengths must be a list/tuple")
            topo_ok = False
        else:
            raw_shards = list(shards)
            if any(not _is_int(v) or v < 0 for v in raw_shards):
                errors.append(f"rank {index}: invalid shard_lengths entries")
                topo_ok = False
            else:
                shards_list = raw_shards
                shards_valid = True
            if _is_int(sp_size) and len(raw_shards) != sp_size:
                errors.append(f"rank {index}: shard_lengths length must equal sp_size")
                topo_ok = False
        if not _is_int(total) or total <= 0:
            errors.append(f"rank {index}: invalid topology.total_tokens")
            topo_ok = False
        elif shards_valid and sum(shards_list) != total:
            errors.append(f"rank {index}: invalid topology.total_tokens")
            topo_ok = False
        if topo_ok:
            topo_norm = {
                "sp_size": sp_size,
                "shard_lengths": shards_list,
                "total_tokens": total,
            }
    sp_rank = record["sp_rank"]
    if not _is_int(sp_rank) or sp_rank < 0:
        errors.append(f"rank {index}: sp_rank must be a nonnegative int")
    elif sp_size_value is not None and sp_rank >= sp_size_value:
        errors.append(f"rank {index}: sp_rank must be smaller than sp_size")
    layout_meta = record["layout_meta"]
    if not isinstance(layout_meta, dict):
        errors.append(f"rank {index}: layout_meta must be a dict")
    else:
        try:
            json_safe(layout_meta)
        except (TypeError, ValueError) as exc:
            errors.append(f"rank {index}: layout_meta is not JSON-safe: {exc}")
    device_type = record["device_type"]
    if not isinstance(device_type, str) or device_type not in {"cpu", "cuda"}:
        errors.append(f"rank {index}: device_type must be cpu or cuda")
    roles = record["roles"]
    if not isinstance(roles, list) or not roles:
        errors.append(f"rank {index}: roles must be a nonempty list")
    else:
        seen_role_names: set[str] = set()
        for r_idx, role in enumerate(roles):
            if not isinstance(role, dict) or set(role.keys()) != _ROLE_KEYS:
                errors.append(f"rank {index}: malformed role {r_idx}")
                continue
            role_name = role["name"]
            if not isinstance(role_name, str) or not role_name:
                errors.append(f"rank {index}: role {r_idx} name must be nonempty str")
            elif role_name in seen_role_names:
                errors.append(f"rank {index}: duplicate role name {role_name!r}")
            else:
                seen_role_names.add(role_name)
            role_fields_ok = True
            for field in ("global_heads", "head_dim"):
                if not _is_int(role[field]) or role[field] <= 0:
                    errors.append(f"rank {index}: role {r_idx} {field} must be positive int")
                    role_fields_ok = False
            role_dtype = role["dtype"]
            if not isinstance(role_dtype, str) or role_dtype not in {
                "float32",
                "float16",
                "bfloat16",
            }:
                errors.append(f"rank {index}: role {r_idx} invalid dtype")
            shape_values: dict[str, list[int] | None] = {}
            shape_valid: dict[str, bool] = {}
            for field in ("observed_shape", "original_shape"):
                val = role[field]
                if val is None:
                    shape_values[field] = None
                    shape_valid[field] = True
                elif (
                    isinstance(val, (str, bytes))
                    or not isinstance(val, (list, tuple))
                    or any(not _is_int(v) or v < 0 for v in val)
                ):
                    errors.append(f"rank {index}: role {r_idx} invalid {field}")
                    shape_values[field] = None
                    shape_valid[field] = False
                else:
                    shape_values[field] = list(val)
                    shape_valid[field] = True
            role_error = role["error"]
            if role_error is not None and not isinstance(role_error, str):
                errors.append(f"rank {index}: role {r_idx} error must be str or None")
            elif role_error is not None and validation_ok is True:
                errors.append(f"rank {index}: role {r_idx} nonempty error with validation_ok true")
            if (
                topo_norm is not None
                and isinstance(direction, str)
                and direction in {"seq_to_head", "head_to_seq"}
                and role_fields_ok
                and shape_valid["observed_shape"]
            ):
                global_heads = role["global_heads"]
                head_dim = role["head_dim"]
                if direction == "seq_to_head":
                    if index >= len(topo_norm["shard_lengths"]):
                        errors.append(
                            f"rank {index}: record index out of range for declared "
                            "topology.sp_size"
                        )
                        expected_tokens = None
                    else:
                        expected_tokens = topo_norm["shard_lengths"][index]
                    expected_heads: int | None = global_heads
                else:
                    expected_tokens = topo_norm["total_tokens"]
                    if global_heads % topo_norm["sp_size"]:
                        errors.append(
                            f"rank {index}: role {r_idx} global_heads must be divisible by sp_size"
                        )
                        expected_heads = None
                    else:
                        expected_heads = global_heads // topo_norm["sp_size"]
                observed_shape = shape_values["observed_shape"]
                if observed_shape is None:
                    if role_error is None:
                        errors.append(f"rank {index}: role {r_idx} observed_shape is required")
                elif expected_heads is not None and expected_tokens is not None:
                    expected_shape = [expected_tokens, expected_heads, head_dim]
                    if observed_shape != expected_shape:
                        errors.append(
                            f"rank {index}: role {r_idx} observed_shape {observed_shape} "
                            f"does not match expected {expected_shape}"
                        )
    for field in ("input_split_sizes", "output_split_sizes"):
        splits = record[field]
        if isinstance(splits, (str, bytes)) or not isinstance(splits, (list, tuple)):
            errors.append(f"rank {index}: {field} must be a list")
        else:
            if any(not _is_int(v) or v < 0 for v in splits):
                errors.append(f"rank {index}: {field} entries must be nonnegative ints")
            elif sp_size_value is not None and len(splits) != sp_size_value:
                errors.append(f"rank {index}: {field} length must equal sp_size")
    transport = record["transport"]
    if not isinstance(transport, Mapping) or set(transport.keys()) != _TRANSPORT_OBSERVE_KEYS:
        errors.append(f"rank {index}: transport snapshot malformed")
    else:
        backend = transport["backend"]
        backend_supported = transport["backend_supported"]
        api_available = transport["api_available"]
        canonical_backend: str | None = None
        if not isinstance(backend, str):
            errors.append(f"rank {index}: transport backend must be str")
        else:
            canonical = backend.lower()
            if torch.version.hip is not None and canonical == "nccl":
                canonical = "rccl"
            if backend != canonical:
                errors.append(
                    f"rank {index}: transport backend must already be canonical "
                    "lowercase/HIP-normalized"
                )
            elif canonical not in {"gloo", "nccl"}:
                errors.append(f"rank {index}: unsupported transport backend {canonical!r}")
            else:
                canonical_backend = canonical
        if not isinstance(backend_supported, bool):
            errors.append(f"rank {index}: transport backend_supported must be bool")
        elif backend_supported is not True:
            errors.append(f"rank {index}: transport backend_supported must be true")
        if not isinstance(api_available, bool):
            errors.append(f"rank {index}: transport api_available must be bool")
        elif api_available is not True:
            errors.append(f"rank {index}: transport api_available must be true")
        for field in ("group_rank", "group_world_size"):
            value = transport[field]
            if not _is_int(value):
                errors.append(f"rank {index}: transport {field} must be int")
            elif field == "group_rank" and value < 0:
                errors.append(f"rank {index}: transport group_rank must be nonnegative")
            elif field == "group_world_size" and value <= 0:
                errors.append(f"rank {index}: transport group_world_size must be positive")
        backend_device_type = transport["backend_device_type"]
        if not (
            backend_device_type is None
            or (isinstance(backend_device_type, str) and backend_device_type in {"cpu", "cuda"})
        ):
            errors.append(f"rank {index}: transport backend_device_type invalid")
        if canonical_backend is not None:
            expected_device_type = {"gloo": "cpu", "nccl": "cuda"}[canonical_backend]
            if backend_device_type != expected_device_type:
                errors.append(f"rank {index}: transport backend_device_type does not match backend")
            if (
                isinstance(device_type, str)
                and device_type in {"cpu", "cuda"}
                and device_type != expected_device_type
            ):
                errors.append(
                    f"rank {index}: transport backend_device_type must match "
                    "role tensor device type"
                )
        configured_device = transport["configured_device"]
        if configured_device is not None:
            if not isinstance(configured_device, str) or (
                configured_device != "cpu"
                and not (configured_device.startswith("cuda:") and configured_device[5:].isdigit())
            ):
                errors.append(f"rank {index}: transport configured_device invalid")
        current_cuda_device = transport["current_cuda_device"]
        if current_cuda_device is not None and (
            not _is_int(current_cuda_device) or current_cuda_device < 0
        ):
            errors.append(f"rank {index}: transport current_cuda_device invalid")
        if canonical_backend == "nccl":
            if not _is_int(current_cuda_device) or current_cuda_device < 0:
                errors.append(
                    f"rank {index}: CUDA transport requires nonnegative int current_cuda_device"
                )
            if (
                configured_device is not None
                and isinstance(configured_device, str)
                and _is_int(current_cuda_device)
                and configured_device != f"cuda:{current_cuda_device}"
            ):
                errors.append(
                    f"rank {index}: transport configured_device must match current_cuda_device"
                )
        elif canonical_backend == "gloo":
            if configured_device not in (None, "cpu"):
                errors.append(f"rank {index}: Gloo requires configured_device None or 'cpu'")
        observe_error = transport["observe_error"]
        if observe_error is not None and not isinstance(observe_error, str):
            errors.append(f"rank {index}: transport observe_error invalid")
        elif observe_error not in (None, ""):
            errors.append(f"rank {index}: transport observe_error: {observe_error}")
    return topo_norm, errors


def _validate_gathered(
    gathered: Any,
    topology: UlyssesSPTopology,
    transport_world: int,
    transport_rank: int | None,
) -> tuple[dict[str, Any], ...]:
    del transport_rank
    if isinstance(gathered, (str, bytes)) or not isinstance(gathered, Sequence):
        raise UlyssesSPUnavailable("transport.preflight must return a sequence of records")
    if len(gathered) not in {topology.sp_size, transport_world}:
        raise UlyssesSPUnavailable("transport.preflight returned an unexpected record count")
    if any(not isinstance(item, Mapping) for item in gathered):
        raise UlyssesSPUnavailable("transport.preflight records must be mappings")
    records = tuple(dict(item) for item in gathered)
    errors: list[str] = []
    topo_norms: list[dict[str, Any] | None] = []
    for index, record in enumerate(records):
        topo_norm, rec_errors = _validate_record_fields(record, index)
        errors.extend(rec_errors)
        topo_norms.append(topo_norm)
    if errors:
        raise UlyssesSPPreflightError("; ".join(errors))
    if len(records) != topology.sp_size:
        raise UlyssesSPPreflightError("gathered record count does not match topology.sp_size")
    expected_topology = {
        "sp_size": topology.sp_size,
        "shard_lengths": list(topology.shard_lengths),
        "total_tokens": topology.total_tokens,
    }
    canonical: list[tuple[Any, ...]] = []
    for index, record in enumerate(records):
        if topo_norms[index] != expected_topology:
            raise UlyssesSPPreflightError("record topology does not match local topology")
        if record["sp_rank"] != index:
            raise UlyssesSPPreflightError("sp_rank must equal gathered index")
        if record["transport"]["group_rank"] != record["sp_rank"]:
            raise UlyssesSPPreflightError("group_rank must equal sp_rank")
        if record["transport"]["group_world_size"] != topology.sp_size:
            raise UlyssesSPPreflightError("group_world_size must equal topology.sp_size")
        roles = record["roles"]
        role_specs = [(r["name"], r["global_heads"], r["head_dim"], r["dtype"]) for r in roles]
        canonical.append(
            (
                record["op"],
                record["direction"],
                topo_norms[index],
                role_specs,
                record["layout_meta"],
                record["transport"]["backend"],
                record["device_type"],
            )
        )
        expected_local = topology.shard_lengths[index]
        if record["direction"] == "seq_to_head":
            exp_input = [expected_local] * topology.sp_size
            exp_output = list(topology.shard_lengths)
        else:
            exp_input = list(topology.shard_lengths)
            exp_output = [expected_local] * topology.sp_size
        if (
            list(record["input_split_sizes"]) != exp_input
            or list(record["output_split_sizes"]) != exp_output
        ):
            raise UlyssesSPPreflightError("per-rank split arrays do not match topology expectation")
    first = canonical[0]
    for index, item in enumerate(canonical[1:], start=1):
        if item != first:
            raise UlyssesSPPreflightError(f"cross-rank canonical mismatch at rank {index}")
    for src in range(len(records)):
        for dst in range(len(records)):
            if records[src]["input_split_sizes"][dst] != records[dst]["output_split_sizes"][src]:
                raise UlyssesSPPreflightError("pairwise split compatibility failed")
    return records


def _preflight_and_validate(
    transport: Any,
    record: dict[str, Any],
    topology: UlyssesSPTopology,
) -> tuple[dict[str, Any], ...]:
    transport_world = (
        record["transport"].get("group_world_size")
        if isinstance(record.get("transport"), Mapping)
        else None
    )
    try:
        gathered = transport.preflight(record)
    except UlyssesSPError:
        raise
    except Exception as exc:
        raise UlyssesSPUnavailable(f"preflight collective failed: {exc}") from exc
    return _validate_gathered(
        gathered,
        topology,
        transport_world if _is_int(transport_world) else topology.sp_size,
        getattr(transport, "rank", None),
    )


def _validate_exchange_output(
    output: Any, input_tensor: torch.Tensor, output_split_sizes: Sequence[int]
) -> torch.Tensor:
    if not isinstance(output, torch.Tensor):
        raise UlyssesSPUnavailable("all_to_all_single must return a torch.Tensor")
    if _is_nested_tensor(output):
        raise UlyssesSPUnavailable("all_to_all_single must return a dense non-nested tensor")
    expected_shape = (sum(output_split_sizes), *input_tensor.shape[1:])
    if (
        tuple(output.shape) != expected_shape
        or output.dtype != input_tensor.dtype
        or output.device != input_tensor.device
        or output.layout != torch.strided
    ):
        raise UlyssesSPUnavailable("all_to_all_single returned an invalid tensor")
    return output


def _pack_seq_to_head(tensor: torch.Tensor, topology: UlyssesSPTopology) -> torch.Tensor:
    tokens, heads, head_dim = tensor.shape
    local_heads = heads // topology.sp_size
    return (
        tensor.contiguous()
        .reshape(tokens, topology.sp_size, local_heads, head_dim)
        .permute(1, 0, 2, 3)
        .contiguous()
        .reshape(topology.sp_size * tokens, local_heads, head_dim)
    )


def _unpack_head_to_seq(
    tensor: torch.Tensor, topology: UlyssesSPTopology, output_split_sizes: Sequence[int]
) -> torch.Tensor:
    local_tokens = topology.local_tokens
    local_heads = tensor.shape[1]
    return (
        tensor.contiguous()
        .reshape(topology.sp_size, local_tokens, local_heads, tensor.shape[2])
        .permute(1, 0, 2, 3)
        .reshape(local_tokens, topology.sp_size * local_heads, tensor.shape[2])
        .contiguous()
    )


def _run_exchange_tensor(
    tensor: torch.Tensor,
    topology: UlyssesSPTopology,
    direction: str,
    transport: Any,
) -> torch.Tensor:
    input_splits, output_splits = _split_arrays(direction, topology)
    send = (
        _pack_seq_to_head(tensor, topology) if direction == "seq_to_head" else tensor.contiguous()
    )
    try:
        out = transport.all_to_all_single(
            send, input_split_sizes=input_splits, output_split_sizes=output_splits
        )
    except UlyssesSPError:
        raise
    except Exception as exc:
        raise UlyssesSPUnavailable(f"all_to_all_single failed: {exc}") from exc
    out = _validate_exchange_output(out, send, output_splits)
    if direction == "seq_to_head":
        return out.contiguous()
    return _unpack_head_to_seq(out, topology, output_splits)


class _UlyssesExchangeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        # Last four positional metadata arguments: topology, record, transport, group_supplied.
        num_tensors = len(args) - 4
        tensors = args[:num_tensors]
        topology, record, transport, group_supplied = args[num_tensors:]
        _preflight_and_validate(transport, record, topology)
        outputs = tuple(
            _run_exchange_tensor(t, topology, record["direction"], transport) for t in tensors
        )
        ctx.set_materialize_grads(False)
        ctx.topology = topology
        ctx.role_meta = record["roles"]
        ctx.op = record["op"]
        ctx.direction = record["direction"]
        ctx.general_errors = tuple(record["general_errors"])
        ctx.layout_meta = record["layout_meta"]
        ctx.transport = transport
        ctx.group_supplied = group_supplied
        ctx.input_shapes = [tuple(t.shape) for t in tensors]
        ctx.input_dtypes = [t.dtype for t in tensors]
        ctx.output_shapes = [tuple(o.shape) for o in outputs]
        ctx.output_dtypes = [o.dtype for o in outputs]
        ctx.device = tensors[0].device if tensors else torch.device("cpu")
        return outputs if len(outputs) != 1 else outputs[0]

    @staticmethod
    def backward(ctx, *grad_outputs):
        if torch.is_grad_enabled():
            raise UlyssesSPError("double backward is unsupported")
        topology = ctx.topology
        device = ctx.device
        guard = torch.cuda.device(device) if device.type == "cuda" else _NullDeviceGuard()
        with guard:
            grad_tensors: list[torch.Tensor | None] = []
            grad_errors: list[str | None] = []
            count_ok = len(grad_outputs) == len(ctx.output_shapes)
            if not count_ok:
                grad_errors = ["output gradient count mismatch"] * len(ctx.role_meta)
                grad_tensors = [None] * len(ctx.role_meta)
            else:
                for index, grad in enumerate(grad_outputs):
                    shape = ctx.output_shapes[index]
                    dtype = ctx.output_dtypes[index]
                    error: str | None = None
                    if grad is None:
                        grad = torch.zeros(shape, dtype=dtype, device=device)
                    elif not isinstance(grad, torch.Tensor):
                        error = "output gradient must be a Tensor or None"
                        grad = None
                    elif tuple(grad.shape) != shape or grad.dtype != dtype or grad.device != device:
                        error = "output gradient shape/dtype/device mismatch"
                        grad = None
                    elif grad.layout != torch.strided:
                        # Must be recorded before contiguous(), which raises on
                        # sparse layouts and would bypass synchronized preflight.
                        error = "output gradient must be a strided dense tensor"
                        grad = None
                    else:
                        grad = grad.contiguous()
                    grad_tensors.append(grad)
                    grad_errors.append(error)
            backward_direction = "head_to_seq" if ctx.direction == "seq_to_head" else "seq_to_head"
            observations = [
                UlyssesRoleObservation(
                    name=meta["name"],
                    tensor=grad,
                    expected_global_heads=meta["global_heads"],
                    expected_head_dim=meta["head_dim"],
                    original_shape=(
                        tuple(meta["original_shape"])
                        if meta["original_shape"] is not None
                        else None
                    ),
                    error=error,
                )
                for grad, error, meta in zip(grad_tensors, grad_errors, ctx.role_meta, strict=True)
            ]
            record, _ = _build_local_record(
                observations,
                topology,
                direction=backward_direction,
                op=ctx.op,
                general_errors=ctx.general_errors,
                layout_meta=ctx.layout_meta,
                transport=ctx.transport,
                group_supplied=ctx.group_supplied,
                validate_transport=True,
            )
            _preflight_and_validate(ctx.transport, record, topology)
            if not record["validation_ok"]:
                raise UlyssesSPPreflightError(
                    "; ".join(record["general_errors"]) or "invalid local backward record"
                )
            input_grads = [
                _run_exchange_tensor(g, topology, backward_direction, ctx.transport)
                for g in grad_tensors
                if g is not None
            ]
        needs = ctx.needs_input_grad[: len(input_grads)]
        result = [g if need else None for g, need in zip(input_grads, needs, strict=True)]
        result.extend([None] * 4)
        return tuple(result)


class _NullDeviceGuard:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def ulysses_backward_anchor(tensor: torch.Tensor) -> torch.Tensor:
    """Zero-gradient seeding anchor for empty-loss/zero-shard backward participation."""
    if not isinstance(tensor, torch.Tensor) or not tensor.requires_grad:
        raise UlyssesSPError("ulysses_backward_anchor requires a Tensor with requires_grad=True")
    if _is_nested_tensor(tensor):
        raise UlyssesSPError("ulysses_backward_anchor requires a dense non-nested Tensor")

    class _Anchor(torch.autograd.Function):
        @staticmethod
        def forward(ctx, t):
            ctx.save_for_backward(t)
            return t.new_zeros(())

        @staticmethod
        def backward(ctx, grad_output):
            del grad_output
            if torch.is_grad_enabled():
                raise UlyssesSPError("double backward is unsupported")
            (t,) = ctx.saved_tensors
            return torch.zeros(t.shape, dtype=t.dtype, device=t.device)

    return _Anchor.apply(tensor)


def _validate_many_inputs(
    observations: Any,
    topology: UlyssesSPTopology,
    op: Any,
    general_errors: Any,
    layout_meta: Any,
) -> None:
    errors: list[str] = []
    if not isinstance(op, str) or not op:
        errors.append("op must be a nonempty str")
    if isinstance(general_errors, (str, bytes)) or not isinstance(general_errors, Sequence):
        errors.append("general_errors must be a sequence of strings")
    elif any(not isinstance(item, str) for item in general_errors):
        errors.append("general_errors entries must be strings")
    _canonical_layout_meta(layout_meta, errors)
    if (
        isinstance(observations, (str, bytes))
        or not isinstance(observations, Sequence)
        or not observations
    ):
        errors.append("observations must be a nonempty sequence")
    else:
        names: set[str] = set()
        for index, obs in enumerate(observations):
            if not isinstance(obs, UlyssesRoleObservation):
                errors.append(f"observation[{index}] must be UlyssesRoleObservation")
                continue
            if not isinstance(obs.name, str) or not obs.name:
                errors.append("role name must be nonempty")
            elif obs.name in names:
                errors.append(f"duplicate role name {obs.name!r}")
            else:
                names.add(obs.name)
            if obs.error is not None:
                errors.append(f"role {obs.name!r} error: {obs.error}")
    if errors:
        raise UlyssesSPError("; ".join(errors))


def _many_impl(
    observations: Sequence[UlyssesRoleObservation],
    topology: UlyssesSPTopology,
    direction: str,
    *,
    op: str,
    general_errors: Sequence[str] = (),
    layout_meta: Mapping[str, Any] | None = None,
    group: Any = None,
    transport: Any = None,
) -> tuple[torch.Tensor, ...]:
    if not isinstance(topology, UlyssesSPTopology):
        raise UlyssesSPError("topology must be UlyssesSPTopology")
    if direction not in {"seq_to_head", "head_to_seq"}:
        raise UlyssesSPError("direction must be 'seq_to_head' or 'head_to_seq'")
    if topology.sp_size == 1:
        _validate_many_inputs(observations, topology, op, general_errors, layout_meta)
        record, _ = _build_local_record(
            observations,
            topology,
            direction=direction,
            op=op,
            general_errors=general_errors,
            layout_meta=layout_meta,
            transport=None,
            group_supplied=False,
            validate_transport=False,
        )
        if not record["validation_ok"]:
            raise UlyssesSPError("; ".join(record["general_errors"]))
        outputs: list[torch.Tensor] = []
        for obs in observations:
            tensor = obs.tensor
            if not isinstance(tensor, torch.Tensor):
                raise UlyssesSPError(f"role {obs.name!r} tensor must be a Tensor")
            outputs.append(tensor.contiguous())
        return tuple(outputs)
    if transport is not None and group is not None:
        group_supplied = True
    else:
        group_supplied = False
    resolved = _resolve_transport(group, transport)
    candidate_tensors = (
        [
            obs.tensor
            for obs in observations
            if isinstance(obs, UlyssesRoleObservation) and isinstance(obs.tensor, torch.Tensor)
        ]
        if isinstance(observations, Sequence) and not isinstance(observations, (str, bytes))
        else []
    )
    common_device = None
    if candidate_tensors and len({t.device for t in candidate_tensors}) == 1:
        common_device = candidate_tensors[0].device
    guard = (
        torch.cuda.device(common_device)
        if common_device is not None and common_device.type == "cuda"
        else _NullDeviceGuard()
    )
    with guard:
        record, _ = _build_local_record(
            observations,
            topology,
            direction=direction,
            op=op,
            general_errors=general_errors,
            layout_meta=layout_meta,
            transport=resolved,
            group_supplied=group_supplied,
            validate_transport=True,
        )
        if not record["validation_ok"]:
            _preflight_and_validate(resolved, record, topology)
            raise UlyssesSPPreflightError(
                "; ".join(record["general_errors"]) or "invalid local record"
            )
        tensors: list[torch.Tensor] = []
        for obs in observations:
            if not isinstance(obs.tensor, torch.Tensor):
                raise UlyssesSPPreflightError(f"role {obs.name!r} tensor missing after validation")
            tensors.append(obs.tensor)
        outputs = _UlyssesExchangeFn.apply(*tensors, topology, record, resolved, group_supplied)
    if len(tensors) == 1:
        return (outputs,)
    return tuple(outputs)


def ulysses_seq_to_head_sharded_many(
    observations: Sequence[UlyssesRoleObservation],
    topology: UlyssesSPTopology,
    *,
    op: str = "generic",
    general_errors: Sequence[str] = (),
    layout_meta: Mapping[str, Any] | None = None,
    group: Any = None,
    transport: Any = None,
) -> tuple[torch.Tensor, ...]:
    return _many_impl(
        observations,
        topology,
        "seq_to_head",
        op=op,
        general_errors=general_errors,
        layout_meta=layout_meta,
        group=group,
        transport=transport,
    )


def ulysses_head_to_seq_sharded_many(
    observations: Sequence[UlyssesRoleObservation],
    topology: UlyssesSPTopology,
    *,
    op: str = "generic",
    general_errors: Sequence[str] = (),
    layout_meta: Mapping[str, Any] | None = None,
    group: Any = None,
    transport: Any = None,
) -> tuple[torch.Tensor, ...]:
    return _many_impl(
        observations,
        topology,
        "head_to_seq",
        op=op,
        general_errors=general_errors,
        layout_meta=layout_meta,
        group=group,
        transport=transport,
    )


def ulysses_seq_to_head_sharded(
    tensor: torch.Tensor,
    topology: UlyssesSPTopology,
    *,
    group: Any = None,
    transport: Any = None,
) -> torch.Tensor:
    obs = UlyssesRoleObservation(name="tensor", tensor=tensor)
    return ulysses_seq_to_head_sharded_many(
        [obs], topology, op="generic", group=group, transport=transport
    )[0]


def ulysses_head_to_seq_sharded(
    tensor: torch.Tensor,
    topology: UlyssesSPTopology,
    *,
    group: Any = None,
    transport: Any = None,
) -> torch.Tensor:
    obs = UlyssesRoleObservation(name="tensor", tensor=tensor)
    return ulysses_head_to_seq_sharded_many(
        [obs], topology, op="generic", group=group, transport=transport
    )[0]


def _validate_split_lists(
    per_rank_splits: Any,
    other_splits: Any,
    size: int,
    *,
    what: str,
) -> list[list[int]]:
    if isinstance(per_rank_splits, (str, bytes)) or not isinstance(per_rank_splits, Sequence):
        raise UlyssesSPError(f"{what} must be a sequence")
    if len(per_rank_splits) != size:
        raise UlyssesSPError(f"{what} must have length {size}")
    normalized: list[list[int]] = []
    for row in per_rank_splits:
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence) or len(row) != size:
            raise UlyssesSPError(f"{what} must contain {size} split lists of length {size}")
        vals: list[int] = []
        for v in row:
            if not _is_int(v) or v < 0:
                raise UlyssesSPError(f"{what} entries must be nonnegative ints")
            vals.append(v)
        normalized.append(vals)
    if other_splits is not None:
        other = _validate_split_lists(other_splits, None, size, what="output_split_sizes")
        for src in range(size):
            for dst in range(size):
                if normalized[src][dst] != other[dst][src]:
                    raise UlyssesSPError("pairwise split compatibility failed")
    return normalized


def simulate_all_to_all_single(
    per_rank_inputs: Sequence[torch.Tensor],
    input_split_sizes: Sequence[Sequence[int]],
    output_split_sizes: Sequence[Sequence[int]],
) -> list[torch.Tensor]:
    """Independent direct-index simulation of all_to_all_single."""
    if isinstance(per_rank_inputs, (str, bytes)) or not isinstance(per_rank_inputs, Sequence):
        raise UlyssesSPError("per_rank_inputs must be a sequence")
    size = len(per_rank_inputs)
    if size == 0:
        raise UlyssesSPError("per_rank_inputs must be nonempty")
    in_splits = _validate_split_lists(input_split_sizes, None, size, what="input_split_sizes")
    out_splits = _validate_split_lists(output_split_sizes, None, size, what="output_split_sizes")
    for src in range(size):
        for dst in range(size):
            if in_splits[src][dst] != out_splits[dst][src]:
                raise UlyssesSPError("pairwise split compatibility failed")
    inputs = []
    for idx, tensor in enumerate(per_rank_inputs):
        if not isinstance(tensor, torch.Tensor):
            raise UlyssesSPError("per_rank_inputs must be 1-D-or-higher tensors")
        if _is_nested_tensor(tensor):
            raise UlyssesSPError("per_rank_inputs must be dense non-nested tensors")
        if tensor.ndim < 1:
            raise UlyssesSPError("per_rank_inputs must be 1-D-or-higher tensors")
        if sum(in_splits[idx]) != tensor.shape[0]:
            raise UlyssesSPError("input_split_sizes must sum to input rows")
        inputs.append(tensor)
    chunks: list[list[torch.Tensor]] = [[] for _ in range(size)]
    for src, tensor in enumerate(inputs):
        offset = 0
        for dst in range(size):
            count = in_splits[src][dst]
            chunks[dst].append(tensor[offset : offset + count])
            offset += count
    outputs: list[torch.Tensor] = []
    for dst in range(size):
        if chunks[dst]:
            outputs.append(torch.cat(chunks[dst], dim=0))
        else:
            ref = inputs[0]
            outputs.append(ref.new_empty((0, *ref.shape[1:])))
    return outputs


def _validate_sim_sequence_inputs(
    per_rank_inputs: Sequence[torch.Tensor],
    topology: UlyssesSPTopology,
    num_heads: int,
    *,
    direction: str,
) -> tuple[torch.Tensor, ...]:
    if not isinstance(topology, UlyssesSPTopology):
        raise UlyssesSPError("topology must be UlyssesSPTopology")
    if not _is_int(num_heads) or num_heads <= 0:
        raise UlyssesSPError("num_heads must be a positive int")
    if num_heads % topology.sp_size:
        raise UlyssesSPError("num_heads must be divisible by sp_size")
    if isinstance(per_rank_inputs, (str, bytes)) or not isinstance(per_rank_inputs, Sequence):
        raise UlyssesSPError("per_rank_inputs must be a sequence")
    if len(per_rank_inputs) != topology.sp_size:
        raise UlyssesSPError("per_rank_inputs length must equal sp_size")
    local_heads = num_heads // topology.sp_size
    tensors: list[torch.Tensor] = []
    ref_dtype = None
    ref_dim = None
    for rank, tensor in enumerate(per_rank_inputs):
        if not isinstance(tensor, torch.Tensor):
            raise UlyssesSPError("simulation inputs must be Tensors")
        if _is_nested_tensor(tensor):
            raise UlyssesSPError("simulation inputs must be dense non-nested Tensors")
        if tensor.device.type != "cpu":
            raise UlyssesSPError("simulation inputs must be CPU tensors")
        if tensor.ndim != 3:
            raise UlyssesSPError("simulation inputs must be 3-D")
        tokens, heads, head_dim = tensor.shape
        if direction == "seq_to_head":
            if tokens != topology.shard_lengths[rank] or heads != num_heads:
                raise UlyssesSPError("simulation input shape does not match topology")
        else:
            if tokens != topology.total_tokens or heads != local_heads:
                raise UlyssesSPError("simulation head-sharded input shape does not match topology")
        if tokens < 0 or head_dim <= 0:
            raise UlyssesSPError("simulation input has invalid dimensions")
        if ref_dtype is None:
            ref_dtype, ref_dim = tensor.dtype, head_dim
        elif tensor.dtype != ref_dtype or head_dim != ref_dim:
            raise UlyssesSPError("simulation inputs must share dtype and head_dim")
        tensors.append(tensor)
    return tuple(tensors)


def simulate_seq_to_head_sharded(
    per_rank_inputs: Sequence[torch.Tensor],
    topology: UlyssesSPTopology,
    *,
    num_heads: int,
) -> list[torch.Tensor]:
    tensors = _validate_sim_sequence_inputs(
        per_rank_inputs, topology, num_heads, direction="seq_to_head"
    )
    local_heads = num_heads // topology.sp_size
    outputs: list[torch.Tensor] = []
    for dst in range(topology.sp_size):
        head_start = dst * local_heads
        chunks = [tensor[:, head_start : head_start + local_heads, :] for tensor in tensors]
        outputs.append(torch.cat(chunks, dim=0).contiguous())
    return outputs


def simulate_head_to_seq_sharded(
    per_rank_inputs: Sequence[torch.Tensor],
    topology: UlyssesSPTopology,
    *,
    num_heads: int,
) -> list[torch.Tensor]:
    tensors = _validate_sim_sequence_inputs(
        per_rank_inputs, topology, num_heads, direction="head_to_seq"
    )
    outputs: list[torch.Tensor] = []
    for dst in range(topology.sp_size):
        start, end = topology.token_range(dst)
        chunks = [tensor[start:end] for tensor in tensors]
        outputs.append(torch.cat(chunks, dim=1).contiguous())
    return outputs


__all__ = [
    "UlyssesRoleObservation",
    "UlyssesSPError",
    "UlyssesSPPreflightError",
    "UlyssesSPTopology",
    "UlyssesSPTransport",
    "UlyssesSPUnavailable",
    "simulate_all_to_all_single",
    "simulate_head_to_seq_sharded",
    "simulate_seq_to_head_sharded",
    "ulysses_backward_anchor",
    "ulysses_head_to_seq_sharded",
    "ulysses_head_to_seq_sharded_many",
    "ulysses_seq_to_head_sharded",
    "ulysses_seq_to_head_sharded_many",
]
