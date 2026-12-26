# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Model-neutral runtime provenance readback primitives and helpers."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any

import torch

from rl_engine.contracts.operators.attention import (
    STRICT_ATTENTION_CORE_ID,
    STRICT_ATTENTION_FA4_SCHEDULE_ID,
    STRICT_ATTENTION_PRODUCTION_CORE_ID,
    STRICT_ATTENTION_REFERENCE_CORE_ID,
    STRICT_ATTENTION_RING_SCHEDULE_ID,
    STRICT_ATTENTION_ROCM_PRODUCTION_CORE_ID,
    STRICT_ATTENTION_ROCM_SCHEDULE_ID,
    STRICT_ATTENTION_SCHEDULE_ID,
)

TOPOLOGY_AXES = ("fsdp", "ep", "sp", "ple", "tp", "cp", "dp")
PLATFORMS = ("cuda", "rocm")

TENSOR_OBSERVATION_DTYPES = (
    "bfloat16",
    "float32",
    "float16",
    "uint8",
    "float8_e4m3fn",
)
STORAGE_KINDS = ("live", "metadata")
SPLIT_KINDS = ("none", "kv_tokens", "reduction_k", "vocab_shards")
SPLIT_MODES = ("disabled", "fixed", "auto")
DOWNCAST_POINTS = ("final_write",)
HEAD_AXES = ("none", "tp", "sp", "tp_sp")
SHARD_ORDERS = ("contiguous",)

PLACEHOLDER_TOKENS = frozenset(
    {"unidentified", "unknown", "placeholder", "unbound", "none", "auto"}
)
REFERENCE_KNOWN_IDS = frozenset(
    {
        "reference",
        "contract_reference",
        "torch",
        "native",
        "pytorch",
        "pytorch-oracle",
        STRICT_ATTENTION_REFERENCE_CORE_ID,
        "rlkernel.attention.reference.v1",
        "rlkernel.cuda.deterministic_attention",
        "rlkernel.rocm.deterministic_attention",
        "rlkernel.triton.deterministic_attention",
        "deterministicattentionop",
        "torch_distributed_balanced_tree",
    }
)
REFERENCE_TOKEN_SET = frozenset({"reference", "torch", "pytorch", "native"})

STANDARD_ATTENTION_IDS = frozenset(
    {
        STRICT_ATTENTION_PRODUCTION_CORE_ID,
        STRICT_ATTENTION_ROCM_PRODUCTION_CORE_ID,
        STRICT_ATTENTION_REFERENCE_CORE_ID,
        STRICT_ATTENTION_CORE_ID,
        STRICT_ATTENTION_FA4_SCHEDULE_ID,
        STRICT_ATTENTION_ROCM_SCHEDULE_ID,
        STRICT_ATTENTION_SCHEDULE_ID,
        STRICT_ATTENTION_RING_SCHEDULE_ID,
        "rlkernel.attention.deterministic.v1",
        "rlkernel.attention.reference.v1",
        "rlkernel.attention.cp_reference",
        "rlkernel_deterministic_cp_reference",
        "deterministic_cp_fallback",
        "flashinfer_qwen3_rope_paged_attention",
        "flashinfer_layout_adapter",
        "pytorch-native-attention-ws1",
        "pytorch-native-kv-cache-attention-ws1",
        "pytorch-deterministic-cp-attention-reference",
        "rlkernel.cuda.deterministic_attention",
        "rlkernel.rocm.deterministic_attention",
        "rlkernel.triton.deterministic_attention",
        "single_batch_fa4_kernel_sm100_no_splitkv",
    }
)
STANDARD_ATTENTION_PREFIXES = (
    "flashinfer_batch_",
    "rlkernel.cuda.attention.",
    "rlkernel.rocm.attention.",
    "pytorch-native-attention",
    "flash_attention_4.",
    "aiter.rocm.",
)
STANDARD_LAYOUTS = frozenset(
    {
        "vllm_paged_kv",
        "vllm_dense_qkv_prefill",
        "megatron_sbh_zigzag_cp",
        "megatron_thd_packed_zigzag_cp",
    }
)
STANDARD_INTERFACES = frozenset({"vllm.attention.forward", "megatron.attention.forward"})


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def normalize_field_segments(key: str) -> tuple[str, ...]:
    """Return a field key/path as stripped lowercase dotted segments.

    This is the single normalization rule shared by raw provenance extraction,
    serialized auxiliary-evidence validation, and role aggregation field matching.
    """
    if not isinstance(key, str):
        raise ValueError(f"field key must be a string, got {type(key).__name__}")
    return tuple(part.strip().lower() for part in key.split("."))


def normalize_field_key(key: str) -> str:
    """Return the canonical lowercase dotted form of a field key/path."""
    return ".".join(normalize_field_segments(key))


def has_malformed_field_segments(key: str) -> bool:
    """Return True when a dotted key/path has empty/whitespace-only segments."""
    if not isinstance(key, str):
        return True
    segments = normalize_field_segments(key)
    return not segments or any(not segment for segment in segments)


def iter_normalized_mapping_entries(
    value: Any, *, prefix: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], Any]]:
    """Yield ``(normalized_path_segments, raw_value)`` for nested/dotted mappings.

    Dotted keys are expanded to their normalized segments, mappings are traversed
    recursively, and list/tuple entries add string index segments so raw traversal
    and flattened dotted paths agree on container depth. Shared by source-provenance
    field cross-checks so case/dotted/nested aliases follow the same recognition
    rules as dotted path extraction.
    """
    if isinstance(value, Mapping):
        for key, raw in value.items():
            if not isinstance(key, str):
                continue
            segments = normalize_field_segments(key)
            path = (*prefix, *segments)
            yield path, raw
            if isinstance(raw, (Mapping, list, tuple)):
                yield from iter_normalized_mapping_entries(raw, prefix=path)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            if isinstance(item, (Mapping, list, tuple)):
                yield from iter_normalized_mapping_entries(item, prefix=(*prefix, str(index)))


def collect_dotted_path_evidence(
    value: Any,
    path: str,
    *,
    malformed_message: str = "malformed dotted evidence path",
) -> list[tuple[str, Any]]:
    """Collect non-null values matching a normalized dotted path.

    Both nested mappings and dotted keys are supported in any case/whitespace form,
    list containers are traversed transparently, and keys extending a matched path
    prefix (for example ``actual_backend.note``) fail closed as malformed dotted
    suffixes. This is the shared field-recognition/extraction rule for source
    provenance and auxiliary evidence.
    """
    remaining = normalize_field_segments(path)
    matches: list[tuple[str, Any]] = []

    def collect(cur: Any, parts: tuple[str, ...], display: str) -> None:
        if not parts:
            return
        if isinstance(cur, (list, tuple)):
            for index, item in enumerate(cur):
                if isinstance(item, (Mapping, list, tuple)):
                    child = f"{display}[{index}]" if display else f"[{index}]"
                    collect(item, parts, child)
            return
        if not isinstance(cur, Mapping):
            return
        for key, raw in cur.items():
            if not isinstance(key, str):
                continue
            location = f"{display}.{key}" if display else key
            if has_malformed_field_segments(key):
                raise ValueError(f"{malformed_message} at {location}")
            key_parts = normalize_field_segments(key)
            if len(key_parts) > len(parts):
                if parts and key_parts[: len(parts)] == parts:
                    raise ValueError(f"{malformed_message} at {location}")
                continue
            if key_parts != parts[: len(key_parts)]:
                continue
            rest = parts[len(key_parts) :]
            child_display = f"{display}.{key}" if display else key
            if not rest:
                if raw is not None:
                    matches.append((child_display, raw))
            elif isinstance(raw, (Mapping, list, tuple)):
                collect(raw, rest, child_display)

    collect(value, remaining, "")
    return matches


def canonical_json(value: Any) -> str:
    """Return canonical compact JSON shared by fingerprints and digests."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_hex(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _canonical_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return _canonical_value(value.value)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"mapping key must be str, got {type(key).__name__}")
            result[key] = _canonical_value(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("non-finite float is not supported")
        return value
    raise ValueError(f"unsupported provenance value type: {type(value).__name__}")


def _sha256_value(value: Any) -> str:
    return hashlib.sha256(canonical_json(_canonical_value(value)).encode("utf-8")).hexdigest()


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping, got {type(value).__name__}")
    for key in value:
        if not isinstance(key, str):
            raise ValueError(f"{name} keys must be str, got {type(key).__name__}")
    return value


def _require_exact_keys(mapping: Mapping[str, Any], keys: tuple[str, ...], name: str) -> None:
    actual = set(mapping)
    expected = set(keys)
    if actual == expected:
        return
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    parts = []
    if missing:
        parts.append(f"missing {missing}")
    if extra:
        parts.append(f"extra {extra}")
    raise ValueError(f"{name} keys mismatch: {', '.join(parts)}")


def _probe_get(obj: Any, name: str) -> Any:
    try:
        return getattr(obj, name)
    except AttributeError as exc:
        raise ValueError(f"topology probe missing required attribute {name!r}") from exc


def _normalize_transport(value: str) -> str:
    text = value.strip().lower()
    # Strip a trailing device suffix such as nccl:0.
    if ":" in text:
        text = text.split(":", 1)[0]
    return text


@dataclass(frozen=True)
class RuntimeProvenanceIssue:
    code: str
    path: str
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or not self.code:
            raise ValueError("issue code must be a non-empty string")
        if not isinstance(self.path, str) or not self.path:
            raise ValueError("issue path must be a non-empty string")
        if not isinstance(self.message, str) or not self.message:
            raise ValueError("issue message must be a non-empty string")

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "path": self.path, "message": self.message}

    def sort_key(self) -> tuple[str, str, str]:
        return (self.path, self.code, self.message)


@dataclass(frozen=True)
class TensorObservation:
    shape: tuple[int, ...]
    dtype: str
    device: str
    is_contiguous: bool
    storage_kind: str

    def __post_init__(self) -> None:
        shape = tuple(self.shape)
        if any(not _is_int(dim) or dim < 0 for dim in shape):
            raise ValueError("TensorObservation.shape must contain nonnegative integers")
        if not isinstance(self.dtype, str) or self.dtype not in TENSOR_OBSERVATION_DTYPES:
            raise ValueError(f"unsupported TensorObservation dtype: {self.dtype!r}")
        if not isinstance(self.device, str) or not re.fullmatch(
            r"(?:cpu|meta|cuda:[0-9]+)", self.device
        ):
            raise ValueError(f"invalid TensorObservation device: {self.device!r}")
        if not isinstance(self.is_contiguous, bool):
            raise ValueError("TensorObservation.is_contiguous must be bool")
        if not isinstance(self.storage_kind, str) or self.storage_kind not in STORAGE_KINDS:
            raise ValueError(f"invalid TensorObservation storage_kind: {self.storage_kind!r}")
        object.__setattr__(self, "shape", shape)

    @classmethod
    def from_tensor(cls, tensor: torch.Tensor) -> "TensorObservation":
        if not isinstance(tensor, torch.Tensor):
            raise ValueError("from_tensor requires a torch.Tensor")
        dtype = str(tensor.dtype).replace("torch.", "")
        device = str(tensor.device)
        return cls(
            shape=tuple(int(dim) for dim in tensor.shape),
            dtype=dtype,
            device=device,
            is_contiguous=bool(tensor.is_contiguous()),
            storage_kind="live",
        )

    @classmethod
    def metadata(
        cls,
        *,
        shape: tuple[int, ...] | list[int],
        dtype: str,
        device: str,
        is_contiguous: bool = True,
    ) -> "TensorObservation":
        return cls(
            shape=tuple(shape),
            dtype=dtype,
            device=device,
            is_contiguous=is_contiguous,
            storage_kind="metadata",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape": list(self.shape),
            "dtype": self.dtype,
            "device": self.device,
            "is_contiguous": self.is_contiguous,
            "storage_kind": self.storage_kind,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TensorObservation":
        mapping = _require_mapping(payload, "TensorObservation")
        _require_exact_keys(
            mapping,
            ("shape", "dtype", "device", "is_contiguous", "storage_kind"),
            "TensorObservation",
        )
        shape = mapping["shape"]
        if not isinstance(shape, (list, tuple)):
            raise ValueError("TensorObservation.shape must be a list or tuple")
        return cls(
            shape=tuple(shape),
            dtype=mapping["dtype"],
            device=mapping["device"],
            is_contiguous=mapping["is_contiguous"],
            storage_kind=mapping["storage_kind"],
        )


SP_LAYOUT_KEYS = (
    "sp_rank",
    "sp_size",
    "total_tokens",
    "shard_lengths",
    "local_token_start",
    "local_token_end",
    "cross_rank_sha256",
)
SP_LAYOUT_BASE_KEYS = SP_LAYOUT_KEYS[:-1]


def _sp_layout_payload(
    *,
    sp_rank: int,
    sp_size: int,
    total_tokens: int,
    shard_lengths: tuple[int, ...],
    local_token_start: int,
    local_token_end: int,
    sp_members: list[int] | tuple[int, ...],
) -> dict[str, Any]:
    return {
        "sp_rank": sp_rank,
        "sp_size": sp_size,
        "total_tokens": total_tokens,
        "shard_lengths": list(shard_lengths),
        "local_token_start": local_token_start,
        "local_token_end": local_token_end,
        "sp_members": list(sp_members),
    }


@dataclass(frozen=True)
class SpLayoutReadback:
    sp_rank: int
    sp_size: int
    total_tokens: int
    shard_lengths: tuple[int, ...]
    local_token_start: int
    local_token_end: int
    cross_rank_sha256: str

    def __post_init__(self) -> None:
        for name in ("sp_rank", "sp_size", "total_tokens", "local_token_start", "local_token_end"):
            if not _is_int(getattr(self, name)):
                raise ValueError(f"SpLayoutReadback.{name} must be int")
        lengths = self.shard_lengths
        if not isinstance(lengths, (list, tuple)) or any(not _is_int(v) for v in lengths):
            raise ValueError("SpLayoutReadback.shard_lengths must be a tuple of ints")
        if not isinstance(self.cross_rank_sha256, str):
            raise ValueError("SpLayoutReadback.cross_rank_sha256 must be str")
        object.__setattr__(self, "shard_lengths", tuple(lengths))

    def to_dict(self) -> dict[str, Any]:
        return {
            "sp_rank": self.sp_rank,
            "sp_size": self.sp_size,
            "total_tokens": self.total_tokens,
            "shard_lengths": list(self.shard_lengths),
            "local_token_start": self.local_token_start,
            "local_token_end": self.local_token_end,
            "cross_rank_sha256": self.cross_rank_sha256,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SpLayoutReadback":
        mapping = _require_mapping(payload, "SpLayoutReadback")
        _require_exact_keys(mapping, SP_LAYOUT_KEYS, "SpLayoutReadback")
        lengths = mapping["shard_lengths"]
        if not isinstance(lengths, (list, tuple)):
            raise ValueError("SpLayoutReadback.shard_lengths must be a list or tuple")
        return cls(
            sp_rank=mapping["sp_rank"],
            sp_size=mapping["sp_size"],
            total_tokens=mapping["total_tokens"],
            shard_lengths=tuple(lengths),
            local_token_start=mapping["local_token_start"],
            local_token_end=mapping["local_token_end"],
            cross_rank_sha256=mapping["cross_rank_sha256"],
        )

    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, Any], *, sp_members: list[int] | tuple[int, ...]
    ) -> "SpLayoutReadback":
        data = _require_mapping(mapping, "SpLayoutReadback.from_mapping")
        _require_exact_keys(data, SP_LAYOUT_BASE_KEYS, "SpLayoutReadback.from_mapping")
        if not isinstance(sp_members, (list, tuple)) or any(not _is_int(v) for v in sp_members):
            raise ValueError("sp_members must be a list of ints")
        members = list(sp_members)
        sp_rank = data["sp_rank"]
        sp_size = data["sp_size"]
        total_tokens = data["total_tokens"]
        shard_lengths = data["shard_lengths"]
        local_start = data["local_token_start"]
        local_end = data["local_token_end"]
        for name, value in (
            ("sp_rank", sp_rank),
            ("sp_size", sp_size),
            ("total_tokens", total_tokens),
            ("local_token_start", local_start),
            ("local_token_end", local_end),
        ):
            if not _is_int(value):
                raise ValueError(f"SpLayoutReadback.{name} must be int")
        if not isinstance(shard_lengths, (list, tuple)) or any(
            not _is_int(v) for v in shard_lengths
        ):
            raise ValueError("shard_lengths must be a tuple of ints")
        lengths = tuple(shard_lengths)
        if sp_size <= 1:
            raise ValueError("sp_size must be > 1 for an SP layout")
        if not (0 <= sp_rank < sp_size):
            raise ValueError("sp_rank must be in [0, sp_size)")
        if len(members) != sp_size:
            raise ValueError("sp_members length must equal sp_size")
        if any(member < 0 for member in members) or len(set(members)) != len(members):
            raise ValueError("sp_members must contain unique nonnegative ranks")
        if total_tokens <= 0:
            raise ValueError("total_tokens must be positive")
        if len(lengths) != sp_size or any(v < 0 for v in lengths):
            raise ValueError("shard_lengths must have sp_size nonnegative entries")
        if sum(lengths) != total_tokens:
            raise ValueError("shard_lengths must sum to total_tokens")
        if local_start != sum(lengths[:sp_rank]):
            raise ValueError("local_token_start must equal sum(shard_lengths[:sp_rank])")
        if local_end != local_start + lengths[sp_rank]:
            raise ValueError("local_token_end must equal local_token_start + local shard length")
        digest = sha256_hex(
            _sp_layout_payload(
                sp_rank=sp_rank,
                sp_size=sp_size,
                total_tokens=total_tokens,
                shard_lengths=lengths,
                local_token_start=local_start,
                local_token_end=local_end,
                sp_members=members,
            )
        )
        return cls(
            sp_rank=sp_rank,
            sp_size=sp_size,
            total_tokens=total_tokens,
            shard_lengths=lengths,
            local_token_start=local_start,
            local_token_end=local_end,
            cross_rank_sha256=digest,
        )


@dataclass(frozen=True)
class TopologyAxisReadback:
    size: int
    rank: int
    transport: str
    members: tuple[int, ...]

    def __post_init__(self) -> None:
        if not _is_int(self.size) or not _is_int(self.rank):
            raise ValueError("TopologyAxisReadback size/rank must be int")
        if not isinstance(self.transport, str):
            raise ValueError("TopologyAxisReadback.transport must be str")
        members = self.members
        if not isinstance(members, (list, tuple)) or any(not _is_int(v) for v in members):
            raise ValueError("TopologyAxisReadback.members must be a tuple of ints")
        object.__setattr__(self, "members", tuple(members))

    def to_dict(self) -> dict[str, Any]:
        return {
            "size": self.size,
            "rank": self.rank,
            "transport": self.transport,
            "members": list(self.members),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TopologyAxisReadback":
        mapping = _require_mapping(payload, "TopologyAxisReadback")
        _require_exact_keys(
            mapping, ("size", "rank", "transport", "members"), "TopologyAxisReadback"
        )
        members = mapping["members"]
        if not isinstance(members, (list, tuple)):
            raise ValueError("TopologyAxisReadback.members must be a list or tuple")
        return cls(
            size=mapping["size"],
            rank=mapping["rank"],
            transport=mapping["transport"],
            members=tuple(members),
        )


@dataclass(frozen=True)
class RuntimeTopologyReadback:
    platform: str
    architecture: str
    device: str
    device_index: int
    torch_version: str
    world_size: int
    rank: int
    distributed_initialized: bool
    groups: dict[str, TopologyAxisReadback]
    sp_layout: SpLayoutReadback | None

    def __post_init__(self) -> None:
        if not isinstance(self.platform, str) or self.platform not in PLATFORMS:
            raise ValueError(f"unsupported topology platform: {self.platform!r}")
        arch = self.architecture
        if not isinstance(arch, str):
            raise ValueError("topology architecture must be str")
        pattern = r"sm[0-9]+" if self.platform == "cuda" else r"gfx[0-9a-z]+"
        if re.fullmatch(pattern, arch) is None:
            raise ValueError(
                f"invalid topology architecture {arch!r} for platform {self.platform!r}"
            )
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("topology device must be a non-empty string")
        if not _is_int(self.device_index) or self.device_index < 0:
            raise ValueError("topology device_index must be a nonnegative int")
        if not isinstance(self.torch_version, str) or not self.torch_version:
            raise ValueError("topology torch_version must be a non-empty string")
        if not _is_int(self.world_size) or self.world_size < 1:
            raise ValueError("topology world_size must be a positive int")
        if not _is_int(self.rank) or self.rank < 0:
            raise ValueError("topology rank must be a nonnegative int")
        if not isinstance(self.distributed_initialized, bool):
            raise ValueError("topology distributed_initialized must be bool")
        groups = self.groups
        if not isinstance(groups, Mapping):
            raise ValueError("topology groups must be a mapping")
        if set(groups) != set(TOPOLOGY_AXES):
            raise ValueError("topology groups must contain exactly the seven axes")
        normalized_groups: dict[str, TopologyAxisReadback] = {}
        for axis in TOPOLOGY_AXES:
            value = groups[axis]
            if not isinstance(value, TopologyAxisReadback):
                raise ValueError(f"topology group {axis!r} must be TopologyAxisReadback")
            normalized_groups[axis] = value
        if self.sp_layout is not None and not isinstance(self.sp_layout, SpLayoutReadback):
            raise ValueError("sp_layout must be SpLayoutReadback or None")
        object.__setattr__(self, "groups", MappingProxyType(normalized_groups))

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "architecture": self.architecture,
            "device": self.device,
            "device_index": self.device_index,
            "torch_version": self.torch_version,
            "world_size": self.world_size,
            "rank": self.rank,
            "distributed_initialized": self.distributed_initialized,
            "groups": {axis: self.groups[axis].to_dict() for axis in TOPOLOGY_AXES},
            "sp_layout": self.sp_layout.to_dict() if self.sp_layout is not None else None,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RuntimeTopologyReadback":
        mapping = _require_mapping(payload, "RuntimeTopologyReadback")
        _require_exact_keys(
            mapping,
            (
                "platform",
                "architecture",
                "device",
                "device_index",
                "torch_version",
                "world_size",
                "rank",
                "distributed_initialized",
                "groups",
                "sp_layout",
            ),
            "RuntimeTopologyReadback",
        )
        groups_payload = _require_mapping(mapping["groups"], "RuntimeTopologyReadback.groups")
        if set(groups_payload) != set(TOPOLOGY_AXES):
            raise ValueError("RuntimeTopologyReadback.groups must contain exactly seven axes")
        groups = {
            axis: TopologyAxisReadback.from_dict(groups_payload[axis]) for axis in TOPOLOGY_AXES
        }
        sp_payload = mapping["sp_layout"]
        sp_layout = None if sp_payload is None else SpLayoutReadback.from_dict(sp_payload)
        return cls(
            platform=mapping["platform"],
            architecture=mapping["architecture"],
            device=mapping["device"],
            device_index=mapping["device_index"],
            torch_version=mapping["torch_version"],
            world_size=mapping["world_size"],
            rank=mapping["rank"],
            distributed_initialized=mapping["distributed_initialized"],
            groups=groups,
            sp_layout=sp_layout,
        )


def canonical_sp_layout_sha256(topology: RuntimeTopologyReadback) -> str:
    if not isinstance(topology, RuntimeTopologyReadback):
        raise ValueError("canonical_sp_layout_sha256 requires RuntimeTopologyReadback")
    layout = topology.sp_layout
    if layout is None:
        raise ValueError("topology has no sp_layout")
    sp_axis = topology.groups["sp"]
    payload = _sp_layout_payload(
        sp_rank=layout.sp_rank,
        sp_size=layout.sp_size,
        total_tokens=layout.total_tokens,
        shard_lengths=layout.shard_lengths,
        local_token_start=layout.local_token_start,
        local_token_end=layout.local_token_end,
        sp_members=list(sp_axis.members),
    )
    return sha256_hex(payload)


class _DefaultTopologyProbe:
    def __init__(self) -> None:
        self.hip_version = torch.version.hip
        self.platform = "rocm" if self.hip_version is not None else "cuda"
        self.cuda_available = bool(torch.cuda.is_available())
        self.device_count = int(torch.cuda.device_count()) if self.cuda_available else 0
        self.device_type = "cuda" if self.cuda_available else "cpu"
        self.torch_version = str(torch.__version__)
        self.distributed_available = bool(torch.distributed.is_available())
        try:
            self.distributed_initialized = bool(torch.distributed.is_initialized())
        except Exception as exc:
            raise ValueError("failed to probe torch.distributed initialization state") from exc
        if self.distributed_initialized and self.distributed_available:
            self.world_size = int(torch.distributed.get_world_size())
            self.rank = int(torch.distributed.get_rank())
        else:
            self.world_size = 1
            self.rank = 0
        index: int | None = None
        if self.cuda_available and self.device_count > 0:
            index = int(torch.cuda.current_device())
        self.device_index = index
        self.device_name = ""
        self.architecture = ""
        if self.cuda_available and index is not None and self.device_count > 0:
            self.device_name = str(torch.cuda.get_device_name(index))
            if self.platform == "rocm":
                raw = str(torch.cuda.get_device_properties(index).gcnArchName)
                self.architecture = raw.split(":", 1)[0]
            else:
                major, minor = torch.cuda.get_device_capability(index)
                self.architecture = f"sm{int(major)}{int(minor)}"

    def current_device(self) -> int:
        if self.cuda_available:
            return int(torch.cuda.current_device())
        return 0

    def get_rank(self, group: Any) -> int:
        return int(torch.distributed.get_rank(group))

    def get_world_size(self, group: Any) -> int:
        return int(torch.distributed.get_world_size(group))

    def get_backend(self, group: Any) -> str:
        return str(torch.distributed.get_backend(group))

    def get_process_group_ranks(self, group: Any) -> list[int]:
        return [int(rank) for rank in torch.distributed.get_process_group_ranks(group)]


def read_qwen4_topology(
    *,
    groups: Mapping[str, Any],
    sp_layout: SpLayoutReadback | None = None,
    probe: Any = None,
) -> RuntimeTopologyReadback:
    if not isinstance(groups, Mapping):
        raise ValueError("groups must be a mapping")
    if set(groups) != set(TOPOLOGY_AXES):
        missing = sorted(set(TOPOLOGY_AXES) - set(groups))
        extra = sorted(set(groups) - set(TOPOLOGY_AXES))
        raise ValueError(f"groups must have exact seven axes; missing={missing} extra={extra}")
    live = probe if probe is not None else _DefaultTopologyProbe()
    platform = _probe_get(live, "platform")
    if platform not in PLATFORMS:
        raise ValueError(f"probe.platform must be cuda or rocm, got {platform!r}")
    hip_version = _probe_get(live, "hip_version")
    if (hip_version is not None) != (platform == "rocm"):
        raise ValueError("probe.hip_version must be non-None iff platform is rocm")
    if not bool(_probe_get(live, "cuda_available")):
        raise ValueError("runtime topology readback requires CUDA/HIP availability")
    if _probe_get(live, "device_type") != "cuda":
        raise ValueError(
            f"probe.device_type must be 'cuda', got {_probe_get(live, 'device_type')!r}"
        )
    device_count = _probe_get(live, "device_count")
    if not _is_int(device_count) or device_count <= 0:
        raise ValueError("probe.device_count must be a positive int")
    device_index = _probe_get(live, "device_index")
    if device_index is None:
        device_index = live.current_device()
    if not _is_int(device_index) or not (0 <= device_index < device_count):
        raise ValueError("probe.device_index is outside [0, device_count)")
    device_name = _probe_get(live, "device_name")
    if not isinstance(device_name, str) or not device_name:
        raise ValueError("probe.device_name must be a non-empty string")
    architecture = _probe_get(live, "architecture")
    if not isinstance(architecture, str):
        raise ValueError("probe.architecture must be a string")
    torch_version = _probe_get(live, "torch_version")
    if not isinstance(torch_version, str) or not torch_version:
        raise ValueError("probe.torch_version must be a non-empty string")
    initialized = _probe_get(live, "distributed_initialized")
    if not isinstance(initialized, bool):
        raise ValueError("probe.distributed_initialized must be bool")
    distributed_available = bool(_probe_get(live, "distributed_available"))
    if not initialized:
        if any(group is not None for group in groups.values()):
            raise ValueError("explicit process groups require initialized torch.distributed")
        probe_world = _probe_get(live, "world_size")
        probe_rank = _probe_get(live, "rank")
        if probe_world not in (0, 1) or probe_rank not in (-1, 0):
            raise ValueError("uninitialized probe world_size/rank must be 0/1 and -1/0")
        world_size = 1
        global_rank = 0
    else:
        if not distributed_available:
            raise ValueError("initialized distributed probe must report available")
        world_size = _probe_get(live, "world_size")
        global_rank = _probe_get(live, "rank")
        if not _is_int(world_size) or world_size < 1:
            raise ValueError("probe.world_size must be a positive int")
        if not _is_int(global_rank) or not (0 <= global_rank < world_size):
            raise ValueError("probe.rank must be in [0, world_size)")
    axes: dict[str, TopologyAxisReadback] = {}
    for axis in TOPOLOGY_AXES:
        group = groups[axis]
        if group is None:
            axes[axis] = TopologyAxisReadback(1, 0, "none", ())
            continue
        if not initialized:
            raise ValueError(f"explicit group for axis {axis!r} requires initialized distributed")
        group_rank = live.get_rank(group)
        group_size = live.get_world_size(group)
        if not _is_int(group_rank) or group_rank < 0:
            raise ValueError(f"probe.get_rank({axis!r}) must be >= 0")
        if not _is_int(group_size) or group_size <= 0:
            raise ValueError(f"probe.get_world_size({axis!r}) must be > 0")
        if group_rank >= group_size:
            raise ValueError(f"probe.get_rank({axis!r}) must be smaller than group size")
        backend = live.get_backend(group)
        if not isinstance(backend, str) or not backend.strip():
            raise ValueError(f"probe.get_backend({axis!r}) must be a non-empty string")
        raw_members = live.get_process_group_ranks(group)
        if not isinstance(raw_members, (list, tuple)) or any(
            not _is_int(member) for member in raw_members
        ):
            raise ValueError(f"probe.get_process_group_ranks({axis!r}) must return ints")
        members = list(raw_members)
        if len(members) != group_size:
            raise ValueError(f"process group members for axis {axis!r} must have length size")
        if len(set(members)) != len(members) or any(
            member < 0 or member >= world_size for member in members
        ):
            raise ValueError(f"process group members for axis {axis!r} are out of range")
        if members[group_rank] != global_rank:
            raise ValueError(f"process group members for axis {axis!r} are not in group-rank order")
        axes[axis] = TopologyAxisReadback(
            size=group_size,
            rank=group_rank,
            transport=_normalize_transport(backend),
            members=tuple(members),
        )
    if (
        initialized
        and world_size > 1
        and all(axis.transport == "none" and not axis.members for axis in axes.values())
    ):
        raise ValueError("initialized world_size>1 runtime requires at least one explicit group")
    sp_axis = axes["sp"]
    if sp_axis.size > 1:
        if sp_layout is None:
            raise ValueError("sp_layout is required when topology SP size > 1")
        if sp_layout.sp_size != sp_axis.size or sp_layout.sp_rank != sp_axis.rank:
            raise ValueError("sp_layout sp_size/sp_rank must match topology sp axis")
    else:
        if sp_layout is not None:
            raise ValueError("sp_layout must be None when topology SP size == 1")
    return RuntimeTopologyReadback(
        platform=platform,
        architecture=architecture,
        device=device_name,
        device_index=int(device_index),
        torch_version=torch_version,
        world_size=int(world_size),
        rank=int(global_rank),
        distributed_initialized=initialized,
        groups=axes,
        sp_layout=sp_layout,
    )


HEAD_SHARDING_KEYS = (
    "full_heads",
    "local_heads",
    "local_head_ids",
    "axis",
    "replication_factor",
    "shard_order",
)


@dataclass(frozen=True)
class HeadShardingReadback:
    full_heads: int
    local_heads: int
    local_head_ids: tuple[int, ...]
    axis: str
    replication_factor: int
    shard_order: str

    def __post_init__(self) -> None:
        for name in ("full_heads", "local_heads", "replication_factor"):
            if not _is_int(getattr(self, name)):
                raise ValueError(f"HeadShardingReadback.{name} must be int")
        ids = self.local_head_ids
        if not isinstance(ids, (list, tuple)) or any(not _is_int(v) for v in ids):
            raise ValueError("HeadShardingReadback.local_head_ids must be a tuple of ints")
        if not isinstance(self.axis, str) or self.axis not in HEAD_AXES:
            raise ValueError(f"invalid HeadShardingReadback.axis: {self.axis!r}")
        if not isinstance(self.shard_order, str) or self.shard_order not in SHARD_ORDERS:
            raise ValueError(f"unsupported HeadShardingReadback.shard_order: {self.shard_order!r}")
        object.__setattr__(self, "local_head_ids", tuple(ids))

    def to_dict(self) -> dict[str, Any]:
        return {
            "full_heads": self.full_heads,
            "local_heads": self.local_heads,
            "local_head_ids": list(self.local_head_ids),
            "axis": self.axis,
            "replication_factor": self.replication_factor,
            "shard_order": self.shard_order,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "HeadShardingReadback":
        mapping = _require_mapping(payload, "HeadShardingReadback")
        _require_exact_keys(mapping, HEAD_SHARDING_KEYS, "HeadShardingReadback")
        ids = mapping["local_head_ids"]
        if not isinstance(ids, (list, tuple)):
            raise ValueError("HeadShardingReadback.local_head_ids must be a list or tuple")
        return cls(
            full_heads=mapping["full_heads"],
            local_heads=mapping["local_heads"],
            local_head_ids=tuple(ids),
            axis=mapping["axis"],
            replication_factor=mapping["replication_factor"],
            shard_order=mapping["shard_order"],
        )


SPLIT_POLICY_KEYS = (
    "split_kind",
    "requested_mode",
    "requested_split_size",
    "actual_mode",
    "actual_split_size",
    "splits",
    "boundaries",
    "total_units",
    "merge_order",
    "downcast_at",
    "source",
    "fallback",
    "fallback_reasons",
)


@dataclass(frozen=True)
class SplitPolicyReadback:
    split_kind: str
    requested_mode: str | None
    requested_split_size: int | None
    actual_mode: str | None
    actual_split_size: int | None
    splits: int | None
    boundaries: tuple[tuple[int, int], ...] | None
    total_units: int | None
    merge_order: str | None
    downcast_at: str | None
    source: str | None
    fallback: bool
    fallback_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.split_kind, str) or self.split_kind not in SPLIT_KINDS:
            raise ValueError(f"invalid SplitPolicyReadback.split_kind: {self.split_kind!r}")
        for name in ("requested_mode", "actual_mode"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or value not in SPLIT_MODES):
                raise ValueError(f"invalid SplitPolicyReadback.{name}: {value!r}")
        for name in ("requested_split_size", "actual_split_size", "total_units"):
            value = getattr(self, name)
            if value is not None and not _is_int(value):
                raise ValueError(f"SplitPolicyReadback.{name} must be int or None")
        if self.splits is not None and not _is_int(self.splits):
            raise ValueError("SplitPolicyReadback.splits must be int or None")
        boundaries = self.boundaries
        if boundaries is not None:
            if not isinstance(boundaries, (list, tuple)):
                raise ValueError("SplitPolicyReadback.boundaries must be tuple or None")
            normalized = []
            for interval in boundaries:
                if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                    raise ValueError("boundaries entries must be two-int pairs")
                start, end = interval
                if not _is_int(start) or not _is_int(end):
                    raise ValueError("boundary bounds must be ints")
                normalized.append((start, end))
            object.__setattr__(self, "boundaries", tuple(normalized))
        for name in ("merge_order", "downcast_at", "source"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"SplitPolicyReadback.{name} must be str or None")
        if not isinstance(self.fallback, bool):
            raise ValueError("SplitPolicyReadback.fallback must be bool")
        reasons = self.fallback_reasons
        if not isinstance(reasons, (list, tuple)) or any(not isinstance(v, str) for v in reasons):
            raise ValueError("SplitPolicyReadback.fallback_reasons must be a tuple of str")
        object.__setattr__(self, "fallback_reasons", tuple(sorted(set(reasons))))

    def to_dict(self) -> dict[str, Any]:
        return {
            "split_kind": self.split_kind,
            "requested_mode": self.requested_mode,
            "requested_split_size": self.requested_split_size,
            "actual_mode": self.actual_mode,
            "actual_split_size": self.actual_split_size,
            "splits": self.splits,
            "boundaries": (
                [[start, end] for start, end in self.boundaries]
                if self.boundaries is not None
                else None
            ),
            "total_units": self.total_units,
            "merge_order": self.merge_order,
            "downcast_at": self.downcast_at,
            "source": self.source,
            "fallback": self.fallback,
            "fallback_reasons": list(self.fallback_reasons),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SplitPolicyReadback":
        mapping = _require_mapping(payload, "SplitPolicyReadback")
        _require_exact_keys(mapping, SPLIT_POLICY_KEYS, "SplitPolicyReadback")
        boundaries = mapping["boundaries"]
        if boundaries is not None:
            if not isinstance(boundaries, (list, tuple)):
                raise ValueError("SplitPolicyReadback.boundaries must be list or tuple")
            boundaries = tuple(boundaries)
        reasons = mapping["fallback_reasons"]
        if not isinstance(reasons, (list, tuple)):
            raise ValueError("SplitPolicyReadback.fallback_reasons must be a list or tuple")
        return cls(
            split_kind=mapping["split_kind"],
            requested_mode=mapping["requested_mode"],
            requested_split_size=mapping["requested_split_size"],
            actual_mode=mapping["actual_mode"],
            actual_split_size=mapping["actual_split_size"],
            splits=mapping["splits"],
            boundaries=boundaries,
            total_units=mapping["total_units"],
            merge_order=mapping["merge_order"],
            downcast_at=mapping["downcast_at"],
            source=mapping["source"],
            fallback=mapping["fallback"],
            fallback_reasons=tuple(reasons),
        )


# ---------------------------------------------------------------------------
# Classification, recipe, flattening, and provenance extraction helpers
# ---------------------------------------------------------------------------


def is_operator_id(value: str) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if any(ord(ch) < 33 or ord(ch) > 126 for ch in value):
        return False
    if any(token in value for token in ("/", "\\", "::")):
        return False
    if value.endswith(".py") or any(ch.isupper() for ch in value):
        return False
    if is_raw_module_or_class_path(value):
        return False
    return True


def is_raw_module_or_class_path(value: str) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if any(token in value for token in ("/", "\\", "::")):
        return True
    if value.endswith(".py") or any(ch.isupper() for ch in value):
        return True
    if any(ch.isspace() for ch in value):
        return True
    lowered = value.lower()
    if lowered.startswith(("rl_engine.", "tests.", "torch.", "pytorch.")):
        return True
    parts = value.split(".")
    if parts and parts[0] in {"rl_engine", "tests", "torch", "pytorch"}:
        return True
    if any(part and part[0].isupper() for part in parts):
        return True
    return False


def _tokens(value: str) -> list[str]:
    return [token for token in re.split(r"[^a-z0-9]+", value.lower()) if token]


def is_reference_like(value: str) -> bool:
    if not isinstance(value, str) or not value:
        return False
    low = value.lower()
    if low in REFERENCE_KNOWN_IDS:
        return True
    parts = [part for part in low.split(".") if part]
    terminal = parts[-1] if parts else ""
    if terminal in REFERENCE_KNOWN_IDS:
        return True
    tokens = _tokens(value)
    if any(token in REFERENCE_KNOWN_IDS for token in tokens):
        return True
    if low.startswith(
        ("pytorch-", "pytorch.", "pytorch_", "torch.", "torch_", "reference.", "reference_")
    ):
        return True
    return any(token in REFERENCE_TOKEN_SET for token in tokens)


def has_reference_token(value: str) -> bool:
    return any(token in REFERENCE_TOKEN_SET for token in _tokens(value))


def placeholder_tokens_in(value: str) -> list[str]:
    return sorted({token for token in _tokens(value) if token in PLACEHOLDER_TOKENS})


def is_placeholder_or_reference(value: str) -> bool:
    if not isinstance(value, str) or not value.strip():
        return True
    if any(token in PLACEHOLDER_TOKENS for token in _tokens(value)):
        return True
    return is_reference_like(value)


def validate_kv_recipe_id(value: Any) -> bool:
    if not isinstance(value, str) or not re.fullmatch(r"e4m3-per16/[A-Za-z0-9_.-]+", value):
        return False
    suffix = value.split("/", 1)[1]
    if not suffix or is_placeholder_or_reference(value):
        return False
    return True


def is_valid_namespaced_recipe_id(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_.-]+)*", value):
        return False
    return not is_placeholder_or_reference(value)


def normalize_accumulator_dtype(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("accumulator dtype must be a string or None")
    mapping = {
        "fp32": "float32",
        "float32": "float32",
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "fp16": "float16",
        "float16": "float16",
    }
    normalized = mapping.get(value.strip().lower())
    if normalized is None:
        raise ValueError(f"unsupported accumulator dtype: {value!r}")
    return normalized


# Decimal evidence fields (split counts/sizes, topology ranks, phase counts) are
# small integers. Parsing is bounded so oversized digit strings fail closed
# through the normal evidence/issue path instead of hitting Python's integer
# string conversion limit.
MAX_EVIDENCE_INT_DIGITS = 64


def parse_evidence_int(value: Any) -> int | None:
    """Parse a strict decimal integer string, returning None when invalid."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if re.fullmatch(r"-?[0-9]+", stripped) is None:
        return None
    if len(stripped.lstrip("-")) > MAX_EVIDENCE_INT_DIGITS:
        return None
    try:
        return int(stripped)
    except (ValueError, OverflowError):
        return None


SCALAR_BACKEND_ALIAS_PATHS: dict[tuple[str, ...], str] = {
    ("execution", "operator"): "execution.operator",
    ("operator",): "operator",
}


def register_scalar_backend_alias(
    evidence: dict[str, list[tuple[str, str]]],
    *,
    segments: tuple[str, ...],
    raw_value: Any,
    key_label: str,
) -> None:
    """Collect a scalar ``execution.operator``/``operator`` backend alias.

    Shared by raw provenance extraction and auxiliary-evidence validation so both
    paths reject blank values and cross-alias conflicts identically. Mapping
    values are namespaces (for example ``execution.operator.{backend_id,...}``)
    and are ignored here.
    """
    label = SCALAR_BACKEND_ALIAS_PATHS.get(tuple(segments))
    if label is None or raw_value is None:
        return
    if isinstance(raw_value, Mapping):
        return
    if isinstance(raw_value, str):
        if not raw_value.strip():
            raise ValueError(f"invalid scalar backend at {label}: {raw_value!r}")
        evidence.setdefault(label, []).append((key_label, raw_value))
        return
    raise ValueError(f"invalid scalar backend at {label}: {raw_value!r}")


def validate_scalar_backend_aliases(evidence: Mapping[str, list[tuple[str, str]]]) -> None:
    values = {value for occurrences in evidence.values() for _, value in occurrences}
    if len(values) > 1:
        details = ", ".join(sorted(values))
        raise ValueError(f"conflicting scalar actual backend evidence: {details}")


def scalar_backend_alias_value(
    evidence: Mapping[str, list[tuple[str, str]]],
) -> tuple[str | None, str | None]:
    """Return the fixed-precedence scalar alias value and label."""
    validate_scalar_backend_aliases(evidence)
    for label in ("execution.operator", "operator"):
        occurrences = evidence.get(label)
        if occurrences:
            return occurrences[0][1], label
    return None, None


SELECTOR_DEPENDENT_TAILS = frozenset(
    {
        "attention_phase",
        "attention_mode",
        "phase",
        "mode",
        "framework_layout",
        "captured_attention_phases",
        "prefill_request_count",
        "decode_request_count",
        "chunked_prefill_attested",
    }
)


def is_selector_dependent_aux_key(key: str) -> bool:
    if not isinstance(key, str):
        return False
    segments = normalize_field_segments(key)
    if not segments:
        return False
    normalized = ".".join(segments)
    if normalized == "dispatch.actual_backend_source" or normalized.startswith("dispatch.pcp_"):
        return True
    return segments[-1] in SELECTOR_DEPENDENT_TAILS


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (bool, int, float, str, Enum))


def _scalar_json_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return _scalar_json_value(value.value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("non-finite float in flattened list")
        return value
    raise ValueError(f"non-scalar list element: {type(value).__name__}")


def _emit_flat(out: dict[str, str], key: str, value: str) -> None:
    if key in out:
        raise ValueError(f"flattened provenance path collision at {key!r}")
    out[key] = value


def _flatten_path_key(key: str) -> str:
    return ".".join(part.strip() for part in key.split("."))


def flatten_scalar_text(value: Any, *, last_segment: str = "") -> str | None:
    """Return the deterministic scalar text emitted by ``flatten_provenance``.

    ``value`` is expected to be a non-container scalar (or an already
    Enum-unwrapped value). Returns ``None`` only for an empty string at a
    ``fallback_reason``/``fallback_reasons`` tail, which flattening omits;
    unsupported value types raise ``ValueError``.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return canonical_json(value)
    if isinstance(value, str):
        if value == "" and last_segment in ("fallback_reason", "fallback_reasons"):
            return None
        if value and all(32 <= ord(ch) < 127 for ch in value):
            return value
        return json.dumps(value, ensure_ascii=True)
    raise ValueError(f"unsupported provenance value type: {type(value).__name__}")


def _flatten_into(out: dict[str, str], path: str, value: Any, depth: int) -> None:
    if value is None:
        return
    last_segment = path.rsplit(".", 1)[-1]
    if isinstance(value, Enum):
        value = value.value
    if isinstance(value, Mapping):
        if not value:
            return
        last = path.rsplit(".", 1)[-1]
        if last in ("semantic_instance", "deterministic_projection"):
            _emit_flat(out, f"{path}_sha256", _sha256_value(value))
            return
        if depth < 3 and all(
            isinstance(key, str) and re.fullmatch(r"[A-Za-z0-9_]+", key) for key in value
        ):
            for key in sorted(value):
                _flatten_into(out, f"{path}.{_flatten_path_key(key)}", value[key], depth + 1)
            return
        _emit_flat(out, f"{path}_sha256", _sha256_value(value))
        return
    if isinstance(value, (list, tuple)):
        last = path.rsplit(".", 1)[-1]
        if last == "sequences":
            _emit_flat(out, f"{path}_sha256", _sha256_value(value))
            return
        if len(value) == 0:
            if last in ("fallback_reason", "fallback_reasons"):
                return
            _emit_flat(out, path, "[]")
            return
        if all(_is_scalar(item) for item in value):
            converted = [_scalar_json_value(item) for item in value]
            text = json.dumps(
                converted,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            )
            _emit_flat(out, path, text)
            return
        _emit_flat(out, f"{path}_sha256", _sha256_value(value))
        return
    text = flatten_scalar_text(value, last_segment=last_segment)
    if text is None:
        return
    _emit_flat(out, path, text)


def flatten_provenance(
    provenance: Mapping[str, Any], *, source: str, prefix: str | None = None
) -> dict[str, str]:
    mapping = _require_mapping(provenance, "provenance")
    prefix = source if prefix is None else prefix
    out: dict[str, str] = {}
    # The deterministic flattening rule uses a stable sorted key traversal.
    for key in sorted(mapping):
        value = mapping[key]
        if source == "registry" and key in ("capability", "contract"):
            _emit_flat(out, f"{prefix}.{key}_sha256", _sha256_value(value))
            continue
        _flatten_into(out, f"{prefix}.{_flatten_path_key(key)}", value, 1)
    return out


_FALSE_TEXT = frozenset({"false", "0", "no", "off"})


def scan_fallback(provenance: Any) -> tuple[bool, tuple[str, ...]]:
    fallback = False
    reasons: set[str] = set()

    def collect_reason_element(element: Any) -> None:
        nonlocal fallback
        if isinstance(element, str):
            if element.strip():
                fallback = True
                reasons.add(element)
        elif isinstance(element, (list, tuple)):
            if element:
                fallback = True
            for nested in element:
                collect_reason_element(nested)
        elif isinstance(element, Mapping):
            if element:
                fallback = True
                before = len(reasons)
                for subkey, subvalue in element.items():
                    if isinstance(subkey, str):
                        sub_low = subkey.lower()
                        sub_tokens = set(_tokens(subkey))
                        if (
                            "reason" in sub_tokens
                            or "reasons" in sub_tokens
                            or sub_low in {"message", "error", "detail", "cause"}
                        ):
                            collect_reason_element(subvalue)
                if len(reasons) == before:
                    try:
                        reasons.add(canonical_json(element))
                    except (TypeError, ValueError):
                        reasons.add(str(element))
        elif isinstance(element, bool):
            if element:
                fallback = True
        elif element is not None:
            text = str(element)
            if text:
                fallback = True
                reasons.add(text)

    def visit(value: Any) -> None:
        nonlocal fallback
        if isinstance(value, Mapping):
            for key, item in value.items():
                if isinstance(key, str):
                    low = key.lower()
                    toks = set(_tokens(key))
                    is_reason_key = "fallback" in toks and ("reason" in toks or "reasons" in toks)
                    is_fallback_key = (
                        "fallback" in toks
                        or low.endswith("_fallback")
                        or low.endswith(".fallback")
                        or low.endswith("_fallback_reason")
                        or low.endswith("_fallback_reasons")
                        or is_reason_key
                    )
                    if is_fallback_key:
                        if is_reason_key:
                            if isinstance(item, str):
                                if item.strip() and item.strip().lower() not in _FALSE_TEXT:
                                    fallback = True
                                    reasons.add(item)
                            elif isinstance(item, (list, tuple)):
                                if item:
                                    fallback = True
                                for element in item:
                                    collect_reason_element(element)
                            elif isinstance(item, bool):
                                if item:
                                    fallback = True
                            elif item is not None:
                                if isinstance(item, Mapping):
                                    if item:
                                        collect_reason_element(item)
                                else:
                                    fallback = True
                                    reasons.add(str(item))
                        else:
                            if isinstance(item, bool):
                                if item:
                                    fallback = True
                            elif isinstance(item, str):
                                if item.strip() and item.strip().lower() not in _FALSE_TEXT:
                                    fallback = True
                            elif isinstance(item, (int, float)):
                                if item != 0:
                                    fallback = True
                            elif isinstance(item, (list, tuple, Mapping)):
                                if len(item) > 0:
                                    fallback = True
                            elif item is not None:
                                fallback = True
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    visit(provenance)
    return fallback, tuple(sorted(reasons))


def _present_backend(mapping: Any, dotted: str) -> tuple[bool, str]:
    if not isinstance(mapping, Mapping):
        return False, ""
    matches = collect_dotted_path_evidence(
        mapping,
        dotted,
        malformed_message="malformed dotted backend evidence path",
    )
    if not matches:
        return False, ""
    values: list[str] = []
    for _, raw in matches:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"invalid actual backend value at {dotted}: {raw!r}")
        values.append(raw)
    if len(set(values)) > 1:
        details = ", ".join(sorted(set(values)))
        raise ValueError(f"conflicting actual backend values at {dotted}: {details}")
    return True, values[0]


GEMM_ROLES = frozenset({"gemm", "moe.experts", "moe.shared_expert"})


def _collect_sequence_backends(provenance: Any) -> str | None:
    if not isinstance(provenance, Mapping):
        return None
    sequence_matches = collect_dotted_path_evidence(
        provenance,
        "execution.sequences",
        malformed_message="malformed execution.sequences evidence path",
    )
    if not sequence_matches:
        return None
    sequence_lists = [raw for _, raw in sequence_matches]
    if len(sequence_lists) > 1 and any(raw != sequence_lists[0] for raw in sequence_lists[1:]):
        raise ValueError("conflicting execution.sequences fields in provenance")
    sequences = sequence_lists[0]
    if sequences is None:
        return None
    if not isinstance(sequences, (list, tuple)):
        raise ValueError("provenance execution.sequences must be a list or tuple")
    if len(sequences) == 0:
        return None
    found: list[str] = []
    missing = False
    for sequence in sequences:
        if not isinstance(sequence, Mapping):
            raise ValueError("provenance execution.sequences entries must be mappings")
        operator_present, operator_value = _present_backend(sequence, "operator.actual_backend")
        direct_present, direct_value = _present_backend(sequence, "actual_backend")
        if operator_present and direct_present and operator_value != direct_value:
            raise ValueError("conflicting execution.sequences actual_backend values across aliases")
        if operator_present:
            found.append(operator_value)
        elif direct_present:
            found.append(direct_value)
        else:
            missing = True
    if not found:
        return None
    if missing:
        raise ValueError("partial execution.sequences operator.actual_backend values are ambiguous")
    if any(item != found[0] for item in found):
        raise ValueError("conflicting execution.sequences operator.actual_backend values")
    return found[0]


def _validate_component_backend(value: str, path: str) -> None:
    if placeholder_tokens_in(value) or is_reference_like(value):
        raise ValueError(f"wrapper/component backend evidence at {path} is reference/placeholder")


def _capability_backend_evidence(mapping: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Return normalized capability backend_id evidence (keys strip/lowercase)."""
    findings: list[tuple[str, str]] = []

    def visit(value: Any, path: tuple[str, ...]) -> None:
        if isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, (Mapping, list, tuple)):
                    visit(item, path)
            return
        if not isinstance(value, Mapping):
            return
        for key, raw in value.items():
            if not isinstance(key, str):
                continue
            if has_malformed_field_segments(key):
                raise ValueError(f"malformed capability backend evidence path at {key!r}")
            key_parts = normalize_field_segments(key)
            full = (*path, *key_parts)
            if "capability" in full[:-1] and "backend_id" in full[full.index("capability") + 1 :]:
                if raw is None:
                    continue
                if full[-1] != "backend_id":
                    raise ValueError(
                        "malformed capability backend_id evidence at " + ".".join(full)
                    )
                if not isinstance(raw, str) or not raw.strip():
                    raise ValueError(f"invalid actual backend value at {'.'.join(full)}: {raw!r}")
                label = (
                    "capability.backend_id"
                    if full == ("capability", "backend_id")
                    else ".".join(full)
                )
                findings.append((label, raw))
                continue
            if isinstance(raw, (Mapping, list, tuple)):
                visit(raw, full)

    visit(mapping, ())
    return sorted(findings, key=lambda item: (item[0], item[1]))


def extract_actual_backend(provenance: Mapping[str, Any], *, role: str) -> tuple[str, str]:
    """Return (actual_backend, source_path) using the pinned role-aware precedence.

    Same-level actual-backend evidence must agree regardless of which higher-priority
    field wins. ``execution.actual_backend`` is the sole wrapper-level field and may
    differ from component evidence (for example vLLM FFN ``det_gemm_swiglu`` wrapping
    ``det_gemm.sm90`` or packed attention wrapper vs per-sequence core), but wrapper
    and component identities must be non-reference and non-placeholder.
    """
    mapping = _require_mapping(provenance, "provenance")

    direct: list[tuple[str, str]] = []
    present, value = _present_backend(mapping, "actual_backend")
    if present:
        direct.append(("actual_backend", value))
    present, value = _present_backend(mapping, "execution.operator.actual_backend")
    if present:
        direct.append(("execution.operator.actual_backend", value))
    sequence_backend = _collect_sequence_backends(mapping)
    if sequence_backend is not None:
        direct.append(("execution.sequences[*].operator.actual_backend", sequence_backend))
    present, value = _present_backend(mapping, "operator.actual_backend")
    if present:
        direct.append(("operator.actual_backend", value))
    direct.extend(_capability_backend_evidence(mapping))
    if len({item for _, item in direct}) > 1:
        details = ", ".join(f"{path}={item!r}" for path, item in direct)
        raise ValueError(f"conflicting actual backend evidence: {details}")

    scalar_evidence: dict[str, list[tuple[str, str]]] = {}
    for entry_path, raw in iter_normalized_mapping_entries(mapping):
        register_scalar_backend_alias(
            scalar_evidence,
            segments=entry_path,
            raw_value=raw,
            key_label=".".join(entry_path),
        )
    validate_scalar_backend_aliases(scalar_evidence)

    gemm_evidence: list[tuple[str, str]] = []
    for path in ("execution.gemm_backend", "gemm_backend"):
        present, value = _present_backend(mapping, path)
        if present:
            gemm_evidence.append((path, value))
    if len({item for _, item in gemm_evidence}) > 1:
        raise ValueError("conflicting gemm backend evidence")
    present, wrapper_backend = _present_backend(mapping, "execution.actual_backend")
    wrapper_path = "execution.actual_backend" if present else None

    if direct and gemm_evidence:
        if role in GEMM_ROLES and gemm_evidence[0][1] != direct[0][1]:
            raise ValueError(
                "gemm component backend disagrees with same-level actual backend evidence"
            )
        _validate_component_backend(gemm_evidence[0][1], gemm_evidence[0][0])
    if wrapper_backend is not None:
        _validate_component_backend(wrapper_backend, wrapper_path or "execution.actual_backend")

    # Non-GEMM roles may expose a gemm component under a wrapper; it must still be
    # non-reference/non-placeholder and consistent between aliases.
    if gemm_evidence:
        _validate_component_backend(gemm_evidence[0][1], gemm_evidence[0][0])

    # Legacy/compact attention provenance can carry component backend lists in
    # outer, nested, sequence, or dotted alias positions; all occurrences must agree.
    backend_evidence_tails = frozenset(
        {
            "actual_backend",
            "gemm_backend",
            "backend_id",
            "implementation_reference",
            "concrete_implementation",
            "factory_reference",
            "concrete_backend",
        }
    )
    row_values: list[str] = []
    for entry_path, entry_raw in iter_normalized_mapping_entries(mapping):
        joined_path = ".".join(entry_path)
        if has_malformed_field_segments(joined_path):
            raise ValueError(f"malformed dotted provenance key at {joined_path}")
        if any(
            part in backend_evidence_tails or part == "core_actual_backends"
            for part in entry_path[:-1]
        ):
            raise ValueError(f"malformed dotted backend evidence path at {joined_path}")
        if not entry_path or entry_path[-1] != "core_actual_backends":
            continue
        if entry_raw is None:
            continue
        row_backends = entry_raw
        if isinstance(row_backends, str):
            try:
                row_backends = json.loads(row_backends)
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid core_actual_backends evidence") from exc
        if not isinstance(row_backends, (list, tuple)) or any(
            not isinstance(item, str) or not item.strip() for item in row_backends
        ):
            raise ValueError("invalid core_actual_backends evidence")
        if len(set(row_backends)) > 1:
            raise ValueError("conflicting core_actual_backends evidence")
        row_values.extend(row_backends)
    if len(set(row_values)) > 1:
        raise ValueError("conflicting core_actual_backends evidence")
    if row_values:
        _validate_component_backend(row_values[0], "core_actual_backends")

    if direct:
        return direct[0][1], direct[0][0]

    if role in GEMM_ROLES:
        ordered = (
            "execution.gemm_backend",
            "gemm_backend",
            "execution.actual_backend",
        )
    else:
        ordered = (
            "execution.actual_backend",
            "operator.actual_backend",
            "gemm_backend",
        )
    for path in ordered:
        present, value = _present_backend(mapping, path)
        if present:
            return value, path

    if scalar_evidence:
        # Fixed alias precedence independent of mapping key insertion order.
        scalar_value, scalar_label = scalar_backend_alias_value(scalar_evidence)
        if scalar_value is not None and scalar_label is not None:
            return scalar_value, scalar_label

    for path in ("semantic_instance.backend_id", "backend_id", "readback.backend_id"):
        present, value = _present_backend(mapping, path)
        if present:
            return value, path

    raise ValueError("provenance does not contain a resolvable actual backend")


def platform_tokens(value: str) -> set[str]:
    if not isinstance(value, str):
        return set()
    return set(re.findall(r"[a-z]+|[0-9]+", value.lower())) & {
        "cuda",
        "rocm",
        "hip",
        "gfx",
        "sm",
    }


def platform_token_mismatch(value: str, platform: str) -> bool:
    tokens = platform_tokens(value)
    if platform == "cuda":
        return bool(tokens & {"rocm", "hip", "gfx"})
    if platform == "rocm":
        return bool(tokens & {"cuda", "sm"})
    return True


__all__ = [
    "DOWNCAST_POINTS",
    "GEMM_ROLES",
    "HEAD_AXES",
    "HeadShardingReadback",
    "MAX_EVIDENCE_INT_DIGITS",
    "PLATFORMS",
    "PLACEHOLDER_TOKENS",
    "REFERENCE_TOKEN_SET",
    "RuntimeProvenanceIssue",
    "RuntimeTopologyReadback",
    "SCALAR_BACKEND_ALIAS_PATHS",
    "SELECTOR_DEPENDENT_TAILS",
    "SHARD_ORDERS",
    "SP_LAYOUT_KEYS",
    "SPLIT_KINDS",
    "SPLIT_MODES",
    "STANDARD_ATTENTION_IDS",
    "STANDARD_ATTENTION_PREFIXES",
    "STANDARD_INTERFACES",
    "STANDARD_LAYOUTS",
    "SpLayoutReadback",
    "SplitPolicyReadback",
    "STORAGE_KINDS",
    "TENSOR_OBSERVATION_DTYPES",
    "TOPOLOGY_AXES",
    "TensorObservation",
    "TopologyAxisReadback",
    "canonical_json",
    "canonical_sp_layout_sha256",
    "collect_dotted_path_evidence",
    "extract_actual_backend",
    "has_malformed_field_segments",
    "iter_normalized_mapping_entries",
    "flatten_provenance",
    "flatten_scalar_text",
    "has_reference_token",
    "is_operator_id",
    "is_placeholder_or_reference",
    "is_raw_module_or_class_path",
    "is_reference_like",
    "is_selector_dependent_aux_key",
    "is_valid_namespaced_recipe_id",
    "normalize_accumulator_dtype",
    "normalize_field_key",
    "normalize_field_segments",
    "parse_evidence_int",
    "placeholder_tokens_in",
    "platform_token_mismatch",
    "platform_tokens",
    "read_qwen4_topology",
    "register_scalar_backend_alias",
    "scalar_backend_alias_value",
    "scan_fallback",
    "sha256_hex",
    "validate_kv_recipe_id",
    "validate_scalar_backend_aliases",
]
