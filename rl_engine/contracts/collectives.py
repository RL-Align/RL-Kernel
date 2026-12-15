# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fail-closed communication contracts, capability dispatch, and provenance.

Every collective site declares its semantic class (``move``, ``order_free``,
``sum``, or ``merge``), wire and accumulator dtypes, canonical reduction
order, downcast point, and optional nested-prefix leaf count.  CP attention
merge contracts bridge :mod:`rl_engine.contracts.operators.attention` so both
modules share one canonical definition of ``global_block_index``,
``online_softmax_lse``, and ``final_write``.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, TypeVar

import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.attention import (
    AttentionMerge,
)
from rl_engine.contracts.operators.attention import (
    DowncastPoint as AttentionDowncastPoint,
)
from rl_engine.contracts.operators.attention import (
    ReductionOrder as AttentionReductionOrder,
)

_EnumT = TypeVar("_EnumT", bound=Enum)
_UNSET: Any = object()

SUPPORTED_NESTED_WORLD_SIZES: tuple[int, ...] = (1, 2, 4, 8)
SUM_WIRE_DTYPES: tuple[str, ...] = ("fp32", "fp16", "bf16")
ORDER_FREE_DTYPES: tuple[str, ...] = ("fp32", "fp16", "bf16", "int32", "int64")
ORDER_FREE_NAN_POLICY_DEFAULT = "propagate_nan_canonical_pos_zero"

_DTYPE_ALIASES: dict[Any, str] = {
    torch.float32: "fp32",
    "fp32": "fp32",
    "float32": "fp32",
    "torch.float32": "fp32",
    torch.float16: "fp16",
    "fp16": "fp16",
    "float16": "fp16",
    "torch.float16": "fp16",
    torch.bfloat16: "bf16",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "torch.bfloat16": "bf16",
    torch.int32: "int32",
    "int32": "int32",
    "torch.int32": "int32",
    torch.int64: "int64",
    "int64": "int64",
    "torch.int64": "int64",
    torch.uint8: "uint8",
    "uint8": "uint8",
    "torch.uint8": "uint8",
    torch.bool: "bool",
    "bool": "bool",
    "torch.bool": "bool",
    "none": "none",
}

_TORCH_DTYPES: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "int32": torch.int32,
    "int64": torch.int64,
    "uint8": torch.uint8,
    "bool": torch.bool,
}

_COLLECTIVE_ENV_VARS: tuple[str, ...] = (
    "HCCL_DETERMINISTIC",
    "HCCL_ALGO",
    "HCCL_BUFFSIZE",
    "ASCEND_LAUNCH_BLOCKING",
    "NCCL_ALGO",
    "NCCL_PROTO",
    "NCCL_DETERMINISTIC",
)


class CollectiveContractError(ValueError):
    """Raised when a collective contract, tensor, or backend violates invariants."""


class CollectiveGroup(str, Enum):
    TP = "tp"
    CP = "cp"
    EP = "ep"
    DP = "dp"
    SP = "sp"


class CollectiveKind(str, Enum):
    MOVE = "move"
    ORDER_FREE = "order_free"
    SUM = "sum"
    MERGE = "merge"


_WORKSPACE_BOUND_KINDS: tuple[CollectiveKind, ...] = (
    CollectiveKind.SUM,
    CollectiveKind.ORDER_FREE,
    CollectiveKind.MERGE,
)


class CollectiveOrder(str, Enum):
    # Balanced binary tree over rank indices; each tree add rounds in wire dtype
    # (matches CUDA ordered_add, ROCm balanced tree, and AscendC reduce kernel).
    FIXED_TREE_PER_ADD_ROUND_V1 = "fixed_tree_per_add_round_v1"
    # Balanced binary tree accumulated in FP32 across all tree levels with a
    # single round-to-nearest-even downcast at final_write.
    ASCEND_FIXED_TREE_FP32_ACC_V1 = "ascend_fixed_tree_fp32_acc_v1"
    # Bit-exact rank-ordered data movement (all_gather / all_gather_many).
    RANK_ORDERED_GATHER_V1 = "rank_ordered_gather_v1"
    # Associative exact reductions (max / min / integer sum).
    EXACT_ORDER_FREE_V1 = "exact_order_free_v1"
    # Shared with rl_engine.contracts.operators.attention.ReductionOrder.
    GLOBAL_BLOCK_INDEX = AttentionReductionOrder.GLOBAL_BLOCK_INDEX.value


class CollectiveDowncastPoint(str, Enum):
    """Downcast boundary for collective outputs (bridges attention.DowncastPoint)."""

    NONE = "none"
    PER_TREE_LEVEL = "per_tree_level"
    FINAL_WRITE = AttentionDowncastPoint.FINAL_WRITE.value


def _enum_value(enum_type: type[_EnumT], value: Any, field_name: str) -> _EnumT:
    if isinstance(value, Enum) and not isinstance(value, enum_type):
        value = value.value
    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        allowed = ", ".join(item.value for item in enum_type)
        raise CollectiveContractError(
            f"{field_name} must be one of: {allowed}; got {value!r}"
        ) from exc


def _positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CollectiveContractError(f"{field_name} must be a positive integer; got {value!r}")
    return value


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def normalize_dtype_name(dtype: Any, field_name: str = "dtype") -> str:
    """Normalize a torch.dtype or canonical string name, failing closed on unknowns."""
    key: Any = dtype.strip().lower() if isinstance(dtype, str) else dtype
    normalized = _DTYPE_ALIASES.get(key)
    if normalized is None:
        raise CollectiveContractError(f"{field_name} is unsupported: {dtype!r}")
    return normalized


_DTYPE_ELEMENT_BYTES: dict[str, int] = {
    "fp32": 4,
    "fp16": 2,
    "bf16": 2,
    "int32": 4,
    "int64": 8,
    "uint8": 1,
    "bool": 1,
}


def min_gather_workspace_bytes(world_size: int, wire_dtype: str | torch.dtype) -> int:
    """Return minimum feasible gather workspace bytes for 1 element per rank.

    Exact formula: ``world_size * element_size(wire_dtype)``.  Chunked
    gather-then-fold cannot process even a single element when
    ``max_workspace_bytes`` is smaller than this bound.
    """
    ws = _positive_int(world_size, "world_size")
    dtype_name = normalize_dtype_name(wire_dtype, "wire_dtype")
    if dtype_name not in _DTYPE_ELEMENT_BYTES:
        raise CollectiveContractError(f"cannot compute workspace bytes for dtype {wire_dtype!r}")
    return ws * _DTYPE_ELEMENT_BYTES[dtype_name]


def dtype_name_to_torch(name: str) -> torch.dtype:
    normalized = normalize_dtype_name(name)
    if normalized not in _TORCH_DTYPES:
        raise CollectiveContractError(f"dtype {name!r} does not map to a torch.dtype")
    return _TORCH_DTYPES[normalized]


def collect_runtime_library_versions() -> dict[str, str]:
    """Capture library versions and collective env vars for JSON provenance."""
    info: dict[str, str] = {"torch": str(torch.__version__)}
    hip_version = getattr(torch.version, "hip", None)
    cuda_version = getattr(torch.version, "cuda", None)
    if hip_version is not None:
        info["hip"] = str(hip_version)
    if cuda_version is not None:
        info["cuda"] = str(cuda_version)
    try:
        import torch_npu  # type: ignore[import-not-found]

        info["torch_npu"] = str(getattr(torch_npu, "__version__", "unknown"))
    except Exception:
        info["torch_npu"] = "unavailable"
    for var in _COLLECTIVE_ENV_VARS:
        value = os.environ.get(var)
        if value is not None:
            info[f"env:{var}"] = value
    return info


@dataclass(frozen=True)
class CollectiveSpec:
    """Executable, fail-closed specification of a deterministic collective site."""

    site: str
    group: CollectiveGroup | str
    kind: CollectiveKind | str
    world_size: int
    wire_dtype: str | torch.dtype
    acc_dtype: str | torch.dtype
    order: CollectiveOrder | str
    downcast_at: CollectiveDowncastPoint | AttentionDowncastPoint | str
    profile: str
    canonical_leaves: int | None = None
    max_workspace_bytes: int | None = None
    nan_policy: str | None = None
    strict: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.site, str) or not self.site.strip():
            raise CollectiveContractError("site must be a non-empty string")
        if not isinstance(self.profile, str) or not self.profile.strip():
            raise CollectiveContractError("profile must be a non-empty string")
        if not isinstance(self.strict, bool):
            raise CollectiveContractError(f"strict must be a bool; got {self.strict!r}")

        group = _enum_value(CollectiveGroup, self.group, "group")
        kind = _enum_value(CollectiveKind, self.kind, "kind")
        order = _enum_value(CollectiveOrder, self.order, "order")
        downcast_at = _enum_value(CollectiveDowncastPoint, self.downcast_at, "downcast_at")
        world_size = _positive_int(self.world_size, "world_size")
        wire_dtype = normalize_dtype_name(self.wire_dtype, "wire_dtype")
        acc_dtype = normalize_dtype_name(self.acc_dtype, "acc_dtype")
        if wire_dtype == "none":
            raise CollectiveContractError("wire_dtype cannot be 'none'")

        canonical_leaves: int | None = None
        if self.canonical_leaves is not None:
            canonical_leaves = _positive_int(self.canonical_leaves, "canonical_leaves")
            if not _is_power_of_two(canonical_leaves):
                raise CollectiveContractError(
                    f"canonical_leaves must be a power of two; got {canonical_leaves}"
                )
            if world_size > canonical_leaves:
                raise CollectiveContractError(
                    f"world_size ({world_size}) must not exceed "
                    f"canonical_leaves ({canonical_leaves})"
                )
            if not _is_power_of_two(world_size):
                raise CollectiveContractError(
                    f"nested-prefix canonical_leaves requires power-of-two world_size; "
                    f"got {world_size}"
                )

        max_workspace_bytes: int | None = None
        if self.max_workspace_bytes is not None:
            max_workspace_bytes = _positive_int(self.max_workspace_bytes, "max_workspace_bytes")
            if kind in _WORKSPACE_BOUND_KINDS:
                min_ws = min_gather_workspace_bytes(world_size, wire_dtype)
                if max_workspace_bytes < min_ws:
                    raise CollectiveContractError(
                        f"max_workspace_bytes={max_workspace_bytes} is smaller than minimum "
                        f"feasible gather workspace {min_ws} bytes "
                        f"(world_size={world_size} * element_size for {wire_dtype})"
                    )

        nan_policy = self.nan_policy
        if kind is CollectiveKind.SUM:
            if world_size not in SUPPORTED_NESTED_WORLD_SIZES:
                raise CollectiveContractError(
                    f"sum collectives require world_size in {SUPPORTED_NESTED_WORLD_SIZES}; "
                    f"got {world_size}"
                )
            if wire_dtype not in SUM_WIRE_DTYPES:
                raise CollectiveContractError(
                    f"sum collectives require wire_dtype in {SUM_WIRE_DTYPES}; got {wire_dtype!r}"
                )
            if order is CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1:
                if acc_dtype != wire_dtype:
                    raise CollectiveContractError(
                        "fixed_tree_per_add_round_v1 requires acc_dtype == wire_dtype "
                        f"({wire_dtype!r}); got {acc_dtype!r}"
                    )
                expected_downcast = (
                    CollectiveDowncastPoint.NONE
                    if wire_dtype == "fp32"
                    else CollectiveDowncastPoint.PER_TREE_LEVEL
                )
                if downcast_at is not expected_downcast:
                    raise CollectiveContractError(
                        f"fixed_tree_per_add_round_v1 with wire_dtype={wire_dtype!r} requires "
                        f"downcast_at={expected_downcast.value!r}; got {downcast_at.value!r}"
                    )
            elif order is CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1:
                if acc_dtype != "fp32":
                    raise CollectiveContractError(
                        f"ascend_fixed_tree_fp32_acc_v1 requires acc_dtype='fp32'; "
                        f"got {acc_dtype!r}"
                    )
                expected_downcast = (
                    CollectiveDowncastPoint.NONE
                    if wire_dtype == "fp32"
                    else CollectiveDowncastPoint.FINAL_WRITE
                )
                if downcast_at is not expected_downcast:
                    raise CollectiveContractError(
                        f"ascend_fixed_tree_fp32_acc_v1 with wire_dtype={wire_dtype!r} requires "
                        f"downcast_at={expected_downcast.value!r}; got {downcast_at.value!r}"
                    )
                # Low-precision wire partials round before entering FP32 accumulation,
                # so nested cross-TP invariance does not hold unless wire_dtype == fp32.
                if wire_dtype != "fp32" and canonical_leaves is not None:
                    raise CollectiveContractError(
                        "ascend_fixed_tree_fp32_acc_v1 with low-precision wire_dtype "
                        f"({wire_dtype!r}) is not cross-TP nested-prefix invariant; "
                        "set canonical_leaves=None or use fixed_tree_per_add_round_v1"
                    )
            else:
                raise CollectiveContractError(
                    f"sum collective incompatible with order {order.value!r}"
                )
        elif kind is CollectiveKind.MOVE:
            if order is not CollectiveOrder.RANK_ORDERED_GATHER_V1:
                raise CollectiveContractError(
                    f"move collective requires order='rank_ordered_gather_v1'; "
                    f"got {order.value!r}"
                )
            if acc_dtype != "none" or downcast_at is not CollectiveDowncastPoint.NONE:
                raise CollectiveContractError(
                    "move collective must have acc_dtype='none' and downcast_at='none'"
                )
        elif kind is CollectiveKind.ORDER_FREE:
            if order is not CollectiveOrder.EXACT_ORDER_FREE_V1:
                raise CollectiveContractError(
                    f"order_free collective requires order='exact_order_free_v1'; "
                    f"got {order.value!r}"
                )
            if wire_dtype not in ORDER_FREE_DTYPES:
                raise CollectiveContractError(
                    f"order_free collective requires wire_dtype in {ORDER_FREE_DTYPES}; "
                    f"got {wire_dtype!r}"
                )
            if acc_dtype != wire_dtype or downcast_at is not CollectiveDowncastPoint.NONE:
                raise CollectiveContractError(
                    "order_free collective requires acc_dtype == wire_dtype and downcast_at='none'"
                )
            if nan_policy is None:
                nan_policy = ORDER_FREE_NAN_POLICY_DEFAULT
            elif not isinstance(nan_policy, str) or not nan_policy.strip():
                raise CollectiveContractError("nan_policy must be a non-empty string when set")
        elif kind is CollectiveKind.MERGE:
            if order is not CollectiveOrder.GLOBAL_BLOCK_INDEX:
                raise CollectiveContractError(
                    f"merge collective requires order='global_block_index'; got {order.value!r}"
                )
            if wire_dtype not in SUM_WIRE_DTYPES:
                raise CollectiveContractError(
                    f"merge collective requires wire_dtype in {SUM_WIRE_DTYPES}; got {wire_dtype!r}"
                )
            if acc_dtype != "fp32":
                raise CollectiveContractError(
                    f"merge collective requires acc_dtype='fp32'; got {acc_dtype!r}"
                )
            if downcast_at is not CollectiveDowncastPoint.FINAL_WRITE:
                raise CollectiveContractError(
                    "merge collective requires downcast_at='final_write'; "
                    f"got {downcast_at.value!r}"
                )

        object.__setattr__(self, "group", group)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "world_size", world_size)
        object.__setattr__(self, "wire_dtype", wire_dtype)
        object.__setattr__(self, "acc_dtype", acc_dtype)
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "downcast_at", downcast_at)
        object.__setattr__(self, "canonical_leaves", canonical_leaves)
        object.__setattr__(self, "max_workspace_bytes", max_workspace_bytes)
        object.__setattr__(self, "nan_policy", nan_policy)

    def validate_tensors(
        self,
        *tensors: torch.Tensor,
        expected_device: torch.device | None = None,
        require_non_scalar: bool = False,
        alignment_bytes: int | None = None,
    ) -> None:
        """Fail-closed runtime validation for collective input/output tensors."""
        if not tensors:
            raise CollectiveContractError("validate_tensors requires at least one tensor")
        if alignment_bytes is not None:
            _positive_int(alignment_bytes, "alignment_bytes")
        expected_dtype = dtype_name_to_torch(str(self.wire_dtype))
        for index, tensor in enumerate(tensors):
            if not isinstance(tensor, torch.Tensor):
                raise CollectiveContractError(
                    f"tensor[{index}] must be a torch.Tensor; got {type(tensor)!r}"
                )
        reference_device = expected_device if expected_device is not None else tensors[0].device
        for index, tensor in enumerate(tensors):
            if tensor.device != reference_device:
                raise CollectiveContractError(
                    f"tensor[{index}] device mismatch: expected {reference_device}, "
                    f"got {tensor.device}"
                )
            if tensor.dtype != expected_dtype:
                raise CollectiveContractError(
                    f"tensor[{index}] dtype mismatch: expected {expected_dtype}, "
                    f"got {tensor.dtype}"
                )
            if not tensor.is_contiguous():
                raise CollectiveContractError(f"tensor[{index}] must be contiguous")
            if require_non_scalar and tensor.dim() == 0:
                raise CollectiveContractError(f"tensor[{index}] must have at least one dimension")
            if alignment_bytes is not None and tensor.numel() > 0:
                if tensor.data_ptr() % alignment_bytes != 0:
                    raise CollectiveContractError(
                        f"tensor[{index}] data_ptr is not aligned to {alignment_bytes} bytes"
                    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "site": self.site,
            "group": self.group.value if isinstance(self.group, Enum) else self.group,
            "kind": self.kind.value if isinstance(self.kind, Enum) else self.kind,
            "world_size": self.world_size,
            "canonical_leaves": self.canonical_leaves,
            "wire_dtype": self.wire_dtype,
            "acc_dtype": self.acc_dtype,
            "order": self.order.value if isinstance(self.order, Enum) else self.order,
            "downcast_at": (
                self.downcast_at.value
                if isinstance(self.downcast_at, Enum)
                else self.downcast_at
            ),
            "profile": self.profile,
            "max_workspace_bytes": self.max_workspace_bytes,
            "nan_policy": self.nan_policy,
            "strict": self.strict,
        }

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class CollectiveBackendCapability:
    """Truthful capability descriptor declared by a collective backend."""

    backend_id: str
    platform: str
    supported_world_sizes: tuple[int, ...]
    supported_kinds: tuple[CollectiveKind, ...]
    supported_orders: tuple[CollectiveOrder, ...]
    supported_wire_dtypes: tuple[str, ...]
    max_message_bytes: int
    max_workspace_bytes: int
    supports_chunked_gather_fold: bool = True
    supports_multi_node: bool = False
    supports_graph_capture: bool = False
    strict_deterministic: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.backend_id, str) or not self.backend_id.strip():
            raise CollectiveContractError("backend_id must be a non-empty string")
        if not isinstance(self.platform, str) or not self.platform.strip():
            raise CollectiveContractError("platform must be a non-empty string")
        _positive_int(self.max_message_bytes, "max_message_bytes")
        _positive_int(self.max_workspace_bytes, "max_workspace_bytes")
        world_sizes = tuple(
            _positive_int(ws, "supported_world_sizes") for ws in self.supported_world_sizes
        )
        kinds = tuple(
            _enum_value(CollectiveKind, k, "supported_kinds") for k in self.supported_kinds
        )
        orders = tuple(
            _enum_value(CollectiveOrder, o, "supported_orders") for o in self.supported_orders
        )
        dtypes = tuple(
            normalize_dtype_name(d, "supported_wire_dtypes") for d in self.supported_wire_dtypes
        )
        object.__setattr__(self, "supported_world_sizes", world_sizes)
        object.__setattr__(self, "supported_kinds", kinds)
        object.__setattr__(self, "supported_orders", orders)
        object.__setattr__(self, "supported_wire_dtypes", dtypes)

    def check_compatibility(
        self,
        spec: CollectiveSpec,
        *,
        message_bytes: int = 0,
        multi_node: bool = False,
        require_graph_capture: bool = False,
    ) -> tuple[bool, tuple[str, ...]]:
        if (
            isinstance(message_bytes, bool)
            or not isinstance(message_bytes, int)
            or message_bytes < 0
        ):
            raise CollectiveContractError(
                f"message_bytes must be a non-negative integer; got {message_bytes!r}"
            )
        reasons: list[str] = []
        if spec.strict and not self.strict_deterministic:
            reasons.append("non-strict backend disallowed when spec.strict=True")
        if spec.world_size not in self.supported_world_sizes:
            reasons.append(
                f"world_size={spec.world_size} not in supported {self.supported_world_sizes}"
            )
        if spec.kind not in self.supported_kinds:
            reasons.append(f"kind={spec.kind.value} not supported")
        if spec.order not in self.supported_orders:
            reasons.append(f"order={spec.order.value} not supported")
        if spec.wire_dtype not in self.supported_wire_dtypes:
            reasons.append(f"wire_dtype={spec.wire_dtype} not supported")
        if message_bytes > self.max_message_bytes:
            reasons.append(
                f"message_bytes={message_bytes} exceeds max_message_bytes={self.max_message_bytes}"
            )
        effective_workspace_caps = [
            cap
            for cap in (self.max_workspace_bytes, spec.max_workspace_bytes)
            if cap is not None
        ]
        effective_workspace_cap = (
            min(effective_workspace_caps) if effective_workspace_caps else None
        )
        if spec.kind in _WORKSPACE_BOUND_KINDS:
            if effective_workspace_cap is not None:
                min_ws = min_gather_workspace_bytes(spec.world_size, spec.wire_dtype)
                if effective_workspace_cap < min_ws:
                    reasons.append(
                        f"effective max_workspace_bytes={effective_workspace_cap} is below "
                        f"minimum feasible gather workspace {min_ws} bytes"
                    )
                if (
                    not self.supports_chunked_gather_fold
                    and message_bytes * spec.world_size > effective_workspace_cap
                ):
                    reasons.append(
                        "backend does not support chunked gather-then-fold to satisfy "
                        f"max_workspace_bytes={effective_workspace_cap}"
                    )
        if multi_node and not self.supports_multi_node:
            reasons.append("multi-node topology not supported")
        if require_graph_capture and not self.supports_graph_capture:
            reasons.append("graph capture not supported")
        return (len(reasons) == 0, tuple(reasons))

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend_id": self.backend_id,
            "platform": self.platform,
            "supported_world_sizes": list(self.supported_world_sizes),
            "supported_kinds": [k.value for k in self.supported_kinds],
            "supported_orders": [o.value for o in self.supported_orders],
            "supported_wire_dtypes": list(self.supported_wire_dtypes),
            "max_message_bytes": self.max_message_bytes,
            "max_workspace_bytes": self.max_workspace_bytes,
            "supports_chunked_gather_fold": self.supports_chunked_gather_fold,
            "supports_multi_node": self.supports_multi_node,
            "supports_graph_capture": self.supports_graph_capture,
            "strict_deterministic": self.strict_deterministic,
        }


@dataclass(frozen=True)
class CollectiveProvenance:
    """JSON-serializable provenance record for a collective dispatch decision."""

    requested_backend: str | None
    selected_backend: str
    platform: str
    fallback: bool
    rejection_reasons: dict[str, tuple[str, ...]]
    spec: dict[str, Any]
    capability: dict[str, Any]
    library_versions: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_backend": self.requested_backend,
            "selected_backend": self.selected_backend,
            "platform": self.platform,
            "fallback": self.fallback,
            "rejection_reasons": {
                backend_id: list(reasons)
                for backend_id, reasons in sorted(self.rejection_reasons.items())
            },
            "spec": self.spec,
            "capability": self.capability,
            "library_versions": dict(sorted(self.library_versions.items())),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


def dispatch_collective_backend(
    spec: CollectiveSpec,
    capabilities: Iterable[CollectiveBackendCapability],
    *,
    requested_backend: str | None = None,
    message_bytes: int = 0,
    multi_node: bool = False,
    require_graph_capture: bool = False,
    library_versions: dict[str, str] | None = None,
) -> tuple[CollectiveBackendCapability, CollectiveProvenance]:
    """Select the first compatible backend capability or fail closed with reasons."""
    candidate_list = list(capabilities)
    if not candidate_list:
        raise CollectiveContractError("no collective backend capabilities registered")

    rejections: dict[str, tuple[str, ...]] = {}
    if requested_backend is not None:
        matching = [cap for cap in candidate_list if cap.backend_id == requested_backend]
        if not matching:
            raise CollectiveContractError(
                f"requested collective backend {requested_backend!r} is not registered; "
                f"available={[cap.backend_id for cap in candidate_list]}"
            )
        candidate_list = matching

    versions = (
        dict(library_versions)
        if library_versions is not None
        else collect_runtime_library_versions()
    )

    for cap in candidate_list:
        ok, reasons = cap.check_compatibility(
            spec,
            message_bytes=message_bytes,
            multi_node=multi_node,
            require_graph_capture=require_graph_capture,
        )
        if ok:
            provenance = CollectiveProvenance(
                requested_backend=requested_backend,
                selected_backend=cap.backend_id,
                platform=cap.platform,
                fallback=False,
                rejection_reasons=rejections,
                spec=spec.to_dict(),
                capability=cap.to_dict(),
                library_versions=versions,
            )
            return cap, provenance
        rejections[cap.backend_id] = reasons

    detail = "; ".join(f"{bid}: {', '.join(rs)}" for bid, rs in rejections.items())
    raise CollectiveContractError(
        f"no compatible collective backend for site={spec.site!r} "
        f"(order={spec.order.value}, strict={spec.strict}): {detail}"
    )


# ---------------------------------------------------------------------------
# Ascend TP/CP Qwen3.6 MoE contract builders
# ---------------------------------------------------------------------------


def build_ascend_tp_sum_spec(
    site: str,
    world_size: int,
    wire_dtype: str | torch.dtype = "bf16",
    *,
    order: CollectiveOrder | str = CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1,
    canonical_leaves: int | None = _UNSET,
    max_workspace_bytes: int | None = None,
    strict: bool = True,
) -> CollectiveSpec:
    """Build a fail-closed TP float-sum collective contract for Ascend."""
    resolved_order = _enum_value(CollectiveOrder, order, "order")
    resolved_wire = normalize_dtype_name(wire_dtype, "wire_dtype")
    if resolved_order is CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1:
        acc_dtype = "fp32"
        downcast_at = (
            CollectiveDowncastPoint.NONE
            if resolved_wire == "fp32"
            else CollectiveDowncastPoint.FINAL_WRITE
        )
        profile = f"ascend-tp-sum-fp32acc-{resolved_wire}-v1"
        resolved_leaves = (
            (8 if resolved_wire == "fp32" else None)
            if canonical_leaves is _UNSET
            else canonical_leaves
        )
    elif resolved_order is CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1:
        acc_dtype = resolved_wire
        downcast_at = (
            CollectiveDowncastPoint.NONE
            if resolved_wire == "fp32"
            else CollectiveDowncastPoint.PER_TREE_LEVEL
        )
        profile = f"ascend-tp-sum-tree-per-add-{resolved_wire}-v1"
        resolved_leaves = 8 if canonical_leaves is _UNSET else canonical_leaves
    else:
        raise CollectiveContractError(f"unsupported TP sum order: {resolved_order.value!r}")

    return CollectiveSpec(
        site=site,
        group=CollectiveGroup.TP,
        kind=CollectiveKind.SUM,
        world_size=world_size,
        canonical_leaves=resolved_leaves,
        wire_dtype=resolved_wire,
        acc_dtype=acc_dtype,
        order=resolved_order,
        downcast_at=downcast_at,
        profile=profile,
        max_workspace_bytes=max_workspace_bytes,
        strict=strict,
    )


def build_ascend_cp_gather_spec(
    site: str,
    world_size: int,
    wire_dtype: str | torch.dtype = "bf16",
    *,
    max_workspace_bytes: int | None = None,
    strict: bool = True,
) -> CollectiveSpec:
    """Build a fail-closed CP data-movement (canonical token gather) contract."""
    resolved_wire = normalize_dtype_name(wire_dtype, "wire_dtype")
    return CollectiveSpec(
        site=site,
        group=CollectiveGroup.CP,
        kind=CollectiveKind.MOVE,
        world_size=world_size,
        canonical_leaves=None,
        wire_dtype=resolved_wire,
        acc_dtype="none",
        order=CollectiveOrder.RANK_ORDERED_GATHER_V1,
        downcast_at=CollectiveDowncastPoint.NONE,
        profile=f"ascend-cp-gather-{resolved_wire}-v1",
        max_workspace_bytes=max_workspace_bytes,
        strict=strict,
    )


@dataclass(frozen=True)
class CPMergeAccuracyTolerance:
    """Two-axis CP attention merge contract tolerances (WS1 C1 + Principle 2).

    - **Invariance axis (bitwise, zero tolerance)**: HCCL-gathered inputs,
      cross-rank outputs, repeated calls, and distributed vs independent
      same-device fixed-order reference must be bitwise identical.
    - **Accuracy axis (contract-bounded tolerance)**: against an independent
      CPU FP64 reference, sourced from ``ws1.json`` (``forward_accuracy`` /
      ``attention``).  CPU vs NPU FP32 transcendentals (``exp``, ``logaddexp``)
      are separate device-math profiles and are never claimed cross-device
      bitwise equal.
    """

    wire_dtype: str
    out_atol: float
    out_rtol: float
    lse_atol: float
    lse_rtol: float
    source: str = "rl_engine.contracts.numerical:ws1.json:forward_accuracy.attention"
    invariance_claim: str = "same_device_bitwise_zero_tolerance"
    cross_device_transcendental_note: str = (
        "CPU vs NPU FP32 transcendentals (exp, logaddexp) are separate device-math "
        "profiles; verify same-device invariance bitwise and cross-device accuracy "
        "against an independent CPU FP64 reference."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "wire_dtype": self.wire_dtype,
            "out_atol": self.out_atol,
            "out_rtol": self.out_rtol,
            "lse_atol": self.lse_atol,
            "lse_rtol": self.lse_rtol,
            "source": self.source,
            "invariance_claim": self.invariance_claim,
            "cross_device_transcendental_note": self.cross_device_transcendental_note,
        }


def resolve_cp_merge_accuracy_tolerance(
    wire_dtype: str | torch.dtype = "bf16",
) -> CPMergeAccuracyTolerance:
    """Resolve CP attention merge accuracy tolerances from the central WS1 contract."""
    resolved_wire = normalize_dtype_name(wire_dtype, "wire_dtype")
    if resolved_wire not in SUM_WIRE_DTYPES:
        raise CollectiveContractError(
            f"CP attention merge wire_dtype must be in {SUM_WIRE_DTYPES}; got {wire_dtype!r}"
        )
    contract = load_contract()
    out_tol = resolve_tolerance(
        contract,
        judgment="forward_accuracy",
        op_class="attention",
        dtype=dtype_name_to_torch(resolved_wire),
    )
    lse_tol = resolve_tolerance(
        contract,
        judgment="forward_accuracy",
        op_class="attention",
        dtype=torch.float32,
    )
    return CPMergeAccuracyTolerance(
        wire_dtype=resolved_wire,
        out_atol=float(out_tol.atol),
        out_rtol=float(out_tol.rtol),
        lse_atol=float(lse_tol.atol),
        lse_rtol=float(lse_tol.rtol),
    )


def build_ascend_cp_attention_merge_spec(
    site: str,
    cp_world_size: int,
    wire_dtype: str | torch.dtype = "bf16",
    *,
    max_workspace_bytes: int | None = None,
    strict: bool = True,
) -> CollectiveSpec:
    """Build a fail-closed CP attention (out, lse) merge contract bridged to attention.py.

    Two-axis verification contract (Principle 2 & Task 31):
    - Invariance (bitwise, zero tolerance): transport payloads, cross-rank
      outputs, repeated execution, and distributed vs same-device fixed-order
      reference must match bitwise (0 bit mismatch).
    - Accuracy (contract tolerance): compare against an independent CPU FP64
      reference using :func:`resolve_cp_merge_accuracy_tolerance`.
    """
    resolved_wire = normalize_dtype_name(wire_dtype, "wire_dtype")
    return CollectiveSpec(
        site=site,
        group=CollectiveGroup.CP,
        kind=CollectiveKind.MERGE,
        world_size=cp_world_size,
        canonical_leaves=None,
        wire_dtype=resolved_wire,
        acc_dtype="fp32",
        order=AttentionReductionOrder.GLOBAL_BLOCK_INDEX.value,
        downcast_at=AttentionDowncastPoint.FINAL_WRITE,
        profile=f"ascend-cp-attn-{AttentionMerge.ONLINE_SOFTMAX_LSE.value}-{resolved_wire}-v1",
        max_workspace_bytes=max_workspace_bytes,
        strict=strict,
    )


__all__ = [
    "CPMergeAccuracyTolerance",
    "CollectiveBackendCapability",
    "CollectiveContractError",
    "CollectiveDowncastPoint",
    "CollectiveGroup",
    "CollectiveKind",
    "CollectiveOrder",
    "CollectiveProvenance",
    "CollectiveSpec",
    "ORDER_FREE_DTYPES",
    "ORDER_FREE_NAN_POLICY_DEFAULT",
    "SUM_WIRE_DTYPES",
    "SUPPORTED_NESTED_WORLD_SIZES",
    "build_ascend_cp_attention_merge_spec",
    "build_ascend_cp_gather_spec",
    "build_ascend_tp_sum_spec",
    "collect_runtime_library_versions",
    "dispatch_collective_backend",
    "dtype_name_to_torch",
    "min_gather_workspace_bytes",
    "normalize_dtype_name",
    "resolve_cp_merge_accuracy_tolerance",
]
