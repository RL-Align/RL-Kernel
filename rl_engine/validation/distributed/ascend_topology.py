# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Explicit multi-device & multi-node topology model, mesh slicing, and reporting.

Implements Issue RL-Align/RL-Kernel#563 Task 28 ("Multi-device/topology validation"):
- Immutable :class:`AscendTopologySpec` with strict fail-closed validation of node
  counts, device counts, ``tp_size`` / ``cp_size`` / ``ep_size`` divisibility,
  backend, transport mode, dtype, and execution scope.
- Strict non-generalization rule: passing on ``world_size=2`` or CPU/Gloo
  (``single_node_simulated``) NEVER certifies ``world_size=8``, real NPU/HCCL
  (``single_node_npu``), or multi-node NPU (``multi_node_npu``) topologies.
- Deterministic 2D/3D process-group mesh construction (:class:`ProcessGroupMesh`).
- Fail-closed all-rank record aggregation (:func:`aggregate_rank_records`), machine-
  readable JSON reporting (:class:`TopologyValidationReport`), and human-readable
  summary formatting (:func:`format_summary_table`).
- Structured extension points for Task 26 (EP backward) and Task 27 (overlap vs
  synchronous parity) marked ``deferred_to_task26_27`` / ``not_run`` until
  implemented and executed.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from rl_engine.contracts.collectives import (
    SUPPORTED_NESTED_WORLD_SIZES,
    CollectiveOrder,
    normalize_dtype_name,
    resolve_cp_merge_accuracy_tolerance,
)

REPORT_SCHEMA_VERSION = "ascend_topology_validation.v1"

SUPPORTED_BACKENDS: tuple[str, ...] = ("gloo", "hccl")
SUPPORTED_TRANSPORT_MODES: tuple[str, ...] = ("all_to_all", "p2p")
SUPPORTED_DTYPES: tuple[str, ...] = ("fp32", "bf16", "fp16")
SUPPORTED_REDUCTION_ORDERS: tuple[str, ...] = (
    CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1.value,
    CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1.value,
)
REQUIRED_WORKLOAD_CASES: tuple[str, ...] = (
    "moe_balanced",
    "moe_severe_skew",
    "moe_empty_expert",
    "moe_empty_rank",
    "moe_all_empty",
    "tp_collectives",
    "cp_attention_merge",
    "combined_tp_cp_ep_pipeline",
)

_CANONICAL_TORCH_DTYPE_NAMES: dict[str, str] = {
    "fp32": "float32",
    "bf16": "bfloat16",
    "fp16": "float16",
}
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_NPU_DEVICE_RE = re.compile(r"^npu:(\d+)$")
_HIDDEN_DIM_TENSOR_NAMES: frozenset[str] = frozenset(
    {
        "hidden_states",
        "moe_output",
        "tp_local_input",
        "tp_all_reduce_out",
        "tp_reduce_scatter_out",
        "tp_all_gather_out",
        "combined_cp_local_out",
        "combined_cp_out",
        "combined_ep_out",
        "combined_tp_all_reduce",
        "combined_tp_reduce_scatter",
        "combined_tp_all_gather",
    }
)
_NON_WIRE_DTYPE_TENSOR_SUBSTRINGS: tuple[str, ...] = ("topk_ids", "valid_mask", "lse")

REQUIRED_CASE_TENSOR_DIGESTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "moe_balanced": (
        ("hidden_states", "topk_ids", "topk_weights", "valid_mask"),
        ("moe_output",),
    ),
    "moe_severe_skew": (
        ("hidden_states", "topk_ids", "topk_weights", "valid_mask"),
        ("moe_output",),
    ),
    "moe_empty_expert": (
        ("hidden_states", "topk_ids", "topk_weights", "valid_mask"),
        ("moe_output",),
    ),
    "moe_empty_rank": (
        ("hidden_states", "topk_ids", "topk_weights", "valid_mask"),
        ("moe_output",),
    ),
    "moe_all_empty": (
        ("hidden_states", "topk_ids", "topk_weights", "valid_mask"),
        ("moe_output",),
    ),
    "tp_collectives": (
        ("tp_local_input",),
        (
            "tp_all_reduce_out",
            "tp_reduce_scatter_out",
            "tp_all_gather_out",
            "tp_rs_roundtrip_out",
        ),
    ),
    "cp_attention_merge": (
        ("cp_local_out", "cp_local_lse"),
        ("cp_merged_out", "cp_merged_lse", "cp_gathered_local_lse"),
    ),
    "combined_tp_cp_ep_pipeline": (
        (
            "combined_cp_local_out",
            "combined_cp_local_lse",
            "combined_topk_ids",
            "combined_topk_weights",
            "combined_valid_mask",
        ),
        (
            "combined_cp_out",
            "combined_cp_lse",
            "combined_cp_gathered_local_lse",
            "combined_ep_out",
            "combined_tp_all_reduce",
            "combined_tp_reduce_scatter",
            "combined_tp_all_gather",
        ),
    ),
}

REQUIRED_CASE_COLLECTIVE_DIGEST_BINDINGS: dict[str, tuple[tuple[str, str], ...]] = {
    "tp_collectives": (
        ("tp:all_reduce", "tp_all_reduce_out"),
        ("tp:all_gather", "tp_all_gather_out"),
        ("tp:rs_roundtrip_all_gather", "tp_rs_roundtrip_out"),
    ),
    "cp_attention_merge": (
        ("cp:merged_out", "cp_merged_out"),
        ("cp:merged_lse", "cp_merged_lse"),
        ("cp:gathered_local_lse", "cp_gathered_local_lse"),
    ),
    "combined_tp_cp_ep_pipeline": (
        ("cp:combined_cp_out", "combined_cp_out"),
        ("cp:combined_cp_lse", "combined_cp_lse"),
        ("cp:combined_local_lse", "combined_cp_gathered_local_lse"),
        ("tp:combined_all_reduce", "combined_tp_all_reduce"),
        ("tp:combined_all_gather", "combined_tp_all_gather"),
    ),
}


def _safe_max_diff(values: Sequence[float]) -> float:
    """NaN-safe maximum over non-negative diff metrics (never swallows NaN/Inf as 0.0)."""
    best = 0.0
    for val in values:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return float("inf")
        if f > best:
            best = f
    return best


def _json_safe_float(value: float | None, *, ndigits: int | None = None) -> float | None:
    """Return a strict RFC 8259 JSON-compliant float, or ``None`` if non-finite."""
    if value is None:
        return None
    f = float(value)
    if not math.isfinite(f):
        return None
    return round(f, ndigits) if ndigits is not None else f


class TopologyValidationError(ValueError):
    """Fail-closed error raised on invalid topology, mesh, scope, or aggregation state."""


class ExecutionScope(str, Enum):
    """Explicit execution scope; results never generalize across scopes."""

    SINGLE_NODE_SIMULATED = "single_node_simulated"
    SINGLE_NODE_NPU = "single_node_npu"
    MULTI_NODE_NPU = "multi_node_npu"


class ValidationStatus(str, Enum):
    """Explicit validation outcome separating passed, failed, skipped, and deferred work."""

    PASSED = "passed"
    FAILED = "failed"
    NOT_RUN = "not_run"
    DEFERRED_TO_TASK26_27 = "deferred_to_task26_27"
    SKIPPED_HARDWARE_UNAVAILABLE = "skipped_hardware_unavailable"


def _require_pos_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise TopologyValidationError(f"{name} must be a positive integer; got {value!r}")
    return value


def _require_non_neg_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TopologyValidationError(f"{name} must be a non-negative integer; got {value!r}")
    return value


def _coerce_scope(value: ExecutionScope | str) -> ExecutionScope:
    if isinstance(value, ExecutionScope):
        return value
    try:
        return ExecutionScope(str(value))
    except ValueError as exc:
        allowed = ", ".join(item.value for item in ExecutionScope)
        raise TopologyValidationError(
            f"execution_scope must be one of ({allowed}); got {value!r}"
        ) from exc


def _coerce_status(value: ValidationStatus | str) -> ValidationStatus:
    if isinstance(value, ValidationStatus):
        return value
    try:
        return ValidationStatus(str(value))
    except ValueError as exc:
        allowed = ", ".join(item.value for item in ValidationStatus)
        raise TopologyValidationError(
            f"status must be one of ({allowed}); got {value!r}"
        ) from exc


def infer_execution_scope(*, backend: str, num_nodes: int) -> ExecutionScope:
    """Infer the truthful execution scope from backend and node count."""
    norm_backend = str(backend).strip().lower()
    nodes = _require_pos_int("num_nodes", num_nodes)
    if norm_backend == "gloo":
        if nodes != 1:
            raise TopologyValidationError(
                f"gloo CPU simulation only supports num_nodes=1; got num_nodes={nodes}"
            )
        return ExecutionScope.SINGLE_NODE_SIMULATED
    if norm_backend == "hccl":
        return ExecutionScope.SINGLE_NODE_NPU if nodes == 1 else ExecutionScope.MULTI_NODE_NPU
    raise TopologyValidationError(
        f"backend must be one of {SUPPORTED_BACKENDS}; got {backend!r}"
    )


@dataclass(frozen=True)
class AscendTopologySpec:
    """Immutable, fail-closed specification of one Ascend TP/CP/EP validation topology."""

    num_nodes: int
    devices_per_node: int
    world_size: int
    tp_size: int
    cp_size: int
    ep_size: int
    backend: str
    transport_mode: str
    dtype: str
    execution_scope: ExecutionScope
    num_experts: int = 8
    top_k: int = 2
    hidden_dim: int = 32
    reduction_order: str = CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1.value
    strict: bool = True
    name: str = ""

    def __post_init__(self) -> None:
        num_nodes = _require_pos_int("num_nodes", self.num_nodes)
        devices_per_node = _require_pos_int("devices_per_node", self.devices_per_node)
        world_size = _require_pos_int("world_size", self.world_size)
        tp_size = _require_pos_int("tp_size", self.tp_size)
        cp_size = _require_pos_int("cp_size", self.cp_size)
        ep_size = _require_pos_int("ep_size", self.ep_size)
        num_experts = _require_pos_int("num_experts", self.num_experts)
        top_k = _require_pos_int("top_k", self.top_k)
        _require_pos_int("hidden_dim", self.hidden_dim)

        if not isinstance(self.strict, bool):
            raise TopologyValidationError(f"strict must be a bool; got {self.strict!r}")

        if world_size != num_nodes * devices_per_node:
            raise TopologyValidationError(
                f"world_size ({world_size}) must equal num_nodes * devices_per_node "
                f"({num_nodes} * {devices_per_node} = {num_nodes * devices_per_node})"
            )

        if tp_size not in SUPPORTED_NESTED_WORLD_SIZES:
            raise TopologyValidationError(
                f"tp_size ({tp_size}) must be in {SUPPORTED_NESTED_WORLD_SIZES}"
            )
        if cp_size not in SUPPORTED_NESTED_WORLD_SIZES:
            raise TopologyValidationError(
                f"cp_size ({cp_size}) must be in {SUPPORTED_NESTED_WORLD_SIZES}"
            )

        tp_cp = tp_size * cp_size
        if tp_cp > world_size or world_size % tp_cp != 0:
            raise TopologyValidationError(
                f"tp_size * cp_size ({tp_size} * {cp_size} = {tp_cp}) must divide "
                f"world_size ({world_size})"
            )
        if ep_size > world_size or world_size % ep_size != 0:
            raise TopologyValidationError(
                f"ep_size ({ep_size}) must divide world_size ({world_size})"
            )

        tp_cp_ep = tp_cp * ep_size
        if tp_cp_ep <= world_size:
            if world_size % tp_cp_ep != 0:
                raise TopologyValidationError(
                    f"tp_size * cp_size * ep_size ({tp_cp_ep}) must divide world_size "
                    f"({world_size}) for an orthogonal 3D/4D mesh"
                )
        elif ep_size % tp_cp != 0:
            raise TopologyValidationError(
                f"ambiguous TP/CP/EP overlap: tp_size*cp_size*ep_size ({tp_cp_ep}) > "
                f"world_size ({world_size}) requires ep_size ({ep_size}) to be a multiple "
                f"of tp_size*cp_size ({tp_cp})"
            )

        if num_experts < ep_size:
            raise TopologyValidationError(
                f"num_experts ({num_experts}) must be >= ep_size ({ep_size})"
            )
        if top_k > num_experts:
            raise TopologyValidationError(
                f"top_k ({top_k}) must be <= num_experts ({num_experts})"
            )

        backend = str(self.backend).strip().lower()
        if backend not in SUPPORTED_BACKENDS:
            raise TopologyValidationError(
                f"backend must be one of {SUPPORTED_BACKENDS}; got {self.backend!r}"
            )

        transport_mode = str(self.transport_mode).strip().lower()
        if transport_mode not in SUPPORTED_TRANSPORT_MODES:
            raise TopologyValidationError(
                f"transport_mode must be one of {SUPPORTED_TRANSPORT_MODES}; "
                f"got {self.transport_mode!r}"
            )

        try:
            dtype = normalize_dtype_name(self.dtype, "dtype")
        except Exception as exc:
            raise TopologyValidationError(str(exc)) from exc
        if dtype not in SUPPORTED_DTYPES:
            raise TopologyValidationError(
                f"dtype must be one of {SUPPORTED_DTYPES}; got {self.dtype!r}"
            )

        reduction_order = str(self.reduction_order).strip()
        if reduction_order not in SUPPORTED_REDUCTION_ORDERS:
            raise TopologyValidationError(
                f"reduction_order must be one of {SUPPORTED_REDUCTION_ORDERS}; "
                f"got {self.reduction_order!r}"
            )

        scope = _coerce_scope(self.execution_scope)
        if scope is ExecutionScope.SINGLE_NODE_SIMULATED:
            if backend != "gloo":
                raise TopologyValidationError(
                    "execution_scope='single_node_simulated' requires backend='gloo'; "
                    f"got backend={backend!r}"
                )
            if num_nodes != 1:
                raise TopologyValidationError(
                    "execution_scope='single_node_simulated' requires num_nodes=1; "
                    f"got num_nodes={num_nodes}"
                )
        elif scope is ExecutionScope.SINGLE_NODE_NPU:
            if backend != "hccl":
                raise TopologyValidationError(
                    "execution_scope='single_node_npu' requires backend='hccl'; "
                    f"got backend={backend!r}"
                )
            if num_nodes != 1:
                raise TopologyValidationError(
                    "execution_scope='single_node_npu' requires num_nodes=1; "
                    f"got num_nodes={num_nodes}"
                )
        elif scope is ExecutionScope.MULTI_NODE_NPU:
            if backend != "hccl":
                raise TopologyValidationError(
                    "execution_scope='multi_node_npu' requires backend='hccl'; "
                    f"got backend={backend!r}"
                )
            if num_nodes < 2:
                raise TopologyValidationError(
                    "execution_scope='multi_node_npu' requires num_nodes >= 2; "
                    f"got num_nodes={num_nodes}"
                )

        canonical_name = (
            self.name.strip()
            if isinstance(self.name, str) and self.name.strip()
            else (
                f"n{num_nodes}x{devices_per_node}_ws{world_size}"
                f"_tp{tp_size}_cp{cp_size}_ep{ep_size}"
                f"_{backend}_{transport_mode}_{dtype}_{scope.value}"
            )
        )

        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "transport_mode", transport_mode)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "execution_scope", scope)
        object.__setattr__(self, "reduction_order", reduction_order)
        object.__setattr__(self, "name", canonical_name)

    @property
    def mesh_layout(self) -> str:
        """Return whether TP/CP/EP form an orthogonal 3D/4D mesh or folded EP mesh."""
        if self.tp_size * self.cp_size * self.ep_size <= self.world_size:
            return "orthogonal_dp_ep_cp_tp"
        return "folded_ep_over_tp_cp"

    @property
    def dp_size(self) -> int:
        if self.mesh_layout == "orthogonal_dp_ep_cp_tp":
            return self.world_size // (self.tp_size * self.cp_size * self.ep_size)
        return self.world_size // (self.tp_size * self.cp_size)

    def topology_key(self) -> str:
        """Stable canonical key uniquely identifying this topology and execution scope."""
        return (
            f"nodes={self.num_nodes}|dev_per_node={self.devices_per_node}|"
            f"ws={self.world_size}|tp={self.tp_size}|cp={self.cp_size}|ep={self.ep_size}|"
            f"backend={self.backend}|transport={self.transport_mode}|dtype={self.dtype}|"
            f"scope={self.execution_scope.value}|experts={self.num_experts}|"
            f"topk={self.top_k}|hidden={self.hidden_dim}|order={self.reduction_order}"
        )

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def certifies(self, target: AscendTopologySpec) -> tuple[bool, tuple[str, ...]]:
        """Strict no-cross-topology-generalization check against ``target``.

        Returns ``(True, ())`` ONLY when ``self`` and ``target`` match identically
        on every topology, backend, transport, dtype, workload-dimension, and
        execution-scope axis.
        """
        if not isinstance(target, AscendTopologySpec):
            raise TopologyValidationError(
                f"target must be an AscendTopologySpec; got {type(target)!r}"
            )
        reasons: list[str] = []
        comparisons = (
            ("execution_scope", self.execution_scope.value, target.execution_scope.value),
            ("backend", self.backend, target.backend),
            ("num_nodes", self.num_nodes, target.num_nodes),
            ("devices_per_node", self.devices_per_node, target.devices_per_node),
            ("world_size", self.world_size, target.world_size),
            ("tp_size", self.tp_size, target.tp_size),
            ("cp_size", self.cp_size, target.cp_size),
            ("ep_size", self.ep_size, target.ep_size),
            ("transport_mode", self.transport_mode, target.transport_mode),
            ("dtype", self.dtype, target.dtype),
            ("num_experts", self.num_experts, target.num_experts),
            ("top_k", self.top_k, target.top_k),
            ("hidden_dim", self.hidden_dim, target.hidden_dim),
            ("reduction_order", self.reduction_order, target.reduction_order),
        )
        for field_name, actual, expected in comparisons:
            if actual != expected:
                reasons.append(
                    f"no cross-topology generalization on {field_name}: "
                    f"validated={actual!r} cannot certify target={expected!r}"
                )
        if target.strict and not self.strict:
            reasons.append(
                "non-strict validation (strict=False) cannot certify a strict=True target"
            )
        return (len(reasons) == 0, tuple(reasons))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "topology_key": self.topology_key(),
            "num_nodes": self.num_nodes,
            "devices_per_node": self.devices_per_node,
            "world_size": self.world_size,
            "tp_size": self.tp_size,
            "cp_size": self.cp_size,
            "ep_size": self.ep_size,
            "dp_size": self.dp_size,
            "mesh_layout": self.mesh_layout,
            "backend": self.backend,
            "transport_mode": self.transport_mode,
            "dtype": self.dtype,
            "execution_scope": self.execution_scope.value,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "hidden_dim": self.hidden_dim,
            "reduction_order": self.reduction_order,
            "strict": self.strict,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AscendTopologySpec:
        return cls(
            num_nodes=int(data["num_nodes"]),
            devices_per_node=int(data["devices_per_node"]),
            world_size=int(data["world_size"]),
            tp_size=int(data["tp_size"]),
            cp_size=int(data["cp_size"]),
            ep_size=int(data["ep_size"]),
            backend=str(data["backend"]),
            transport_mode=str(data["transport_mode"]),
            dtype=str(data["dtype"]),
            execution_scope=_coerce_scope(data["execution_scope"]),
            num_experts=int(data.get("num_experts", max(8, int(data["ep_size"]) * 2))),
            top_k=int(data.get("top_k", 2)),
            hidden_dim=int(data.get("hidden_dim", 32)),
            reduction_order=str(
                data.get("reduction_order", CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1.value)
            ),
            strict=bool(data.get("strict", True)),
            name=str(data.get("name", "")),
        )


@dataclass(frozen=True)
class RankGroupMembership:
    """Deterministic TP/CP/EP subgroup coordinates and global rank lists for one rank."""

    global_rank: int
    node_rank: int
    local_rank: int
    dp_rank: int
    tp_rank: int
    cp_rank: int
    ep_rank: int
    tp_group_ranks: tuple[int, ...]
    cp_group_ranks: tuple[int, ...]
    ep_group_ranks: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_rank": self.global_rank,
            "node_rank": self.node_rank,
            "local_rank": self.local_rank,
            "dp_rank": self.dp_rank,
            "tp_rank": self.tp_rank,
            "cp_rank": self.cp_rank,
            "ep_rank": self.ep_rank,
            "tp_group_ranks": list(self.tp_group_ranks),
            "tp_group_size": len(self.tp_group_ranks),
            "cp_group_ranks": list(self.cp_group_ranks),
            "cp_group_size": len(self.cp_group_ranks),
            "ep_group_ranks": list(self.ep_group_ranks),
            "ep_group_size": len(self.ep_group_ranks),
        }


@dataclass(frozen=True)
class ProcessGroupMesh:
    """Deterministic 2D/3D process-group partition over ``0 .. world_size - 1``."""

    topology: AscendTopologySpec
    tp_groups: tuple[tuple[int, ...], ...]
    cp_groups: tuple[tuple[int, ...], ...]
    ep_groups: tuple[tuple[int, ...], ...]
    memberships: tuple[RankGroupMembership, ...]

    def rank_membership(self, global_rank: int) -> RankGroupMembership:
        r = _require_non_neg_int("global_rank", global_rank)
        if r >= self.topology.world_size:
            raise TopologyValidationError(
                f"global_rank {r} out of range [0, {self.topology.world_size})"
            )
        return self.memberships[r]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mesh_layout": self.topology.mesh_layout,
            "world_size": self.topology.world_size,
            "dp_size": self.topology.dp_size,
            "tp_groups": [list(g) for g in self.tp_groups],
            "cp_groups": [list(g) for g in self.cp_groups],
            "ep_groups": [list(g) for g in self.ep_groups],
        }


def build_process_group_mesh(topology: AscendTopologySpec) -> ProcessGroupMesh:
    """Construct deterministic 2D/3D TP/CP/EP subgroup partitions and verify bijection."""
    if not isinstance(topology, AscendTopologySpec):
        raise TopologyValidationError(
            f"topology must be an AscendTopologySpec; got {type(topology)!r}"
        )

    ws = topology.world_size
    tp = topology.tp_size
    cp = topology.cp_size
    ep = topology.ep_size
    dp = topology.dp_size

    tp_groups_list: list[tuple[int, ...]] = []
    cp_groups_list: list[tuple[int, ...]] = []
    ep_groups_list: list[tuple[int, ...]] = []

    rank_to_tp: dict[int, tuple[int, ...]] = {}
    rank_to_cp: dict[int, tuple[int, ...]] = {}
    rank_to_ep: dict[int, tuple[int, ...]] = {}
    rank_coords: dict[int, tuple[int, int, int, int]] = {}

    if topology.mesh_layout == "orthogonal_dp_ep_cp_tp":
        # Row-major 4D coordinate index: r = (((dp_i * ep + ep_i) * cp + cp_i) * tp) + tp_i
        def _rank_of(dp_i: int, ep_i: int, cp_i: int, tp_i: int) -> int:
            return (((dp_i * ep + ep_i) * cp + cp_i) * tp) + tp_i

        for dp_i in range(dp):
            for ep_i in range(ep):
                for cp_i in range(cp):
                    grp = tuple(_rank_of(dp_i, ep_i, cp_i, tp_i) for tp_i in range(tp))
                    tp_groups_list.append(grp)
                    for r in grp:
                        rank_to_tp[r] = grp

        for dp_i in range(dp):
            for ep_i in range(ep):
                for tp_i in range(tp):
                    grp = tuple(_rank_of(dp_i, ep_i, cp_i, tp_i) for cp_i in range(cp))
                    cp_groups_list.append(grp)
                    for r in grp:
                        rank_to_cp[r] = grp

        for dp_i in range(dp):
            for cp_i in range(cp):
                for tp_i in range(tp):
                    grp = tuple(_rank_of(dp_i, ep_i, cp_i, tp_i) for ep_i in range(ep))
                    ep_groups_list.append(grp)
                    for r in grp:
                        rank_to_ep[r] = grp

        for dp_i in range(dp):
            for ep_i in range(ep):
                for cp_i in range(cp):
                    for tp_i in range(tp):
                        r = _rank_of(dp_i, ep_i, cp_i, tp_i)
                        rank_coords[r] = (dp_i, tp_i, cp_i, ep_i)
    else:
        # Folded EP over dense (dp_dense, cp, tp): dense layers use TPxCP while MoE
        # layers shard experts across contiguous EP groups of size ep_size.
        def _dense_rank(dp_i: int, cp_i: int, tp_i: int) -> int:
            return ((dp_i * cp + cp_i) * tp) + tp_i

        for dp_i in range(dp):
            for cp_i in range(cp):
                grp = tuple(_dense_rank(dp_i, cp_i, tp_i) for tp_i in range(tp))
                tp_groups_list.append(grp)
                for r in grp:
                    rank_to_tp[r] = grp

        for dp_i in range(dp):
            for tp_i in range(tp):
                grp = tuple(_dense_rank(dp_i, cp_i, tp_i) for cp_i in range(cp))
                cp_groups_list.append(grp)
                for r in grp:
                    rank_to_cp[r] = grp

        for base in range(0, ws, ep):
            grp = tuple(range(base, base + ep))
            ep_groups_list.append(grp)
            for r in grp:
                rank_to_ep[r] = grp

        for dp_i in range(dp):
            for cp_i in range(cp):
                for tp_i in range(tp):
                    r = _dense_rank(dp_i, cp_i, tp_i)
                    ep_i = rank_to_ep[r].index(r)
                    rank_coords[r] = (dp_i, tp_i, cp_i, ep_i)

    # Verify exact disjoint partition coverage for every axis.
    for axis_name, groups, expected_size in (
        ("tp", tp_groups_list, tp),
        ("cp", cp_groups_list, cp),
        ("ep", ep_groups_list, ep),
    ):
        flat = [r for grp in groups for r in grp]
        if any(len(grp) != expected_size for grp in groups):
            raise TopologyValidationError(
                f"{axis_name} group size invariant violated: expected {expected_size}"
            )
        if sorted(flat) != list(range(ws)):
            raise TopologyValidationError(
                f"{axis_name} groups do not partition ranks 0..{ws - 1}"
            )

    memberships: list[RankGroupMembership] = []
    for r in range(ws):
        dp_i, tp_i, cp_i, ep_i = rank_coords[r]
        tp_grp = rank_to_tp[r]
        cp_grp = rank_to_cp[r]
        ep_grp = rank_to_ep[r]
        if tp_grp[tp_i] != r or cp_grp[cp_i] != r or ep_grp[ep_i] != r:
            raise TopologyValidationError(f"mesh rank coordinate mismatch for rank {r}")
        memberships.append(
            RankGroupMembership(
                global_rank=r,
                node_rank=r // topology.devices_per_node,
                local_rank=r % topology.devices_per_node,
                dp_rank=dp_i,
                tp_rank=tp_i,
                cp_rank=cp_i,
                ep_rank=ep_i,
                tp_group_ranks=tp_grp,
                cp_group_ranks=cp_grp,
                ep_group_ranks=ep_grp,
            )
        )

    return ProcessGroupMesh(
        topology=topology,
        tp_groups=tuple(tp_groups_list),
        cp_groups=tuple(cp_groups_list),
        ep_groups=tuple(ep_groups_list),
        memberships=tuple(memberships),
    )


def build_progression_matrix(
    *,
    backend: str = "gloo",
    transport_mode: str = "all_to_all",
    dtype: str = "bf16",
    include_npu_targets: bool = True,
    include_multi_node_targets: bool = True,
    strict: bool = True,
) -> tuple[AscendTopologySpec, ...]:
    """Build the canonical Issue #563 Task 28 topology progression matrix.

    Progression order:
    1. Single-node 2-rank TP / CP / EP combinations
    2. Single-node 4-rank combined TP+CP, TP+EP, CP+EP, and EP4 topologies
    3. Single-node 8-rank 3D TP+CP+EP and wide-EP topologies
    4. Multi-node NPU (2 nodes x 8 NPUs = 16 ranks) TP+CP+EP topologies

    When ``backend == "gloo"``, single-node simulated specs are emitted for local
    CPU/Gloo execution AND real NPU/HCCL single-node + multi-node specs are
    included as explicit separate-scope entries so reports truthfully show them
    as ``unvalidated_or_skipped_configurations`` rather than silently omitting
    or falsely certifying them.
    """
    norm_backend = str(backend).strip().lower()
    if norm_backend not in SUPPORTED_BACKENDS:
        raise TopologyValidationError(
            f"backend must be one of {SUPPORTED_BACKENDS}; got {backend!r}"
        )

    single_node_shapes: tuple[tuple[int, int, int, int, int], ...] = (
        # (world_size, tp, cp, ep, num_experts)
        # Stage 1: single-node 2-rank
        (2, 2, 1, 1, 8),
        (2, 1, 2, 1, 8),
        (2, 1, 1, 2, 8),
        # Stage 2: single-node 4-rank
        (4, 2, 2, 1, 8),
        (4, 2, 1, 2, 8),
        (4, 1, 2, 2, 8),
        (4, 1, 1, 4, 8),
        # Stage 3: single-node 8-rank
        (8, 2, 2, 2, 16),
        (8, 2, 1, 4, 16),
        (8, 4, 2, 1, 16),
        (8, 1, 1, 8, 16),
    )

    specs: list[AscendTopologySpec] = []
    primary_scope = infer_execution_scope(backend=norm_backend, num_nodes=1)
    for ws, tp, cp, ep, n_exp in single_node_shapes:
        specs.append(
            AscendTopologySpec(
                num_nodes=1,
                devices_per_node=ws,
                world_size=ws,
                tp_size=tp,
                cp_size=cp,
                ep_size=ep,
                backend=norm_backend,
                transport_mode=transport_mode,
                dtype=dtype,
                execution_scope=primary_scope,
                num_experts=n_exp,
                strict=strict,
            )
        )

    # When running CPU/Gloo simulation, also list real single-node NPU HCCL targets
    # so the report explicitly separates them as unvalidated on CPU/Gloo.
    if norm_backend == "gloo" and include_npu_targets:
        for ws, tp, cp, ep, n_exp in (
            (2, 1, 1, 2, 8),
            (4, 2, 1, 2, 8),
            (4, 2, 2, 1, 8),
            (8, 2, 2, 2, 16),
            (8, 1, 1, 8, 16),
        ):
            specs.append(
                AscendTopologySpec(
                    num_nodes=1,
                    devices_per_node=ws,
                    world_size=ws,
                    tp_size=tp,
                    cp_size=cp,
                    ep_size=ep,
                    backend="hccl",
                    transport_mode=transport_mode,
                    dtype=dtype,
                    execution_scope=ExecutionScope.SINGLE_NODE_NPU,
                    num_experts=n_exp,
                    strict=strict,
                )
            )

    if include_multi_node_targets:
        multi_node_shapes: tuple[tuple[int, int, int, int, int, int], ...] = (
            # (num_nodes, devices_per_node, tp, cp, ep, num_experts)
            (2, 8, 2, 2, 4, 16),
            (2, 8, 2, 1, 8, 16),
            (2, 8, 2, 2, 16, 32),
        )
        for num_nodes, dev_per_node, tp, cp, ep, n_exp in multi_node_shapes:
            specs.append(
                AscendTopologySpec(
                    num_nodes=num_nodes,
                    devices_per_node=dev_per_node,
                    world_size=num_nodes * dev_per_node,
                    tp_size=tp,
                    cp_size=cp,
                    ep_size=ep,
                    backend="hccl",
                    transport_mode=transport_mode,
                    dtype=dtype,
                    execution_scope=ExecutionScope.MULTI_NODE_NPU,
                    num_experts=n_exp,
                    strict=strict,
                )
            )

    return tuple(specs)


def load_preset_topologies(path: str | Path) -> tuple[AscendTopologySpec, ...]:
    """Load validated :class:`AscendTopologySpec` entries from a JSON preset file."""
    preset_path = Path(path)
    raw = json.loads(preset_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or "topologies" not in raw:
        raise TopologyValidationError(
            f"preset file {preset_path} must be a JSON object with a 'topologies' list"
        )
    items = raw["topologies"]
    if not isinstance(items, list) or not items:
        raise TopologyValidationError(
            f"preset file {preset_path} must contain a non-empty 'topologies' list"
        )
    return tuple(AscendTopologySpec.from_dict(entry) for entry in items)


# ---------------------------------------------------------------------------
# All-rank record schema & deferred Task 26 / Task 27 extension schema
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorDigestRecord:
    """Bit-exact metadata and SHA-256 digest of a tensor's raw bytes."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    numel: int
    sha256_raw_bytes: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "numel": self.numel,
            "sha256_raw_bytes": self.sha256_raw_bytes,
        }


@dataclass(frozen=True)
class MemoryMetricsRecord:
    """Device-truthful memory and workspace measurements with explicit scope tags."""

    device_type: str
    npu_memory_available: bool
    npu_peak_memory_bytes: int | None
    transport_peak_buffer_bytes: int | None = None
    collective_max_workspace_bytes: int | None = None
    npu_peak_memory_scope: str = "unavailable_on_cpu_gloo"
    transport_buffer_scope: str | None = None
    collective_configured_workspace_cap_bytes: int | None = None
    collective_workspace_scope: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_type": self.device_type,
            "npu_memory_available": self.npu_memory_available,
            "npu_peak_memory_bytes": self.npu_peak_memory_bytes,
            "npu_peak_memory_scope": self.npu_peak_memory_scope,
            "transport_peak_buffer_bytes": self.transport_peak_buffer_bytes,
            "transport_buffer_scope": self.transport_buffer_scope,
            "collective_max_workspace_bytes": self.collective_max_workspace_bytes,
            "collective_configured_workspace_cap_bytes": (
                self.collective_configured_workspace_cap_bytes
            ),
            "collective_workspace_scope": self.collective_workspace_scope,
        }


@dataclass(frozen=True)
class AccuracyMetricsRecord:
    """Separate invariance (raw bit mismatches) and reference accuracy metrics."""

    reference_kind: str
    max_abs_diff: float
    max_rel_diff: float
    bit_mismatches: int
    accuracy_passed: bool
    accuracy_atol: float | None = None
    accuracy_rtol: float | None = None
    has_unexpected_nonfinite: bool = False
    nonfinite_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_kind": self.reference_kind,
            "max_abs_diff": _json_safe_float(self.max_abs_diff),
            "max_rel_diff": _json_safe_float(self.max_rel_diff),
            "max_abs_diff_nonfinite": not math.isfinite(float(self.max_abs_diff)),
            "max_rel_diff_nonfinite": not math.isfinite(float(self.max_rel_diff)),
            "bit_mismatches": self.bit_mismatches,
            "accuracy_passed": self.accuracy_passed,
            "accuracy_atol": _json_safe_float(self.accuracy_atol),
            "accuracy_rtol": _json_safe_float(self.accuracy_rtol),
            "has_unexpected_nonfinite": self.has_unexpected_nonfinite,
            "nonfinite_count": self.nonfinite_count,
        }


@dataclass(frozen=True)
class ProvenanceRecord:
    """Executed operator, backend, transport, and contract identity provenance."""

    operator_ids: tuple[str, ...]
    backend_id: str
    transport_backend_id: str | None
    transport_mode: str | None
    contract_ids: tuple[str, ...]
    fallback_detected: bool = False
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator_ids": list(self.operator_ids),
            "backend_id": self.backend_id,
            "transport_backend_id": self.transport_backend_id,
            "transport_mode": self.transport_mode,
            "contract_ids": list(self.contract_ids),
            "fallback_detected": self.fallback_detected,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class RankCaseRecord:
    """Per-rank, per-workload-case execution record."""

    case_name: str
    category: str
    status: str
    is_empty_edge_case: bool
    active_tokens: int
    input_tensors: tuple[TensorDigestRecord, ...]
    output_tensors: tuple[TensorDigestRecord, ...]
    provenance: ProvenanceRecord
    accuracy: AccuracyMetricsRecord
    stage_timings_ms: Mapping[str, float]
    memory: MemoryMetricsRecord
    collective_digest_checks: Mapping[str, str] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_name": self.case_name,
            "category": self.category,
            "status": self.status,
            "is_empty_edge_case": self.is_empty_edge_case,
            "active_tokens": self.active_tokens,
            "input_tensors": [t.to_dict() for t in self.input_tensors],
            "output_tensors": [t.to_dict() for t in self.output_tensors],
            "provenance": self.provenance.to_dict(),
            "accuracy": self.accuracy.to_dict(),
            "stage_timings_ms": {
                str(k): _json_safe_float(v, ndigits=6)
                for k, v in sorted(self.stage_timings_ms.items())
            },
            "memory": self.memory.to_dict(),
            "collective_digest_checks": dict(sorted(self.collective_digest_checks.items())),
            "error": self.error,
        }


@dataclass(frozen=True)
class RankValidationRecord:
    """Complete per-rank validation record collected from every rank in the topology."""

    global_rank: int
    hostname: str
    device: str
    membership: RankGroupMembership
    cases: tuple[RankCaseRecord, ...]
    rank_passed: bool
    rank_errors: tuple[str, ...]
    rank_wall_time_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_rank": self.global_rank,
            "hostname": self.hostname,
            "device": self.device,
            "membership": self.membership.to_dict(),
            "cases": [c.to_dict() for c in self.cases],
            "rank_passed": self.rank_passed,
            "rank_errors": list(self.rank_errors),
            "rank_wall_time_ms": _json_safe_float(self.rank_wall_time_ms, ndigits=6),
        }


@dataclass(frozen=True)
class ExtensionStageRecord:
    """Structured extension-point status entry for Task 26 and Task 27 validators."""

    stage_id: str
    task_ref: str
    description: str
    status: ValidationStatus
    implemented: bool
    reason: str
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        status = _coerce_status(self.status)
        if not self.implemented and status is ValidationStatus.PASSED:
            raise TopologyValidationError(
                f"unimplemented extension stage {self.stage_id!r} cannot be marked 'passed'"
            )
        object.__setattr__(self, "status", status)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "task_ref": self.task_ref,
            "description": self.description,
            "status": self.status.value,
            "implemented": self.implemented,
            "reason": self.reason,
            "metrics": dict(self.metrics),
        }


def default_deferred_extension_stages() -> tuple[ExtensionStageRecord, ...]:
    """Return canonical deferred placeholders for Task 26 (EP backward) & Task 27 (overlap)."""
    return (
        ExtensionStageRecord(
            stage_id="task26_ep_backward",
            task_ref="#563 Task 26",
            description="Deterministic EP backward dispatch/combine gradient parity",
            status=ValidationStatus.DEFERRED_TO_TASK26_27,
            implemented=False,
            reason=(
                "Deferred to Issue #563 Task 26 (EP backward deterministic gradients); "
                "not executed in Task 28 forward topology validation."
            ),
        ),
        ExtensionStageRecord(
            stage_id="task27_overlap_vs_sync_parity",
            task_ref="#563 Task 27",
            description="Overlap compute/comm vs synchronous bitwise parity",
            status=ValidationStatus.DEFERRED_TO_TASK26_27,
            implemented=False,
            reason=(
                "Deferred to Issue #563 Task 27 (overlap vs synchronous parity); "
                "not executed in Task 28 forward topology validation."
            ),
        ),
    )


def _validate_passed_configuration_invariants(cfg: ConfigurationValidationReport) -> list[str]:
    """Check all completeness, non-negativity, and summary-vs-detail invariants on a passed cfg."""
    issues: list[str] = []
    ws = cfg.topology.world_size

    if cfg.status is not ValidationStatus.PASSED:
        issues.append(f"configuration status is {cfg.status.value!r}, expected 'passed'")
    if not cfg.all_ranks_recorded:
        issues.append("all_ranks_recorded must be True")
    if cfg.aggregation_errors:
        issues.append(
            f"passed configuration has non-empty aggregation_errors: "
            f"{list(cfg.aggregation_errors)}"
        )
    if cfg.expected_world_size != ws:
        issues.append(
            f"expected_world_size ({cfg.expected_world_size}) != topology.world_size ({ws})"
        )
    if len(cfg.rank_records) != ws:
        issues.append(
            f"len(rank_records) ({len(cfg.rank_records)}) != topology.world_size ({ws})"
        )
    recorded_ids = [r.global_rank for r in cfg.rank_records]
    if len(set(recorded_ids)) != len(recorded_ids) or set(recorded_ids) != set(range(ws)):
        issues.append(
            f"rank_records must contain exact unique ranks 0..{ws - 1}, got {recorded_ids}"
        )
    if cfg.recorded_ranks != tuple(range(ws)) or cfg.missing_ranks != ():
        issues.append(
            f"recorded_ranks={list(cfg.recorded_ranks)} / missing_ranks={list(cfg.missing_ranks)} "
            f"inconsistent with world_size={ws}"
        )

    # Check non-negativity and finiteness of timing, memory, and workspace summaries.
    max_wt = float(cfg.max_rank_wall_time_ms)
    if not math.isfinite(max_wt) or max_wt < 0.0:
        issues.append(
            f"max_rank_wall_time_ms must be finite and >= 0, got {cfg.max_rank_wall_time_ms!r}"
        )
    for field_name, value in (
        ("max_npu_peak_memory_bytes", cfg.max_npu_peak_memory_bytes),
        ("max_transport_peak_buffer_bytes", cfg.max_transport_peak_buffer_bytes),
        ("max_collective_workspace_bytes", cfg.max_collective_workspace_bytes),
    ):
        if value is not None and (isinstance(value, bool) or int(value) < 0):
            issues.append(f"{field_name} must be >= 0 when present, got {value!r}")

    # Recompute all per-rank / per-case aggregates and verify exact agreement.
    recomputed_bits = 0
    abs_vals: list[float] = []
    rel_vals: list[float] = []
    recomputed_fb = 0
    wall_times: list[float] = []
    npu_peaks: list[int] = []
    transport_peaks: list[int] = []
    collective_workspaces: list[int] = []

    for r in cfg.rank_records:
        if not r.rank_passed or r.rank_errors:
            issues.append(f"rank {r.global_rank} did not pass cleanly")
        wt = float(r.rank_wall_time_ms)
        if not math.isfinite(wt) or wt < 0.0:
            issues.append(
                f"rank {r.global_rank} has invalid rank_wall_time_ms={r.rank_wall_time_ms!r}"
            )
        else:
            wall_times.append(wt)
        if len(r.cases) != cfg.total_cases_per_rank:
            issues.append(
                f"rank {r.global_rank} has {len(r.cases)} cases != "
                f"total_cases_per_rank ({cfg.total_cases_per_rank})"
            )
        for c in r.cases:
            recomputed_bits += int(c.accuracy.bit_mismatches)
            abs_vals.append(float(c.accuracy.max_abs_diff))
            rel_vals.append(float(c.accuracy.max_rel_diff))
            if c.provenance.fallback_detected:
                recomputed_fb += 1
            if c.accuracy.has_unexpected_nonfinite or c.accuracy.nonfinite_count > 0:
                issues.append(f"rank {r.global_rank} case {c.case_name!r} has non-finite error")
            if not c.accuracy.accuracy_passed or c.status != ValidationStatus.PASSED.value:
                issues.append(f"rank {r.global_rank} case {c.case_name!r} did not pass")
            for stage_name, ms in c.stage_timings_ms.items():
                fms = float(ms)
                if not math.isfinite(fms) or fms < 0.0:
                    issues.append(
                        f"rank {r.global_rank} case {c.case_name!r} has invalid "
                        f"stage_timings_ms[{stage_name!r}]={ms!r}"
                    )
            for mem_field, mem_val, bucket in (
                ("npu_peak_memory_bytes", c.memory.npu_peak_memory_bytes, npu_peaks),
                (
                    "transport_peak_buffer_bytes",
                    c.memory.transport_peak_buffer_bytes,
                    transport_peaks,
                ),
                (
                    "collective_max_workspace_bytes",
                    c.memory.collective_max_workspace_bytes,
                    collective_workspaces,
                ),
            ):
                if mem_val is not None:
                    if isinstance(mem_val, bool) or int(mem_val) < 0:
                        issues.append(
                            f"rank {r.global_rank} case {c.case_name!r} has negative "
                            f"{mem_field}={mem_val!r}"
                        )
                    else:
                        bucket.append(int(mem_val))

    recomputed_abs = _safe_max_diff(abs_vals)
    recomputed_rel = _safe_max_diff(rel_vals)
    recomputed_wall = max(wall_times) if wall_times else 0.0
    recomputed_npu = max(npu_peaks) if npu_peaks else None
    recomputed_transport = max(transport_peaks) if transport_peaks else None
    recomputed_coll_ws = max(collective_workspaces) if collective_workspaces else None

    if recomputed_bits != cfg.total_bit_mismatches:
        issues.append(
            f"summary total_bit_mismatches ({cfg.total_bit_mismatches}) != "
            f"recomputed per-rank sum ({recomputed_bits})"
        )
    if not math.isfinite(recomputed_abs) or not math.isfinite(float(cfg.max_abs_diff)):
        issues.append("passed configuration cannot have non-finite max_abs_diff")
    elif abs(recomputed_abs - float(cfg.max_abs_diff)) > 1e-12:
        issues.append(
            f"summary max_abs_diff ({cfg.max_abs_diff}) != "
            f"recomputed per-rank max ({recomputed_abs})"
        )
    if not math.isfinite(recomputed_rel) or not math.isfinite(float(cfg.max_rel_diff)):
        issues.append("passed configuration cannot have non-finite max_rel_diff")
    elif abs(recomputed_rel - float(cfg.max_rel_diff)) > 1e-12:
        issues.append(
            f"summary max_rel_diff ({cfg.max_rel_diff}) != "
            f"recomputed per-rank max ({recomputed_rel})"
        )
    if recomputed_fb != cfg.unexpected_fallback_count:
        issues.append(
            f"summary unexpected_fallback_count ({cfg.unexpected_fallback_count}) != "
            f"recomputed per-rank count ({recomputed_fb})"
        )
    if math.isfinite(max_wt) and abs(recomputed_wall - max_wt) > 1e-6:
        issues.append(
            f"summary max_rank_wall_time_ms ({cfg.max_rank_wall_time_ms}) != "
            f"recomputed per-rank max ({recomputed_wall})"
        )
    if cfg.max_npu_peak_memory_bytes != recomputed_npu:
        issues.append(
            f"summary max_npu_peak_memory_bytes ({cfg.max_npu_peak_memory_bytes}) != "
            f"recomputed ({recomputed_npu})"
        )
    if cfg.max_transport_peak_buffer_bytes != recomputed_transport:
        issues.append(
            f"summary max_transport_peak_buffer_bytes ({cfg.max_transport_peak_buffer_bytes}) != "
            f"recomputed ({recomputed_transport})"
        )
    if cfg.max_collective_workspace_bytes != recomputed_coll_ws:
        issues.append(
            f"summary max_collective_workspace_bytes ({cfg.max_collective_workspace_bytes}) != "
            f"recomputed ({recomputed_coll_ws})"
        )
    if cfg.active_token_cases_passed < 1:
        issues.append("passed configuration must have active_token_cases_passed >= 1")
    return issues


@dataclass(frozen=True)
class ConfigurationValidationReport:
    """Aggregated all-rank validation result for one exact topology and scope."""

    topology: AscendTopologySpec
    mesh: ProcessGroupMesh
    status: ValidationStatus
    all_ranks_recorded: bool
    expected_world_size: int
    recorded_ranks: tuple[int, ...]
    missing_ranks: tuple[int, ...]
    total_cases_per_rank: int
    active_token_cases_passed: int
    total_bit_mismatches: int
    max_abs_diff: float
    max_rel_diff: float
    unexpected_fallback_count: int
    max_npu_peak_memory_bytes: int | None
    max_transport_peak_buffer_bytes: int | None
    max_collective_workspace_bytes: int | None
    max_rank_wall_time_ms: float
    aggregation_errors: tuple[str, ...]
    rank_records: tuple[RankValidationRecord, ...]
    extension_stages: tuple[ExtensionStageRecord, ...]
    workspace_accounting_scope: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status is ValidationStatus.PASSED:
            issues = _validate_passed_configuration_invariants(self)
            if issues:
                raise TopologyValidationError(
                    "invalid passed ConfigurationValidationReport: " + "; ".join(issues)
                )

    @property
    def passed(self) -> bool:
        return self.status is ValidationStatus.PASSED

    def to_dict(self) -> dict[str, Any]:
        total_nonfinite = sum(
            int(c.accuracy.nonfinite_count) for r in self.rank_records for c in r.cases
        )
        has_nonfinite = (
            total_nonfinite > 0
            or not math.isfinite(float(self.max_abs_diff))
            or not math.isfinite(float(self.max_rel_diff))
            or any(c.accuracy.has_unexpected_nonfinite for r in self.rank_records for c in r.cases)
        )
        return {
            "topology": self.topology.to_dict(),
            "mesh": self.mesh.to_dict(),
            "status": self.status.value,
            "passed": self.passed,
            "all_ranks_recorded": self.all_ranks_recorded,
            "expected_world_size": self.expected_world_size,
            "recorded_ranks": list(self.recorded_ranks),
            "missing_ranks": list(self.missing_ranks),
            "total_cases_per_rank": self.total_cases_per_rank,
            "active_token_cases_passed": self.active_token_cases_passed,
            "total_bit_mismatches": self.total_bit_mismatches,
            "max_abs_diff": _json_safe_float(self.max_abs_diff),
            "max_rel_diff": _json_safe_float(self.max_rel_diff),
            "has_unexpected_nonfinite": has_nonfinite,
            "total_nonfinite_count": total_nonfinite,
            "unexpected_fallback_count": self.unexpected_fallback_count,
            "max_npu_peak_memory_bytes": self.max_npu_peak_memory_bytes,
            "max_transport_peak_buffer_bytes": self.max_transport_peak_buffer_bytes,
            "max_collective_workspace_bytes": self.max_collective_workspace_bytes,
            "workspace_accounting_scope": dict(self.workspace_accounting_scope),
            "max_rank_wall_time_ms": _json_safe_float(self.max_rank_wall_time_ms, ndigits=6),
            "aggregation_errors": list(self.aggregation_errors),
            "extension_stages": [s.to_dict() for s in self.extension_stages],
            "rank_records": [r.to_dict() for r in self.rank_records],
        }


@dataclass(frozen=True)
class SkippedConfigurationRecord:
    """Explicit record of a topology that did NOT run and is NOT certified."""

    topology: AscendTopologySpec
    status: ValidationStatus
    reason: str
    extension_stages: tuple[ExtensionStageRecord, ...] = field(
        default_factory=default_deferred_extension_stages
    )

    def __post_init__(self) -> None:
        status = _coerce_status(self.status)
        if status is ValidationStatus.PASSED:
            raise TopologyValidationError("skipped configuration can never have status='passed'")
        object.__setattr__(self, "status", status)

    def to_dict(self) -> dict[str, Any]:
        return {
            "topology": self.topology.to_dict(),
            "status": self.status.value,
            "certified": False,
            "reason": self.reason,
            "extension_stages": [s.to_dict() for s in self.extension_stages],
        }


def _validate_host_and_device_identity(
    topology: AscendTopologySpec,
    ordered_records: Sequence[RankValidationRecord],
    errors: list[str],
) -> None:
    """Fail-closed verification of real node/host/device identity vs execution_scope."""
    if not ordered_records:
        return

    hostnames_by_node: dict[int, set[str]] = {}
    ranks_by_host: dict[str, list[int]] = {}
    host_device_owners: dict[tuple[str, str], list[int]] = {}

    for rec in ordered_records:
        host = rec.hostname.strip() if isinstance(rec.hostname, str) else ""
        dev = rec.device.strip().lower() if isinstance(rec.device, str) else ""
        if not host:
            errors.append(f"rank {rec.global_rank} reported empty hostname")
        if not dev:
            errors.append(f"rank {rec.global_rank} reported empty device")

        hostnames_by_node.setdefault(rec.membership.node_rank, set()).add(host)
        ranks_by_host.setdefault(host, []).append(rec.global_rank)
        host_device_owners.setdefault((host, dev), []).append(rec.global_rank)

        if topology.execution_scope is ExecutionScope.SINGLE_NODE_SIMULATED:
            if dev != "cpu":
                errors.append(
                    f"rank {rec.global_rank} reported device={rec.device!r} under "
                    "single_node_simulated scope (expected 'cpu')"
                )
        else:
            # single_node_npu or multi_node_npu requires real npu:<index> devices.
            if _NPU_DEVICE_RE.match(dev) is None:
                errors.append(
                    f"rank {rec.global_rank} reported non-NPU device={rec.device!r} under "
                    f"{topology.execution_scope.value} scope (expected 'npu:<idx>')"
                )

    distinct_hosts = sorted(h for h in ranks_by_host if h)
    if topology.execution_scope is ExecutionScope.SINGLE_NODE_SIMULATED:
        if len(distinct_hosts) != 1:
            errors.append(
                f"single_node_simulated expects 1 distinct hostname, got {distinct_hosts}"
            )
    elif topology.execution_scope is ExecutionScope.SINGLE_NODE_NPU:
        if len(distinct_hosts) != 1:
            errors.append(
                f"single_node_npu expects 1 distinct hostname, got {distinct_hosts}"
            )
    elif topology.execution_scope is ExecutionScope.MULTI_NODE_NPU:
        if len(distinct_hosts) != topology.num_nodes:
            errors.append(
                f"multi_node_npu requires {topology.num_nodes} distinct hostnames, "
                f"got {len(distinct_hosts)} ({distinct_hosts})"
            )
        for node_rank, hosts in sorted(hostnames_by_node.items()):
            if len(hosts) != 1:
                errors.append(
                    f"node_rank {node_rank} spans multiple hostnames: {sorted(hosts)}"
                )
        for host, host_ranks in sorted(ranks_by_host.items()):
            if len(host_ranks) != topology.devices_per_node:
                errors.append(
                    f"multi_node_npu host {host!r} ran {len(host_ranks)} ranks, "
                    f"expected devices_per_node={topology.devices_per_node}"
                )

    if topology.execution_scope in (ExecutionScope.SINGLE_NODE_NPU, ExecutionScope.MULTI_NODE_NPU):
        for (host, dev), owners in sorted(host_device_owners.items()):
            if len(owners) > 1:
                errors.append(
                    f"duplicate NPU device {dev!r} on host {host!r} shared by ranks "
                    f"{owners} (possible device spoofing)"
                )


def _validate_tensor_digests(
    rank: int,
    case: RankCaseRecord,
    topology: AscendTopologySpec,
    errors: list[str],
) -> tuple[dict[str, TensorDigestRecord], dict[str, TensorDigestRecord]]:
    """Verify exact required non-empty SHA-256 digests matching dtype and hidden_dim."""
    expected_torch_dtype = _CANONICAL_TORCH_DTYPE_NAMES[topology.dtype]

    if not case.input_tensors:
        errors.append(f"rank {rank} case {case.case_name!r} has empty input_tensors digests")
    if not case.output_tensors:
        errors.append(f"rank {rank} case {case.case_name!r} has empty output_tensors digests")

    in_by_name: dict[str, TensorDigestRecord] = {}
    out_by_name: dict[str, TensorDigestRecord] = {}

    for direction, tensors, target_map in (
        ("input", case.input_tensors, in_by_name),
        ("output", case.output_tensors, out_by_name),
    ):
        for td in tensors:
            if not isinstance(td.name, str) or not td.name.strip():
                errors.append(
                    f"rank {rank} case {case.case_name!r} has unnamed {direction} tensor digest"
                )
                continue
            if td.name in target_map:
                errors.append(
                    f"rank {rank} case {case.case_name!r} has duplicate {direction} "
                    f"tensor digest {td.name!r}"
                )
            else:
                target_map[td.name] = td
            if not isinstance(td.sha256_raw_bytes, str) or not _SHA256_HEX_RE.match(
                td.sha256_raw_bytes
            ):
                errors.append(
                    f"rank {rank} case {case.case_name!r} {direction} tensor {td.name!r} has "
                    f"empty or invalid sha256_raw_bytes={td.sha256_raw_bytes!r}"
                )
            expected_numel = math.prod(td.shape) if td.shape else 1
            if int(td.numel) != int(expected_numel):
                errors.append(
                    f"rank {rank} case {case.case_name!r} {direction} tensor {td.name!r} "
                    f"numel={td.numel} != prod(shape={list(td.shape)})={expected_numel}"
                )
            lower_name = td.name.lower()
            is_non_wire = any(sub in lower_name for sub in _NON_WIRE_DTYPE_TENSOR_SUBSTRINGS)
            if not is_non_wire and td.dtype != expected_torch_dtype:
                errors.append(
                    f"rank {rank} case {case.case_name!r} {direction} tensor {td.name!r} "
                    f"dtype={td.dtype!r} != expected topology dtype {expected_torch_dtype!r}"
                )
            if td.name in _HIDDEN_DIM_TENSOR_NAMES:
                if not td.shape or int(td.shape[-1]) != topology.hidden_dim:
                    errors.append(
                        f"rank {rank} case {case.case_name!r} {direction} tensor {td.name!r} "
                        f"trailing dim={td.shape[-1] if td.shape else None} != "
                        f"topology.hidden_dim={topology.hidden_dim}"
                    )

    req_spec = REQUIRED_CASE_TENSOR_DIGESTS.get(case.case_name)
    if req_spec is not None:
        req_in, req_out = req_spec
        missing_in = [name for name in req_in if name not in in_by_name]
        missing_out = [name for name in req_out if name not in out_by_name]
        if missing_in:
            errors.append(
                f"rank {rank} case {case.case_name!r} missing required input tensor digests: "
                f"{missing_in}"
            )
        if missing_out:
            errors.append(
                f"rank {rank} case {case.case_name!r} missing required output tensor digests: "
                f"{missing_out}"
            )

    return in_by_name, out_by_name


def _validate_case_accuracy_and_bounds(
    rank: int,
    case: RankCaseRecord,
    topology: AscendTopologySpec,
    effective_strict: bool,
    errors: list[str],
) -> None:
    """Independently verify finiteness, bounds, and bit-vs-diff consistency (anti-tamper)."""
    acc = case.accuracy
    abs_val = float(acc.max_abs_diff)
    rel_val = float(acc.max_rel_diff)

    if acc.has_unexpected_nonfinite or acc.nonfinite_count > 0:
        errors.append(
            f"rank {rank} case {case.case_name!r} reported unexpected non-finite values "
            f"(nonfinite_count={acc.nonfinite_count})"
        )
    if not math.isfinite(abs_val) or abs_val < 0.0:
        errors.append(
            f"rank {rank} case {case.case_name!r} has non-finite or negative "
            f"max_abs_diff={acc.max_abs_diff!r}"
        )
    if not math.isfinite(rel_val) or rel_val < 0.0:
        errors.append(
            f"rank {rank} case {case.case_name!r} has non-finite or negative "
            f"max_rel_diff={acc.max_rel_diff!r}"
        )
    if int(acc.bit_mismatches) < 0:
        errors.append(
            f"rank {rank} case {case.case_name!r} has negative "
            f"bit_mismatches={acc.bit_mismatches!r}"
        )

    if not math.isfinite(abs_val) or not math.isfinite(rel_val):
        return

    # Impossible numeric combination: positive abs diff with exact zero rel diff.
    if abs_val > 0.0 and rel_val == 0.0:
        errors.append(
            f"rank {rank} case {case.case_name!r} has inconsistent metrics: "
            f"max_abs_diff={abs_val} > 0 while max_rel_diff=0.0"
        )

    if case.category in ("moe_ep", "tp_collective"):
        # Same-dtype bitwise oracle: zero bit mismatches mathematically implies zero diff.
        if int(acc.bit_mismatches) == 0 and (abs_val > 0.0 or rel_val > 0.0):
            errors.append(
                f"rank {rank} case {case.case_name!r} claims bit_mismatches=0 yet "
                f"max_abs_diff={abs_val}, max_rel_diff={rel_val}"
            )
        if effective_strict and (abs_val > 0.0 or rel_val > 0.0):
            errors.append(
                f"rank {rank} case {case.case_name!r} exceeds strict zero-diff bound: "
                f"max_abs_diff={abs_val}, max_rel_diff={rel_val}"
            )
        bound = 0.0 if effective_strict else (
            float(acc.accuracy_atol) if acc.accuracy_atol is not None else 1e-2
        )
        if abs_val > bound:
            errors.append(
                f"rank {rank} case {case.case_name!r} max_abs_diff={abs_val} exceeds "
                f"accuracy bound {bound}"
            )
    elif case.category in ("cp_merge", "combined_tp_cp_ep"):
        cp_tol = resolve_cp_merge_accuracy_tolerance(topology.dtype)
        max_atol = max(float(cp_tol.out_atol), float(cp_tol.lse_atol))
        max_rtol = max(float(cp_tol.out_rtol), float(cp_tol.lse_rtol))
        if abs_val > max_atol and rel_val > max_rtol:
            errors.append(
                f"rank {rank} case {case.case_name!r} exceeds CP merge contract tolerances: "
                f"max_abs_diff={abs_val} > atol={max_atol} and "
                f"max_rel_diff={rel_val} > rtol={max_rtol}"
            )
        if abs_val > max(max_atol * 100.0, 1.0):
            errors.append(
                f"rank {rank} case {case.case_name!r} max_abs_diff={abs_val} exceeds "
                f"contract sanity ceiling for dtype={topology.dtype!r}"
            )


def _validate_case_provenance(
    rank: int,
    case: RankCaseRecord,
    topology: AscendTopologySpec,
    errors: list[str],
) -> None:
    """Verify executed backend, transport mode, dtype, hidden_dim, and operators."""
    prov = case.provenance
    if not prov.operator_ids:
        errors.append(f"rank {rank} case {case.case_name!r} reported empty operator_ids")
    if not prov.contract_ids:
        errors.append(f"rank {rank} case {case.case_name!r} reported empty contract_ids")

    expected_coll_backend = (
        "ascend_cpu_simulation"
        if topology.backend == "gloo"
        else "ascend_hccl_gather_fixed_tree"
    )
    expected_ep_backend = f"hccl_ep_{topology.backend}_{topology.transport_mode}"

    if case.category in ("moe_ep", "combined_tp_cp_ep"):
        if prov.transport_mode != topology.transport_mode:
            errors.append(
                f"rank {rank} case {case.case_name!r} transport_mode={prov.transport_mode!r} "
                f"!= topology.transport_mode={topology.transport_mode!r}"
            )
        if prov.transport_backend_id != expected_ep_backend:
            errors.append(
                f"rank {rank} case {case.case_name!r} "
                f"transport_backend_id={prov.transport_backend_id!r} "
                f"!= expected {expected_ep_backend!r}"
            )
        if not any("expert" in op_id.lower() for op_id in prov.operator_ids):
            errors.append(
                f"rank {rank} case {case.case_name!r} missing expert operator provenance"
            )

    if case.category in ("tp_collective", "cp_merge", "combined_tp_cp_ep"):
        if prov.backend_id != expected_coll_backend:
            errors.append(
                f"rank {rank} case {case.case_name!r} backend_id={prov.backend_id!r} "
                f"!= expected {expected_coll_backend!r} for backend={topology.backend!r}"
            )
    elif case.category == "moe_ep":
        if prov.backend_id != expected_ep_backend:
            errors.append(
                f"rank {rank} case {case.case_name!r} backend_id={prov.backend_id!r} "
                f"!= expected {expected_ep_backend!r}"
            )

    details = prov.details
    required_checks: list[tuple[str, Any]] = [
        ("actual_backend", topology.backend),
        ("actual_dtype", topology.dtype),
        ("actual_hidden_dim", topology.hidden_dim),
    ]
    if case.category in ("moe_ep", "combined_tp_cp_ep"):
        required_checks.extend(
            [
                ("actual_transport_mode", topology.transport_mode),
                ("actual_num_experts", topology.num_experts),
                ("actual_top_k", topology.top_k),
            ]
        )
    if case.category in ("tp_collective", "combined_tp_cp_ep"):
        required_checks.append(("actual_reduction_order", topology.reduction_order))

    for key, expected_val in required_checks:
        if key not in details:
            errors.append(
                f"rank {rank} case {case.case_name!r} missing required provenance.details[{key!r}]"
            )
        elif details[key] != expected_val:
            errors.append(
                f"rank {rank} case {case.case_name!r} provenance.details[{key!r}]="
                f"{details[key]!r} != expected {expected_val!r}"
            )


def aggregate_rank_records(
    topology: AscendTopologySpec,
    rank_records: Sequence[RankValidationRecord],
    *,
    strict: bool | None = None,
    extension_stages: Sequence[ExtensionStageRecord] | None = None,
    required_cases: Sequence[str] | None = None,
) -> ConfigurationValidationReport:
    """Aggregate and fail-closed validate all ranks' records for one topology.

    Fails closed if:
    - Any rank in ``0 .. world_size - 1`` is missing or duplicated.
    - Hostnames or device identifiers conflict with ``execution_scope``, ``num_nodes``,
      or ``devices_per_node`` (blocks single-host/duplicate-device spoofing).
    - Any rank reports group memberships disagreeing with :func:`build_process_group_mesh`.
    - Ranks report inconsistent case lists or omit any case in ``required_cases``.
    - Any case omits input/output SHA-256 digests, has invalid digest format, or
      disagrees with ``topology.dtype``, ``topology.transport_mode``,
      ``topology.backend``, or ``topology.hidden_dim``.
    - CPU/Gloo records report non-None NPU memory or ``npu_memory_available=True``,
      or NPU/HCCL records omit NPU memory availability.
    - Any rank encountered an error, failed a case, had ``bit_mismatches > 0``
      (when ``strict=True``), or triggered an unexpected fallback (when ``strict=True``).
    - Subgroup peers disagree on collective output digests (TP ``all_reduce`` /
      ``all_gather`` / ``reduce_scatter`` round-trip or CP ``merge_out`` / ``merge_lse``).
    - Zero non-empty active-token cases executed and passed.
    """
    effective_strict = topology.strict if strict is None else bool(strict)
    expected_required_cases = (
        tuple(REQUIRED_WORKLOAD_CASES) if required_cases is None else tuple(required_cases)
    )
    mesh = build_process_group_mesh(topology)
    stages = (
        tuple(extension_stages)
        if extension_stages is not None
        else default_deferred_extension_stages()
    )

    errors: list[str] = []
    by_rank: dict[int, RankValidationRecord] = {}
    duplicate_ranks: list[int] = []

    for rec in rank_records:
        if rec.global_rank in by_rank:
            duplicate_ranks.append(rec.global_rank)
        else:
            by_rank[rec.global_rank] = rec

    if duplicate_ranks:
        errors.append(f"duplicate rank records detected: {sorted(set(duplicate_ranks))}")

    expected_ranks = set(range(topology.world_size))
    recorded_set = set(by_rank.keys())
    missing = tuple(sorted(expected_ranks - recorded_set))
    unexpected = tuple(sorted(recorded_set - expected_ranks))

    if missing:
        errors.append(
            f"missing rank records: expected world_size={topology.world_size}, "
            f"missing ranks={list(missing)}"
        )
    if unexpected:
        errors.append(f"unexpected out-of-range rank records: {list(unexpected)}")

    all_ranks_recorded = len(missing) == 0 and len(unexpected) == 0 and len(duplicate_ranks) == 0

    ordered_records = tuple(by_rank[r] for r in sorted(by_rank.keys()))
    _validate_host_and_device_identity(topology, ordered_records, errors)

    # Verify per-rank mesh membership, case list consistency, errors, and memory truthfulness.
    ref_case_names: tuple[str, ...] | None = None
    total_bit_mismatches = 0
    max_abs_diff = 0.0
    max_rel_diff = 0.0
    unexpected_fallbacks = 0
    npu_peaks: list[int] = []
    transport_peaks: list[int] = []
    collective_workspaces: list[int] = []
    collective_caps: list[int] = []
    npu_scopes: set[str] = set()
    transport_scopes: set[str] = set()
    collective_scopes: set[str] = set()
    max_wall_ms = 0.0
    active_case_names_all_ranks: dict[str, bool] = {}

    # Cross-rank collective digest buckets: (case_name, check_key, group_ranks) -> {rank: digest}
    digest_buckets: dict[tuple[str, str, tuple[int, ...]], dict[int, str]] = {}

    for rec in ordered_records:
        rank_wt = float(rec.rank_wall_time_ms)
        if not math.isfinite(rank_wt) or rank_wt < 0.0:
            errors.append(
                f"rank {rec.global_rank} reported invalid rank_wall_time_ms="
                f"{rec.rank_wall_time_ms!r}"
            )
        else:
            max_wall_ms = max(max_wall_ms, rank_wt)

        if rec.global_rank < topology.world_size:
            expected_mem = mesh.rank_membership(rec.global_rank)
            if rec.membership != expected_mem:
                errors.append(
                    f"rank {rec.global_rank} membership mismatch: "
                    f"recorded={rec.membership.to_dict()} vs expected={expected_mem.to_dict()}"
                )

        if not rec.rank_passed:
            errors.append(
                f"rank {rec.global_rank} marked failed: {list(rec.rank_errors) or ['unknown']}"
            )
        elif rec.rank_errors:
            errors.append(
                f"rank {rec.global_rank} reported errors despite rank_passed=True: "
                f"{list(rec.rank_errors)}"
            )

        case_names = tuple(c.case_name for c in rec.cases)
        if len(set(case_names)) != len(case_names):
            errors.append(f"rank {rec.global_rank} reported duplicate case names: {case_names}")
        if ref_case_names is None:
            ref_case_names = case_names
        elif case_names != ref_case_names:
            errors.append(
                f"rank {rec.global_rank} case list {list(case_names)} disagrees with "
                f"reference {list(ref_case_names)}"
            )

        missing_req = [name for name in expected_required_cases if name not in case_names]
        if missing_req:
            errors.append(
                f"rank {rec.global_rank} missing required workload cases: {missing_req}"
            )

        for case in rec.cases:
            _, out_by_name = _validate_tensor_digests(rec.global_rank, case, topology, errors)
            _validate_case_provenance(rec.global_rank, case, topology, errors)
            _validate_case_accuracy_and_bounds(
                rec.global_rank, case, topology, effective_strict, errors
            )

            # Memory truthfulness checks.
            npu_scopes.add(case.memory.npu_peak_memory_scope)
            if case.memory.transport_buffer_scope:
                transport_scopes.add(case.memory.transport_buffer_scope)
            if case.memory.collective_workspace_scope:
                collective_scopes.add(case.memory.collective_workspace_scope)
            if case.memory.collective_configured_workspace_cap_bytes is not None:
                collective_caps.append(int(case.memory.collective_configured_workspace_cap_bytes))

            if topology.backend == "gloo":
                if (
                    case.memory.npu_memory_available
                    or case.memory.npu_peak_memory_bytes is not None
                ):
                    errors.append(
                        f"rank {rec.global_rank} case {case.case_name!r} misreported NPU memory "
                        "on CPU/Gloo backend"
                    )
            elif topology.backend == "hccl":
                if (
                    not case.memory.npu_memory_available
                    or case.memory.npu_peak_memory_bytes is None
                ):
                    errors.append(
                        f"rank {rec.global_rank} case {case.case_name!r} missing NPU peak memory "
                        "measurement on HCCL backend"
                    )

            for stage_name, ms_val in case.stage_timings_ms.items():
                fms = float(ms_val)
                if not math.isfinite(fms) or fms < 0.0:
                    errors.append(
                        f"rank {rec.global_rank} case {case.case_name!r} has invalid "
                        f"stage_timings_ms[{stage_name!r}]={ms_val!r}"
                    )

            for mem_field, mem_val, target_list in (
                ("npu_peak_memory_bytes", case.memory.npu_peak_memory_bytes, npu_peaks),
                (
                    "transport_peak_buffer_bytes",
                    case.memory.transport_peak_buffer_bytes,
                    transport_peaks,
                ),
                (
                    "collective_max_workspace_bytes",
                    case.memory.collective_max_workspace_bytes,
                    collective_workspaces,
                ),
            ):
                if mem_val is not None:
                    if isinstance(mem_val, bool) or int(mem_val) < 0:
                        errors.append(
                            f"rank {rec.global_rank} case {case.case_name!r} has negative "
                            f"{mem_field}={mem_val!r}"
                        )
                    else:
                        target_list.append(int(mem_val))

            total_bit_mismatches += int(case.accuracy.bit_mismatches)
            max_abs_diff = _safe_max_diff((max_abs_diff, float(case.accuracy.max_abs_diff)))
            max_rel_diff = _safe_max_diff((max_rel_diff, float(case.accuracy.max_rel_diff)))

            if case.provenance.fallback_detected:
                unexpected_fallbacks += 1
                if effective_strict:
                    errors.append(
                        f"rank {rec.global_rank} case {case.case_name!r} triggered unexpected "
                        f"fallback under strict=True"
                    )

            if effective_strict and case.accuracy.bit_mismatches > 0:
                errors.append(
                    f"rank {rec.global_rank} case {case.case_name!r} has "
                    f"{case.accuracy.bit_mismatches} raw bit mismatches under strict=True"
                )

            if not case.accuracy.accuracy_passed:
                errors.append(
                    f"rank {rec.global_rank} case {case.case_name!r} failed accuracy check "
                    f"(max_abs_diff={case.accuracy.max_abs_diff}, "
                    f"max_rel_diff={case.accuracy.max_rel_diff})"
                )

            if case.status != ValidationStatus.PASSED.value or case.error is not None:
                errors.append(
                    f"rank {rec.global_rank} case {case.case_name!r} failed "
                    f"(status={case.status!r}, error={case.error!r})"
                )

            if not case.is_empty_edge_case and case.active_tokens > 0:
                prev = active_case_names_all_ranks.get(case.case_name, True)
                active_case_names_all_ranks[case.case_name] = prev and (
                    case.status == ValidationStatus.PASSED.value
                    and case.accuracy.accuracy_passed
                    and not case.accuracy.has_unexpected_nonfinite
                    and (not effective_strict or case.accuracy.bit_mismatches == 0)
                )

            # Verify required collective_digest_checks keys & bind them to output_tensors.
            required_bindings = REQUIRED_CASE_COLLECTIVE_DIGEST_BINDINGS.get(case.case_name, ())
            for check_key, bound_output_name in required_bindings:
                if check_key not in case.collective_digest_checks:
                    errors.append(
                        f"rank {rec.global_rank} case {case.case_name!r} missing required "
                        f"collective_digest_checks key {check_key!r}"
                    )
                    continue
                check_digest = case.collective_digest_checks[check_key]
                bound_td = out_by_name.get(bound_output_name)
                if bound_td is not None and check_digest != bound_td.sha256_raw_bytes:
                    errors.append(
                        f"rank {rec.global_rank} case {case.case_name!r} output tensor "
                        f"{bound_output_name!r} digest ({bound_td.sha256_raw_bytes}) disagrees "
                        f"with collective_digest_checks[{check_key!r}] ({check_digest})"
                    )
                if bound_td is not None and _SHA256_HEX_RE.match(bound_td.sha256_raw_bytes):
                    grp = (
                        rec.membership.tp_group_ranks
                        if check_key.startswith("tp:")
                        else rec.membership.cp_group_ranks
                        if check_key.startswith("cp:")
                        else rec.membership.ep_group_ranks
                        if check_key.startswith("ep:")
                        else tuple(range(topology.world_size))
                    )
                    out_bucket_key = (case.case_name, f"output:{bound_output_name}", grp)
                    digest_buckets.setdefault(out_bucket_key, {})[rec.global_rank] = (
                        bound_td.sha256_raw_bytes
                    )

            # Collect subgroup collective output digests for cross-rank verification.
            for check_key, digest in case.collective_digest_checks.items():
                if not isinstance(digest, str) or not _SHA256_HEX_RE.match(digest):
                    errors.append(
                        f"rank {rec.global_rank} case {case.case_name!r} collective digest "
                        f"{check_key!r} is empty or invalid: {digest!r}"
                    )
                    continue
                if check_key.startswith("tp:"):
                    grp = rec.membership.tp_group_ranks
                elif check_key.startswith("cp:"):
                    grp = rec.membership.cp_group_ranks
                elif check_key.startswith("ep:"):
                    grp = rec.membership.ep_group_ranks
                else:
                    grp = tuple(range(topology.world_size))
                bucket_key = (case.case_name, check_key, grp)
                digest_buckets.setdefault(bucket_key, {})[rec.global_rank] = digest

    # Verify cross-rank subgroup digest consistency.
    for (case_name, check_key, grp), rank_digests in sorted(digest_buckets.items()):
        if all_ranks_recorded and set(rank_digests.keys()) != set(grp):
            errors.append(
                f"incomplete collective digest group for {case_name}/{check_key}: "
                f"got ranks {sorted(rank_digests.keys())}, expected {list(grp)}"
            )
        unique_digests = set(rank_digests.values())
        if len(unique_digests) > 1:
            errors.append(
                f"cross-rank bit digest divergence in {case_name}/{check_key} "
                f"across subgroup {list(grp)}: {dict(sorted(rank_digests.items()))}"
            )

    # Check extension stages: if an implemented extension stage ran and failed, fail closed.
    for stage in stages:
        if stage.implemented and stage.status is ValidationStatus.FAILED:
            errors.append(f"extension stage {stage.stage_id!r} failed: {stage.reason}")

    active_passed_count = sum(1 for ok in active_case_names_all_ranks.values() if ok)
    if active_passed_count == 0:
        errors.append(
            "zero non-empty active-token workload cases passed; empty-only execution cannot pass"
        )

    workspace_scope_summary = {
        "npu_peak_memory_scopes": sorted(npu_scopes),
        "transport_buffer_scopes": sorted(transport_scopes),
        "collective_workspace_scopes": sorted(collective_scopes),
        "collective_configured_workspace_cap_bytes": (
            max(collective_caps) if collective_caps else None
        ),
    }

    final_status = ValidationStatus.PASSED if not errors else ValidationStatus.FAILED
    return ConfigurationValidationReport(
        topology=topology,
        mesh=mesh,
        status=final_status,
        all_ranks_recorded=all_ranks_recorded,
        expected_world_size=topology.world_size,
        recorded_ranks=tuple(sorted(by_rank.keys())),
        missing_ranks=missing,
        total_cases_per_rank=len(ref_case_names) if ref_case_names is not None else 0,
        active_token_cases_passed=active_passed_count,
        total_bit_mismatches=total_bit_mismatches,
        max_abs_diff=max_abs_diff,
        max_rel_diff=max_rel_diff,
        unexpected_fallback_count=unexpected_fallbacks,
        max_npu_peak_memory_bytes=max(npu_peaks) if npu_peaks else None,
        max_transport_peak_buffer_bytes=max(transport_peaks) if transport_peaks else None,
        max_collective_workspace_bytes=(
            max(collective_workspaces) if collective_workspaces else None
        ),
        max_rank_wall_time_ms=max_wall_ms,
        aggregation_errors=tuple(errors),
        rank_records=ordered_records,
        extension_stages=stages,
        workspace_accounting_scope=workspace_scope_summary,
    )


@dataclass(frozen=True)
class TopologyValidationReport:
    """Top-level report strictly separating validated, failed, and unvalidated configs."""

    schema_version: str
    execution_host: str
    requested_backend: str
    requested_world_size: int
    strict: bool
    validated_configurations: tuple[ConfigurationValidationReport, ...]
    failed_configurations: tuple[ConfigurationValidationReport, ...]
    unvalidated_or_skipped_configurations: tuple[SkippedConfigurationRecord, ...]
    library_versions: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for cfg in self.validated_configurations:
            issues = _validate_passed_configuration_invariants(cfg)
            if issues:
                raise TopologyValidationError(
                    f"configuration {cfg.topology.name!r} violates passed invariants "
                    f"and must not be placed in validated_configurations: " + "; ".join(issues)
                )
            if self.strict:
                if not cfg.topology.strict:
                    raise TopologyValidationError(
                        f"configuration {cfg.topology.name!r} ran with strict=False and cannot "
                        "be placed in validated_configurations of a strict=True report"
                    )
                if cfg.total_bit_mismatches > 0:
                    raise TopologyValidationError(
                        f"configuration {cfg.topology.name!r} has "
                        f"{cfg.total_bit_mismatches} bit mismatches and cannot be placed "
                        "in validated_configurations of a strict=True report"
                    )
                if cfg.unexpected_fallback_count > 0:
                    raise TopologyValidationError(
                        f"configuration {cfg.topology.name!r} had "
                        f"{cfg.unexpected_fallback_count} unexpected fallbacks and cannot be "
                        "placed in validated_configurations of a strict=True report"
                    )

    @property
    def overall_passed(self) -> bool:
        if len(self.validated_configurations) == 0 or len(self.failed_configurations) > 0:
            return False
        if self.strict and any(
            not c.topology.strict
            or c.total_bit_mismatches > 0
            or c.unexpected_fallback_count > 0
            for c in self.validated_configurations
        ):
            return False
        return True

    def is_certified(self, target: AscendTopologySpec) -> tuple[bool, tuple[str, ...]]:
        """Check whether ``target`` is strictly certified by this report (no generalization)."""
        if not isinstance(target, AscendTopologySpec):
            raise TopologyValidationError(
                f"target must be an AscendTopologySpec; got {type(target)!r}"
            )
        if not self.validated_configurations:
            return (
                False,
                (
                    f"no configurations passed validation in this report; "
                    f"target {target.name!r} is not certified",
                ),
            )
        closest_reasons: tuple[str, ...] | None = None
        for cfg in self.validated_configurations:
            ok, reasons = cfg.topology.certifies(target)
            if ok:
                inv_issues = _validate_passed_configuration_invariants(cfg)
                if (
                    not inv_issues
                    and (not target.strict or cfg.total_bit_mismatches == 0)
                    and (not target.strict or cfg.unexpected_fallback_count == 0)
                ):
                    return (True, ())
                detail = "; ".join(inv_issues) if inv_issues else "strict invariants failed"
                return (
                    False,
                    (
                        f"matching topology {cfg.topology.name!r} did not satisfy strict "
                        f"certification invariants: {detail}",
                    ),
                )
            if closest_reasons is None or len(reasons) < len(closest_reasons):
                closest_reasons = reasons
        return (False, closest_reasons or ("no validated configuration matched target topology",))

    def assert_certified(self, target: AscendTopologySpec) -> None:
        """Fail closed unless ``target`` is explicitly validated on its exact scope."""
        ok, reasons = self.is_certified(target)
        if not ok:
            raise TopologyValidationError(
                f"Topology {target.name!r} is NOT certified by this report: " + "; ".join(reasons)
            )

    def _validated_scopes(self) -> list[str]:
        return sorted({c.topology.execution_scope.value for c in self.validated_configurations})

    def _not_certified_scopes(self) -> list[str]:
        validated = set(self._validated_scopes())
        return [s.value for s in ExecutionScope if s.value not in validated]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "execution_host": self.execution_host,
            "requested_backend": self.requested_backend,
            "requested_world_size": self.requested_world_size,
            "strict": self.strict,
            "summary": {
                "overall_passed": self.overall_passed,
                "validated_count": len(self.validated_configurations),
                "failed_count": len(self.failed_configurations),
                "unvalidated_or_skipped_count": len(self.unvalidated_or_skipped_configurations),
                "validated_scopes": self._validated_scopes(),
                "not_certified_scopes": self._not_certified_scopes(),
            },
            "non_generalization_policy": {
                "strict_per_topology_scope": True,
                "rule": (
                    "Each configuration is certified strictly for its exact "
                    "(num_nodes, devices_per_node, world_size, tp_size, cp_size, ep_size, "
                    "backend, transport_mode, dtype, execution_scope). Passing on smaller "
                    "world_size or CPU/Gloo never certifies larger world_size, real NPU/HCCL, "
                    "or multi-node topologies."
                ),
                "validated_topology_keys": [
                    c.topology.topology_key() for c in self.validated_configurations
                ],
                "failed_topology_keys": [
                    c.topology.topology_key() for c in self.failed_configurations
                ],
                "unvalidated_or_skipped_topology_keys": [
                    s.topology.topology_key() for s in self.unvalidated_or_skipped_configurations
                ],
            },
            "library_versions": dict(sorted(self.library_versions.items())),
            "validated_configurations": [c.to_dict() for c in self.validated_configurations],
            "failed_configurations": [c.to_dict() for c in self.failed_configurations],
            "unvalidated_or_skipped_configurations": [
                s.to_dict() for s in self.unvalidated_or_skipped_configurations
            ],
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    lines = [sep, header_line, sep]
    for row in rows:
        lines.append("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    lines.append(sep)
    return "\n".join(lines)


def format_summary_table(report: TopologyValidationReport) -> str:
    """Render a concise human-readable summary separating validated vs unvalidated configs."""
    sections: list[str] = [
        f"Ascend Multi-Device/Topology Validation Summary ({report.schema_version})",
        f"Host: {report.execution_host} | Requested backend: {report.requested_backend} "
        f"| Requested world_size: {report.requested_world_size} | Strict: {report.strict}",
        f"Validated: {len(report.validated_configurations)} | "
        f"Failed: {len(report.failed_configurations)} | "
        f"Unvalidated/Skipped: {len(report.unvalidated_or_skipped_configurations)} | "
        f"Overall passed (executed scope only): {report.overall_passed}",
        "",
        "=== Validated Configurations (Passed) ===",
    ]

    val_headers = (
        "Topology",
        "Scope",
        "Backend/Mode",
        "Dtype",
        "Ranks",
        "BitErr",
        "MaxAbs",
        "NPUPeakB",
        "WallMs",
    )
    if report.validated_configurations:
        val_rows = [
            (
                f"N{c.topology.num_nodes}x{c.topology.devices_per_node} "
                f"TP{c.topology.tp_size}xCP{c.topology.cp_size}xEP{c.topology.ep_size}",
                c.topology.execution_scope.value,
                f"{c.topology.backend}/{c.topology.transport_mode}",
                c.topology.dtype,
                f"{len(c.recorded_ranks)}/{c.expected_world_size}",
                str(c.total_bit_mismatches),
                f"{c.max_abs_diff:.2e}" if math.isfinite(float(c.max_abs_diff)) else "NON_FINITE",
                "N/A(CPU)"
                if c.max_npu_peak_memory_bytes is None
                else str(c.max_npu_peak_memory_bytes),
                f"{c.max_rank_wall_time_ms:.1f}",
            )
            for c in report.validated_configurations
        ]
        sections.append(_format_table(val_headers, val_rows))
    else:
        sections.append("(none)")

    if report.failed_configurations:
        sections.extend(["", "=== Failed Configurations ==="])
        fail_headers = ("Topology", "Scope", "Backend/Mode", "Ranks", "BitErr", "First Error")
        fail_rows = [
            (
                f"N{c.topology.num_nodes}x{c.topology.devices_per_node} "
                f"TP{c.topology.tp_size}xCP{c.topology.cp_size}xEP{c.topology.ep_size}",
                c.topology.execution_scope.value,
                f"{c.topology.backend}/{c.topology.transport_mode}",
                f"{len(c.recorded_ranks)}/{c.expected_world_size}",
                str(c.total_bit_mismatches),
                c.aggregation_errors[0] if c.aggregation_errors else "failed",
            )
            for c in report.failed_configurations
        ]
        sections.append(_format_table(fail_headers, fail_rows))

    sections.extend(["", "=== Unvalidated or Skipped Configurations (NOT Certified) ==="])
    if report.unvalidated_or_skipped_configurations:
        skip_headers = ("Topology", "Scope", "Backend/Mode", "Dtype", "Status", "Reason")
        skip_rows = [
            (
                f"N{s.topology.num_nodes}x{s.topology.devices_per_node} "
                f"TP{s.topology.tp_size}xCP{s.topology.cp_size}xEP{s.topology.ep_size}",
                s.topology.execution_scope.value,
                f"{s.topology.backend}/{s.topology.transport_mode}",
                s.topology.dtype,
                s.status.value,
                s.reason,
            )
            for s in report.unvalidated_or_skipped_configurations
        ]
        sections.append(_format_table(skip_headers, skip_rows))
    else:
        sections.append("(none)")

    # Show extension stage statuses (Task 26 / Task 27).
    sample_stages: Sequence[ExtensionStageRecord] = ()
    if report.validated_configurations:
        sample_stages = report.validated_configurations[0].extension_stages
    elif report.failed_configurations:
        sample_stages = report.failed_configurations[0].extension_stages
    elif report.unvalidated_or_skipped_configurations:
        sample_stages = report.unvalidated_or_skipped_configurations[0].extension_stages

    if sample_stages:
        sections.extend(["", "=== Extension Stages (Task 26 / Task 27 Plug-In Schema) ==="])
        ext_headers = ("Stage ID", "Task Ref", "Status", "Implemented", "Reason")
        ext_rows = [
            (st.stage_id, st.task_ref, st.status.value, str(st.implemented), st.reason)
            for st in sample_stages
        ]
        sections.append(_format_table(ext_headers, ext_rows))

    validated_scopes = {c.topology.execution_scope.value for c in report.validated_configurations}
    not_certified = [s.value for s in ExecutionScope if s.value not in validated_scopes]
    sections.extend(
        [
            "",
            "=== Non-Generalization Notice ===",
            f"Scopes NOT certified by this run: {not_certified or ['none']}",
        ]
    )
    return "\n".join(sections)


__all__ = [
    "AscendTopologySpec",
    "AccuracyMetricsRecord",
    "ConfigurationValidationReport",
    "ExecutionScope",
    "ExtensionStageRecord",
    "MemoryMetricsRecord",
    "ProcessGroupMesh",
    "ProvenanceRecord",
    "RankCaseRecord",
    "RankGroupMembership",
    "RankValidationRecord",
    "REPORT_SCHEMA_VERSION",
    "REQUIRED_CASE_COLLECTIVE_DIGEST_BINDINGS",
    "REQUIRED_CASE_TENSOR_DIGESTS",
    "REQUIRED_WORKLOAD_CASES",
    "SUPPORTED_BACKENDS",
    "SUPPORTED_DTYPES",
    "SUPPORTED_REDUCTION_ORDERS",
    "SUPPORTED_TRANSPORT_MODES",
    "SkippedConfigurationRecord",
    "TensorDigestRecord",
    "TopologyValidationError",
    "TopologyValidationReport",
    "ValidationStatus",
    "aggregate_rank_records",
    "build_process_group_mesh",
    "build_progression_matrix",
    "default_deferred_extension_stages",
    "format_summary_table",
    "infer_execution_scope",
    "load_preset_topologies",
]
