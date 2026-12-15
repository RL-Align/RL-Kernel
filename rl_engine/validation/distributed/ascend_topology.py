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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from rl_engine.contracts.collectives import (
    SUPPORTED_NESTED_WORLD_SIZES,
    CollectiveOrder,
    normalize_dtype_name,
)

REPORT_SCHEMA_VERSION = "ascend_topology_validation.v1"

SUPPORTED_BACKENDS: tuple[str, ...] = ("gloo", "hccl")
SUPPORTED_TRANSPORT_MODES: tuple[str, ...] = ("all_to_all", "p2p")
SUPPORTED_DTYPES: tuple[str, ...] = ("fp32", "bf16", "fp16")
SUPPORTED_REDUCTION_ORDERS: tuple[str, ...] = (
    CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1.value,
    CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1.value,
)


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
            f"topk={self.top_k}|order={self.reduction_order}"
        )

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def certifies(self, target: AscendTopologySpec) -> tuple[bool, tuple[str, ...]]:
        """Strict no-cross-topology-generalization check against ``target``.

        Returns ``(True, ())`` ONLY when ``self`` and ``target`` match identically
        on every topology, backend, transport, dtype, and execution-scope axis.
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
    """Device-truthful memory measurements (never fabricates NPU memory on CPU)."""

    device_type: str
    npu_memory_available: bool
    npu_peak_memory_bytes: int | None
    transport_peak_buffer_bytes: int | None = None
    collective_max_workspace_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_type": self.device_type,
            "npu_memory_available": self.npu_memory_available,
            "npu_peak_memory_bytes": self.npu_peak_memory_bytes,
            "transport_peak_buffer_bytes": self.transport_peak_buffer_bytes,
            "collective_max_workspace_bytes": self.collective_max_workspace_bytes,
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_kind": self.reference_kind,
            "max_abs_diff": self.max_abs_diff,
            "max_rel_diff": self.max_rel_diff,
            "bit_mismatches": self.bit_mismatches,
            "accuracy_passed": self.accuracy_passed,
            "accuracy_atol": self.accuracy_atol,
            "accuracy_rtol": self.accuracy_rtol,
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
                str(k): round(float(v), 6) for k, v in sorted(self.stage_timings_ms.items())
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
            "rank_wall_time_ms": round(float(self.rank_wall_time_ms), 6),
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

    @property
    def passed(self) -> bool:
        return self.status is ValidationStatus.PASSED

    def to_dict(self) -> dict[str, Any]:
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
            "max_abs_diff": self.max_abs_diff,
            "max_rel_diff": self.max_rel_diff,
            "unexpected_fallback_count": self.unexpected_fallback_count,
            "max_npu_peak_memory_bytes": self.max_npu_peak_memory_bytes,
            "max_transport_peak_buffer_bytes": self.max_transport_peak_buffer_bytes,
            "max_collective_workspace_bytes": self.max_collective_workspace_bytes,
            "max_rank_wall_time_ms": round(float(self.max_rank_wall_time_ms), 6),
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


def aggregate_rank_records(
    topology: AscendTopologySpec,
    rank_records: Sequence[RankValidationRecord],
    *,
    strict: bool | None = None,
    extension_stages: Sequence[ExtensionStageRecord] | None = None,
) -> ConfigurationValidationReport:
    """Aggregate and fail-closed validate all ranks' records for one topology.

    Fails closed if:
    - Any rank in ``0 .. world_size - 1`` is missing or duplicated.
    - Any rank reports group memberships disagreeing with :func:`build_process_group_mesh`.
    - Ranks report inconsistent case lists.
    - CPU/Gloo records report non-None NPU memory or ``npu_memory_available=True``,
      or NPU/HCCL records omit NPU memory availability.
    - Any rank encountered an error, failed a case, had ``bit_mismatches > 0``
      (when ``strict=True``), or triggered an unexpected fallback (when ``strict=True``).
    - Subgroup peers disagree on collective output digests (TP ``all_reduce`` /
      ``all_gather`` or CP ``merge_out`` / ``merge_lse``).
    - Zero non-empty active-token cases executed and passed.
    """
    effective_strict = topology.strict if strict is None else bool(strict)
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

    # Verify per-rank mesh membership, case list consistency, errors, and memory truthfulness.
    ref_case_names: tuple[str, ...] | None = None
    total_bit_mismatches = 0
    max_abs_diff = 0.0
    max_rel_diff = 0.0
    unexpected_fallbacks = 0
    npu_peaks: list[int] = []
    transport_peaks: list[int] = []
    collective_workspaces: list[int] = []
    max_wall_ms = 0.0
    active_case_names_all_ranks: dict[str, bool] = {}

    # Cross-rank collective digest buckets: (case_name, check_key, group_ranks) -> {rank: digest}
    digest_buckets: dict[tuple[str, str, tuple[int, ...]], dict[int, str]] = {}

    for rec in ordered_records:
        max_wall_ms = max(max_wall_ms, float(rec.rank_wall_time_ms))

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

        for case in rec.cases:
            # Memory truthfulness checks.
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

            if case.memory.npu_peak_memory_bytes is not None:
                npu_peaks.append(int(case.memory.npu_peak_memory_bytes))
            if case.memory.transport_peak_buffer_bytes is not None:
                transport_peaks.append(int(case.memory.transport_peak_buffer_bytes))
            if case.memory.collective_max_workspace_bytes is not None:
                collective_workspaces.append(int(case.memory.collective_max_workspace_bytes))

            total_bit_mismatches += int(case.accuracy.bit_mismatches)
            max_abs_diff = max(max_abs_diff, float(case.accuracy.max_abs_diff))
            max_rel_diff = max(max_rel_diff, float(case.accuracy.max_rel_diff))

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
                    and (not effective_strict or case.accuracy.bit_mismatches == 0)
                )

            # Collect subgroup collective output digests for cross-rank verification.
            for check_key, digest in case.collective_digest_checks.items():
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
            if not cfg.passed or not cfg.all_ranks_recorded:
                raise TopologyValidationError(
                    f"configuration {cfg.topology.name!r} failed validation or is missing ranks "
                    "and must not be placed in validated_configurations"
                )

    @property
    def overall_passed(self) -> bool:
        return len(self.validated_configurations) > 0 and len(self.failed_configurations) == 0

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
                if (
                    cfg.passed
                    and cfg.all_ranks_recorded
                    and (not target.strict or cfg.total_bit_mismatches == 0)
                    and (not target.strict or cfg.unexpected_fallback_count == 0)
                ):
                    return (True, ())
                return (
                    False,
                    (
                        f"matching topology {cfg.topology.name!r} did not satisfy strict "
                        "certification invariants",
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
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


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
                f"{c.max_abs_diff:.2e}",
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
