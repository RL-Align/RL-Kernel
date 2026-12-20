# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Unit, negative-control, anti-spoofing, multi-rank Gloo, and CLI tests for Task 28."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from rl_engine.validation.distributed import (
    EXPERT_OPERATOR_ID,
    MOE_WORKLOAD_CASES,
    REPORT_SCHEMA_VERSION,
    REQUIRED_WORKLOAD_CASES,
    AccuracyMetricsRecord,
    AscendTopologySpec,
    ExecutionScope,
    ExtensionStageRecord,
    MemoryMetricsRecord,
    ProvenanceRecord,
    RankCaseRecord,
    RankValidationRecord,
    TensorDigestRecord,
    TopologyValidationError,
    TopologyValidationReport,
    ValidationStatus,
    aggregate_rank_records,
    build_moe_workload_case,
    build_process_group_mesh,
    build_progression_matrix,
    compute_accuracy_metrics,
    count_unexpected_nonfinite,
    default_deferred_extension_stages,
    format_summary_table,
    load_preset_topologies,
    run_ascend_topology_validation,
    run_single_topology_validation,
    synchronize_device_for_timing,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PRESET_PATH = REPO_ROOT / "configs" / "suites" / "ws2" / "ascend_topology_validation_matrix.json"
CLI_SCRIPT = REPO_ROOT / "scripts" / "verify_ascend_topology_validation.py"

_WIRE_TO_TORCH_STR = {"fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}


def _sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _sleeping_worker(
    rank: int,
    topology_dict: dict[str, Any],
    init_method: str,
    result_dir: str,
    result_queue: Any,
) -> None:
    """Top-level spawnable worker that intentionally hangs to test timeout cleanup."""
    del rank, topology_dict, init_method, result_dir, result_queue
    time.sleep(30.0)


def _make_synthetic_case(
    topology: AscendTopologySpec,
    rank: int,
    case_name: str,
    *,
    is_empty: bool | None = None,
    active_tokens: int | None = None,
    bit_mismatches: int = 0,
    fallback_detected: bool = False,
    npu_memory_available: bool | None = None,
    npu_peak_memory_bytes: int | None = None,
    tp_digest_override: str | None = None,
    dtype_override: str | None = None,
    transport_mode_override: str | None = None,
    hidden_dim_override: int | None = None,
) -> RankCaseRecord:
    is_npu = topology.backend == "hccl"
    resolved_npu_avail = is_npu if npu_memory_available is None else npu_memory_available
    resolved_npu_peak = (
        (4096 if is_npu else None) if npu_peak_memory_bytes is None else npu_peak_memory_bytes
    )
    eff_dtype = topology.dtype if dtype_override is None else dtype_override
    torch_dtype_str = _WIRE_TO_TORCH_STR[eff_dtype]
    eff_mode = (
        topology.transport_mode if transport_mode_override is None else transport_mode_override
    )
    eff_hidden = topology.hidden_dim if hidden_dim_override is None else hidden_dim_override

    if case_name in MOE_WORKLOAD_CASES:
        category = "moe_ep"
    elif case_name == "tp_collectives":
        category = "tp_collective"
    elif case_name == "cp_attention_merge":
        category = "cp_merge"
    else:
        category = "combined_tp_cp_ep"

    resolved_empty = (case_name == "moe_all_empty") if is_empty is None else is_empty
    resolved_tokens = (0 if resolved_empty else 6) if active_tokens is None else active_tokens

    coll_backend = (
        "ascend_hccl_gather_fixed_tree" if is_npu else "ascend_cpu_simulation"
    )
    ep_backend = f"hccl_ep_{topology.backend}_{eff_mode}"

    if category == "moe_ep":
        backend_id = ep_backend
        transport_backend_id: str | None = ep_backend
        transport_mode: str | None = eff_mode
        op_ids = ("ep:dispatch", EXPERT_OPERATOR_ID, "ep:return_and_combine")
        in_tensors = (
            TensorDigestRecord(
                "hidden_states",
                (resolved_tokens, eff_hidden),
                torch_dtype_str,
                resolved_tokens * eff_hidden,
                _sha(f"{case_name}:in:{rank}"),
            ),
            TensorDigestRecord(
                "topk_ids",
                (resolved_tokens, topology.top_k),
                "int64",
                resolved_tokens * topology.top_k,
                _sha(f"{case_name}:ids:{rank}"),
            ),
            TensorDigestRecord(
                "topk_weights",
                (resolved_tokens, topology.top_k),
                torch_dtype_str,
                resolved_tokens * topology.top_k,
                _sha(f"{case_name}:weights:{rank}"),
            ),
            TensorDigestRecord(
                "valid_mask",
                (resolved_tokens, topology.top_k),
                "bool",
                resolved_tokens * topology.top_k,
                _sha(f"{case_name}:mask:{rank}"),
            ),
        )
        out_tensors = (
            TensorDigestRecord(
                "moe_output",
                (resolved_tokens, eff_hidden),
                torch_dtype_str,
                resolved_tokens * eff_hidden,
                _sha(f"{case_name}:out:{rank}"),
            ),
        )
        digest_checks: dict[str, str] = {}
        details: dict[str, Any] = {
            "actual_backend": topology.backend,
            "actual_dtype": eff_dtype,
            "actual_hidden_dim": eff_hidden,
            "actual_transport_mode": eff_mode,
            "actual_num_experts": topology.num_experts,
            "actual_top_k": topology.top_k,
            "expert_operator_id": EXPERT_OPERATOR_ID,
        }
        mem = MemoryMetricsRecord(
            device_type="npu" if is_npu else "cpu",
            npu_memory_available=resolved_npu_avail,
            npu_peak_memory_bytes=resolved_npu_peak,
            npu_peak_memory_scope=(
                "per_case_device_peak_allocated" if is_npu else "unavailable_on_cpu_gloo"
            ),
            transport_peak_buffer_bytes=256,
            transport_buffer_scope="cumulative_ep_transport_tracked_buffer_peak_bytes",
        )
    elif category == "tp_collective":
        backend_id = coll_backend
        transport_backend_id = None
        transport_mode = None
        op_ids = ("tp:all_reduce", "tp:reduce_scatter", "tp:all_gather")
        ar_sha = tp_digest_override if tp_digest_override is not None else _sha("tp:ar:shared")
        in_tensors = (
            TensorDigestRecord(
                "tp_local_input",
                (8 * topology.tp_size, eff_hidden),
                torch_dtype_str,
                8 * topology.tp_size * eff_hidden,
                _sha(f"tp:in:{rank}"),
            ),
        )
        ag_sha = _sha("tp:ag:shared")
        rs_rt_sha = _sha("tp:rs_rt:shared")
        out_tensors = (
            TensorDigestRecord(
                "tp_all_reduce_out",
                (8 * topology.tp_size, eff_hidden),
                torch_dtype_str,
                8 * topology.tp_size * eff_hidden,
                ar_sha,
            ),
            TensorDigestRecord(
                "tp_reduce_scatter_out",
                (8, eff_hidden),
                torch_dtype_str,
                8 * eff_hidden,
                _sha(f"tp:rs:{rank}"),
            ),
            TensorDigestRecord(
                "tp_all_gather_out",
                (8 * topology.tp_size, eff_hidden),
                torch_dtype_str,
                8 * topology.tp_size * eff_hidden,
                ag_sha,
            ),
            TensorDigestRecord(
                "tp_rs_roundtrip_out",
                (8 * topology.tp_size, eff_hidden),
                torch_dtype_str,
                8 * topology.tp_size * eff_hidden,
                rs_rt_sha,
            ),
        )
        digest_checks = {
            "tp:all_reduce": ar_sha,
            "tp:all_gather": ag_sha,
            "tp:rs_roundtrip_all_gather": rs_rt_sha,
        }
        details = {
            "actual_backend": topology.backend,
            "actual_dtype": eff_dtype,
            "actual_hidden_dim": eff_hidden,
            "actual_reduction_order": topology.reduction_order,
        }
        mem = MemoryMetricsRecord(
            device_type="npu" if is_npu else "cpu",
            npu_memory_available=resolved_npu_avail,
            npu_peak_memory_bytes=resolved_npu_peak,
            npu_peak_memory_scope=(
                "per_case_device_peak_allocated" if is_npu else "unavailable_on_cpu_gloo"
            ),
            collective_max_workspace_bytes=1024,
            collective_configured_workspace_cap_bytes=4096,
            collective_workspace_scope="per_case_collective_gather_workspace_peak_bytes",
        )
    elif category == "cp_merge":
        backend_id = coll_backend
        transport_backend_id = None
        transport_mode = None
        op_ids = ("cp:all_gather", "cp:merge_cp_attention_partials")
        in_tensors = (
            TensorDigestRecord(
                "cp_local_out",
                (1, 4, 8, 16),
                torch_dtype_str,
                1 * 4 * 8 * 16,
                _sha(f"cp:in:{rank}"),
            ),
            TensorDigestRecord(
                "cp_local_lse",
                (1, 4, 8),
                "float32",
                1 * 4 * 8,
                _sha(f"cp:lse_in:{rank}"),
            ),
        )
        out_tensors = (
            TensorDigestRecord(
                "cp_merged_out",
                (1, 4, 8, 16),
                torch_dtype_str,
                1 * 4 * 8 * 16,
                _sha("cp:out:shared"),
            ),
            TensorDigestRecord(
                "cp_merged_lse",
                (1, 4, 8),
                "float32",
                1 * 4 * 8,
                _sha("cp:lse:shared"),
            ),
            TensorDigestRecord(
                "cp_gathered_local_lse",
                (topology.cp_size, 1, 4, 8),
                "float32",
                topology.cp_size * 1 * 4 * 8,
                _sha("cp:local_lse:shared"),
            ),
        )
        digest_checks = {
            "cp:merged_out": _sha("cp:out:shared"),
            "cp:merged_lse": _sha("cp:lse:shared"),
            "cp:gathered_local_lse": _sha("cp:local_lse:shared"),
        }
        details = {
            "actual_backend": topology.backend,
            "actual_dtype": eff_dtype,
            "actual_hidden_dim": eff_hidden,
        }
        mem = MemoryMetricsRecord(
            device_type="npu" if is_npu else "cpu",
            npu_memory_available=resolved_npu_avail,
            npu_peak_memory_bytes=resolved_npu_peak,
            npu_peak_memory_scope=(
                "per_case_device_peak_allocated" if is_npu else "unavailable_on_cpu_gloo"
            ),
            collective_max_workspace_bytes=1024,
            collective_configured_workspace_cap_bytes=4096,
            collective_workspace_scope="per_case_collective_gather_workspace_peak_bytes",
        )
    else:
        backend_id = coll_backend
        transport_backend_id = ep_backend
        transport_mode = eff_mode
        op_ids = ("cp:merge", "ep:dispatch", EXPERT_OPERATOR_ID, "tp:all_reduce")
        ar_sha = tp_digest_override if tp_digest_override is not None else _sha("comb:ar:shared")
        in_tensors = (
            TensorDigestRecord(
                "combined_cp_local_out",
                (1, 1, 4, eff_hidden),
                torch_dtype_str,
                4 * eff_hidden,
                _sha(f"comb:in:{rank}"),
            ),
            TensorDigestRecord(
                "combined_cp_local_lse",
                (1, 1, 4),
                "float32",
                4,
                _sha(f"comb:lse_in:{rank}"),
            ),
            TensorDigestRecord(
                "combined_topk_ids",
                (4, topology.top_k),
                "int64",
                4 * topology.top_k,
                _sha(f"comb:ids:{rank}"),
            ),
            TensorDigestRecord(
                "combined_topk_weights",
                (4, topology.top_k),
                torch_dtype_str,
                4 * topology.top_k,
                _sha(f"comb:w:{rank}"),
            ),
            TensorDigestRecord(
                "combined_valid_mask",
                (4, topology.top_k),
                "bool",
                4 * topology.top_k,
                _sha(f"comb:m:{rank}"),
            ),
        )
        comb_ag_sha = _sha("comb:ag:shared")
        out_tensors = (
            TensorDigestRecord(
                "combined_cp_out",
                (1, 1, 4, eff_hidden),
                torch_dtype_str,
                4 * eff_hidden,
                _sha("comb:cp_out:shared"),
            ),
            TensorDigestRecord(
                "combined_cp_lse",
                (1, 1, 4),
                "float32",
                4,
                _sha("comb:cp_lse:shared"),
            ),
            TensorDigestRecord(
                "combined_cp_gathered_local_lse",
                (topology.cp_size, 1, 1, 4),
                "float32",
                topology.cp_size * 4,
                _sha("comb:cp_local_lse:shared"),
            ),
            TensorDigestRecord(
                "combined_ep_out",
                (4, eff_hidden),
                torch_dtype_str,
                4 * eff_hidden,
                _sha(f"comb:ep:{rank}"),
            ),
            TensorDigestRecord(
                "combined_tp_all_reduce",
                (4, eff_hidden),
                torch_dtype_str,
                4 * eff_hidden,
                ar_sha,
            ),
            TensorDigestRecord(
                "combined_tp_reduce_scatter",
                (4 // topology.tp_size, eff_hidden),
                torch_dtype_str,
                (4 // topology.tp_size) * eff_hidden,
                _sha(f"comb:rs:{rank}"),
            ),
            TensorDigestRecord(
                "combined_tp_all_gather",
                (4, eff_hidden),
                torch_dtype_str,
                4 * eff_hidden,
                comb_ag_sha,
            ),
        )
        digest_checks = {
            "cp:combined_cp_out": _sha("comb:cp_out:shared"),
            "cp:combined_cp_lse": _sha("comb:cp_lse:shared"),
            "cp:combined_local_lse": _sha("comb:cp_local_lse:shared"),
            "tp:combined_all_reduce": ar_sha,
            "tp:combined_all_gather": comb_ag_sha,
        }
        details = {
            "actual_backend": topology.backend,
            "actual_dtype": eff_dtype,
            "actual_hidden_dim": eff_hidden,
            "actual_transport_mode": eff_mode,
            "actual_num_experts": topology.num_experts,
            "actual_top_k": topology.top_k,
            "actual_reduction_order": topology.reduction_order,
            "expert_operator_id": EXPERT_OPERATOR_ID,
        }
        mem = MemoryMetricsRecord(
            device_type="npu" if is_npu else "cpu",
            npu_memory_available=resolved_npu_avail,
            npu_peak_memory_bytes=resolved_npu_peak,
            npu_peak_memory_scope=(
                "per_case_device_peak_allocated" if is_npu else "unavailable_on_cpu_gloo"
            ),
            transport_peak_buffer_bytes=256,
            transport_buffer_scope="cumulative_ep_transport_tracked_buffer_peak_bytes",
            collective_max_workspace_bytes=1024,
            collective_configured_workspace_cap_bytes=4096,
            collective_workspace_scope="per_case_collective_gather_workspace_peak_bytes",
        )

    return RankCaseRecord(
        case_name=case_name,
        category=category,
        status=ValidationStatus.PASSED.value,
        is_empty_edge_case=resolved_empty,
        active_tokens=resolved_tokens,
        input_tensors=in_tensors,
        output_tensors=out_tensors,
        provenance=ProvenanceRecord(
            operator_ids=op_ids,
            backend_id=backend_id,
            transport_backend_id=transport_backend_id,
            transport_mode=transport_mode,
            contract_ids=(f"contract:{case_name}",),
            fallback_detected=fallback_detected,
            details=details,
        ),
        accuracy=AccuracyMetricsRecord(
            reference_kind="independent_unit_oracle",
            max_abs_diff=0.0 if bit_mismatches == 0 else 1e-3,
            max_rel_diff=0.0 if bit_mismatches == 0 else 1e-3,
            bit_mismatches=bit_mismatches,
            accuracy_passed=True,
            accuracy_atol=0.0,
            accuracy_rtol=0.0,
        ),
        stage_timings_ms={"total_ms": 1.25},
        memory=mem,
        collective_digest_checks=digest_checks,
    )


def _make_synthetic_rank_records(
    topology: AscendTopologySpec,
    *,
    case_names: tuple[str, ...] = REQUIRED_WORKLOAD_CASES,
    is_empty: bool | None = None,
    active_tokens: int | None = None,
    bit_mismatches: int = 0,
    fallback_detected: bool = False,
    npu_memory_available: bool | None = None,
    npu_peak_memory_bytes: int | None = None,
    tp_digest_per_rank: dict[int, str] | None = None,
    hostname_per_rank: dict[int, str] | None = None,
    device_per_rank: dict[int, str] | None = None,
    dtype_override: str | None = None,
    transport_mode_override: str | None = None,
    hidden_dim_override: int | None = None,
) -> list[RankValidationRecord]:
    mesh = build_process_group_mesh(topology)
    is_npu = topology.backend == "hccl"
    records: list[RankValidationRecord] = []
    for r in range(topology.world_size):
        mem = mesh.rank_membership(r)
        default_host = f"node-{mem.node_rank}" if topology.num_nodes > 1 else "unit-host"
        default_dev = f"npu:{mem.local_rank}" if is_npu else "cpu"
        host = default_host if hostname_per_rank is None else hostname_per_rank[r]
        dev = default_dev if device_per_rank is None else device_per_rank[r]
        tp_dig = None if tp_digest_per_rank is None else tp_digest_per_rank[r]

        cases = tuple(
            _make_synthetic_case(
                topology,
                r,
                cname,
                is_empty=is_empty,
                active_tokens=active_tokens,
                bit_mismatches=bit_mismatches if cname == case_names[0] else 0,
                fallback_detected=fallback_detected if cname == case_names[0] else False,
                npu_memory_available=npu_memory_available,
                npu_peak_memory_bytes=npu_peak_memory_bytes,
                tp_digest_override=tp_dig if cname == "tp_collectives" else None,
                dtype_override=dtype_override,
                transport_mode_override=transport_mode_override,
                hidden_dim_override=hidden_dim_override,
            )
            for cname in case_names
        )
        records.append(
            RankValidationRecord(
                global_rank=r,
                hostname=host,
                device=dev,
                membership=mem,
                cases=cases,
                rank_passed=True,
                rank_errors=(),
                rank_wall_time_ms=2.0,
            )
        )
    return records


# ---------------------------------------------------------------------------
# 1. Topology Validation, Immutability & Mesh Slicing
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_topology_spec_immutability_and_roundtrip() -> None:
    spec = AscendTopologySpec(
        num_nodes=1,
        devices_per_node=4,
        world_size=4,
        tp_size=2,
        cp_size=1,
        ep_size=2,
        backend="gloo",
        transport_mode="all_to_all",
        dtype="bf16",
        execution_scope=ExecutionScope.SINGLE_NODE_SIMULATED,
    )
    with pytest.raises(FrozenInstanceError):
        spec.tp_size = 4  # type: ignore[misc]

    rebuilt = AscendTopologySpec.from_dict(spec.to_dict())
    assert rebuilt == spec
    assert rebuilt.topology_key() == spec.topology_key()
    assert rebuilt.fingerprint() == spec.fingerprint()
    assert spec.mesh_layout == "orthogonal_dp_ep_cp_tp"
    assert spec.dp_size == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "num_nodes": 1,
            "devices_per_node": 4,
            "world_size": 2,
            "tp_size": 2,
            "cp_size": 1,
            "ep_size": 1,
            "backend": "gloo",
            "transport_mode": "all_to_all",
            "dtype": "bf16",
            "execution_scope": ExecutionScope.SINGLE_NODE_SIMULATED,
        },
        {
            "num_nodes": 1,
            "devices_per_node": 4,
            "world_size": 4,
            "tp_size": 4,
            "cp_size": 2,
            "ep_size": 1,
            "backend": "gloo",
            "transport_mode": "all_to_all",
            "dtype": "bf16",
            "execution_scope": ExecutionScope.SINGLE_NODE_SIMULATED,
        },
        {
            "num_nodes": 1,
            "devices_per_node": 4,
            "world_size": 4,
            "tp_size": 2,
            "cp_size": 1,
            "ep_size": 3,
            "backend": "gloo",
            "transport_mode": "all_to_all",
            "dtype": "bf16",
            "execution_scope": ExecutionScope.SINGLE_NODE_SIMULATED,
        },
        {
            "num_nodes": 1,
            "devices_per_node": 4,
            "world_size": 4,
            "tp_size": 2,
            "cp_size": 2,
            "ep_size": 2,
            "backend": "gloo",
            "transport_mode": "all_to_all",
            "dtype": "bf16",
            "execution_scope": ExecutionScope.SINGLE_NODE_SIMULATED,
        },
        {
            "num_nodes": 1,
            "devices_per_node": 6,
            "world_size": 6,
            "tp_size": 3,
            "cp_size": 1,
            "ep_size": 2,
            "backend": "gloo",
            "transport_mode": "all_to_all",
            "dtype": "bf16",
            "execution_scope": ExecutionScope.SINGLE_NODE_SIMULATED,
        },
        {
            "num_nodes": 1,
            "devices_per_node": 2,
            "world_size": 2,
            "tp_size": 2,
            "cp_size": 1,
            "ep_size": 1,
            "backend": "hccl",
            "transport_mode": "all_to_all",
            "dtype": "bf16",
            "execution_scope": ExecutionScope.SINGLE_NODE_SIMULATED,
        },
        {
            "num_nodes": 1,
            "devices_per_node": 2,
            "world_size": 2,
            "tp_size": 2,
            "cp_size": 1,
            "ep_size": 1,
            "backend": "gloo",
            "transport_mode": "all_to_all",
            "dtype": "bf16",
            "execution_scope": ExecutionScope.SINGLE_NODE_NPU,
        },
        {
            "num_nodes": 1,
            "devices_per_node": 8,
            "world_size": 8,
            "tp_size": 2,
            "cp_size": 2,
            "ep_size": 2,
            "backend": "hccl",
            "transport_mode": "all_to_all",
            "dtype": "bf16",
            "execution_scope": ExecutionScope.MULTI_NODE_NPU,
        },
        {
            "num_nodes": 1,
            "devices_per_node": 4,
            "world_size": 4,
            "tp_size": 1,
            "cp_size": 1,
            "ep_size": 4,
            "backend": "gloo",
            "transport_mode": "all_to_all",
            "dtype": "bf16",
            "execution_scope": ExecutionScope.SINGLE_NODE_SIMULATED,
            "num_experts": 2,
        },
        {
            "num_nodes": 1,
            "devices_per_node": 2,
            "world_size": 2,
            "tp_size": 1,
            "cp_size": 1,
            "ep_size": 2,
            "backend": "gloo",
            "transport_mode": "rdma_magic",
            "dtype": "bf16",
            "execution_scope": ExecutionScope.SINGLE_NODE_SIMULATED,
        },
        {
            "num_nodes": True,
            "devices_per_node": 2,
            "world_size": 2,
            "tp_size": 2,
            "cp_size": 1,
            "ep_size": 1,
            "backend": "gloo",
            "transport_mode": "all_to_all",
            "dtype": "bf16",
            "execution_scope": ExecutionScope.SINGLE_NODE_SIMULATED,
        },
    ],
)
def test_invalid_topology_fail_closed(kwargs: dict) -> None:
    with pytest.raises(TopologyValidationError):
        AscendTopologySpec(**kwargs)


@pytest.mark.unit
def test_process_group_mesh_2d_3d_and_folded() -> None:
    tp2_ep2 = AscendTopologySpec(
        num_nodes=1,
        devices_per_node=4,
        world_size=4,
        tp_size=2,
        cp_size=1,
        ep_size=2,
        backend="gloo",
        transport_mode="all_to_all",
        dtype="bf16",
        execution_scope=ExecutionScope.SINGLE_NODE_SIMULATED,
    )
    m_tp_ep = build_process_group_mesh(tp2_ep2)
    assert m_tp_ep.tp_groups == ((0, 1), (2, 3))
    assert m_tp_ep.ep_groups == ((0, 2), (1, 3))
    assert m_tp_ep.cp_groups == ((0,), (1,), (2,), (3,))
    assert m_tp_ep.rank_membership(3).tp_rank == 1
    assert m_tp_ep.rank_membership(3).ep_rank == 1

    tp2_cp2 = AscendTopologySpec(
        num_nodes=1,
        devices_per_node=4,
        world_size=4,
        tp_size=2,
        cp_size=2,
        ep_size=1,
        backend="gloo",
        transport_mode="p2p",
        dtype="bf16",
        execution_scope=ExecutionScope.SINGLE_NODE_SIMULATED,
    )
    m_tp_cp = build_process_group_mesh(tp2_cp2)
    assert m_tp_cp.tp_groups == ((0, 1), (2, 3))
    assert m_tp_cp.cp_groups == ((0, 2), (1, 3))
    assert m_tp_cp.ep_groups == ((0,), (1,), (2,), (3,))

    mn_orth = AscendTopologySpec(
        num_nodes=2,
        devices_per_node=8,
        world_size=16,
        tp_size=2,
        cp_size=2,
        ep_size=4,
        backend="hccl",
        transport_mode="all_to_all",
        dtype="bf16",
        execution_scope=ExecutionScope.MULTI_NODE_NPU,
        num_experts=16,
    )
    m_orth = build_process_group_mesh(mn_orth)
    assert mn_orth.mesh_layout == "orthogonal_dp_ep_cp_tp"
    assert len(m_orth.tp_groups) == 8
    assert len(m_orth.cp_groups) == 8
    assert len(m_orth.ep_groups) == 4
    r9 = m_orth.rank_membership(9)
    assert r9.node_rank == 1
    assert r9.local_rank == 1

    mn_folded = AscendTopologySpec(
        num_nodes=2,
        devices_per_node=8,
        world_size=16,
        tp_size=2,
        cp_size=2,
        ep_size=16,
        backend="hccl",
        transport_mode="all_to_all",
        dtype="bf16",
        execution_scope=ExecutionScope.MULTI_NODE_NPU,
        num_experts=32,
    )
    m_fold = build_process_group_mesh(mn_folded)
    assert mn_folded.mesh_layout == "folded_ep_over_tp_cp"
    assert m_fold.ep_groups == (tuple(range(16)),)


@pytest.mark.unit
def test_progression_matrix_and_preset_file() -> None:
    matrix = build_progression_matrix(backend="gloo", transport_mode="all_to_all", dtype="bf16")
    scopes = {s.execution_scope for s in matrix}
    assert scopes == {
        ExecutionScope.SINGLE_NODE_SIMULATED,
        ExecutionScope.SINGLE_NODE_NPU,
        ExecutionScope.MULTI_NODE_NPU,
    }
    sim_world_sizes = sorted(
        {s.world_size for s in matrix if s.execution_scope is ExecutionScope.SINGLE_NODE_SIMULATED}
    )
    assert sim_world_sizes == [2, 4, 8]

    preset = load_preset_topologies(PRESET_PATH)
    assert len(preset) >= 10
    assert any(s.execution_scope is ExecutionScope.MULTI_NODE_NPU for s in preset)


# ---------------------------------------------------------------------------
# 2. Non-Generalization Rule & Anti-Spoofing Integrity (P1 #3)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_no_cross_topology_generalization_rules() -> None:
    ws2_gloo = AscendTopologySpec(
        num_nodes=1,
        devices_per_node=2,
        world_size=2,
        tp_size=1,
        cp_size=1,
        ep_size=2,
        backend="gloo",
        transport_mode="all_to_all",
        dtype="bf16",
        execution_scope=ExecutionScope.SINGLE_NODE_SIMULATED,
        hidden_dim=32,
    )
    cfg = aggregate_rank_records(ws2_gloo, _make_synthetic_rank_records(ws2_gloo))
    assert cfg.passed, f"unexpected errors: {cfg.aggregation_errors}"

    report = TopologyValidationReport(
        schema_version=REPORT_SCHEMA_VERSION,
        execution_host="unit-host",
        requested_backend="gloo",
        requested_world_size=2,
        strict=True,
        validated_configurations=(cfg,),
        failed_configurations=(),
        unvalidated_or_skipped_configurations=(),
    )
    report.assert_certified(ws2_gloo)

    non_certified_targets = [
        AscendTopologySpec(
            num_nodes=1,
            devices_per_node=8,
            world_size=8,
            tp_size=2,
            cp_size=2,
            ep_size=2,
            backend="gloo",
            transport_mode="all_to_all",
            dtype="bf16",
            execution_scope=ExecutionScope.SINGLE_NODE_SIMULATED,
        ),
        AscendTopologySpec(
            num_nodes=1,
            devices_per_node=2,
            world_size=2,
            tp_size=1,
            cp_size=1,
            ep_size=2,
            backend="hccl",
            transport_mode="all_to_all",
            dtype="bf16",
            execution_scope=ExecutionScope.SINGLE_NODE_NPU,
        ),
        AscendTopologySpec(
            num_nodes=2,
            devices_per_node=8,
            world_size=16,
            tp_size=2,
            cp_size=2,
            ep_size=4,
            backend="hccl",
            transport_mode="all_to_all",
            dtype="bf16",
            execution_scope=ExecutionScope.MULTI_NODE_NPU,
            num_experts=16,
        ),
        replace(ws2_gloo, transport_mode="p2p"),
        replace(ws2_gloo, dtype="fp16"),
        replace(ws2_gloo, hidden_dim=64),
    ]
    for target in non_certified_targets:
        ok, reasons = report.is_certified(target)
        assert not ok
        assert reasons
        with pytest.raises(TopologyValidationError, match="NOT certified"):
            report.assert_certified(target)


@pytest.mark.unit
def test_spoofing_rejection_all_codex_counterexamples() -> None:
    # (a) Same host + same npu:0 spoofing as a 2-node (multi_node_npu) run MUST fail closed.
    multi_node_topo = AscendTopologySpec(
        num_nodes=2,
        devices_per_node=2,
        world_size=4,
        tp_size=2,
        cp_size=1,
        ep_size=2,
        backend="hccl",
        transport_mode="all_to_all",
        dtype="bf16",
        execution_scope=ExecutionScope.MULTI_NODE_NPU,
        hidden_dim=32,
    )
    # Valid 2-node distinct hosts + distinct NPUs passes.
    valid_mn = aggregate_rank_records(
        multi_node_topo, _make_synthetic_rank_records(multi_node_topo)
    )
    assert valid_mn.passed, f"valid multi-node failed: {valid_mn.aggregation_errors}"

    # Spoofed: all 4 ranks on same host and same npu:0 -> rejected.
    spoof_mn_recs = _make_synthetic_rank_records(
        multi_node_topo,
        hostname_per_rank={0: "single-box", 1: "single-box", 2: "single-box", 3: "single-box"},
        device_per_rank={0: "npu:0", 1: "npu:0", 2: "npu:0", 3: "npu:0"},
    )
    spoof_mn_rep = aggregate_rank_records(multi_node_topo, spoof_mn_recs)
    assert not spoof_mn_rep.passed
    assert any("distinct hostnames" in err for err in spoof_mn_rep.aggregation_errors)
    assert any("duplicate NPU device" in err for err in spoof_mn_rep.aggregation_errors)

    # Spoofed single-node 2-NPU with duplicate npu:0 on same host -> rejected.
    sn_npu = AscendTopologySpec(
        num_nodes=1,
        devices_per_node=2,
        world_size=2,
        tp_size=1,
        cp_size=1,
        ep_size=2,
        backend="hccl",
        transport_mode="all_to_all",
        dtype="bf16",
        execution_scope=ExecutionScope.SINGLE_NODE_NPU,
    )
    dup_npu_recs = _make_synthetic_rank_records(
        sn_npu, device_per_rank={0: "npu:0", 1: "npu:0"}
    )
    dup_npu_rep = aggregate_rank_records(sn_npu, dup_npu_recs)
    assert not dup_npu_rep.passed
    assert any("duplicate NPU device" in err for err in dup_npu_rep.aggregation_errors)

    # Spoofed real NPU scope using CPU device -> rejected.
    cpu_on_npu_recs = _make_synthetic_rank_records(
        sn_npu, device_per_rank={0: "cpu", 1: "cpu"}
    )
    cpu_on_npu_rep = aggregate_rank_records(sn_npu, cpu_on_npu_recs)
    assert not cpu_on_npu_rep.passed
    assert any("non-NPU device" in err for err in cpu_on_npu_rep.aggregation_errors)

    # (b) Execution actually run with bf16 + all_to_all relabeled as fp32 + p2p -> rejected.
    claimed_fp32_p2p = AscendTopologySpec(
        num_nodes=1,
        devices_per_node=2,
        world_size=2,
        tp_size=1,
        cp_size=1,
        ep_size=2,
        backend="gloo",
        transport_mode="p2p",
        dtype="fp32",
        execution_scope=ExecutionScope.SINGLE_NODE_SIMULATED,
    )
    relabeled_recs = _make_synthetic_rank_records(
        claimed_fp32_p2p,
        dtype_override="bf16",
        transport_mode_override="all_to_all",
    )
    relabeled_rep = aggregate_rank_records(claimed_fp32_p2p, relabeled_recs)
    assert not relabeled_rep.passed
    assert any("dtype=" in err for err in relabeled_rep.aggregation_errors)
    assert any("transport_mode=" in err for err in relabeled_rep.aggregation_errors)

    # (c1) Keeping only moe_balanced (dropping skew/empty/TP/CP/combined cases) -> rejected.
    gloo_ws2 = AscendTopologySpec(
        num_nodes=1,
        devices_per_node=2,
        world_size=2,
        tp_size=1,
        cp_size=1,
        ep_size=2,
        backend="gloo",
        transport_mode="all_to_all",
        dtype="bf16",
        execution_scope=ExecutionScope.SINGLE_NODE_SIMULATED,
    )
    balanced_only_recs = _make_synthetic_rank_records(gloo_ws2, case_names=("moe_balanced",))
    balanced_only_rep = aggregate_rank_records(gloo_ws2, balanced_only_recs)
    assert not balanced_only_rep.passed
    assert any(
        "missing required workload cases" in err for err in balanced_only_rep.aggregation_errors
    )

    # (c2) Clearing/emptying input/output digests -> rejected.
    cleared_recs = _make_synthetic_rank_records(gloo_ws2)
    bad_case = replace(cleared_recs[0].cases[0], input_tensors=(), output_tensors=())
    cleared_recs[0] = replace(cleared_recs[0], cases=(bad_case, *cleared_recs[0].cases[1:]))
    cleared_rep = aggregate_rank_records(gloo_ws2, cleared_recs)
    assert not cleared_rep.passed
    assert any("empty input_tensors digests" in err for err in cleared_rep.aggregation_errors)
    assert any("empty output_tensors digests" in err for err in cleared_rep.aggregation_errors)

    # Empty SHA-256 string inside a TensorDigestRecord -> rejected.
    bad_sha_recs = _make_synthetic_rank_records(gloo_ws2)
    bad_td = replace(bad_sha_recs[0].cases[0].output_tensors[0], sha256_raw_bytes="")
    bad_sha_case = replace(bad_sha_recs[0].cases[0], output_tensors=(bad_td,))
    bad_sha_recs[0] = replace(bad_sha_recs[0], cases=(bad_sha_case, *bad_sha_recs[0].cases[1:]))
    bad_sha_rep = aggregate_rank_records(gloo_ws2, bad_sha_recs)
    assert not bad_sha_rep.passed
    assert any("empty or invalid sha256_raw_bytes" in err for err in bad_sha_rep.aggregation_errors)

    # (d) Changing hidden_dim from 32 to 64 without matching records -> rejected.
    claimed_h64 = replace(gloo_ws2, hidden_dim=64)
    h32_recs = _make_synthetic_rank_records(claimed_h64, hidden_dim_override=32)
    h_mismatch_rep = aggregate_rank_records(claimed_h64, h32_recs)
    assert not h_mismatch_rep.passed
    assert any("topology.hidden_dim=64" in err for err in h_mismatch_rep.aggregation_errors)
    assert any("actual_hidden_dim" in err for err in h_mismatch_rep.aggregation_errors)


@pytest.mark.unit
def test_hccl_without_npu_marks_skipped_not_passed() -> None:
    hccl_spec = AscendTopologySpec(
        num_nodes=1,
        devices_per_node=4,
        world_size=4,
        tp_size=2,
        cp_size=1,
        ep_size=2,
        backend="hccl",
        transport_mode="all_to_all",
        dtype="bf16",
        execution_scope=ExecutionScope.SINGLE_NODE_NPU,
    )
    report = run_ascend_topology_validation(
        [hccl_spec],
        requested_backend="hccl",
        requested_world_size=4,
    )
    assert not report.overall_passed
    assert len(report.validated_configurations) == 0
    assert len(report.unvalidated_or_skipped_configurations) == 1
    assert (
        report.unvalidated_or_skipped_configurations[0].status
        is ValidationStatus.SKIPPED_HARDWARE_UNAVAILABLE
    )
    with pytest.raises(TopologyValidationError):
        report.assert_certified(hccl_spec)


# ---------------------------------------------------------------------------
# 3. All-Rank Aggregation, Timeout Cleanup, Timing Sync & Workspace Scope
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_aggregation_fails_on_missing_rank_and_duplicate_rank() -> None:
    topo = AscendTopologySpec(
        num_nodes=1,
        devices_per_node=4,
        world_size=4,
        tp_size=2,
        cp_size=1,
        ep_size=2,
        backend="gloo",
        transport_mode="all_to_all",
        dtype="bf16",
        execution_scope=ExecutionScope.SINGLE_NODE_SIMULATED,
    )
    records = _make_synthetic_rank_records(topo)

    missing_report = aggregate_rank_records(topo, records[:3])
    assert not missing_report.passed
    assert not missing_report.all_ranks_recorded
    assert missing_report.missing_ranks == (3,)
    assert any("missing rank" in err for err in missing_report.aggregation_errors)

    dup_report = aggregate_rank_records(topo, [records[0], records[0], records[1], records[2]])
    assert not dup_report.passed
    assert not dup_report.all_ranks_recorded
    assert any("duplicate rank" in err for err in dup_report.aggregation_errors)

    with pytest.raises(TopologyValidationError):
        TopologyValidationReport(
            schema_version=REPORT_SCHEMA_VERSION,
            execution_host="unit-host",
            requested_backend="gloo",
            requested_world_size=4,
            strict=True,
            validated_configurations=(missing_report,),
            failed_configurations=(),
            unvalidated_or_skipped_configurations=(),
        )


@pytest.mark.unit
def test_aggregation_fails_on_bit_mismatch_fallback_digest_and_cpu_npu_memory() -> None:
    topo = AscendTopologySpec(
        num_nodes=1,
        devices_per_node=4,
        world_size=4,
        tp_size=2,
        cp_size=1,
        ep_size=2,
        backend="gloo",
        transport_mode="all_to_all",
        dtype="bf16",
        execution_scope=ExecutionScope.SINGLE_NODE_SIMULATED,
    )

    bit_recs = _make_synthetic_rank_records(topo, bit_mismatches=1)
    bit_rep = aggregate_rank_records(topo, bit_recs, strict=True)
    assert not bit_rep.passed
    assert bit_rep.total_bit_mismatches == 4
    assert any("raw bit mismatches" in err for err in bit_rep.aggregation_errors)

    fb_recs = _make_synthetic_rank_records(topo, fallback_detected=True)
    fb_rep = aggregate_rank_records(topo, fb_recs, strict=True)
    assert not fb_rep.passed
    assert fb_rep.unexpected_fallback_count == 4
    assert any("unexpected fallback" in err for err in fb_rep.aggregation_errors)

    div_recs = _make_synthetic_rank_records(
        topo,
        tp_digest_per_rank={
            0: _sha("aaa"),
            1: _sha("bbb"),
            2: _sha("ccc"),
            3: _sha("ccc"),
        },
    )
    div_rep = aggregate_rank_records(topo, div_recs, strict=True)
    assert not div_rep.passed
    assert any("cross-rank bit digest divergence" in err for err in div_rep.aggregation_errors)

    mem_recs = _make_synthetic_rank_records(
        topo, npu_memory_available=True, npu_peak_memory_bytes=4096
    )
    mem_rep = aggregate_rank_records(topo, mem_recs, strict=True)
    assert not mem_rep.passed
    assert any("misreported NPU memory" in err for err in mem_rep.aggregation_errors)

    empty_recs = _make_synthetic_rank_records(
        topo, case_names=("moe_all_empty",), is_empty=True, active_tokens=0
    )
    empty_rep = aggregate_rank_records(
        topo, empty_recs, strict=True, required_cases=("moe_all_empty",)
    )
    assert not empty_rep.passed
    assert any("zero non-empty active-token" in err for err in empty_rep.aggregation_errors)

    bad_mem_recs = _make_synthetic_rank_records(topo)
    bad_mem = replace(bad_mem_recs[0].membership, tp_group_ranks=(0, 3))
    bad_mem_recs[0] = replace(bad_mem_recs[0], membership=bad_mem)
    mem_mismatch_rep = aggregate_rank_records(topo, bad_mem_recs, strict=True)
    assert not mem_mismatch_rep.passed
    assert any("membership mismatch" in err for err in mem_mismatch_rep.aggregation_errors)


@pytest.mark.unit
def test_extension_stages_task26_27_deferred_and_hook_plugin() -> None:
    stages = default_deferred_extension_stages()
    by_id = {s.stage_id: s for s in stages}
    assert set(by_id.keys()) == {"task26_ep_backward", "task27_overlap_vs_sync_parity"}
    for st in stages:
        assert st.status is ValidationStatus.DEFERRED_TO_TASK26_27
        assert not st.implemented

    with pytest.raises(TopologyValidationError):
        ExtensionStageRecord(
            stage_id="task26_ep_backward",
            task_ref="#563 Task 26",
            description="bad",
            status=ValidationStatus.PASSED,
            implemented=False,
            reason="cannot pass unimplemented",
        )

    topo = AscendTopologySpec(
        num_nodes=1,
        devices_per_node=2,
        world_size=2,
        tp_size=1,
        cp_size=1,
        ep_size=2,
        backend="gloo",
        transport_mode="all_to_all",
        dtype="bf16",
        execution_scope=ExecutionScope.SINGLE_NODE_SIMULATED,
    )
    recs = _make_synthetic_rank_records(topo)
    failing_t26 = ExtensionStageRecord(
        stage_id="task26_ep_backward",
        task_ref="#563 Task 26",
        description="EP backward gradient check",
        status=ValidationStatus.FAILED,
        implemented=True,
        reason="injected grad bit mismatch",
        metrics={"grad_bit_mismatches": 3},
    )
    rep_fail = aggregate_rank_records(topo, recs, extension_stages=(failing_t26,))
    assert not rep_fail.passed
    assert any("task26_ep_backward" in err for err in rep_fail.aggregation_errors)


@pytest.mark.unit
def test_timer_synchronization_helper_and_workspace_scope_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # CPU path
    assert synchronize_device_for_timing(torch.device("cpu")) == "cpu_synchronous"

    # Simulated NPU synchronize hook verification (P2 #5)
    npu_sync_calls: list[Any] = []
    fake_npu = SimpleNamespace(synchronize=lambda dev=None: npu_sync_calls.append(dev))
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    fake_npu_dev = SimpleNamespace(type="npu")
    assert synchronize_device_for_timing(fake_npu_dev) == "torch.npu.synchronize"  # type: ignore[arg-type]
    assert npu_sync_calls == [fake_npu_dev]

    # Simulated CUDA synchronize hook verification (P2 #5)
    cuda_sync_calls: list[Any] = []
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda dev=None: cuda_sync_calls.append(dev)
    )
    fake_cuda_dev = SimpleNamespace(type="cuda")
    assert synchronize_device_for_timing(fake_cuda_dev) == "torch.cuda.synchronize"  # type: ignore[arg-type]
    assert cuda_sync_calls == [fake_cuda_dev]

    # Workspace accounting scope fields are explicitly exposed in config reports.
    topo = AscendTopologySpec(
        num_nodes=1,
        devices_per_node=2,
        world_size=2,
        tp_size=2,
        cp_size=1,
        ep_size=1,
        backend="gloo",
        transport_mode="all_to_all",
        dtype="bf16",
        execution_scope=ExecutionScope.SINGLE_NODE_SIMULATED,
    )
    cfg = aggregate_rank_records(topo, _make_synthetic_rank_records(topo))
    assert cfg.passed
    ws_scope = cfg.workspace_accounting_scope
    assert ws_scope["npu_peak_memory_scopes"] == ["unavailable_on_cpu_gloo"]
    assert ws_scope["transport_buffer_scopes"] == [
        "cumulative_ep_transport_tracked_buffer_peak_bytes"
    ]
    assert ws_scope["collective_workspace_scopes"] == [
        "per_case_collective_gather_workspace_peak_bytes"
    ]
    assert ws_scope["collective_configured_workspace_cap_bytes"] == 4096


@pytest.mark.unit
def test_worker_timeout_terminates_children_and_fails_closed() -> None:
    """P1 #1 regression: stuck worker children must be terminated cleanly on timeout."""
    topo = AscendTopologySpec(
        num_nodes=1,
        devices_per_node=2,
        world_size=2,
        tp_size=1,
        cp_size=1,
        ep_size=2,
        backend="gloo",
        transport_mode="all_to_all",
        dtype="bf16",
        execution_scope=ExecutionScope.SINGLE_NODE_SIMULATED,
    )
    t0 = time.monotonic()
    cfg = run_single_topology_validation(
        topo,
        timeout_seconds=0.5,
        _worker_fn=_sleeping_worker,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 10.0, f"timeout cleanup took too long: {elapsed:.2f}s"
    assert not cfg.passed
    assert any("timed out" in err for err in cfg.aggregation_errors)


@pytest.mark.unit
def test_moe_workload_generators_cover_mask_mixed_weights_and_edge_cases() -> None:
    for case_name in MOE_WORKLOAD_CASES:
        cases = [
            build_moe_workload_case(
                case_name,
                ep_rank=r,
                ep_world_size=4,
                num_experts=8,
                top_k=2,
                hidden_dim=16,
                dtype=torch.bfloat16,
            )
            for r in range(4)
        ]
        if case_name == "moe_balanced":
            # Explicit masked slots + non-uniform mixed router weights
            assert (~cases[0].valid_mask).any()
            active_w = cases[0].topk_weights[cases[0].valid_mask].float()
            assert float(active_w.max() - active_w.min()) > 0.05
        elif case_name == "moe_severe_skew":
            for c in cases:
                assert (c.topk_ids == 0).all()
        elif case_name == "moe_empty_expert":
            for c in cases:
                assert ((c.topk_ids % 2) == 0).all()
        elif case_name == "moe_empty_rank":
            assert cases[0].active_tokens > 0
            assert all(c.active_tokens == 0 for c in cases[1:])
        elif case_name == "moe_all_empty":
            assert all(c.active_tokens == 0 and c.is_empty_edge_case for c in cases)


# ---------------------------------------------------------------------------
# 4. Real Multi-Rank Gloo Execution (world_size=2, world_size=4, world_size=8)
# ---------------------------------------------------------------------------


@pytest.mark.ws2
@pytest.mark.parametrize("transport_mode", ("all_to_all", "p2p"))
def test_gloo_world_size_2_moe_ep_all_cases(transport_mode: str) -> None:
    spec = AscendTopologySpec(
        num_nodes=1,
        devices_per_node=2,
        world_size=2,
        tp_size=1,
        cp_size=1,
        ep_size=2,
        backend="gloo",
        transport_mode=transport_mode,
        dtype="bf16",
        execution_scope=ExecutionScope.SINGLE_NODE_SIMULATED,
        num_experts=8,
        top_k=2,
        hidden_dim=32,
        strict=True,
    )
    cfg = run_single_topology_validation(spec)
    assert cfg.passed, f"errors={cfg.aggregation_errors}"
    assert cfg.all_ranks_recorded
    assert cfg.recorded_ranks == (0, 1)
    assert cfg.total_bit_mismatches == 0
    assert cfg.unexpected_fallback_count == 0
    assert cfg.max_npu_peak_memory_bytes is None
    assert cfg.active_token_cases_passed >= 6

    for rec in cfg.rank_records:
        assert tuple(c.case_name for c in rec.cases) == REQUIRED_WORKLOAD_CASES
        for c in rec.cases:
            assert c.accuracy.bit_mismatches == 0
            assert not c.memory.npu_memory_available
            assert c.memory.npu_peak_memory_bytes is None
            assert c.provenance.details["timing_synchronized"] is True

    r0_cases = {c.case_name: c for c in cfg.rank_records[0].cases}
    r1_cases = {c.case_name: c for c in cfg.rank_records[1].cases}
    assert r0_cases["moe_severe_skew"].provenance.details["recv_rank_counts"][0] > 0
    assert r0_cases["moe_severe_skew"].provenance.details["recv_rank_counts"][1] > 0
    assert sum(r1_cases["moe_severe_skew"].provenance.details["recv_rank_counts"]) == 0
    assert r1_cases["moe_empty_rank"].active_tokens == 0
    assert r0_cases["moe_all_empty"].active_tokens == 0
    assert r1_cases["moe_all_empty"].active_tokens == 0


@pytest.mark.ws2
@pytest.mark.parametrize(
    ("tp_size", "cp_size", "ep_size", "transport_mode"),
    [
        (2, 1, 2, "all_to_all"),
        (2, 2, 1, "p2p"),
    ],
)
def test_gloo_world_size_4_combined_topologies_and_signal_coverage(
    tp_size: int,
    cp_size: int,
    ep_size: int,
    transport_mode: str,
) -> None:
    """Verifies TP2xEP2 / TP2xCP2 plus P2 #4 mask, weights, local LSE, RS, expert provenance."""
    spec = AscendTopologySpec(
        num_nodes=1,
        devices_per_node=4,
        world_size=4,
        tp_size=tp_size,
        cp_size=cp_size,
        ep_size=ep_size,
        backend="gloo",
        transport_mode=transport_mode,
        dtype="bf16",
        execution_scope=ExecutionScope.SINGLE_NODE_SIMULATED,
        num_experts=8,
        top_k=2,
        hidden_dim=32,
        strict=True,
    )
    cfg = run_single_topology_validation(spec)
    assert cfg.passed, f"errors={cfg.aggregation_errors}"
    assert cfg.all_ranks_recorded
    assert cfg.recorded_ranks == (0, 1, 2, 3)
    assert cfg.total_bit_mismatches == 0
    assert cfg.unexpected_fallback_count == 0
    assert cfg.max_npu_peak_memory_bytes is None
    assert cfg.workspace_accounting_scope["npu_peak_memory_scopes"] == ["unavailable_on_cpu_gloo"]

    r0 = {c.case_name: c for c in cfg.rank_records[0].cases}
    # Mask & expert provenance in moe_balanced
    assert r0["moe_balanced"].provenance.details["masked_slot_count"] > 0
    assert EXPERT_OPERATOR_ID in r0["moe_balanced"].provenance.operator_ids
    assert "valid_mask" in {t.name for t in r0["moe_balanced"].input_tensors}
    assert "topk_weights" in {t.name for t in r0["moe_balanced"].input_tensors}

    # Reduce-scatter + roundtrip check in tp_collectives
    assert "tp_reduce_scatter_out" in {t.name for t in r0["tp_collectives"].output_tensors}
    assert "tp:rs_roundtrip_all_gather" in r0["tp_collectives"].collective_digest_checks

    # Local LSE + merged LSE in cp_attention_merge
    assert "cp_gathered_local_lse" in {t.name for t in r0["cp_attention_merge"].output_tensors}
    assert r0["cp_attention_merge"].provenance.details["local_lse_transport_bit_mismatches"] == 0

    # Combined pipeline: mask, weights, local & combined LSE, RS output, expert provenance
    comb = r0["combined_tp_cp_ep_pipeline"]
    comb_in_names = {t.name for t in comb.input_tensors}
    comb_out_names = {t.name for t in comb.output_tensors}
    assert {
        "combined_cp_local_lse",
        "combined_topk_weights",
        "combined_valid_mask",
    } <= comb_in_names
    assert {
        "combined_cp_lse",
        "combined_cp_gathered_local_lse",
        "combined_tp_reduce_scatter",
    } <= comb_out_names
    assert comb.provenance.details["masked_slot_count"] > 0
    assert comb.provenance.details["local_lse_transport_bit_mismatches"] == 0
    assert EXPERT_OPERATOR_ID in comb.provenance.operator_ids


# ---------------------------------------------------------------------------
# 5. CLI End-to-End Smoke, P1 #1 (ws=8 No Deadlock) & P1 #2 (--strict + LSE)
# ---------------------------------------------------------------------------


@pytest.mark.ws2
def test_cli_world_size_8_tp2_cp2_ep2_both_no_deadlock(tmp_path: Path) -> None:
    """P1 #1 regression: world_size=8 TP2xCP2xEP2 --transport-mode both finishes without hanging."""
    out_json = tmp_path / "ws8_tp2_cp2_ep2_both.json"
    t0 = time.monotonic()
    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--backend",
            "gloo",
            "--world-size",
            "8",
            "--tp",
            "2",
            "--cp",
            "2",
            "--ep",
            "2",
            "--transport-mode",
            "both",
            "--strict",
            "--output-json",
            str(out_json),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    elapsed = time.monotonic() - t0
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert elapsed < 55.0, f"world_size=8 run was unexpectedly slow: {elapsed:.1f}s"

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["summary"]["overall_passed"] is True
    assert data["summary"]["validated_count"] == 2
    assert data["summary"]["failed_count"] == 0
    modes_validated = {c["topology"]["transport_mode"] for c in data["validated_configurations"]}
    assert modes_validated == {"all_to_all", "p2p"}
    for cfg in data["validated_configurations"]:
        assert cfg["all_ranks_recorded"] is True
        assert cfg["recorded_ranks"] == list(range(8))
        assert cfg["total_bit_mismatches"] == 0
        assert cfg["max_npu_peak_memory_bytes"] is None


@pytest.mark.ws2
@pytest.mark.parametrize("cli_strict_flag", ("--strict", "--no-strict"))
def test_strict_override_and_combined_lse_injection_fails_closed(
    tmp_path: Path,
    cli_strict_flag: str,
) -> None:
    """P1 #2 regression: --strict overrides strict=false preset AND +100 LSE error fails closed."""
    preset_file = tmp_path / "tp2_nonstrict_preset.json"
    preset_file.write_text(
        json.dumps(
            {
                "schema_version": "ascend_topology_validation_preset.v1",
                "topologies": [
                    {
                        "name": "tp2_nonstrict",
                        "num_nodes": 1,
                        "devices_per_node": 2,
                        "world_size": 2,
                        "tp_size": 2,
                        "cp_size": 1,
                        "ep_size": 1,
                        "backend": "gloo",
                        "transport_mode": "all_to_all",
                        "dtype": "bf16",
                        "execution_scope": "single_node_simulated",
                        "num_experts": 8,
                        "top_k": 2,
                        "hidden_dim": 32,
                        "strict": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    report_json = tmp_path / f"lse_injected_{cli_strict_flag.strip('-')}.json"

    # Inject +100.0 ONLY into combined LSE inside spawned worker processes via a thin driver.
    driver_code = """
import sys
import rl_engine.validation.distributed.ascend_runner as runner
from rl_engine.distributed.transports.hccl import AscendDeterministicCollective

_orig_merge = AscendDeterministicCollective.merge_cp_attention_partials

def _poisoned_merge(
    self, local_out, local_lse, global_block_index, *, spec=None, validate_signature=True
):
    out, lse = _orig_merge(
        self,
        local_out,
        local_lse,
        global_block_index,
        spec=spec,
        validate_signature=validate_signature,
    )
    if spec is not None and spec.site == "validation.task28.combined.cp_merge":
        lse = lse + 100.0
    return out, lse

AscendDeterministicCollective.merge_cp_attention_partials = _poisoned_merge

# Use in-process thread/fork-free monkeypatch inside child workers by wrapping _mp_spawn_worker.
_orig_worker = runner._mp_spawn_worker
"""
    # Because mp.spawn uses 'spawn', apply the patch via a temporary sitecustomize.py on PYTHONPATH.
    patch_dir = tmp_path / "patch_pkg"
    patch_dir.mkdir()
    (patch_dir / "sitecustomize.py").write_text(
        driver_code.split("# Use in-process")[0],
        encoding="utf-8",
    )

    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = f"{patch_dir}:{REPO_ROOT}"

    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--backend",
            "gloo",
            "--world-size",
            "2",
            "--preset",
            str(preset_file),
            cli_strict_flag,
            "--output-json",
            str(report_json),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 1, (
        f"expected non-zero exit!\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    data = json.loads(report_json.read_text(encoding="utf-8"))
    expected_strict = cli_strict_flag == "--strict"
    assert data["strict"] is expected_strict
    assert data["summary"]["overall_passed"] is False
    assert data["summary"]["validated_count"] == 0
    assert data["summary"]["failed_count"] == 1

    failed_cfg = data["failed_configurations"][0]
    assert failed_cfg["topology"]["strict"] is expected_strict
    assert failed_cfg["total_bit_mismatches"] > 0
    assert failed_cfg["max_abs_diff"] >= 99.0


@pytest.mark.ws2
def test_cli_end_to_end_explicit_and_matrix_json_reports(tmp_path: Path) -> None:
    explicit_json = tmp_path / "explicit_ws4_tp2_ep2.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--backend",
            "gloo",
            "--world-size",
            "4",
            "--tp",
            "2",
            "--cp",
            "1",
            "--ep",
            "2",
            "--transport-mode",
            "all_to_all",
            "--dtype",
            "bf16",
            "--strict",
            "--output-json",
            str(explicit_json),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "=== Validated Configurations (Passed) ===" in proc.stdout
    assert "=== Unvalidated or Skipped Configurations (NOT Certified) ===" in proc.stdout
    assert "N/A(CPU)" in proc.stdout

    data = json.loads(explicit_json.read_text(encoding="utf-8"))
    assert data["schema_version"] == REPORT_SCHEMA_VERSION
    assert data["summary"]["overall_passed"] is True
    assert data["summary"]["validated_count"] == 1
    assert data["summary"]["failed_count"] == 0
    assert "single_node_npu" in data["summary"]["not_certified_scopes"]
    assert "multi_node_npu" in data["summary"]["not_certified_scopes"]

    val_cfg = data["validated_configurations"][0]
    assert val_cfg["all_ranks_recorded"] is True
    assert val_cfg["recorded_ranks"] == [0, 1, 2, 3]
    assert val_cfg["total_bit_mismatches"] == 0
    assert val_cfg["max_npu_peak_memory_bytes"] is None
    assert len(val_cfg["rank_records"]) == 4
    assert {st["stage_id"]: st["status"] for st in val_cfg["extension_stages"]} == {
        "task26_ep_backward": "deferred_to_task26_27",
        "task27_overlap_vs_sync_parity": "deferred_to_task26_27",
    }

    # Matrix mode at ws=2 separates validated ws=2 Gloo from unvalidated ws=4/8/NPU/multi-node.
    matrix_json = tmp_path / "matrix_ws2.json"
    proc_m = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--backend",
            "gloo",
            "--world-size",
            "2",
            "--matrix",
            "--output-json",
            str(matrix_json),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc_m.returncode == 0, f"stdout:\n{proc_m.stdout}\nstderr:\n{proc_m.stderr}"
    mdata = json.loads(matrix_json.read_text(encoding="utf-8"))
    assert mdata["summary"]["validated_count"] == 3
    assert mdata["summary"]["failed_count"] == 0
    assert mdata["summary"]["unvalidated_or_skipped_count"] > 0
    for skipped in mdata["unvalidated_or_skipped_configurations"]:
        assert skipped["certified"] is False
        assert skipped["status"] in ("not_run", "skipped_hardware_unavailable")

    summary_text = format_summary_table(
        run_ascend_topology_validation(
            build_progression_matrix(backend="gloo")[:2],
            requested_backend="gloo",
            requested_world_size=2,
        )
    )
    assert "Non-Generalization Notice" in summary_text


# ---------------------------------------------------------------------------
# 6. Second-Review Regression Tests (Non-Finite NaN/Inf & Report Tampering)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_finiteness_checks_preserve_masked_neginf_and_reject_nan_or_mismatch() -> None:
    """P1 #1 unit test: matching masked -inf LSE passes; NaN, +inf, mismatched -inf fail."""
    # Legitimate masked -inf LSE row (both actual and reference == -inf) passes.
    lse_a = torch.tensor([float("-inf"), 1.25, -0.5], dtype=torch.float32)
    lse_r = torch.tensor([float("-inf"), 1.25, -0.5], dtype=torch.float32)
    assert count_unexpected_nonfinite(lse_a, lse_r, allow_matching_neginf=True) == 0
    assert compute_accuracy_metrics(lse_a, lse_r, allow_matching_neginf=True) == (0.0, 0.0)

    # Non-LSE tensor with -inf must fail closed even when both sides are -inf.
    assert count_unexpected_nonfinite(lse_a, lse_r, allow_matching_neginf=False) == 1
    assert compute_accuracy_metrics(lse_a, lse_r, allow_matching_neginf=False) == (
        float("inf"),
        float("inf"),
    )

    # Mismatched -inf vs finite in LSE fails closed.
    lse_bad_mask = torch.tensor([0.0, 1.25, -0.5], dtype=torch.float32)
    assert count_unexpected_nonfinite(lse_bad_mask, lse_r, allow_matching_neginf=True) == 1
    assert compute_accuracy_metrics(lse_bad_mask, lse_r, allow_matching_neginf=True) == (
        float("inf"),
        float("inf"),
    )

    # NaN in actual (or even on both sides) fails closed for both LSE and non-LSE.
    nan_t = torch.tensor([float("nan"), 1.25, -0.5], dtype=torch.float32)
    assert count_unexpected_nonfinite(nan_t, lse_r, allow_matching_neginf=True) == 1
    assert count_unexpected_nonfinite(nan_t, nan_t, allow_matching_neginf=True) == 1
    assert compute_accuracy_metrics(nan_t, lse_r, allow_matching_neginf=True) == (
        float("inf"),
        float("inf"),
    )

    # +inf fails closed for LSE too.
    posinf_t = torch.tensor([float("inf"), 1.25, -0.5], dtype=torch.float32)
    assert count_unexpected_nonfinite(posinf_t, lse_r, allow_matching_neginf=True) == 1
    assert compute_accuracy_metrics(posinf_t, lse_r, allow_matching_neginf=True) == (
        float("inf"),
        float("inf"),
    )


@pytest.mark.ws2
def test_tp2_reduce_scatter_nan_injection_fails_under_no_strict(tmp_path: Path) -> None:
    """P1 #1 regression: NaN in TP2 non-combined reduce_scatter fails even under --no-strict."""
    report_json = tmp_path / "tp2_rs_nan_nonstrict.json"
    patch_dir = tmp_path / "nan_patch_pkg"
    patch_dir.mkdir()
    (patch_dir / "sitecustomize.py").write_text(
        """
from rl_engine.distributed.transports.hccl import AscendDeterministicCollective

_orig_rs = AscendDeterministicCollective.reduce_scatter

def _nan_rs(self, input, *, spec=None, **kwargs):
    out = _orig_rs(self, input, spec=spec, **kwargs)
    if spec is not None and spec.site == "validation.task28.tp_sum":
        out = out.clone()
        out.reshape(-1)[0] = float("nan")
    return out

AscendDeterministicCollective.reduce_scatter = _nan_rs
""",
        encoding="utf-8",
    )

    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = f"{patch_dir}:{REPO_ROOT}"

    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--backend",
            "gloo",
            "--world-size",
            "2",
            "--tp",
            "2",
            "--cp",
            "1",
            "--ep",
            "1",
            "--no-strict",
            "--output-json",
            str(report_json),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 1, (
        f"expected non-zero exit on NaN under --no-strict!\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )

    raw_json_text = report_json.read_text(encoding="utf-8")
    assert "Infinity" not in raw_json_text
    assert "NaN" not in raw_json_text
    data = json.loads(raw_json_text)
    # Strict RFC 8259 JSON round-trip with allow_nan=False must succeed.
    json.dumps(data, allow_nan=False)

    assert data["strict"] is False
    assert data["summary"]["overall_passed"] is False
    assert data["summary"]["validated_count"] == 0
    assert data["summary"]["failed_count"] == 1

    failed_cfg = data["failed_configurations"][0]
    assert failed_cfg["total_bit_mismatches"] > 0
    assert failed_cfg["max_abs_diff"] is None
    assert failed_cfg["has_unexpected_nonfinite"] is True
    assert failed_cfg["total_nonfinite_count"] >= 2
    for rank_rec in failed_cfg["rank_records"]:
        tp_case = next(c for c in rank_rec["cases"] if c["case_name"] == "tp_collectives")
        assert tp_case["status"] == "failed"
        assert tp_case["accuracy"]["accuracy_passed"] is False
        assert tp_case["accuracy"]["has_unexpected_nonfinite"] is True
        assert tp_case["accuracy"]["nonfinite_count"] >= 1
        assert tp_case["accuracy"]["bit_mismatches"] >= 1
        assert tp_case["accuracy"]["max_abs_diff"] is None
        assert tp_case["accuracy"]["max_abs_diff_nonfinite"] is True
        assert "non-finite" in (tp_case["error"] or "")


@pytest.mark.ws2
@pytest.mark.parametrize("poison_target", ("out", "lse"))
def test_cp2_repeated_merge_nan_injection_fails_under_no_strict(
    tmp_path: Path,
    poison_target: str,
) -> None:
    """P1 regression: NaN in SECOND merge_cp_attention_partials out/lse fails under --no-strict."""
    report_json = tmp_path / f"cp2_repeat_{poison_target}_nan.json"
    patch_dir = tmp_path / f"cp_repeat_patch_{poison_target}"
    patch_dir.mkdir()
    (patch_dir / "sitecustomize.py").write_text(
        f"""
from rl_engine.distributed.transports.hccl import AscendDeterministicCollective

_orig_merge = AscendDeterministicCollective.merge_cp_attention_partials
_call_count = 0

def _poisoned_second_cp_merge(self, local_out, local_lse, global_block_index, *, spec=None, **kw):
    global _call_count
    out, lse = _orig_merge(self, local_out, local_lse, global_block_index, spec=spec, **kw)
    if spec is not None and spec.site == "validation.task28.cp_merge":
        _call_count += 1
        if _call_count == 2:
            if {poison_target!r} == "out":
                out = out.clone()
                out.reshape(-1)[1] = float("nan")
            else:
                lse = lse.clone()
                lse.reshape(-1)[1] = float("nan")
    return out, lse

AscendDeterministicCollective.merge_cp_attention_partials = _poisoned_second_cp_merge
""",
        encoding="utf-8",
    )

    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = f"{patch_dir}:{REPO_ROOT}"

    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--backend",
            "gloo",
            "--world-size",
            "2",
            "--tp",
            "1",
            "--cp",
            "2",
            "--ep",
            "1",
            "--no-strict",
            "--output-json",
            str(report_json),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 1, (
        f"expected non-zero exit on repeated CP {poison_target} NaN under --no-strict!\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )

    raw_json_text = report_json.read_text(encoding="utf-8")
    assert "Infinity" not in raw_json_text
    assert "NaN" not in raw_json_text
    data = json.loads(raw_json_text)
    json.dumps(data, allow_nan=False)

    assert data["summary"]["overall_passed"] is False
    assert data["summary"]["validated_count"] == 0
    assert data["summary"]["failed_count"] == 1
    failed_cfg = data["failed_configurations"][0]
    assert failed_cfg["has_unexpected_nonfinite"] is True
    assert failed_cfg["total_nonfinite_count"] >= 2
    for rank_rec in failed_cfg["rank_records"]:
        cp_case = next(c for c in rank_rec["cases"] if c["case_name"] == "cp_attention_merge")
        assert cp_case["status"] == "failed"
        assert cp_case["accuracy"]["accuracy_passed"] is False
        assert cp_case["accuracy"]["has_unexpected_nonfinite"] is True
        assert cp_case["accuracy"]["nonfinite_count"] >= 1
        assert cp_case["accuracy"]["max_abs_diff"] is None
        assert "non-finite" in (cp_case["error"] or "")


@pytest.mark.unit
def test_report_evidence_completeness_and_tampering_rejection() -> None:
    """P2 #2 regression: reproduce all four report-tampering counterexamples."""
    topo = AscendTopologySpec(
        num_nodes=1,
        devices_per_node=4,
        world_size=4,
        tp_size=2,
        cp_size=1,
        ep_size=2,
        backend="gloo",
        transport_mode="all_to_all",
        dtype="bf16",
        execution_scope=ExecutionScope.SINGLE_NODE_SIMULATED,
    )

    # Baseline valid report passes.
    base_recs = _make_synthetic_rank_records(topo)
    base_rep = aggregate_rank_records(topo, base_recs)
    assert base_rep.passed, f"baseline failed: {base_rep.aggregation_errors}"

    # (a) Replace ONLY rank 0's combined_tp_all_reduce output SHA with "a" * 64 -> FAILS.
    recs_a = list(_make_synthetic_rank_records(topo))
    r0_cases_a: list[RankCaseRecord] = []
    for c in recs_a[0].cases:
        if c.case_name == "combined_tp_cp_ep_pipeline":
            new_outs = tuple(
                replace(td, sha256_raw_bytes="a" * 64)
                if td.name == "combined_tp_all_reduce"
                else td
                for td in c.output_tensors
            )
            c = replace(c, output_tensors=new_outs)
        r0_cases_a.append(c)
    recs_a[0] = replace(recs_a[0], cases=tuple(r0_cases_a))
    rep_a = aggregate_rank_records(topo, recs_a)
    assert not rep_a.passed
    assert any("disagrees with collective_digest_checks" in err for err in rep_a.aggregation_errors)
    assert any(
        "cross-rank bit digest divergence" in err and "combined_tp_all_reduce" in err
        for err in rep_a.aggregation_errors
    )

    # (b) Delete collective_digest_checks -> FAILS.
    recs_b = [
        replace(
            rec,
            cases=tuple(replace(c, collective_digest_checks={}) for c in rec.cases),
        )
        for rec in _make_synthetic_rank_records(topo)
    ]
    rep_b = aggregate_rank_records(topo, recs_b)
    assert not rep_b.passed
    assert any(
        "missing required collective_digest_checks key" in err
        for err in rep_b.aggregation_errors
    )

    # (c) Truncate each workload case's inputs/outputs to keep ONLY the first digest -> FAILS.
    recs_c = [
        replace(
            rec,
            cases=tuple(
                replace(
                    c,
                    input_tensors=c.input_tensors[:1],
                    output_tensors=c.output_tensors[:1],
                )
                for c in rec.cases
            ),
        )
        for rec in _make_synthetic_rank_records(topo)
    ]
    rep_c = aggregate_rank_records(topo, recs_c)
    assert not rep_c.passed
    assert any("missing required input tensor digests" in err for err in rep_c.aggregation_errors)
    assert any("missing required output tensor digests" in err for err in rep_c.aggregation_errors)

    # (d1) Modify moe_balanced's max_abs_diff to 999 (even keeping accuracy_passed=True) -> FAILS.
    recs_d = list(_make_synthetic_rank_records(topo))
    r0_cases_d = tuple(
        replace(c, accuracy=replace(c.accuracy, max_abs_diff=999.0))
        if c.case_name == "moe_balanced"
        else c
        for c in recs_d[0].cases
    )
    recs_d[0] = replace(recs_d[0], cases=r0_cases_d)
    rep_d = aggregate_rank_records(topo, recs_d)
    assert not rep_d.passed
    assert any("999.0" in err for err in rep_d.aggregation_errors)

    # (d2) Even under non-strict with bit_mismatches=1 and matching rel_diff, max_abs=999 FAILS.
    recs_d2 = list(_make_synthetic_rank_records(topo))
    r0_cases_d2 = tuple(
        replace(
            c,
            accuracy=replace(
                c.accuracy,
                max_abs_diff=999.0,
                max_rel_diff=99.0,
                bit_mismatches=1,
                accuracy_passed=True,
                accuracy_atol=1e-2,
            ),
        )
        if c.case_name == "moe_balanced"
        else c
        for c in recs_d2[0].cases
    )
    recs_d2[0] = replace(recs_d2[0], cases=r0_cases_d2)
    rep_d2 = aggregate_rank_records(replace(topo, strict=False), recs_d2, strict=False)
    assert not rep_d2.passed
    assert any("exceeds accuracy bound" in err for err in rep_d2.aggregation_errors)

    # (d3) Tampering summary max_abs_diff vs detail records on a passed report fails __post_init__.
    with pytest.raises(TopologyValidationError, match="summary max_abs_diff"):
        replace(base_rep, max_abs_diff=999.0)


@pytest.mark.unit
def test_report_reconstruction_tampering_rank_truncation_and_negative_metrics() -> None:
    """P2 #3 regression: dataclasses.replace tampering on passing TP2 config must fail closed."""
    tp2 = AscendTopologySpec(
        num_nodes=1,
        devices_per_node=2,
        world_size=2,
        tp_size=2,
        cp_size=1,
        ep_size=1,
        backend="gloo",
        transport_mode="all_to_all",
        dtype="bf16",
        execution_scope=ExecutionScope.SINGLE_NODE_SIMULATED,
    )
    recs = _make_synthetic_rank_records(tp2)
    cfg = aggregate_rank_records(tp2, recs)
    assert cfg.passed

    # (a) Truncating rank_records to 1 entry instead of world_size=2 fails closed.
    with pytest.raises(TopologyValidationError, match="len\\(rank_records\\)"):
        replace(cfg, rank_records=cfg.rank_records[:1])

    # (b) Setting max_rank_wall_time_ms=-1 fails closed.
    with pytest.raises(TopologyValidationError, match="max_rank_wall_time_ms"):
        replace(cfg, max_rank_wall_time_ms=-1.0)

    # (c) Setting max_collective_workspace_bytes=-1 fails closed.
    with pytest.raises(TopologyValidationError, match="max_collective_workspace_bytes"):
        replace(cfg, max_collective_workspace_bytes=-1)

    # Negative per-rank wall time or negative workspace bytes also fail aggregate_rank_records.
    neg_wt_recs = [replace(recs[0], rank_wall_time_ms=-5.0), recs[1]]
    neg_wt_rep = aggregate_rank_records(tp2, neg_wt_recs)
    assert not neg_wt_rep.passed
    assert any("rank_wall_time_ms" in err for err in neg_wt_rep.aggregation_errors)

    bad_tp_case = replace(
        recs[0].cases[5],
        memory=replace(recs[0].cases[5].memory, collective_max_workspace_bytes=-1),
    )
    neg_ws_recs = [
        replace(recs[0], cases=(*recs[0].cases[:5], bad_tp_case, *recs[0].cases[6:])),
        recs[1],
    ]
    neg_ws_rep = aggregate_rank_records(tp2, neg_ws_recs)
    assert not neg_ws_rep.passed
    assert any("collective_max_workspace_bytes" in err for err in neg_ws_rep.aggregation_errors)


@pytest.mark.unit
def test_multi_node_npu_classification_consistent_with_single_node_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-node NPU specs must be classified skipped by local runner, not crash it."""
    import rl_engine.validation.distributed.ascend_runner as ascend_runner

    mn_spec = AscendTopologySpec(
        num_nodes=2,
        devices_per_node=8,
        world_size=16,
        tp_size=2,
        cp_size=2,
        ep_size=4,
        backend="hccl",
        transport_mode="all_to_all",
        dtype="bf16",
        execution_scope=ExecutionScope.MULTI_NODE_NPU,
        num_experts=16,
    )

    # (a) Gloo host -> skipped_hardware_unavailable.
    gloo_res = ascend_runner._classify_unexecutable_reason(
        mn_spec,
        requested_backend="gloo",
        available_world_size=16,
        available_num_nodes=1,
        available_npus=0,
    )
    assert gloo_res is not None
    assert gloo_res[0] is ValidationStatus.SKIPPED_HARDWARE_UNAVAILABLE
    assert "not available on local gloo host" in gloo_res[1]

    # (b) HCCL with insufficient nodes -> skipped_hardware_unavailable.
    one_node_res = ascend_runner._classify_unexecutable_reason(
        mn_spec,
        requested_backend="hccl",
        available_world_size=16,
        available_num_nodes=1,
        available_npus=16,
    )
    assert one_node_res is not None
    assert one_node_res[0] is ValidationStatus.SKIPPED_HARDWARE_UNAVAILABLE
    assert "not available on local hccl host" in one_node_res[1]

    # (c) HCCL with num_nodes>=2 and npus>=16 STILL cannot use local single-node spawner.
    local_runner_res = ascend_runner._classify_unexecutable_reason(
        mn_spec,
        requested_backend="hccl",
        available_world_size=16,
        available_num_nodes=2,
        available_npus=16,
    )
    assert local_runner_res is not None
    assert local_runner_res[0] is ValidationStatus.SKIPPED_HARDWARE_UNAVAILABLE
    assert "local single-node runner" in local_runner_res[1]
    assert "run_in_initialized_process_group" in local_runner_res[1]

    # (d) run_ascend_topology_validation records it cleanly as skipped even if 16 NPUs exist.
    monkeypatch.setattr(ascend_runner, "_npu_device_count", lambda: 16)
    report = run_ascend_topology_validation(
        [mn_spec],
        requested_backend="hccl",
        requested_world_size=16,
        available_num_nodes=2,
    )
    assert not report.overall_passed
    assert len(report.validated_configurations) == 0
    assert len(report.failed_configurations) == 0
    assert len(report.unvalidated_or_skipped_configurations) == 1
    skipped = report.unvalidated_or_skipped_configurations[0]
    assert skipped.status is ValidationStatus.SKIPPED_HARDWARE_UNAVAILABLE
    assert "local single-node runner" in skipped.reason
    assert "run_in_initialized_process_group" in skipped.reason
    with pytest.raises(TopologyValidationError):
        report.assert_certified(mn_spec)

    # (e) Explicitly forcing run_single_topology_validation still fails closed.
    with pytest.raises(TopologyValidationError, match="local single-node processes only"):
        run_single_topology_validation(mn_spec)


@pytest.mark.unit
def test_cli_multi_node_npu_reports_skipped_without_crashing(tmp_path: Path) -> None:
    """CLI multi-node path must emit a clean skipped JSON report instead of crashing."""
    import os

    # Case 1: Simulated 16-NPU host where _npu_device_count() >= world_size and num_nodes=2.
    patch_dir = tmp_path / "npu16_patch"
    patch_dir.mkdir()
    (patch_dir / "sitecustomize.py").write_text(
        "import rl_engine.validation.distributed.ascend_runner as _ar\n"
        "_ar._npu_device_count = lambda: 16\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{patch_dir}{os.pathsep}{REPO_ROOT}"

    out_json_16 = tmp_path / "mn_hccl_16npu.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--backend",
            "hccl",
            "--world-size",
            "16",
            "--num-nodes",
            "2",
            "--tp",
            "2",
            "--cp",
            "2",
            "--ep",
            "4",
            "--output-json",
            str(out_json_16),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 1, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "[ERROR]" not in proc.stderr
    assert "Non-Generalization Notice" in proc.stdout
    data = json.loads(out_json_16.read_text(encoding="utf-8"))
    assert data["summary"]["validated_count"] == 0
    assert data["summary"]["failed_count"] == 0
    assert data["summary"]["unvalidated_or_skipped_count"] == 1
    entry = data["unvalidated_or_skipped_configurations"][0]
    assert entry["status"] == "skipped_hardware_unavailable"
    assert entry["certified"] is False
    assert entry["topology"]["execution_scope"] == "multi_node_npu"
    assert "local single-node runner" in entry["reason"]
    assert "run_in_initialized_process_group" in entry["reason"]

    # Case 2: Unpatched host (0 NPUs) with explicit multi-node CLI args also reports cleanly.
    out_json_0 = tmp_path / "mn_hccl_0npu.json"
    env_plain = dict(os.environ)
    env_plain["PYTHONPATH"] = str(REPO_ROOT)
    proc_plain = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--backend",
            "hccl",
            "--world-size",
            "16",
            "--num-nodes",
            "2",
            "--tp",
            "2",
            "--cp",
            "2",
            "--ep",
            "4",
            "--output-json",
            str(out_json_0),
        ],
        cwd=str(REPO_ROOT),
        env=env_plain,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_plain.returncode == 1, (
        f"stdout:\n{proc_plain.stdout}\nstderr:\n{proc_plain.stderr}"
    )
    assert "[ERROR]" not in proc_plain.stderr
    data_plain = json.loads(out_json_0.read_text(encoding="utf-8"))
    assert data_plain["summary"]["unvalidated_or_skipped_count"] == 1
    entry_plain = data_plain["unvalidated_or_skipped_configurations"][0]
    assert entry_plain["status"] == "skipped_hardware_unavailable"
    assert entry_plain["certified"] is False
