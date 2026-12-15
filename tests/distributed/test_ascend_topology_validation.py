# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Unit, negative-control, multi-rank Gloo, and CLI tests for Task 28 topology validation."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest
import torch

from rl_engine.validation.distributed import (
    MOE_WORKLOAD_CASES,
    REPORT_SCHEMA_VERSION,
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
    default_deferred_extension_stages,
    format_summary_table,
    load_preset_topologies,
    run_ascend_topology_validation,
    run_single_topology_validation,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PRESET_PATH = REPO_ROOT / "configs" / "suites" / "ws2" / "ascend_topology_validation_matrix.json"
CLI_SCRIPT = REPO_ROOT / "scripts" / "verify_ascend_topology_validation.py"


def _make_synthetic_rank_records(
    topology: AscendTopologySpec,
    *,
    case_name: str = "moe_balanced",
    is_empty: bool = False,
    active_tokens: int = 6,
    bit_mismatches: int = 0,
    fallback_detected: bool = False,
    npu_memory_available: bool | None = None,
    npu_peak_memory_bytes: int | None = None,
    tp_digest_per_rank: dict[int, str] | None = None,
) -> list[RankValidationRecord]:
    mesh = build_process_group_mesh(topology)
    is_npu = topology.backend == "hccl"
    resolved_npu_avail = is_npu if npu_memory_available is None else npu_memory_available
    resolved_npu_peak = (
        (1024 if is_npu else None) if npu_peak_memory_bytes is None else npu_peak_memory_bytes
    )

    records: list[RankValidationRecord] = []
    for r in range(topology.world_size):
        mem = mesh.rank_membership(r)
        digest_checks: dict[str, str] = {}
        if tp_digest_per_rank is not None:
            digest_checks["tp:all_reduce"] = tp_digest_per_rank[r]
        case = RankCaseRecord(
            case_name=case_name,
            category="moe_ep",
            status=ValidationStatus.PASSED.value,
            is_empty_edge_case=is_empty,
            active_tokens=active_tokens,
            input_tensors=(
                TensorDigestRecord(
                    "x",
                    (active_tokens, topology.hidden_dim),
                    topology.dtype,
                    active_tokens * topology.hidden_dim,
                    "in_sha",
                ),
            ),
            output_tensors=(
                TensorDigestRecord(
                    "y",
                    (active_tokens, topology.hidden_dim),
                    topology.dtype,
                    active_tokens * topology.hidden_dim,
                    "out_sha",
                ),
            ),
            provenance=ProvenanceRecord(
                operator_ids=("op:test",),
                backend_id="hccl_ep_gloo_all_to_all",
                transport_backend_id="hccl_ep_gloo_all_to_all",
                transport_mode=topology.transport_mode,
                contract_ids=("contract:1",),
                fallback_detected=fallback_detected,
            ),
            accuracy=AccuracyMetricsRecord(
                reference_kind="independent_single_device_moe_forward",
                max_abs_diff=0.0 if bit_mismatches == 0 else 1e-3,
                max_rel_diff=0.0 if bit_mismatches == 0 else 1e-3,
                bit_mismatches=bit_mismatches,
                accuracy_passed=True,
                accuracy_atol=0.0,
                accuracy_rtol=0.0,
            ),
            stage_timings_ms={"total_ms": 1.25},
            memory=MemoryMetricsRecord(
                device_type="npu" if is_npu else "cpu",
                npu_memory_available=resolved_npu_avail,
                npu_peak_memory_bytes=resolved_npu_peak,
                transport_peak_buffer_bytes=256,
            ),
            collective_digest_checks=digest_checks,
        )
        records.append(
            RankValidationRecord(
                global_rank=r,
                hostname="unit-host",
                device="npu:0" if is_npu else "cpu",
                membership=mem,
                cases=(case,),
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
        # world_size != num_nodes * devices_per_node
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
        # tp_size * cp_size > world_size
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
        # ep_size does not divide world_size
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
        # Ambiguous overlap: tp*cp*ep = 8 > 4 and ep=2 is not multiple of tp*cp=4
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
        # Non-power-of-two tp_size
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
        # Scope mismatch: single_node_simulated cannot claim hccl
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
        # Scope mismatch: single_node_npu cannot use gloo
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
        # Scope mismatch: multi_node_npu requires num_nodes >= 2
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
        # num_experts < ep_size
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
        # Invalid transport_mode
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
        # Bool instead of int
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
    # 2D: TP2 x EP2 on 4 ranks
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

    # 2D: TP2 x CP2 on 4 ranks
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

    # 3D multi-node: 2 nodes x 8 NPUs = 16 ranks, TP2 x CP2 x EP4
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
    assert r9.global_rank in r9.tp_group_ranks
    assert r9.global_rank in r9.cp_group_ranks
    assert r9.global_rank in r9.ep_group_ranks

    # Folded EP over TP x CP: 2 nodes x 8 NPUs = 16 ranks, TP2 x CP2 x EP16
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
    assert len(m_fold.tp_groups) == 8
    assert len(m_fold.cp_groups) == 8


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
# 2. Non-Generalization Rule (Fail-Closed Scope Certification)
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
    )
    cfg = aggregate_rank_records(ws2_gloo, _make_synthetic_rank_records(ws2_gloo))
    assert cfg.passed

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

    # Exact match certifies.
    report.assert_certified(ws2_gloo)

    # Different world_size, real NPU/HCCL, multi-node, transport, dtype, or TP/EP MUST NOT certify.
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
        AscendTopologySpec(
            num_nodes=1,
            devices_per_node=2,
            world_size=2,
            tp_size=1,
            cp_size=1,
            ep_size=2,
            backend="gloo",
            transport_mode="p2p",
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
            backend="gloo",
            transport_mode="all_to_all",
            dtype="fp16",
            execution_scope=ExecutionScope.SINGLE_NODE_SIMULATED,
        ),
    ]
    for target in non_certified_targets:
        ok, reasons = report.is_certified(target)
        assert not ok
        assert reasons
        with pytest.raises(TopologyValidationError, match="NOT certified"):
            report.assert_certified(target)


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
# 3. All-Rank Aggregation & Fail-Closed Negative Controls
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

    # Missing rank 3
    missing_report = aggregate_rank_records(topo, records[:3])
    assert not missing_report.passed
    assert not missing_report.all_ranks_recorded
    assert missing_report.missing_ranks == (3,)
    assert any("missing rank" in err for err in missing_report.aggregation_errors)

    # Duplicate rank 0 (even with 4 entries total, rank 3 is missing)
    dup_report = aggregate_rank_records(topo, [records[0], records[0], records[1], records[2]])
    assert not dup_report.passed
    assert not dup_report.all_ranks_recorded
    assert any("duplicate rank" in err for err in dup_report.aggregation_errors)

    # Placing a failed/incomplete report in validated_configurations is rejected fail-closed.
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

    # 1. Bit mismatch in strict mode
    bit_recs = _make_synthetic_rank_records(topo, bit_mismatches=1)
    bit_rep = aggregate_rank_records(topo, bit_recs, strict=True)
    assert not bit_rep.passed
    assert bit_rep.total_bit_mismatches == 4
    assert any("raw bit mismatches" in err for err in bit_rep.aggregation_errors)

    # 2. Unexpected fallback in strict mode
    fb_recs = _make_synthetic_rank_records(topo, fallback_detected=True)
    fb_rep = aggregate_rank_records(topo, fb_recs, strict=True)
    assert not fb_rep.passed
    assert fb_rep.unexpected_fallback_count == 4
    assert any("unexpected fallback" in err for err in fb_rep.aggregation_errors)

    # 3. Cross-rank TP digest divergence within TP group (0, 1)
    div_recs = _make_synthetic_rank_records(
        topo,
        tp_digest_per_rank={0: "aaa", 1: "bbb", 2: "ccc", 3: "ccc"},
    )
    div_rep = aggregate_rank_records(topo, div_recs, strict=True)
    assert not div_rep.passed
    assert any("cross-rank bit digest divergence" in err for err in div_rep.aggregation_errors)

    # 4. Misreported NPU memory on CPU/Gloo
    mem_recs = _make_synthetic_rank_records(
        topo, npu_memory_available=True, npu_peak_memory_bytes=4096
    )
    mem_rep = aggregate_rank_records(topo, mem_recs, strict=True)
    assert not mem_rep.passed
    assert any("misreported NPU memory" in err for err in mem_rep.aggregation_errors)

    # 5. Empty-only cases cannot pass active-token validation
    empty_recs = _make_synthetic_rank_records(
        topo, case_name="moe_all_empty", is_empty=True, active_tokens=0
    )
    empty_rep = aggregate_rank_records(topo, empty_recs, strict=True)
    assert not empty_rep.passed
    assert any("zero non-empty active-token" in err for err in empty_rep.aggregation_errors)

    # 6. Membership mismatch fails closed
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

    # Unimplemented stage can never falsely claim 'passed'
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

    # Plugging an implemented failing Task 26 stage causes aggregation to fail closed.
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
def test_moe_workload_generators_cover_all_routing_edge_cases() -> None:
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
        if case_name == "moe_severe_skew":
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
# 4. Real Multi-Rank Gloo Execution (world_size=2 and world_size=4)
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

    expected_cases = (
        *MOE_WORKLOAD_CASES,
        "tp_collectives",
        "cp_attention_merge",
        "combined_tp_cp_ep_pipeline",
    )
    for rec in cfg.rank_records:
        assert tuple(c.case_name for c in rec.cases) == expected_cases
        for c in rec.cases:
            assert c.accuracy.bit_mismatches == 0
            assert not c.memory.npu_memory_available
            assert c.memory.npu_peak_memory_bytes is None

    # Confirm severe skew routed all tokens to rank 0 and empty_rank had rank 1 emitting 0.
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
def test_gloo_world_size_4_combined_topologies(
    tp_size: int,
    cp_size: int,
    ep_size: int,
    transport_mode: str,
) -> None:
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
    assert all(
        st.status is ValidationStatus.DEFERRED_TO_TASK26_27 for st in cfg.extension_stages
    )


# ---------------------------------------------------------------------------
# 5. CLI End-to-End Smoke Check
# ---------------------------------------------------------------------------


@pytest.mark.ws2
def test_cli_end_to_end_explicit_and_matrix_json_reports(tmp_path: Path) -> None:
    # Explicit TP2 x EP2 on world_size=4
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
        check=False,
    )
    assert proc_m.returncode == 0, f"stdout:\n{proc_m.stdout}\nstderr:\n{proc_m.stderr}"
    mdata = json.loads(matrix_json.read_text(encoding="utf-8"))
    assert mdata["summary"]["validated_count"] == 3  # ws=2: TP2, CP2, EP2
    assert mdata["summary"]["failed_count"] == 0
    assert mdata["summary"]["unvalidated_or_skipped_count"] > 0
    for skipped in mdata["unvalidated_or_skipped_configurations"]:
        assert skipped["certified"] is False
        assert skipped["status"] in ("not_run", "skipped_hardware_unavailable")
    # Also verify format_summary_table round-trip on a non-trivial report.
    summary_text = format_summary_table(
        run_ascend_topology_validation(
            build_progression_matrix(backend="gloo")[:2],
            requested_backend="gloo",
            requested_world_size=2,
        )
    )
    assert "Non-Generalization Notice" in summary_text
