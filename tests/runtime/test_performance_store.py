# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for runtime performance records and storage."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from benchmarks.common.profiler import PerformanceProfiler
from rl_engine.runtime import semantic_registry
from rl_engine.runtime.performance import (
    DeviceSoftwareIdentity,
    EndToEndPerformanceRecord,
    ExecutionPhase,
    MeasurementScope,
    OperatorPerformanceRecord,
    OperatorWorkloadKey,
    PerformanceStore,
    PerformanceStoreError,
)


def _workload(
    *,
    phase: ExecutionPhase = ExecutionPhase.PREFILL,
    device_type: str = "npu",
) -> OperatorWorkloadKey:
    return OperatorWorkloadKey(
        semantic_op="det_gemm",
        phase=phase,
        device_type=device_type,
        device_model="Ascend910B",
        software_version="CANN-8.0",
        dtype="bfloat16",
        layout="row_major",
        shape=(128, 4096),
        numerical_contract_id="contract.gemm.strict.v1",
        topology={"tp": 2, "cp": 1},
    )


def _op_record(
    workload: OperatorWorkloadKey, *, kernel_ms: float = 1.5, workspace: int = 1024
) -> OperatorPerformanceRecord:
    return OperatorPerformanceRecord(
        workload=workload,
        backend_id="ascend_cube_v1",
        descriptor_fingerprint="desc_fp_1",
        implementation_fingerprint="impl_fp_1",
        warmup_iterations=5,
        measured_iterations=20,
        synchronized=True,
        kernel_latency_ms=kernel_ms,
        peak_workspace_bytes=workspace,
        peak_allocated_bytes=workspace * 2,
    )


def _e2e_record(**overrides) -> EndToEndPerformanceRecord:
    kwargs = dict(
        workload_id="qwen3_6_moe_tp2",
        model_id="Qwen3.6-35B-A3B",
        phase=ExecutionPhase.TRAIN,
        device=DeviceSoftwareIdentity("npu", "Ascend910B", "CANN-8.0"),
        plan_fingerprint="plan_fp_1",
        warmup_steps=2,
        measured_steps=10,
        step_latency_ms=420.5,
        peak_allocated_bytes=32 * 1024**3,
        peak_reserved_bytes=36 * 1024**3,
        topology={"tp": 2, "ep": 4},
    )
    kwargs.update(overrides)
    return EndToEndPerformanceRecord(**kwargs)


def test_workload_identity_matches_registry():
    requirements = semantic_registry.OperatorRequirements(device="cuda:0", dtype="torch.bfloat16")
    workload = replace(_workload(device_type="gpu"), dtype="bf16")
    assert workload.device_type == requirements.device == "cuda"
    assert workload.dtype == requirements.dtype == "bfloat16"
    assert workload.key_fingerprint == semantic_registry.canonical_fingerprint(workload.to_dict())


def test_operator_record_totals_and_validation():
    wl = _workload()
    rec = replace(_op_record(wl, kernel_ms=2.0, workspace=4096), elapsed_latency_ms=5.0)
    assert rec.scope is MeasurementScope.OPERATOR
    assert pytest.approx(rec.total_latency_ms) == 2.0
    assert pytest.approx(rec.elapsed_latency_ms) == 5.0

    for invalid in (-1.0, float("nan"), float("inf"), False):
        with pytest.raises(ValueError, match="kernel_latency_ms"):
            replace(rec, kernel_latency_ms=invalid)
    with pytest.raises(ValueError, match="synchronized"):
        OperatorPerformanceRecord.from_dict({**rec.to_dict(), "synchronized": "false"})

    # Workspace greater than PyTorch allocator peak is allowed (e.g., external/C++ pool).
    large_ws = replace(rec, peak_workspace_bytes=8192, peak_allocated_bytes=1024)
    assert large_ws.peak_workspace_bytes == 8192
    assert large_ws.peak_allocated_bytes == 1024

    with pytest.raises(ValueError, match="synchronized"):
        OperatorPerformanceRecord(
            workload=wl,
            backend_id="ascend_cube_v1",
            descriptor_fingerprint="d1",
            implementation_fingerprint="i1",
            warmup_iterations=5,
            measured_iterations=10,
            synchronized=False,
            kernel_latency_ms=1.0,
        )


def test_store_separates_operator_and_e2e_records_and_roundtrips_json(tmp_path: Path):
    wl = _workload()
    op_rec = _op_record(wl)
    e2e_rec = _e2e_record()

    updated = replace(e2e_rec, device=replace(e2e_rec.device, software_version="CANN-8.1"))
    store = PerformanceStore(operator_records=[op_rec], e2e_records=[e2e_rec, updated])
    path = store.save_json(tmp_path / "perf.json")
    reloaded = PerformanceStore.load_json(path)

    assert reloaded.operator_records() == (op_rec,)
    assert {record.device.software_version for record in reloaded.e2e_records()} == {
        "CANN-8.0",
        "CANN-8.1",
    }
    assert reloaded.lookup_operator_record(wl, backend_id="ascend_cube_v1") == op_rec
    assert (
        reloaded.lookup_operator_record(
            wl, backend_id="ascend_cube_v1", descriptor_fingerprint="stale"
        )
        is None
    )

    with pytest.raises(PerformanceStoreError, match="already exists"):
        store.add_operator_record(_op_record(wl, kernel_ms=3.0))


@pytest.mark.parametrize("topology", [{"ranks": {2, 10}}, {"mesh": {"ranks": frozenset({2, 10})}}])
def test_set_topology_survives_json_roundtrip(tmp_path: Path, topology):
    op = _op_record(replace(_workload(), topology=topology))
    e2e = _e2e_record(topology=topology)
    store = PerformanceStore(operator_records=[op], e2e_records=[e2e])
    loaded = PerformanceStore.load_json(store.save_json(tmp_path / "perf.json"))

    (loaded_op,) = loaded.operator_records(op.workload)
    (loaded_e2e,) = loaded.e2e_records(e2e.workload_id)
    assert loaded_op == op
    assert loaded_e2e == e2e

    store.add_operator_record(loaded_op)
    store.add_e2e_record(loaded_e2e)
    assert store.operator_records() == (op,)
    assert store.e2e_records() == (e2e,)


def test_lookup_operator_record_rejects_ambiguous_partial_key():
    wl = _workload()
    rec1 = _op_record(wl, kernel_ms=1.5)
    rec2 = replace(rec1, implementation_fingerprint="impl_fp_2", kernel_latency_ms=0.8)
    rec3 = replace(rec1, factory_options_fingerprint="opts_fp_2", kernel_latency_ms=0.6)
    store = PerformanceStore(operator_records=[rec1, rec2, rec3])

    with pytest.raises(PerformanceStoreError, match="ambiguous"):
        store.lookup_operator_record(wl, backend_id="ascend_cube_v1")

    with pytest.raises(PerformanceStoreError, match="ambiguous"):
        store.lookup_operator_record(
            wl,
            backend_id="ascend_cube_v1",
            descriptor_fingerprint="desc_fp_1",
            implementation_fingerprint="impl_fp_1",
        )

    assert (
        store.lookup_operator_record(
            wl,
            backend_id="ascend_cube_v1",
            descriptor_fingerprint="desc_fp_1",
            implementation_fingerprint="impl_fp_2",
        )
        == rec2
    )
    assert (
        store.lookup_operator_record(
            wl,
            backend_id="ascend_cube_v1",
            descriptor_fingerprint="desc_fp_1",
            implementation_fingerprint="impl_fp_1",
            factory_options_fingerprint="opts_fp_2",
        )
        == rec3
    )


def test_schema_versions_and_validation_constraints():
    wl = _workload()
    with pytest.raises(ValueError, match="must not be empty"):
        replace(wl, device_model="")

    with pytest.raises(ValueError, match="non-empty tuple of non-negative ints"):
        replace(wl, shape=(-0.5, 4096))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="must be ints >= 1"):
        replace(_op_record(wl), measured_iterations=1.5)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="must not be empty"):
        replace(_op_record(wl), backend_id="")

    with pytest.raises(ValueError, match="must not be empty"):
        _e2e_record(workload_id="")

    with pytest.raises(ValueError, match="unsupported operator performance record version"):
        replace(_op_record(wl), schema_version="rlkernel.runtime.performance.operator_record.v1")

    with pytest.raises(ValueError, match="unsupported end-to-end performance record version"):
        _e2e_record(schema_version="rlkernel.runtime.performance.e2e_record.v0")

    with pytest.raises(ValueError, match="step_latency_ms"):
        _e2e_record(step_latency_ms=float("nan"))

    with pytest.raises(ValueError, match="peak_allocated_bytes"):
        _e2e_record(peak_allocated_bytes=float("nan"))  # type: ignore[arg-type]


@pytest.fixture
def prov() -> semantic_registry.OperatorInstanceProvenance:
    return semantic_registry.OperatorInstanceProvenance(
        semantic_op="det_gemm",
        backend_id="vendor_v1",
        target="rollout",
        factory_reference="mod.Factory",
        concrete_implementation="mod.Impl",
        descriptor_fingerprint="d_fp",
        implementation_fingerprint="i_fp",
        instance_fingerprint="inst_fp",
        factory_options_fingerprint="opts_fp_1",
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_profiler_reports_device_synchronization(device, prov):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    profiler = PerformanceProfiler(device=torch.device(device), warmup=1, repeat=2)
    x = torch.ones(32, 32, device=device, dtype=torch.float32)
    workload = replace(
        _workload(device_type=device),
        device_model=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        software_version=torch.__version__,
        dtype="float32",
        shape=tuple(x.shape),
        topology={},
    )
    record = profiler.measure_operator_record(lambda: x @ x, workload=workload, provenance=prov)
    assert record.synchronized is (device == "cuda")
    assert OperatorPerformanceRecord.from_dict(record.to_dict()) == record


@pytest.mark.parametrize("event_ms", [0.42, 0.0])
def test_profiler_npu_uses_events_and_accelerator_memory(monkeypatch, prov, event_ms):
    class FakeEvent:
        def __init__(self, enable_timing: bool = False):
            assert enable_timing is True
            self.recorded = False
            self.synced = False

        def record(self):
            self.recorded = True

        def synchronize(self):
            self.synced = True

        def elapsed_time(self, other: FakeEvent) -> float:
            assert self.recorded and other.recorded and other.synced
            return event_ms

    fake_mod = ModuleType("npu")
    fake_mod.Event = FakeEvent
    fake_mod.is_available = lambda: True
    fake_mod.synchronize = lambda device=None: None
    fake_mod.reset_peak_memory_stats = lambda device=None: None
    fake_mod.max_memory_allocated = lambda device=None: 2048

    monkeypatch.setitem(sys.modules, "torch_npu", fake_mod)
    monkeypatch.setattr(torch, "npu", fake_mod, raising=False)

    profiler = PerformanceProfiler(device=torch.device("cpu"), warmup=1, repeat=2)
    profiler.device = SimpleNamespace(type="npu", index=0)

    wl = _workload(phase=ExecutionPhase.DECODE, device_type="npu")
    rec = profiler.measure_operator_record(
        lambda: None,
        workload=wl,
        provenance=prov,
        peak_workspace_bytes=4096,
    )
    assert rec.warmup_iterations == 1
    assert rec.measured_iterations == 2
    assert rec.factory_options_fingerprint == "opts_fp_1"
    assert rec.synchronized is True
    assert rec.kernel_latency_ms == pytest.approx(event_ms)
    assert rec.total_latency_ms == (event_ms or rec.elapsed_latency_ms)
    assert OperatorPerformanceRecord.from_dict(rec.to_dict()) == rec
    assert rec.elapsed_latency_ms is not None and rec.elapsed_latency_ms > 0
    assert rec.peak_allocated_bytes == 2048
    assert rec.peak_workspace_bytes == 4096

    # PREFILL is valid under both "rollout" and "training" provenance targets.
    prefill_wl = _workload(phase=ExecutionPhase.PREFILL, device_type="npu")
    train_prov = replace(prov, target="training")
    assert (
        profiler.measure_operator_record(
            lambda: None, workload=prefill_wl, provenance=train_prov
        ).workload.phase
        is ExecutionPhase.PREFILL
    )

    with pytest.raises(ValueError, match="must agree"):
        profiler.measure_operator_record(lambda: None, workload=wl, provenance=train_prov)

    with pytest.raises(ValueError, match="must agree"):
        profiler.measure_operator_record(
            lambda: None,
            workload=_workload(phase=ExecutionPhase.DECODE, device_type="cpu"),
            provenance=prov,
        )


def test_profiler_npu_unmounted_fails_closed_on_timing(monkeypatch):
    monkeypatch.delattr(torch, "npu", raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", None)

    profiler = PerformanceProfiler(device=torch.device("cpu"), warmup=1, repeat=1)
    profiler.device = SimpleNamespace(type="npu", index=0)

    profiler._sync()
    profiler._reset_memory()
    assert profiler._peak_memory_bytes() is None

    with pytest.raises(ValueError, match="device timing events are required"):
        profiler._time_kernel(lambda: None)
