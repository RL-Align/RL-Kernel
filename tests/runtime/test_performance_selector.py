# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for constraint-aware operator selector."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Sequence

import pytest
import torch

from benchmarks.common.profiler import PerformanceProfiler
from rl_engine.reference.definitions import selected_logprobs_reference
from rl_engine.reference.logprob.logp import NativeLogpOp
from rl_engine.runtime.performance import (
    ExecutionPhase,
    OperatorPerformanceRecord,
    OperatorWorkloadKey,
    PerformanceStore,
)
from rl_engine.runtime.selector import (
    OperatorSelectionError,
    OperatorSelector,
    SelectionDecision,
    SelectionObjective,
    SelectionPolicy,
    SelectionStatus,
)
from rl_engine.runtime.semantic_registry import (
    OperatorBackendDescriptor,
    OperatorFallbackPolicy,
    OperatorLifecycle,
    OperatorRequirements,
    OperatorResolutionPolicy,
    SemanticOperatorCatalog,
)


def _workload(phase: ExecutionPhase = ExecutionPhase.PREFILL) -> OperatorWorkloadKey:
    return OperatorWorkloadKey(
        semantic_op="det_gemm",
        phase=phase,
        device_type="npu",
        device_model="Ascend910B",
        software_version="CANN-8.0",
        dtype="bfloat16",
        layout="row_major",
        shape=(128, 4096),
        numerical_contract_id="contract.gemm.strict.v1",
        topology={"tp": 2, "cp": 1},
    )


def _descriptor(
    backend_id: str,
    *,
    contract_id: str = "contract.gemm.strict.v1",
    workspace_bytes: int | None = 1024,
    extra_dimensions: dict[str, Any] | None = None,
) -> OperatorBackendDescriptor:
    return OperatorBackendDescriptor(
        semantic_op="det_gemm",
        backend_id=backend_id,
        supported_targets=frozenset({"training", "rollout"}),
        supported_devices=frozenset({"npu"}),
        supported_dtypes=frozenset({"bfloat16"}),
        supported_topologies={
            "training": {"tp": (1, 2, 4), "cp": (1, 2)},
            "rollout": {"tp": (1, 2, 4), "cp": (1,)},
        },
        determinism_or_alignment_properties={
            "deterministic": True,
            "numerical_contract_id": contract_id,
            "workspace_bytes": workspace_bytes,
            "validated_workloads": {
                "npu": {
                    "phases": ("train", "prefill"),
                    "layouts": ("row_major",),
                    "shapes": ((64, 4096), (128, 4096)),
                    **(extra_dimensions or {}),
                }
            },
        },
        lifecycle=OperatorLifecycle.REQUEST,
        implementation_class_or_factory=lambda: object(),
        fallback_policy=OperatorFallbackPolicy.ERROR,
        version_or_build_fingerprint="v1",
    )


def _reqs() -> OperatorRequirements:
    return OperatorRequirements(
        device="npu",
        dtype="bfloat16",
        topology={"tp": 2, "cp": 1},
        alignment_properties={
            "deterministic": True,
            "numerical_contract_id": "contract.gemm.strict.v1",
        },
    )


def _rec(
    wl: OperatorWorkloadKey,
    desc: OperatorBackendDescriptor,
    *,
    kernel_ms: float,
    workspace: int | None = 1024,
    options_fp: str = "",
) -> OperatorPerformanceRecord:
    return OperatorPerformanceRecord(
        workload=wl,
        backend_id=desc.backend_id,
        descriptor_fingerprint=desc.descriptor_fingerprint,
        implementation_fingerprint="impl_v1",
        warmup_iterations=5,
        measured_iterations=10,
        synchronized=True,
        kernel_latency_ms=kernel_ms,
        peak_workspace_bytes=workspace,
        peak_allocated_bytes=4096 if workspace is None else workspace,
        factory_options_fingerprint=options_fp,
    )


def _policy(workload: OperatorWorkloadKey, **overrides: Any) -> SelectionPolicy:
    """Build a policy from the workload phase; each test overrides only what it asserts on."""
    return SelectionPolicy(**{"phase": workload.phase, **overrides})


def _select(
    selector: OperatorSelector,
    workload: OperatorWorkloadKey,
    *,
    candidate_backends: Sequence[str] | None = None,
    **policy_overrides: Any,
) -> SelectionDecision:
    return selector.select(
        workload=workload,
        requirements=_reqs(),
        policy=_policy(workload, **policy_overrides),
        candidate_backends=candidate_backends,
    )


def test_selects_by_objective_within_memory_budget():
    wl = _workload(ExecutionPhase.TRAIN)
    d_base = _descriptor("ascend_base", workspace_bytes=1024)
    d_fast = _descriptor("ascend_fast", workspace_bytes=4096)
    d_oom = _descriptor("ascend_oom", workspace_bytes=65536)

    catalog = SemanticOperatorCatalog([d_base, d_fast, d_oom])
    store = PerformanceStore(
        operator_records=[
            _rec(wl, d_base, kernel_ms=3.0, workspace=1024),
            _rec(wl, d_fast, kernel_ms=1.2, workspace=4096),
            _rec(wl, d_oom, kernel_ms=0.5, workspace=65536),
        ]
    )
    selector = OperatorSelector(catalog, store)
    fingerprints = {desc.backend_id: "impl_v1" for desc in (d_base, d_fast, d_oom)}

    by_lat = _select(
        selector,
        wl,
        objective=SelectionObjective.MIN_LATENCY,
        max_workspace_bytes=8192,
        implementation_fingerprints=fingerprints,
    )
    assert by_lat.selected_backend_id == "ascend_fast"
    assert by_lat.status is SelectionStatus.TUNED
    assert by_lat.reason == "selected by min_latency"
    assert by_lat.rejected_candidates[0].stage == "memory_budget"

    by_mem = _select(
        selector,
        wl,
        objective=SelectionObjective.MIN_WORKSPACE,
        max_workspace_bytes=8192,
        implementation_fingerprints=fingerprints,
    )
    assert by_mem.selected_backend_id == "ascend_base"
    assert by_mem.status is SelectionStatus.TUNED

    # Unmeasured candidate with smaller declared workspace wins MIN_WORKSPACE as UNTUNED;
    # a latency-only record (peak_workspace_bytes=None) also stays UNTUNED by declared bound.
    d_tiny = _descriptor("ascend_tiny", workspace_bytes=256)
    catalog.register_backend(d_tiny)
    unmeasured_ws = _select(
        selector,
        wl,
        objective=SelectionObjective.MIN_WORKSPACE,
        max_workspace_bytes=8192,
        implementation_fingerprints=fingerprints,
    )
    assert unmeasured_ws.selected_backend_id == "ascend_tiny"
    assert unmeasured_ws.is_untuned is True

    store.add_operator_record(_rec(wl, d_tiny, kernel_ms=2.0, workspace=None))
    declared_ws = _select(
        selector,
        wl,
        objective=SelectionObjective.MIN_WORKSPACE,
        max_workspace_bytes=8192,
        implementation_fingerprints={**fingerprints, "ascend_tiny": "impl_v1"},
    )
    assert declared_ws.selected_backend_id == "ascend_tiny"
    assert declared_ws.is_untuned is True
    assert declared_ws.measurement is None


def test_fingerprint_isolation_and_partial_measurement_fallback():
    wl = _workload(ExecutionPhase.TRAIN)
    d_base = _descriptor("ascend_base", workspace_bytes=1024)
    d_fast = _descriptor("ascend_fast", workspace_bytes=4096)
    catalog = SemanticOperatorCatalog([d_base, d_fast])
    store = PerformanceStore(
        operator_records=[
            _rec(wl, d_fast, kernel_ms=0.5, workspace=1024, options_fp=""),
            _rec(wl, d_fast, kernel_ms=0.3, workspace=512, options_fp="opts_tile256"),
        ]
    )
    selector = OperatorSelector(catalog, store)

    # Stale implementation fingerprint cannot use the stored measurement.
    stale = _select(
        selector,
        wl,
        max_workspace_bytes=2048,
        implementation_fingerprints={"ascend_fast": "impl_v2"},
    )
    assert stale.is_untuned and stale.selected_backend_id == "ascend_base"

    # Partial measurements with default_backend_id fall back to UNTUNED default.
    fallback = _select(
        selector,
        wl,
        default_backend_id="ascend_base",
        implementation_fingerprints={"ascend_fast": "impl_v1"},
    )
    assert fallback.is_untuned and fallback.selected_backend_id == "ascend_base"

    partial = _select(
        selector,
        wl,
        implementation_fingerprints={"ascend_fast": "impl_v1"},
    )
    assert partial.status is SelectionStatus.TUNED
    assert "partial measurements" in partial.reason
    assert (
        partial.measurement is not None
        and partial.measurement.kernel_latency_ms == pytest.approx(0.5)
    )

    custom_opts = _select(
        selector,
        wl,
        implementation_fingerprints={"ascend_fast": "impl_v1"},
        factory_options_fingerprints={"ascend_fast": "opts_tile256"},
    )
    assert (
        custom_opts.measurement is not None
        and custom_opts.measurement.kernel_latency_ms == pytest.approx(0.3)
    )


def test_untuned_ordering_pinned_and_fail_closed_rejections():
    wl = _workload()
    d_ok = _descriptor("ascend_ok", workspace_bytes=1024)
    d_alt = _descriptor("ascend_alt", workspace_bytes=256)
    d_bad = _descriptor("ascend_approx", contract_id="approx.v1", workspace_bytes=512)
    selector = OperatorSelector(SemanticOperatorCatalog([d_ok, d_alt, d_bad]))

    ordered = _select(
        selector,
        wl,
        candidate_backends=("missing_op", "ascend_ok", "ascend_alt", "ascend_ok"),
    )
    assert ordered.selected_backend_id == "ascend_ok"
    assert ordered.eligible_backends == ("ascend_ok", "ascend_alt")
    assert ordered.rejected_candidates[0].stage == "registration"

    pinned = _select(
        selector,
        wl,
        pinned_backend_id="ascend_ok",
        max_workspace_bytes=2048,
    )
    assert pinned.status is SelectionStatus.PINNED
    assert json.loads(json.dumps(pinned.to_dict()))["status"] == "pinned"

    with pytest.raises(OperatorSelectionError) as bad_contract:
        _select(selector, wl, pinned_backend_id="ascend_approx")
    assert any(r.stage == "alignment_properties" for r in bad_contract.value.rejected_candidates)

    with pytest.raises(OperatorSelectionError, match="over budget"):
        _select(selector, wl, pinned_backend_id="ascend_ok", max_workspace_bytes=512)


def test_shape_domain_requires_exact_membership():
    wl = _workload()
    selector = OperatorSelector(SemanticOperatorCatalog([_descriptor("ok")]))

    accepted = _select(selector, wl)
    assert accepted.selected_backend_id == "ok"

    # A shape is one composite key: sub-tuples and same-element neighbours must not match.
    for rejected_shape in (
        (4096,),
        (64, 128),
        (128, 64),
        (4096, 4096),
        (64, 4096, 128),
        (96, 4096),
    ):
        with pytest.raises(OperatorSelectionError) as invalid:
            _select(selector, replace(wl, shape=rejected_shape))
        assert invalid.value.rejected_candidates[0].stage == "workload"


def test_undeclared_workload_dimension_rejects_moe_workload():
    wl = _workload()
    selector = OperatorSelector(SemanticOperatorCatalog([_descriptor("ok")]))
    # The descriptor declares no expert_token_counts domain, so an MoE workload fails closed.
    with pytest.raises(OperatorSelectionError) as invalid:
        _select(selector, replace(wl, expert_token_counts=(4, 4)))
    assert invalid.value.rejected_candidates[0].stage == "workload"
    assert "expert_token_counts" in invalid.value.rejected_candidates[0].reason


@pytest.mark.parametrize(
    "dimension, value", [("expert_token_counts", (4, 4)), ("speculative_draft_len", 2)]
)
def test_optional_workload_domain_checks_missing_values(dimension, value):
    catalog = SemanticOperatorCatalog(
        [
            _descriptor("specialized", extra_dimensions={dimension: (value,)}),
            _descriptor("dense", extra_dimensions={dimension: (None,)}),
            _descriptor("general", extra_dimensions={dimension: "*"}),
        ]
    )
    selector = OperatorSelector(catalog)
    wl = _workload()
    decision = _select(selector, wl)
    assert set(decision.eligible_backends) == {"dense", "general"}
    (rejection,) = decision.rejected_candidates
    assert rejection.backend_id == "specialized"
    assert rejection.stage == "workload"
    assert dimension in rejection.reason

    specialized = _select(selector, replace(wl, **{dimension: value}))
    assert set(specialized.eligible_backends) == {"specialized", "general"}


def test_non_strict_selection_rejects_unobservable_backend():
    valid = _descriptor("valid")
    opaque = replace(
        valid,
        backend_id="opaque",
        determinism_or_alignment_properties={
            **valid.determinism_or_alignment_properties,
            "strict_observable": False,
        },
    )
    selector = OperatorSelector(SemanticOperatorCatalog([opaque, valid]))
    policy = OperatorResolutionPolicy(strict=False)
    wl = _workload()
    decision = _select(selector, wl, resolution_policy=policy)
    assert decision.eligible_backends == ("valid",)
    assert decision.selected_backend_id == "valid"
    (rejection,) = decision.rejected_candidates
    assert rejection.backend_id == "opaque"
    assert rejection.stage == "resolution"
    assert "unobservable" in rejection.reason

    with pytest.raises(OperatorSelectionError, match="ineligible"):
        _select(selector, wl, resolution_policy=policy, pinned_backend_id="opaque")
    with pytest.raises(OperatorSelectionError, match="no eligible backend"):
        _select(selector, wl, resolution_policy=policy, candidate_backends=["opaque"])


@pytest.mark.e2e
def test_select_and_run_profiled_logp_on_cpu(tmp_path):
    logits = torch.tensor([[1.0, 2.0, -1.0], [0.5, -2.0, 3.0]], dtype=torch.float32)
    token_ids = torch.tensor([1, 0])
    topology = {"ranks": {0}}
    requirements = OperatorRequirements(device="cpu", dtype="float32", topology=topology)
    workload = OperatorWorkloadKey(
        semantic_op="selected_logprob",
        phase=ExecutionPhase.PREFILL,
        device_type="cpu",
        device_model="cpu",
        software_version=torch.__version__,
        dtype="float32",
        layout="contiguous",
        shape=tuple(logits.shape),
        numerical_contract_id="contract.logp.v1",
        topology=topology,
    )
    domain = {"phases": ("prefill",), "layouts": ("contiguous",), "shapes": (workload.shape,)}
    reference = OperatorBackendDescriptor(
        semantic_op=workload.semantic_op,
        backend_id="reference",
        supported_targets=frozenset({"rollout"}),
        supported_devices=frozenset({"cpu"}),
        supported_dtypes=frozenset({"float32"}),
        supported_topologies={"ranks": (0,)},
        determinism_or_alignment_properties={
            "numerical_contract_id": workload.numerical_contract_id,
            "validated_workloads": {"cpu": domain},
        },
        lifecycle=OperatorLifecycle.REQUEST,
        implementation_class_or_factory=NativeLogpOp,
        fallback_policy=OperatorFallbackPolicy.ERROR,
        version_or_build_fingerprint="v1",
    )
    opaque = replace(reference, backend_id="opaque", implementation_class_or_factory=None)
    draft = replace(
        reference,
        backend_id="draft",
        determinism_or_alignment_properties={
            **reference.determinism_or_alignment_properties,
            "validated_workloads": {"cpu": {**domain, "speculative_draft_len": (2,)}},
        },
    )
    catalog = SemanticOperatorCatalog([opaque, draft, reference])
    policy = _policy(workload, resolution_policy=OperatorResolutionPolicy(strict=False))
    cold = OperatorSelector(catalog).select(
        workload=workload, requirements=requirements, policy=policy
    )
    assert cold.eligible_backends == ("reference",)
    assert cold.status is SelectionStatus.UNTUNED

    session = catalog.session(policy.resolution_policy)
    op = session.instantiate(cold.resolution)
    record = PerformanceProfiler(device=logits.device, warmup=1, repeat=2).measure_operator_record(
        lambda: op(logits, token_ids),
        workload=workload,
        provenance=session.instance_provenance(cold.resolution, op),
    )
    path = PerformanceStore(operator_records=[record]).save_json(tmp_path / "perf.json")
    loaded = PerformanceStore.load_json(path)
    (reloaded,) = loaded.operator_records()

    decision = OperatorSelector(catalog, loaded).select(
        workload=reloaded.workload,
        requirements=requirements,
        policy=replace(
            policy,
            implementation_fingerprints={record.backend_id: record.implementation_fingerprint},
            factory_options_fingerprints={record.backend_id: record.factory_options_fingerprint},
        ),
    )
    assert decision.status is SelectionStatus.TUNED
    assert decision.measurement == record
    selected = session.instantiate(decision.resolution)
    expected = selected_logprobs_reference(logits, token_ids)
    torch.testing.assert_close(selected(logits, token_ids), expected, rtol=0, atol=0)


def test_min_workspace_honours_default_backend_under_incomplete_measurements():
    wl = _workload(ExecutionPhase.TRAIN)
    d_roomy = _descriptor("ascend_roomy", workspace_bytes=4096)
    d_tight = _descriptor("ascend_tight", workspace_bytes=512)
    selector = OperatorSelector(SemanticOperatorCatalog([d_roomy, d_tight]))

    ranked = _select(selector, wl, objective=SelectionObjective.MIN_WORKSPACE)
    assert ranked.selected_backend_id == "ascend_tight"

    # An explicit default is an operator preference and beats incomplete evidence.
    configured = _select(
        selector,
        wl,
        objective=SelectionObjective.MIN_WORKSPACE,
        default_backend_id="ascend_roomy",
    )
    assert configured.selected_backend_id == "ascend_roomy"
    assert configured.is_untuned is True
    assert configured.reason == "configured default under incomplete measurements"


def test_default_backend_wins_unless_tuning_has_complete_evidence():
    wl = _workload(ExecutionPhase.TRAIN)
    d_fast = _descriptor("ascend_fast", workspace_bytes=4096)
    d_base = _descriptor("ascend_base", workspace_bytes=1024)
    store = PerformanceStore(
        operator_records=[
            _rec(wl, d_fast, kernel_ms=0.5, workspace=4096),
            _rec(wl, d_base, kernel_ms=3.0, workspace=1024),
        ]
    )
    selector = OperatorSelector(SemanticOperatorCatalog([d_fast, d_base]), store)
    fingerprints = {"ascend_fast": "impl_v1", "ascend_base": "impl_v1"}

    tuned = _select(
        selector,
        wl,
        default_backend_id="ascend_base",
        implementation_fingerprints=fingerprints,
    )
    assert tuned.selected_backend_id == "ascend_fast"
    assert tuned.status is SelectionStatus.TUNED

    disabled = _select(
        selector,
        wl,
        default_backend_id="ascend_base",
        enable_tuning=False,
        implementation_fingerprints=fingerprints,
    )
    assert disabled.selected_backend_id == "ascend_base"
    assert disabled.reason == "configured default with tuning disabled"

    disabled_no_default = _select(selector, wl, enable_tuning=False)
    assert disabled_no_default.selected_backend_id == "ascend_base"
    assert disabled_no_default.reason == "tuning disabled"


def test_workload_domain_guards_and_policy_validation():
    wl = _workload()
    desc_none_ws = _descriptor("no_ws", workspace_bytes=None)
    # String layout in validated_workloads ("row_major" vs tuple) must not substring-match.
    bad_domain_props = dict(_descriptor("bad_domain").determinism_or_alignment_properties)
    bad_domain_props["validated_workloads"] = {
        "npu": {"phases": ("prefill",), "layouts": "row_major", "shapes": (wl.shape,)}
    }
    desc_bad_domain = replace(
        _descriptor("bad_domain"), determinism_or_alignment_properties=bad_domain_props
    )
    selector = OperatorSelector(SemanticOperatorCatalog([desc_none_ws, desc_bad_domain]))

    with pytest.raises(OperatorSelectionError) as invalid:
        _select(selector, wl, max_workspace_bytes=8192)
    stages = {r.backend_id: r.stage for r in invalid.value.rejected_candidates}
    assert stages == {"no_ws": "memory_budget", "bad_domain": "workload"}

    for unsupported in (
        replace(wl, shape=(96, 4096)),
        replace(wl, layout="column_major"),
        replace(wl, phase=ExecutionPhase.VERIFY),
    ):
        with pytest.raises(OperatorSelectionError) as invalid_wl:
            _select(OperatorSelector(SemanticOperatorCatalog([_descriptor("ok")])), unsupported)
        assert invalid_wl.value.rejected_candidates[0].stage == "workload"

    with pytest.raises(ValueError, match="agree on device, dtype, topology, and contract"):
        _select(selector, replace(wl, numerical_contract_id="other.v1"))

    for bad_kwargs in (
        {"max_workspace_bytes": -1},
        {"pinned_backend_id": "   "},
        {"implementation_fingerprints": {"a": "v1", "a ": "v2"}},
    ):
        with pytest.raises(ValueError):
            _policy(wl, **bad_kwargs)

    with pytest.raises(ValueError, match="unsupported selection decision schema version"):
        SelectionDecision(
            workload=wl,
            selected_backend_id="no_ws",
            resolution=selector.catalog.session().resolve(
                semantic_op="det_gemm",
                requested_backend="no_ws",
                target="rollout",
                requirements=_reqs(),
            ),
            status=SelectionStatus.UNTUNED,
            reason="untuned",
            objective=SelectionObjective.MIN_LATENCY,
            max_workspace_bytes=None,
            schema_version="bad.v0",
        )
