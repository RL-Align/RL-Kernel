# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for Task 34 (Part 2) fail-closed execution plan binding and IntegrationPlan wiring."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from rl_engine.reference.definitions import selected_logprobs_reference
from rl_engine.reference.logprob.logp import NativeLogpOp
from rl_engine.runtime.performance import (
    ExecutionPhase,
    OperatorPerformanceRecord,
    OperatorWorkloadKey,
    PerformanceStore,
)
from rl_engine.runtime.plan import IntegrationPlan
from rl_engine.runtime.selector import (
    BindingExecutionRecord,
    ExecutionObservation,
    ExecutionPlanBinder,
    OperatorSelectionError,
    OperatorSelector,
    PlanBindingError,
    PlanBindingMismatchError,
    SelectionCache,
    SelectionCacheKey,
    SelectionObjective,
    SelectionPolicy,
    SelectionStatus,
    ShapeBucketSpec,
    UnsupportedBucketError,
    compute_implementation_fingerprint,
)
from rl_engine.runtime.semantic_registry import (
    OperatorBackendDescriptor,
    OperatorFallbackPolicy,
    OperatorLifecycle,
    OperatorRequirements,
    SemanticOperatorCatalog,
)


def _wl(op: str = "det_gemm", **kw: Any) -> OperatorWorkloadKey:
    defaults: dict[str, Any] = dict(
        semantic_op=op,
        phase=ExecutionPhase.PREFILL,
        device_type="npu",
        device_model="Ascend910B",
        software_version="CANN-8.0",
        dtype="bfloat16",
        layout="row_major",
        shape=(128, 4096),
        numerical_contract_id="contract.gemm.strict.v1",
        topology={"tp_size": 2, "cp_size": 1},
    )
    defaults.update(kw)
    return OperatorWorkloadKey(**defaults)


def _desc(
    backend_id: str,
    *,
    op: str = "det_gemm",
    contract: str = "contract.gemm.strict.v1",
    ws: int | None = 1024,
    shapes: tuple[tuple[int, ...], ...] = ((64, 4096), (128, 4096), (256, 4096)),
    layouts: tuple[str, ...] = ("row_major", "col_major"),
    dtypes: frozenset[str] = frozenset({"bfloat16", "float16", "float32"}),
    extra_dims: dict[str, Any] | None = None,
    extra_props: dict[str, Any] | None = None,
    factory: Any = None,
) -> OperatorBackendDescriptor:
    return OperatorBackendDescriptor(
        semantic_op=op,
        backend_id=backend_id,
        supported_targets=frozenset({"training", "rollout"}),
        supported_devices=frozenset({"npu", "cpu"}),
        supported_dtypes=dtypes,
        supported_topologies={"*": "*"},
        determinism_or_alignment_properties={
            "deterministic": True,
            "numerical_contract_id": contract,
            "workspace_bytes": ws,
            "validated_workloads": {
                "*": {
                    "phases": ("train", "prefill", "decode", "verify"),
                    "layouts": layouts,
                    "shapes": shapes,
                    **(extra_dims or {}),
                }
            },
            **(extra_props or {}),
        },
        lifecycle=OperatorLifecycle.REQUEST,
        implementation_class_or_factory=factory or (lambda: object()),
        fallback_policy=OperatorFallbackPolicy.ERROR,
        version_or_build_fingerprint=f"{backend_id}-v1",
    )


def _reqs(
    device: str = "npu",
    dtype: str = "bfloat16",
    topology: dict[str, Any] | None = None,
    contract: str = "contract.gemm.strict.v1",
) -> OperatorRequirements:
    return OperatorRequirements(
        device=device,
        dtype=dtype,
        topology=topology or {"tp_size": 2, "cp_size": 1},
        alignment_properties={"deterministic": True, "numerical_contract_id": contract},
    )


def _perf(
    wl: OperatorWorkloadKey, desc: OperatorBackendDescriptor, ms: float, ws: int = 1024
) -> OperatorPerformanceRecord:
    return OperatorPerformanceRecord(
        workload=wl,
        backend_id=desc.backend_id,
        descriptor_fingerprint=desc.descriptor_fingerprint,
        implementation_fingerprint="impl_v1",
        warmup_iterations=3,
        measured_iterations=10,
        synchronized=True,
        kernel_latency_ms=ms,
        peak_workspace_bytes=ws,
        peak_allocated_bytes=ws * 2,
    )


def _kf(
    wl: OperatorWorkloadKey, bucket: str, pol: SelectionPolicy, fp: str = "v1", **kw: Any
) -> SelectionCacheKey:
    return SelectionCacheKey.from_workload(
        wl, bucket_id=bucket, implementation_fingerprint=fp, policy=pol, **kw
    )


def _b(
    bucket_id: str = "b128",
    shape: tuple[int, ...] = (128, 4096),
    op: str | None = "det_gemm",
) -> ShapeBucketSpec:
    return ShapeBucketSpec(bucket_id, shape, validated=True, operator=op)


def _strict_cache(*buckets: ShapeBucketSpec, max_entries: int = 1024) -> SelectionCache:
    return SelectionCache(max_entries=max_entries, validated_buckets=buckets or (_b(),))


def test_end_to_end_selector_modes_budget_and_integration_plan():
    wl = _wl(phase=ExecutionPhase.TRAIN)
    d_base, d_fast, d_oom = (
        _desc("ascend_base", ws=1024),
        _desc("ascend_fast", ws=4096),
        _desc("ascend_oom", ws=65536),
    )
    catalog = SemanticOperatorCatalog([d_base, d_fast, d_oom])
    store = PerformanceStore(
        operator_records=[
            _perf(wl, d_base, 3.0, 1024),
            _perf(wl, d_fast, 1.1, 4096),
            _perf(wl, d_oom, 0.4, 65536),
        ]
    )
    selector = OperatorSelector(catalog, store)
    fps = {d.backend_id: "impl_v1" for d in (d_base, d_fast, d_oom)}
    set_fp = compute_implementation_fingerprint(catalog, semantic_op="det_gemm")
    plan = IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="P/R")
    binder = plan.create_execution_binder(selector, strict_buckets=False)

    def _bind(b: ExecutionPlanBinder, site: str, pol: SelectionPolicy, impl: str):
        return b.bind_site(
            site_id=site,
            cache_key=_kf(wl, "b128", pol, set_fp),
            workload=wl,
            requirements=_reqs(),
            policy=pol,
            executor=lambda x: ExecutionObservation(x * 2, impl),
        )

    tuned = _bind(
        binder, "layer0.ffn.up",
        SelectionPolicy(
            ExecutionPhase.TRAIN, SelectionObjective.MIN_LATENCY, 8192,
            implementation_fingerprints=fps,
        ),
        "ascend_fast",
    )
    assert tuned.bound_implementation == "ascend_fast"
    assert tuned.decision.status is SelectionStatus.TUNED
    assert (tuned.integration_module, tuned.integration_implementation) == ("ffn", "rl_kernel")
    out = tuned.execute(3)
    assert out.output == 6 and out.provenance.verified

    pin_pol = SelectionPolicy(
        ExecutionPhase.TRAIN, max_workspace_bytes=8192, pinned_backend_id="ascend_base"
    )
    pinned = _bind(binder, "layer0.ffn.pinned", pin_pol, "ascend_base")
    assert pinned.lookup_result.reason == "pinned_override"
    assert pinned.decision.status is SelectionStatus.PINNED

    notune_pol = SelectionPolicy(
        ExecutionPhase.TRAIN, enable_tuning=False,
        default_backend_id="ascend_base", implementation_fingerprints=fps,
    )
    untuned = _bind(binder, "layer0.ffn.untuned", notune_pol, "ascend_base")
    assert untuned.lookup_result.reason == "tuning_disabled"
    assert untuned.decision.status is SelectionStatus.UNTUNED

    before = len(binder.cache)
    oom_pol = SelectionPolicy(
        ExecutionPhase.TRAIN, max_workspace_bytes=8192, pinned_backend_id="ascend_oom"
    )
    with pytest.raises(OperatorSelectionError, match="over budget"):
        _bind(binder, "layer0.ffn.oom", oom_pol, "ascend_oom")
    assert len(binder.cache) == before

    payload = json.loads(json.dumps(plan.to_bound_dict(binder), sort_keys=True))
    assert payload["cases"]["ffn"]["case_id"] == "R/R"
    assert len(payload["execution_plan"]["bindings"]) == 3
    assert payload["execution_plan"]["plan_digest"] == binder.to_dict()["plan_digest"]

    native_desc = _desc("native_prod", extra_props={"implementation_family": "production"})
    strict_binder = plan.create_execution_binder(
        OperatorSelector(SemanticOperatorCatalog([native_desc])),
        cache=_strict_cache(),
        enforce_integration_plan=True,
    )
    with pytest.raises(PlanBindingError, match="requires 'rl_kernel'"):
        _bind(
            strict_binder, "layer0.ffn.bad",
            replace(notune_pol, default_backend_id="native_prod"), "native_prod",
        )


def test_bound_execution_fail_closed_mismatch_and_catalog_instantiation():
    wl, pol = _wl(), SelectionPolicy(ExecutionPhase.PREFILL)
    binder = ExecutionPlanBinder(
        OperatorSelector(SemanticOperatorCatalog([_desc("ascend_fast")])),
        cache=_strict_cache(),
    )
    key = _kf(wl, "b128", pol)

    fallback = binder.bind_site(
        site_id="layer1.gemm", cache_key=key, workload=wl, requirements=_reqs(), policy=pol,
        executor=lambda x: {"output": x, "executed_implementation": "silent_cpu_fallback"},
    )
    with pytest.raises(FrozenInstanceError):
        fallback.bound_implementation = "other"  # type: ignore[misc]
    with pytest.raises(PlanBindingMismatchError) as mismatch:
        fallback.execute(42)
    assert mismatch.value.bound_implementation == "ascend_fast"
    assert mismatch.value.executed_implementation == "silent_cpu_fallback"
    assert not mismatch.value.record.verified and not fallback.execution_records()[0]["verified"]

    unverified = binder.bind_site(
        site_id="layer1.unverified", cache_key=key, workload=wl, requirements=_reqs(), policy=pol,
        executor=lambda x: x + 1,
    )
    with pytest.raises(PlanBindingMismatchError, match="could not be verified"):
        unverified.execute(10)
    assert unverified.execution_records()[-1]["executed_implementation"] is None

    verified_cb = binder.bind_site(
        site_id="layer1.verified_cb", cache_key=key, workload=wl, requirements=_reqs(), policy=pol,
        executor=lambda x: (x * 3, "ascend_fast"), verifier=lambda raw: raw[1],
    )
    res = verified_cb.execute(7)
    assert res.output == (21, "ascend_fast") and res.provenance.verified
    assert isinstance(res.provenance, BindingExecutionRecord)

    logits = torch.tensor([[1.0, 2.0, -1.0], [0.5, -2.0, 3.0]], dtype=torch.float32)
    token_ids = torch.tensor([1, 0])
    logp_wl = OperatorWorkloadKey(
        semantic_op="selected_logprob",
        phase=ExecutionPhase.PREFILL,
        device_type="cpu",
        device_model="cpu",
        software_version=torch.__version__,
        dtype="float32",
        layout="contiguous",
        shape=tuple(logits.shape),
        numerical_contract_id="contract.logp.v1",
        topology={"world_size": 1},
    )
    logp_desc = _desc(
        "rlkernel.reference_logp",
        op="selected_logprob",
        contract="contract.logp.v1",
        shapes=(tuple(logits.shape),),
        layouts=("contiguous",),
        dtypes=frozenset({"float32"}),
        factory=NativeLogpOp,
    )
    logp_pol = SelectionPolicy(ExecutionPhase.PREFILL)
    logp_key = _kf(logp_wl, "b2x3", logp_pol, "logp_v1")
    logp_reqs = _reqs("cpu", "float32", {"world_size": 1}, "contract.logp.v1")
    logp_binder = ExecutionPlanBinder(
        OperatorSelector(SemanticOperatorCatalog([logp_desc])),
        cache=_strict_cache(_b("b2x3", tuple(logits.shape), op="selected_logprob")),
    )

    unobserved_logp = logp_binder.bind_site(
        site_id="head.logprob.unobserved", cache_key=logp_key,
        workload=logp_wl, requirements=logp_reqs, policy=logp_pol,
    )
    with pytest.raises(PlanBindingMismatchError, match="could not be verified"):
        unobserved_logp.execute(logits, token_ids)
    assert unobserved_logp.execution_records()[-1]["executed_implementation"] is None

    verified_logp = logp_binder.bind_site(
        site_id="head.logprob", cache_key=logp_key,
        workload=logp_wl, requirements=logp_reqs, policy=logp_pol,
        verifier=lambda out: "rlkernel.reference_logp" if isinstance(out, torch.Tensor) else None,
    )
    result = verified_logp.execute(logits, token_ids)
    assert (
        result.provenance.verified
        and result.provenance.executed_implementation == "rlkernel.reference_logp"
    )
    torch.testing.assert_close(
        result.output, selected_logprobs_reference(logits, token_ids), rtol=0, atol=0
    )

    class _FallbackWrapper:
        def __init__(self) -> None:
            self.executed_backend: str | None = None

        def __call__(self, value: Any) -> Any:
            self.executed_backend = "fallback_backend"
            return value

    class _IntermittentFallbackWrapper:
        def __init__(self) -> None:
            self.last_executed_implementation: str | None = "selected_backend"
            self.calls = 0

        def __call__(self, value: Any) -> Any:
            self.calls += 1
            if self.calls == 1:
                self.last_executed_implementation = "selected_backend"
            return value

    class _StaticAttrWrapper:
        last_executed_implementation = "selected_backend"

        def __call__(self, value: Any) -> Any:
            return value

    for site_name, wrapper_cls, expect_calls in (
        ("default.fallback_reported", _FallbackWrapper, 1),
        ("default.intermittent_silent", _IntermittentFallbackWrapper, 2),
        ("default.static_class_attr", _StaticAttrWrapper, 1),
    ):
        w_cat = SemanticOperatorCatalog([_desc("selected_backend", factory=wrapper_cls)])
        bound_w = ExecutionPlanBinder(
            OperatorSelector(w_cat), cache=_strict_cache()
        ).bind_site(
            site_id=site_name, cache_key=key, workload=wl, requirements=_reqs(), policy=pol
        )
        if expect_calls == 2:
            assert bound_w.execute("ok1").provenance.verified is True
        with pytest.raises(PlanBindingMismatchError) as exc_info:
            bound_w.execute("ok2")
        assert exc_info.value.record.verified is False
        expected_impl = "fallback_backend" if wrapper_cls is _FallbackWrapper else None
        assert exc_info.value.executed_implementation == expected_impl


def test_dense_moe_speculative_and_bucketed_plan_binding():
    dense_ops = ("attention", "rmsnorm", "rope", "embedding", "sampling")
    descs = [_desc(f"ascend_{op}", op=op, contract=f"contract.{op}.v1") for op in dense_ops]
    descs.extend([
        _desc(
            "ascend_moe_combine_det", op="moe_combine", contract="contract.moe.v1",
            shapes=((16, 2048), (32, 2048)), extra_dims={"expert_token_counts": ((4, 4, 4, 4),)},
        ),
        _desc(
            "ascend_spec_verify_det", op="speculative_verify", contract="contract.spec.v1",
            shapes=((8, 4, 4096),), extra_dims={"speculative_draft_len": (4,)},
        ),
    ])
    binder = ExecutionPlanBinder(
        OperatorSelector(SemanticOperatorCatalog(descs)),
        cache=_strict_cache(
            ShapeBucketSpec("b128", (128, 4096), validated=True),
            ShapeBucketSpec("draft4", (8, 4, 4096), validated=True, operator="speculative_verify"),
        ),
        integration_plan=IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="R/R"),
    )

    prefill_pol = SelectionPolicy(ExecutionPhase.PREFILL)
    for op in dense_ops:
        wl = _wl(op=op, numerical_contract_id=f"contract.{op}.v1")
        bound = binder.bind_site(
            site_id=f"dense.{op}", cache_key=_kf(wl, "b128", prefill_pol, f"{op}_v1"),
            workload=wl, requirements=_reqs(contract=f"contract.{op}.v1"), policy=prefill_pol,
            executor=lambda x, _b=f"ascend_{op}": ExecutionObservation(x, _b),
        )
        assert bound.execute("ok").provenance.verified

    moe_wl = _wl(
        op="moe_combine", phase=ExecutionPhase.DECODE, shape=(16, 2048),
        numerical_contract_id="contract.moe.v1", expert_token_counts=(4, 4, 4, 4),
    )
    moe_pol = SelectionPolicy(ExecutionPhase.DECODE)
    moe_key = _kf(moe_wl, "b16", moe_pol, "moe_v1")
    valid_buckets = (
        ShapeBucketSpec("b16", (16, 2048), validated=True, operator="moe_combine"),
        ShapeBucketSpec("b32", (32, 2048), validated=True, operator="moe_combine"),
    )
    before_count = len(binder.bindings())
    moe_exec = lambda x: ExecutionObservation(x, "ascend_moe_combine_det")  # noqa: E731
    with pytest.raises(UnsupportedBucketError):
        binder.bind_buckets(
            site_id="layer2.moe_combine",
            buckets=(*valid_buckets, ShapeBucketSpec("b64", (64, 2048), validated=False)),
            base_cache_key=moe_key, base_workload=moe_wl,
            requirements=_reqs(contract="contract.moe.v1"), policy=moe_pol, executor=moe_exec,
        )
    assert len(binder.bindings()) == before_count

    bound_buckets = binder.bind_buckets(
        site_id="layer2.moe_combine", buckets=valid_buckets, base_cache_key=moe_key,
        base_workload=moe_wl, requirements=_reqs(contract="contract.moe.v1"),
        policy=moe_pol, executor=moe_exec,
    )
    assert set(bound_buckets) == {"b16", "b32"}
    assert binder.get_binding("layer2.moe_combine", bucket_id="b16") is bound_buckets["b16"]
    with pytest.raises(PlanBindingError, match="multiple bound buckets"):
        binder.get_binding("layer2.moe_combine")
    with pytest.raises(PlanBindingError, match="no bound operator call"):
        binder.get_binding("missing_site")
    moe_prov = bound_buckets["b16"].execute("t").provenance.to_dict()
    assert moe_prov["expert_token_counts"] == [4, 4, 4, 4]

    spec_wl = _wl(
        op="speculative_verify", phase=ExecutionPhase.VERIFY, shape=(8, 4, 4096),
        numerical_contract_id="contract.spec.v1", speculative_draft_len=4,
    )
    spec_pol = SelectionPolicy(ExecutionPhase.VERIFY)
    bound_spec = binder.bind_site(
        site_id="decode.spec_verify", cache_key=_kf(spec_wl, "draft4", spec_pol, "spec_v1"),
        workload=spec_wl, requirements=_reqs(contract="contract.spec.v1"), policy=spec_pol,
        executor=lambda x: ExecutionObservation(x, "ascend_spec_verify_det"),
    )
    spec_res = bound_spec.execute("draft")
    assert spec_res.provenance.to_dict()["draft_length"] == 4
    assert spec_res.provenance.integration_module == "logp"
    summary = binder.to_dict()
    assert len(summary["bindings"]) == len(dense_ops) + 3
    assert json.loads(json.dumps(summary))["plan_digest"] == summary["plan_digest"]


def test_multithreaded_binder_safety():
    pol = SelectionPolicy(ExecutionPhase.PREFILL)
    shapes = tuple((16 * (i + 1), 4096) for i in range(12))
    buckets = tuple(_b(f"b{i}", shapes[i]) for i in range(len(shapes)))
    catalog = SemanticOperatorCatalog([_desc("ascend_ok", shapes=shapes)])
    conc_cache = SelectionCache(max_entries=6, validated_buckets=buckets)
    conc_binder = ExecutionPlanBinder(OperatorSelector(catalog), cache=conc_cache)
    barrier = threading.Barrier(8)

    def _worker(tid: int) -> list[bool]:
        barrier.wait()
        verified: list[bool] = []
        for step in range(25):
            idx = (tid + step) % len(shapes)
            wl = _wl(shape=shapes[idx])
            key = _kf(wl, f"b{idx}", pol)
            bound = conc_binder.bind_site(
                site_id=f"site_{idx % 4}",
                cache_key=key,
                workload=wl,
                requirements=_reqs(),
                policy=pol,
                executor=lambda v: ExecutionObservation(v, "ascend_ok"),
            )
            verified.append(bound.execute(step).provenance.verified)
        return verified

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(8)))
    assert all(all(flags) for flags in results)
    assert len(conc_cache) == 6
    stats = conc_cache.stats()
    assert stats["entries"] == 6
    assert stats["evictions"] > 0
    assert stats["hits"] + stats["misses"] == 8 * 25
    assert len(conc_binder.execution_records()) == 8 * 25


def test_r2_freshness_conflicts_and_atomic_buckets():
    """Regressions for R2-1 (freshness/concurrency), R2-2 (conflicts), and R2-4 (atomic)."""
    wl, pol = _wl(), SelectionPolicy(ExecutionPhase.PREFILL)
    key, reqs = _kf(wl, "b128", pol), _reqs()

    def _bind_fac(cls: Any, sid: str = "s"):
        cat = SemanticOperatorCatalog([_desc("selected_backend", factory=cls)])
        return ExecutionPlanBinder(OperatorSelector(cat), cache=_strict_cache()).bind_site(
            site_id=sid, cache_key=key, workload=wl, requirements=reqs, policy=pol
        )

    # R2-1: read-only property, non-resettable method, and failed-reset setter fail closed.
    class _ReadOnlyProp:
        _last: str | None = None

        @property
        def last_executed_implementation(self) -> str | None:
            return self._last

        def __call__(self, v: Any) -> Any:
            if v == "first":
                self._last = "selected_backend"
            return v

    class _UnresettableMethod:
        _last: str | None = None

        def executed_implementation(self) -> str | None:
            return self._last

        def __call__(self, v: Any) -> Any:
            if v == "first":
                self._last = "selected_backend"
            return v

    class _NoopResetProp:
        _last: str | None = "selected_backend"

        @property
        def last_executed_implementation(self) -> str | None:
            return self._last

        @last_executed_implementation.setter
        def last_executed_implementation(self, _v: Any) -> None:
            pass

        def __call__(self, v: Any) -> Any:
            return v

    for cls in (_ReadOnlyProp, _UnresettableMethod, _NoopResetProp):
        b = _bind_fac(cls)
        with pytest.raises(PlanBindingMismatchError) as exc:
            b.execute("first")
        assert exc.value.executed_implementation is None and not exc.value.record.verified

    # R2-1: two-thread concurrent fallback vs selected call on shared wrapper cannot race.
    class _SharedWrapper:
        last_executed_implementation: str | None = None

        def __call__(self, mode: str) -> str:
            self.last_executed_implementation = f"{mode}_backend"
            return mode

    shared_b = _bind_fac(_SharedWrapper, "shared")
    barrier = threading.Barrier(2)

    def _run_mode(mode: str) -> str:
        barrier.wait()
        for _ in range(15):
            if mode == "selected":
                assert shared_b.execute(mode).provenance.verified
            else:
                with pytest.raises(PlanBindingMismatchError) as exc:
                    shared_b.execute(mode)
                assert exc.value.executed_implementation == "fallback_backend"
        return mode

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(_run_mode, ("fallback", "selected"))) == ["fallback", "selected"]

    # R2-2: conflicting result envelope, mapping, and object attribute all fail closed.
    for kind in ("envelope", "mapping", "object"):
        class _ConflictWrapper:
            executed_backend: str | None = None

            def __call__(self, v: Any, _k: str = kind) -> Any:
                self.executed_backend = "fallback_backend"
                if _k == "envelope":
                    return ExecutionObservation(v, "selected_backend")
                if _k == "mapping":
                    return {"output": v, "executed_implementation": "selected_backend"}
                return SimpleNamespace(output=v, executed_implementation="selected_backend")

        cb = _bind_fac(_ConflictWrapper, f"c.{kind}")
        with pytest.raises(PlanBindingMismatchError, match="conflicting") as exc:
            cb.execute("x")
        assert exc.value.executed_implementation == "fallback_backend"
        assert cb.execution_records()[-1]["verified"] is False

    # R2-4: failed bind_buckets preserves existing live bindings atomically.
    cat = SemanticOperatorCatalog([_desc("selected_backend"), _desc("old_backend")])
    abinder = ExecutionPlanBinder(
        OperatorSelector(cat), cache=_strict_cache(_b("a-good", (128, 4096)))
    )
    old = abinder.bind_site(
        site_id="site", cache_key=_kf(wl, "a-good", pol), workload=wl, requirements=reqs,
        policy=pol, candidate_backends=("old_backend",),
        executor=lambda x: ExecutionObservation(x, "old_backend"),
    )
    with pytest.raises(OperatorSelectionError):
        abinder.bind_buckets(
            site_id="site",
            buckets=[ShapeBucketSpec("a-good", (128, 4096)), ShapeBucketSpec("b-bad", (96, 4096))],
            base_cache_key=_kf(wl, "a-good", pol), base_workload=wl, requirements=reqs,
            policy=pol, candidate_backends=("selected_backend",),
            executor=lambda x: ExecutionObservation(x, "selected_backend"),
        )
    assert abinder.get_binding("site", bucket_id="a-good") is old
    assert abinder.get_binding("site", bucket_id="a-good").bound_implementation == "old_backend"


def test_r3_r4_shared_instance_lock_dual_result_custom_executor_and_verifier():
    """Regressions for R3-1 (singleton lock), R3-2 (dual), R3-3 (custom), and R4-1 (verifier)."""
    wl, pol = _wl(), SelectionPolicy(ExecutionPhase.PREFILL)
    key, reqs = _kf(wl, "b128", pol), _reqs()

    def _bind(b: ExecutionPlanBinder, sid: str, **kw: Any):
        return b.bind_site(
            site_id=sid, cache_key=key, workload=wl, requirements=reqs, policy=pol, **kw
        )

    # R3-1: singleton factory bound to two sites shares one instance lock without leakage.
    class _Singleton:
        def __init__(self) -> None:
            self.last_executed_implementation: str | None = None
            self.active = self.max_active = 0

        def __call__(self, mode: str) -> str:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.last_executed_implementation = f"{mode}_backend"
            self.active -= 1
            return mode

    singleton = _Singleton()
    s_cat = SemanticOperatorCatalog([_desc("selected_backend", factory=lambda: singleton)])
    sbinder = ExecutionPlanBinder(OperatorSelector(s_cat), cache=_strict_cache())
    ba, bb = _bind(sbinder, "sa"), _bind(sbinder, "sb")
    assert ba.executor._instance is bb.executor._instance and ba.executor._lock is bb.executor._lock
    b2 = threading.Barrier(2)

    def _run_pair(item: tuple[Any, str]) -> None:
        handle, mode = item
        b2.wait()
        for _ in range(15):
            if mode == "selected":
                assert handle.execute(mode).provenance.verified
            else:
                with pytest.raises(PlanBindingMismatchError) as exc:
                    handle.execute(mode)
                assert exc.value.executed_implementation == "fallback_backend"

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(_run_pair, ((ba, "fallback"), (bb, "selected"))))
    assert singleton.max_active == 1

    # R3-2: dict subclass with both attribute and mapping key reconciles both independently.
    class _DualResult(dict):
        def __init__(self, attr_impl: str, map_impl: str) -> None:
            super().__init__(output="val", executed_implementation=map_impl)
            self.output, self.executed_implementation = "val", attr_impl

    sel = OperatorSelector(SemanticOperatorCatalog([_desc("selected_backend")]))
    dbinder = ExecutionPlanBinder(sel, cache=_strict_cache())
    ok_res = _bind(
        dbinder, "dual.ok", executor=lambda _: _DualResult("selected_backend", "selected_backend")
    ).execute("x")
    assert ok_res.output == "val" and ok_res.provenance.verified

    disagree = _bind(
        dbinder, "dual.bad", executor=lambda _: _DualResult("selected_backend", "fallback_backend")
    )
    with pytest.raises(PlanBindingMismatchError, match="conflicting") as exc:
        disagree.execute("x")
    assert exc.value.executed_implementation == "fallback_backend"
    assert disagree.execution_records()[-1]["verified"] is False

    # R3-3: custom executor=/executor_factory= fresh method protocol, stale/broken & conflicts.
    class _FreshExec:
        _last: str | None = "selected_backend"

        def reset_execution_observation(self) -> None:
            self._last = None

        def executed_implementation(self) -> str | None:
            return self._last

        def __call__(self, mode: str) -> str:
            if mode in ("selected", "fallback"):
                self._last = f"{mode}_backend"
            return mode

    class _StaleExec:
        _last: str | None = None

        def executed_implementation(self) -> str | None:
            return self._last

        def __call__(self, v: str) -> str:
            self._last = "selected_backend"
            return v

    class _ConflictExec:
        def executed_implementation(self) -> str:
            return "fallback_backend"

        def __call__(self, v: str) -> ExecutionObservation:
            return ExecutionObservation(v, "selected_backend")

    class _BrokenResetExec(_FreshExec):
        def reset_execution_observation(self) -> None:
            raise RuntimeError("reset failed")

    cbinder = ExecutionPlanBinder(sel, cache=_strict_cache())
    for use_fac in (False, True):
        kw = {"executor_factory": lambda _: _FreshExec()} if use_fac else {"executor": _FreshExec()}
        fb = _bind(cbinder, f"cm.fresh.{use_fac}", **kw)
        assert fb.execute("selected").provenance.verified
        for arg, exp_impl in (("missing", None), ("fallback", "fallback_backend")):
            with pytest.raises(PlanBindingMismatchError) as exc:
                fb.execute(arg)
            assert exc.value.executed_implementation == exp_impl

    for name, cls, use_fac, match in (
        ("cm.stale", _StaleExec, False, "could not be verified"),
        ("cm.reset_fail", _BrokenResetExec, True, "could not be verified"),
        ("cm.conflict", _ConflictExec, False, "conflicting"),
        ("cm.conflict_fac", _ConflictExec, True, "conflicting"),
    ):
        kw = {"executor_factory": lambda _, _c=cls: _c()} if use_fac else {"executor": cls()}
        bad_b = _bind(cbinder, name, **kw)
        with pytest.raises(PlanBindingMismatchError, match=match):
            bad_b.execute("selected")
        assert bad_b.execution_records()[-1]["verified"] is False

    # R4-1: explicit verifier runs under the shared per-instance lock across all 3 paths & binders.
    class _VerifierBacked:
        actual: str | None = None
        in_use = max_in_use = 0

        def __call__(self, mode: str) -> str:
            self.in_use += 1
            self.max_in_use = max(self.max_in_use, self.in_use)
            self.actual = f"{mode}_backend"
            self.in_use -= 1
            return mode

    for path in ("catalog", "executor", "executor_factory"):
        inst, b3 = _VerifierBacked(), threading.Barrier(2)

        def _ver(_raw: str, _i: _VerifierBacked = inst) -> str | None:
            _i.in_use += 1
            _i.max_in_use = max(_i.max_in_use, _i.in_use)
            time.sleep(0.0005)
            observed = _i.actual
            _i.in_use -= 1
            return observed

        def _mk(sid: str, _p: str = path, _i: _VerifierBacked = inst, _v: Any = _ver) -> Any:
            cat = SemanticOperatorCatalog(
                [_desc("selected_backend", factory=(lambda: _i) if _p == "catalog" else None)]
            )
            kw: dict[str, Any] = {"verifier": _v}
            if _p == "executor":
                kw["executor"] = _i
            elif _p == "executor_factory":
                kw["executor_factory"] = lambda _: _i
            return _bind(
                ExecutionPlanBinder(OperatorSelector(cat), cache=_strict_cache()), sid, **kw
            )

        def _vrun(item: tuple[Any, str], _b: threading.Barrier = b3) -> None:
            handle, mode = item
            _b.wait()
            for _ in range(10):
                if mode == "selected":
                    assert handle.execute(mode).provenance.verified
                else:
                    with pytest.raises(PlanBindingMismatchError) as exc:
                        handle.execute(mode)
                    assert exc.value.executed_implementation == "fallback_backend"
                    assert handle.execution_records()[-1]["verified"] is False

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(_vrun, ((_mk("va"), "fallback"), (_mk("vb"), "selected"))))
        assert inst.max_in_use == 1


def test_ocr_binding_regressions_integration_provenance_and_strict_cache():
    """Regressions for OCR-1 (strict integration provenance) and OCR-4 (strict_buckets conflict)."""
    pol = SelectionPolicy(ExecutionPhase.PREFILL)
    wl = _wl(numerical_contract_id="contract.v1")
    reqs = _reqs(contract="contract.v1")
    key = _kf(wl, "b128", pol)

    # OCR-1 (High): enforce_integration_plan=True requires positive provenance matching impl.
    rl_plan = IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="R/R")
    prod_plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/P")
    for plan, extra_props, err_match in (
        (rl_plan, {}, "omits implementation provenance"),
        (rl_plan, {"selection": "runtime_native"}, "requires 'rl_kernel'"),
        (
            rl_plan,
            {"implementation_family": "rl_kernel", "selection": "runtime_native"},
            "conflicting implementation provenance",
        ),
        (rl_plan, {"implementation_family": "custom_unknown"}, "unknown implementation_family"),
        (prod_plan, {}, "omits implementation provenance"),
        (prod_plan, {"implementation_family": "rl_kernel"}, "requires 'production'"),
    ):
        desc = _desc("cand_op", contract="contract.v1", extra_props=extra_props)
        binder = plan.create_execution_binder(
            OperatorSelector(SemanticOperatorCatalog([desc])),
            cache=_strict_cache(),
            enforce_integration_plan=True,
        )
        with pytest.raises(PlanBindingError, match=err_match):
            binder.bind_site(
                site_id="ffn.strict", cache_key=key, workload=wl, requirements=reqs, policy=pol,
                executor=lambda x: ExecutionObservation(x, "cand_op"),
            )

    for plan, extra_props, exp_impl in (
        (rl_plan, {"implementation_family": "rl_kernel"}, "rl_kernel"),
        (prod_plan, {"implementation_family": "production"}, "production"),
        (prod_plan, {"selection": "runtime_native"}, "production"),
    ):
        desc = _desc("cand_ok", contract="contract.v1", extra_props=extra_props)
        binder = plan.create_execution_binder(
            OperatorSelector(SemanticOperatorCatalog([desc])),
            cache=_strict_cache(),
            enforce_integration_plan=True,
        )
        bound = binder.bind_site(
            site_id="ffn.strict.ok", cache_key=key, workload=wl, requirements=reqs, policy=pol,
            executor=lambda x: ExecutionObservation(x, "cand_ok"),
        )
        assert bound.integration_implementation == exp_impl

    # Default ExecutionPlanBinder and create_execution_binder enforce strict_buckets=True.
    sel = OperatorSelector(SemanticOperatorCatalog([_desc("ascend_v1", contract="contract.v1")]))
    default_binder = ExecutionPlanBinder(sel)
    default_plan_binder = rl_plan.create_execution_binder(sel)
    assert default_binder.cache.strict_buckets is True
    assert default_plan_binder.cache.strict_buckets is True
    for b in (default_binder, default_plan_binder):
        with pytest.raises(UnsupportedBucketError, match="not registered"):
            b.bind_site(
                site_id="unreg", cache_key=key, workload=wl, requirements=reqs, policy=pol,
                executor=lambda x: ExecutionObservation(x, "ascend_v1"),
            )

    # OCR-4 (Medium): create_execution_binder & ExecutionPlanBinder reject strict_buckets conflicts.
    for make in (rl_plan.create_execution_binder, ExecutionPlanBinder):
        with pytest.raises(ValueError, match="strict_buckets=True conflicts"):
            make(sel, cache=SelectionCache(strict_buckets=False), strict_buckets=True)
        with pytest.raises(ValueError, match="strict_buckets=False conflicts"):
            make(sel, cache=SelectionCache(strict_buckets=True), strict_buckets=False)
    strict_supplied = SelectionCache(strict_buckets=True)
    assert rl_plan.create_execution_binder(sel, cache=strict_supplied).cache is strict_supplied
    assert (
        rl_plan.create_execution_binder(
            sel, cache=strict_supplied, strict_buckets=True
        ).cache
        is strict_supplied
    )


def test_bound_method_owner_observation_and_strict_integration_route_enforcement():
    """Regressions for PR #1320 P1 (bound method owner capture) and P2 (strict route errors)."""
    pol = SelectionPolicy(ExecutionPhase.PREFILL)
    wl = _wl(numerical_contract_id="contract.v1")
    reqs = _reqs(contract="contract.v1")
    key = _kf(wl, "b128", pol)

    # P1: bound method executor=op.forward & executor_factory=lambda _: op.forward observe op.
    class _BoundMethodConflictOp:
        def __init__(self) -> None:
            self.executed_backend: str | None = None

        def forward(self, value: Any) -> dict[str, Any]:
            self.executed_backend = "fallback"
            return {"output": value, "executed_implementation": "fast"}

    class _BoundMethodCleanOp:
        def __init__(self) -> None:
            self.executed_backend: str | None = None

        def forward(self, value: Any) -> Any:
            self.executed_backend = "fast"
            return value

    fast_desc = _desc(
        "fast", contract="contract.v1", extra_props={"implementation_family": "rl_kernel"}
    )
    sel = OperatorSelector(SemanticOperatorCatalog([fast_desc]))
    binder = ExecutionPlanBinder(sel, cache=_strict_cache())

    for label, make_kw in (
        ("executor", lambda op: {"executor": op.forward}),
        ("executor_factory", lambda op: {"executor_factory": lambda _lr, _o=op: _o.forward}),
    ):
        conflict_op = _BoundMethodConflictOp()
        bound_conflict = binder.bind_site(
            site_id=f"bm.conflict.{label}",
            cache_key=key,
            workload=wl,
            requirements=reqs,
            policy=pol,
            **make_kw(conflict_op),
        )
        with pytest.raises(PlanBindingMismatchError, match="conflicting") as exc:
            bound_conflict.execute("x")
        assert exc.value.executed_implementation == "fallback"
        assert bound_conflict.execution_records()[-1]["verified"] is False

        clean_op = _BoundMethodCleanOp()
        bound_clean = binder.bind_site(
            site_id=f"bm.clean.{label}",
            cache_key=key,
            workload=wl,
            requirements=reqs,
            policy=pol,
            **make_kw(clean_op),
        )
        res = bound_clean.execute("ok")
        assert res.output == "ok" and res.provenance.verified is True
        assert res.provenance.executed_implementation == "fast"

    # P2: enforce_integration_plan=True rejects missing IntegrationPlan and unmapped operators.
    no_plan_binder = ExecutionPlanBinder(
        sel, cache=_strict_cache(), integration_plan=None, enforce_integration_plan=True
    )
    with pytest.raises(PlanBindingError, match="requires an IntegrationPlan"):
        no_plan_binder.bind_site(
            site_id="strict.no_plan",
            cache_key=key,
            workload=wl,
            requirements=reqs,
            policy=pol,
            executor=lambda x: ExecutionObservation(x, "fast"),
        )

    rl_plan = IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="R/R")
    unmapped_wl = _wl(op="custom_unmapped_op", numerical_contract_id="contract.v1")
    unmapped_key = _kf(unmapped_wl, "b128", pol)
    unmapped_desc = _desc(
        "custom_fast",
        op="custom_unmapped_op",
        contract="contract.v1",
        extra_props={"implementation_family": "rl_kernel"},
    )
    unmapped_sel = OperatorSelector(SemanticOperatorCatalog([unmapped_desc]))
    unmapped_cache = _strict_cache(_b("b128", (128, 4096), op="custom_unmapped_op"))
    strict_unmapped_binder = rl_plan.create_execution_binder(
        unmapped_sel, cache=unmapped_cache, enforce_integration_plan=True
    )
    with pytest.raises(PlanBindingError, match="unmapped operator"):
        strict_unmapped_binder.bind_site(
            site_id="strict.unmapped",
            cache_key=unmapped_key,
            workload=unmapped_wl,
            requirements=reqs,
            policy=pol,
            executor=lambda x: ExecutionObservation(x, "custom_fast"),
        )
    # Supplying an explicit integration_module allows strict provenance verification to proceed.
    bound_explicit = strict_unmapped_binder.bind_site(
        site_id="strict.explicit",
        cache_key=unmapped_key,
        workload=unmapped_wl,
        requirements=reqs,
        policy=pol,
        integration_module="ffn",
        executor=lambda x: ExecutionObservation(x, "custom_fast"),
    )
    assert bound_explicit.integration_module == "ffn"
    assert bound_explicit.integration_implementation == "rl_kernel"

    # Non-enforced binder still allows unmapped operators without error.
    lax_unmapped_binder = rl_plan.create_execution_binder(
        unmapped_sel, cache=unmapped_cache, enforce_integration_plan=False
    )
    bound_lax = lax_unmapped_binder.bind_site(
        site_id="lax.unmapped",
        cache_key=unmapped_key,
        workload=unmapped_wl,
        requirements=reqs,
        policy=pol,
        executor=lambda x: ExecutionObservation(x, "custom_fast"),
    )
    assert bound_lax.integration_module is None and bound_lax.integration_implementation is None
