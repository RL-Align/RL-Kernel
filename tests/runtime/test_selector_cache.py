# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for Task 34 (Part 1) selection cache, bucket validation, and bounded invalidation."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import pytest

from rl_engine.runtime.performance import (
    ExecutionPhase,
    OperatorPerformanceRecord,
    OperatorWorkloadKey,
    PerformanceStore,
)
from rl_engine.runtime.selector import (
    ExecutionDirection,
    OperatorSelectionError,
    OperatorSelector,
    SelectionCache,
    SelectionCacheError,
    SelectionCacheKey,
    SelectionObjective,
    SelectionPolicy,
    SelectionStatus,
    ShapeBucketSpec,
    TopologyKey,
    UnsupportedBucketError,
    compute_candidate_backends_fingerprint,
    compute_implementation_fingerprint,
    compute_policy_fingerprint,
    compute_requirements_fingerprint,
    compute_store_fingerprint,
    extract_capabilities_digest,
    validate_bucket,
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


def _b(bucket_id: str = "b128", shape: tuple[int, ...] = (128, 4096)) -> ShapeBucketSpec:
    return ShapeBucketSpec(bucket_id, shape, validated=True, operator="det_gemm")


def _key(policy: SelectionPolicy | None = None, **kw: Any) -> SelectionCacheKey:
    pol = policy or SelectionPolicy(phase=ExecutionPhase.PREFILL)
    defaults: dict[str, Any] = dict(
        operator="det_gemm",
        chip="Ascend910B3",
        software_versions={"cann": "8.0", "driver": "24.1", "torch": "2.4.1"},
        implementation_fingerprint="impl_set_v1",
        numerical_rules="contract.gemm.strict.v1",
        dtype="bfloat16",
        layout="row_major",
        shape=(128, 4096),
        bucket_id="b128",
        phase=ExecutionPhase.PREFILL,
        direction=ExecutionDirection.FORWARD,
        topology=TopologyKey(world_size=8, tp_size=2, cp_size=1, ep_size=1, dp_size=4, pp_size=1),
        policy_fingerprint=compute_policy_fingerprint(pol),
    )
    defaults.update(kw)
    return SelectionCacheKey(**defaults)


class _CountingSelector(OperatorSelector):
    def __init__(self, catalog: SemanticOperatorCatalog, store: PerformanceStore | None = None):
        super().__init__(catalog, store)
        self.calls = 0

    def select(self, **kwargs: Any):
        self.calls += 1
        return super().select(**kwargs)


def _kf(
    wl: OperatorWorkloadKey, bucket: str, pol: SelectionPolicy, fp: str = "v1", **kw: Any
) -> SelectionCacheKey:
    return SelectionCacheKey.from_workload(
        wl, bucket_id=bucket, implementation_fingerprint=fp, policy=pol, **kw
    )


def _select(
    cache: SelectionCache,
    key: SelectionCacheKey,
    selector: OperatorSelector,
    wl: OperatorWorkloadKey,
    pol: SelectionPolicy,
    site_id: str = "layer0.proj",
    reqs: OperatorRequirements | None = None,
):
    return cache.get_or_select(
        key, selector, workload=wl, requirements=reqs or _reqs(), policy=pol, site_id=site_id
    )


def test_cache_key_canonical_stability_roundtrip_and_strict_validation():
    pol = SelectionPolicy(phase=ExecutionPhase.PREFILL)
    ka = _key(
        pol,
        dtype="bf16",
        software_versions={"torch": "2.4.1", "CANN": "8.0", "driver": "24.1"},
        topology={"world_size": 8, "tp": 2, "dp": 4},
    )
    kb = _key(
        pol,
        dtype="bfloat16",
        software_versions={"driver": "24.1", "cann": "8.0", "torch": "2.4.1"},
        topology=TopologyKey(world_size=8, tp_size=2, dp_size=4),
    )
    assert ka == kb and ka.canonical_json() == kb.canonical_json()
    assert ka.digest() == kb.digest() and len(ka.digest()) == 64
    assert hash(ka) == hash(kb) and len({ka, kb}) == 1
    assert SelectionCacheKey.from_dict(json.loads(ka.canonical_json())) == ka

    catalog = SemanticOperatorCatalog([_desc("ascend_a"), _desc("ascend_b")])
    fp_a = compute_implementation_fingerprint(catalog, semantic_op="det_gemm")
    fp_b = compute_implementation_fingerprint(
        catalog, semantic_op="det_gemm", candidate_backends=("ascend_a",)
    )
    assert len(fp_a) == 64 and fp_a != fp_b

    for bad_topo in (
        {"world_size": True}, {"tp_size": False}, {"cp_size": 0}, {"ep_size": -1},
        {"dp_size": True}, {"pp_size": 0}, {"tp": 2, "tp_size": 4}, {"unknown_dim": 2},
    ):
        with pytest.raises(ValueError):
            TopologyKey.from_mapping(bad_topo)

    for bad_kw in (
        {"operator": " "}, {"chip": ""}, {"software_versions": {}},
        {"software_versions": {"cann": "8.0", "CANN": "8.1"}},
        {"implementation_fingerprint": ""}, {"numerical_rules": " "},
        {"dtype": ""}, {"layout": ""}, {"bucket_id": ""}, {"policy_fingerprint": ""},
        {"shape": ()}, {"shape": (-1, 64)}, {"shape": (True, 64)},
        {"expert_token_counts": (4, -1)}, {"expert_token_counts": (False, 4)},
        {"draft_length": -1}, {"draft_length": True}, {"schema_version": "bad.v0"},
        {"requirements_fingerprint": " "}, {"candidate_backends_fingerprint": ""},
        {"store_fingerprint": " "},
    ):
        with pytest.raises(ValueError):
            _key(pol, **bad_kw)

    for bad_cache in (
        {"max_entries": 0}, {"max_entries": True}, {"max_audit_records": 0},
        {"max_audit_records": False}, {"strict_buckets": 1},
    ):
        with pytest.raises(ValueError):
            SelectionCache(**bad_cache)


def test_single_dimension_invalidation_matrix():
    """Changing EACH cache key dimension one at a time must miss and report the exact field."""
    base_pol = SelectionPolicy(ExecutionPhase.PREFILL, SelectionObjective.MIN_LATENCY)
    alt_pol = SelectionPolicy(ExecutionPhase.PREFILL, SelectionObjective.MIN_WORKSPACE)
    train_pol = SelectionPolicy(ExecutionPhase.TRAIN, SelectionObjective.MIN_LATENCY)
    base_topo_dict = {
        "world_size": 8, "tp_size": 2, "cp_size": 1, "ep_size": 1, "dp_size": 4, "pp_size": 1,
    }
    base_wl = _wl(
        device_model="Ascend910B3",
        shape=(128, 4096),
        topology=base_topo_dict,
        expert_token_counts=(4, 4),
        speculative_draft_len=2,
    )
    desc = _desc(
        "ascend_det",
        extra_dims={"expert_token_counts": ((4, 4), (8, 0)), "speculative_draft_len": (2, 4)},
    )
    alt_desc = replace(
        desc,
        backend_id="ascend_det_v2",
        determinism_or_alignment_properties={
            **desc.determinism_or_alignment_properties,
            "numerical_contract_id": "contract.gemm.strict.v2",
        },
    )
    catalog = SemanticOperatorCatalog([desc, alt_desc])
    topo = TopologyKey(**base_topo_dict)
    base_key = _kf(
        base_wl,
        "b128",
        base_pol,
        "impl_v1",
        software_versions={"runtime": "CANN-8.0", "cann": "8.0", "torch_npu": "2.4.1"},
    )
    buckets = (_b("b128", (128, 4096)), _b("b128_alt", (128, 4096)), _b("b64", (64, 4096)))

    class _Cap:
        def cache_key(self) -> dict[str, str]:
            return {"soc": "910b3_cube"}

    sw2 = {"runtime": "CANN-8.1", "cann": "8.1", "torch_npu": "2.4.1"}
    v2 = "contract.gemm.strict.v2"
    alt_fp = compute_policy_fingerprint(alt_pol)
    c80 = {"expert_token_counts": (8, 0)}
    matrix: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], Any]] = [
        ("chip", {"chip": "npu:Ascend910C"}, {"device_model": "Ascend910C"}, {}, None),
        ("capabilities_digest", {"capabilities": _Cap()}, {}, {}, None),
        (
            "software_versions",
            {"software_versions": sw2},
            {"software_version": "CANN-8.1"},
            {},
            None,
        ),
        ("implementation_fingerprint", {"implementation_fingerprint": "impl_v2"}, {}, {}, None),
        (
            "numerical_rules",
            {"numerical_rules": v2},
            {"numerical_contract_id": v2},
            {"contract": v2},
            None,
        ),
        ("dtype", {"dtype": "float16"}, {"dtype": "float16"}, {"dtype": "float16"}, None),
        ("layout", {"layout": "col_major"}, {"layout": "col_major"}, {}, None),
        ("shape", {"shape": (64, 4096), "bucket_id": "b64"}, {"shape": (64, 4096)}, {}, None),
        ("bucket_id", {"bucket_id": "b128_alt"}, {}, {}, None),
        ("direction", {"direction": ExecutionDirection.BACKWARD}, {}, {}, None),
        *[
            (
                f"topology.{f}",
                {"topology": replace(topo, **{f: v})},
                {"topology": {**base_topo_dict, f: v}},
                {"topology": {**base_topo_dict, f: v}},
                None,
            )
            for f, v in (
                ("world_size", 16), ("tp_size", 4), ("cp_size", 2),
                ("ep_size", 4), ("dp_size", 2), ("pp_size", 2),
            )
        ],
        ("expert_token_counts", c80, c80, {}, None),
        ("draft_length", {"draft_length": 4}, {"speculative_draft_len": 4}, {}, None),
        ("policy_fingerprint", {"policy_fingerprint": alt_fp}, {}, {}, alt_pol),
    ]

    for dim, key_upd, wl_upd, req_upd, pol_ovr in matrix:
        selector = _CountingSelector(catalog)
        cache = SelectionCache(validated_buckets=buckets)
        first = _select(
            cache, base_key, selector, base_wl, base_pol, reqs=_reqs(topology=base_topo_dict)
        )
        assert not first.hit and first.reason == "cache_miss" and selector.calls == 1
        repeat = _select(
            cache, base_key, selector, base_wl, base_pol, reqs=_reqs(topology=base_topo_dict)
        )
        assert repeat.hit and repeat.reason == "cache_hit" and selector.calls == 1
        eff_req = _reqs(**{"topology": base_topo_dict, **req_upd})
        second = _select(
            cache,
            replace(base_key, **key_upd),
            selector,
            replace(base_wl, **wl_upd),
            pol_ovr or base_pol,
            reqs=eff_req,
        )
        expected_dims = (
            ("shape", "bucket_id")
            if dim == "shape"
            else ((dim, "requirements") if req_upd else (dim,))
        )
        assert not second.hit and selector.calls == 2
        assert second.invalidated_fields == expected_dims
        assert second.reason == f"invalidated:{','.join(expected_dims)}"
        assert second.previous_digest == first.cache_digest

    selector = _CountingSelector(catalog)
    cache = SelectionCache(validated_buckets=buckets)
    _select(cache, base_key, selector, base_wl, base_pol, reqs=_reqs(topology=base_topo_dict))
    train_key = replace(
        base_key,
        phase=ExecutionPhase.TRAIN,
        policy_fingerprint=compute_policy_fingerprint(train_pol),
    )
    res = _select(
        cache,
        train_key,
        selector,
        replace(base_wl, phase=ExecutionPhase.TRAIN),
        train_pol,
        reqs=_reqs(topology=base_topo_dict),
    )
    assert not res.hit and res.invalidated_fields == ("phase", "policy_fingerprint")
    assert res.reason == "invalidated:phase,policy_fingerprint"


def test_duck_typed_capabilities_cache_key_and_fingerprint():
    class CapKey:
        def __init__(self, rev: str) -> None:
            self.rev = rev

        def cache_key(self) -> dict[str, str]:
            return {"chip": "Ascend910B3", "cube_rev": self.rev}

    class CapFp:
        def __init__(self, fp: str) -> None:
            self._fp = fp

        def fingerprint(self) -> str:
            return self._fp

    class CapAttr:
        fingerprint = "npu-cap-static-v1"

    class BadCap:
        pass

    class EmptyCap:
        def cache_key(self) -> str:
            return "  "

    assert extract_capabilities_digest(None) is None
    assert extract_capabilities_digest(CapKey("r1")) != extract_capabilities_digest(CapKey("r2"))
    assert extract_capabilities_digest(CapFp("f1")) != extract_capabilities_digest(CapFp("f2"))
    assert extract_capabilities_digest(CapAttr()) is not None
    with pytest.raises(TypeError, match="cache_key\\(\\) or fingerprint\\(\\)"):
        extract_capabilities_digest(BadCap())
    with pytest.raises(ValueError, match="non-empty"):
        extract_capabilities_digest(EmptyCap())

    pol, wl = SelectionPolicy(ExecutionPhase.PREFILL), _wl()
    selector = _CountingSelector(SemanticOperatorCatalog([_desc("ascend_ok")]))
    cache = SelectionCache(validated_buckets=(_b(),))
    k1 = _kf(wl, "b128", pol, capabilities=CapKey("r1"))
    k2 = _kf(wl, "b128", pol, capabilities=CapKey("r2"))
    r1 = cache.get_or_select(
        k1, selector, workload=wl, requirements=_reqs(), policy=pol,
        site_id="s", capabilities=CapKey("r1"),
    )
    r2 = cache.get_or_select(
        k2, selector, workload=wl, requirements=_reqs(), policy=pol,
        site_id="s", capabilities=CapKey("r2"),
    )
    assert not r1.hit and not r2.hit and r2.invalidated_fields == ("capabilities_digest",)
    with pytest.raises(SelectionCacheError, match="capabilities_digest"):
        cache.get_or_select(
            k1, selector, workload=wl, requirements=_reqs(), policy=pol,
            site_id="s", capabilities=CapKey("r2"),
        )


def test_per_bucket_shape_validation_and_coexistence():
    b64 = ShapeBucketSpec("b64", (64, 4096), validated=True, operator="det_gemm")
    b128 = ShapeBucketSpec("b128", (128, 4096), validated=True, operator="det_gemm")
    b256 = ShapeBucketSpec("b256", (256, 4096), validated=False, operator="det_gemm")
    buckets = (b64, b128, b256)

    assert validate_bucket((64, 4096), buckets, operator="det_gemm") == b64
    assert validate_bucket((128, 4096), buckets, bucket_id="b128", operator="det_gemm") == b128
    with pytest.raises(UnsupportedBucketError, match="does not match any validated bucket"):
        validate_bucket((96, 4096), buckets, operator="det_gemm")
    with pytest.raises(UnsupportedBucketError, match="not validated"):
        validate_bucket((256, 4096), buckets, bucket_id="b256", operator="det_gemm")
    with pytest.raises(UnsupportedBucketError, match="does not match validated bucket"):
        validate_bucket((128, 4096), buckets, bucket_id="b64", operator="det_gemm")
    with pytest.raises(UnsupportedBucketError, match="not registered"):
        validate_bucket((64, 4096), buckets, bucket_id="b_missing", operator="det_gemm")
    with pytest.raises(UnsupportedBucketError, match="ambiguously"):
        validate_bucket(
            (64, 4096),
            (b64, ShapeBucketSpec("b64_dup", (64, 4096), validated=True, operator="det_gemm")),
            operator="det_gemm",
        )

    pol = SelectionPolicy(ExecutionPhase.PREFILL)
    selector = _CountingSelector(SemanticOperatorCatalog([_desc("ascend_fast")]))

    # Default SelectionCache() is strict_buckets=True and fails closed on unregistered buckets.
    default_cache = SelectionCache()
    assert default_cache.strict_buckets is True
    wl64, wl128, wl96 = _wl(shape=(64, 4096)), _wl(shape=(128, 4096)), _wl(shape=(96, 4096))
    k64, k128, k96 = _kf(wl64, "b64", pol), _kf(wl128, "b128", pol), _kf(wl96, "b96", pol)
    with pytest.raises(UnsupportedBucketError, match="not registered"):
        _select(default_cache, k64, selector, wl64, pol, "gemm0")
    assert selector.calls == 0

    opt_out_cache = SelectionCache(strict_buckets=False)
    assert opt_out_cache.strict_buckets is False
    assert not _select(opt_out_cache, k64, selector, wl64, pol, "gemm0").hit
    selector.calls = 0

    cache = SelectionCache(validated_buckets=buckets)
    r64 = _select(cache, k64, selector, wl64, pol, "gemm0")
    r128 = _select(cache, k128, selector, wl128, pol, "gemm0")
    assert not r64.hit and not r128.hit and r128.invalidated_fields == ("shape", "bucket_id")
    assert _select(cache, k64, selector, wl64, pol, "gemm0").hit
    assert _select(cache, k128, selector, wl128, pol, "gemm0").hit
    assert selector.calls == 2

    wl64_sw = replace(wl64, software_version="CANN-8.1")
    r64_sw = _select(cache, _kf(wl64_sw, "b64", pol), selector, wl64_sw, pol, "gemm0")
    assert not r64_sw.hit and r64_sw.invalidated_fields == ("software_versions",)
    with pytest.raises(UnsupportedBucketError):
        _select(cache, k96, selector, wl96, pol, "gemm0")
    assert cache.stats()["bucket_rejections"] == 1
    assert any(rec["event"] == "bucket_rejected" for rec in cache.audit_records())
    with pytest.raises(SelectionCacheError, match="shape"):
        _select(cache, k64, selector, wl128, pol, "gemm0")


def test_cache_request_drift_requirements_and_candidates():
    """Drifting requirements or candidate_backends must never hit a stale cached decision."""
    pol = SelectionPolicy(ExecutionPhase.PREFILL)
    wl = _wl(
        device_type="cpu", device_model="cpu", software_version="test", dtype="float32",
        shape=(8, 8), numerical_contract_id="contract.v1", topology={"world_size": 1},
    )
    kw = dict(contract="contract.v1", shapes=((8, 8),), dtypes=frozenset({"float32"}))
    desc_a = _desc("backend_a", **kw, extra_props={"align_mode": "strict"})
    desc_b = _desc("backend_b", **kw, extra_props={"align_mode": "relaxed"})
    catalog = SemanticOperatorCatalog([desc_a, desc_b])
    selector = _CountingSelector(catalog)
    cache = SelectionCache(validated_buckets=(_b("b8", (8, 8)),))
    base_key = _kf(wl, "b8", pol, "candidate-set-v1")

    def _req(**align: Any) -> OperatorRequirements:
        return OperatorRequirements(
            "cpu", "float32", {"world_size": 1}, {"numerical_contract_id": "contract.v1", **align}
        )

    def _get(req: OperatorRequirements, cands: Any = None, site: str = "s", k: Any = base_key):
        return cache.get_or_select(
            k, selector, workload=wl, requirements=req, policy=pol,
            candidate_backends=cands, site_id=site,
        )

    req_det, req_nondet = _req(deterministic=True), _req(deterministic=False)
    req_relaxed = _req(deterministic=True, align_mode="relaxed")

    first = _get(req_det, ("backend_a",))
    assert not first.hit and first.decision.selected_backend_id == "backend_a"
    assert selector.calls == 1

    for cands in (("backend_b",), ("backend_a",)):
        with pytest.raises(OperatorSelectionError):
            _get(req_nondet, cands)
    assert selector.calls == 3 and len(cache) == 1

    cand_b = _get(req_det, ("backend_b",))
    assert not cand_b.hit and cand_b.decision.selected_backend_id == "backend_b"
    assert cand_b.invalidated_fields == ("candidate_backends",)

    req_change = _get(req_relaxed, ("backend_b",))
    assert not req_change.hit and req_change.invalidated_fields == ("requirements",)

    hit_a = _get(req_det, ("backend_a",))
    assert hit_a.hit and hit_a.decision.selected_backend_id == "backend_a" and selector.calls == 5

    all_before = _get(req_det, None, "cat")
    catalog.register_backend(replace(desc_a, version_or_build_fingerprint="a-v2"), replace=True)
    all_after = _get(req_det, None, "cat")
    assert not all_before.hit and not all_after.hit
    assert all_after.invalidated_fields == ("candidate_backends",)

    bad_req = replace(
        base_key, requirements_fingerprint=compute_requirements_fingerprint(req_nondet)
    )
    with pytest.raises(SelectionCacheError, match="requirements_fingerprint"):
        _get(req_det, None, "s", bad_req)
    bad_cand_fp = compute_candidate_backends_fingerprint(
        selector, semantic_op="det_gemm", candidate_backends=("backend_b",)
    )
    bad_cand = replace(base_key, candidate_backends_fingerprint=bad_cand_fp)
    with pytest.raises(SelectionCacheError, match="candidate_backends_fingerprint"):
        _get(req_det, ("backend_a",), "s", bad_cand)


def test_lru_eviction_manual_invalidation_and_multithreaded_cache_safety():
    pol = SelectionPolicy(ExecutionPhase.PREFILL)
    shapes = tuple((16 * (i + 1), 4096) for i in range(12))
    buckets = tuple(_b(f"b{i}", shapes[i]) for i in range(len(shapes)))
    catalog = SemanticOperatorCatalog([_desc("ascend_ok", shapes=shapes)])
    selector = _CountingSelector(catalog)
    cache = SelectionCache(max_entries=2, validated_buckets=buckets)
    wls = [_wl(shape=s) for s in shapes[:3]]
    keys = [_kf(wls[i], f"b{i}", pol) for i in range(3)]

    r0 = _select(cache, keys[0], selector, wls[0], pol, "s0")
    r1 = _select(cache, keys[1], selector, wls[1], pol, "s1")
    assert cache.lookup(keys[0], site_id="s0") is None
    assert cache.lookup(r0.cache_key, site_id="s0") is not None
    assert (
        cache.lookup(
            keys[0], site_id="s0", workload=wls[0], policy=pol,
            requirements=_reqs(), selector=selector,
        )
        is not None
    )
    _select(cache, keys[2], selector, wls[2], pol, "s2")
    assert len(cache) == 2 and cache.stats()["evictions"] == 1
    assert cache.lookup(r1.cache_key, site_id="s1") is None
    assert cache.lookup(r0.cache_key, site_id="s0") is not None
    assert any(rec["event"] == "evicted" for rec in cache.audit_records())

    with pytest.raises(ValueError, match="specify site_id or predicate"):
        cache.invalidate()
    assert cache.invalidate(site_id="s0") == 1
    assert cache.invalidate(predicate=lambda k, _d: k.bucket_id == "b2") == 1
    assert len(cache) == 0
    _select(cache, keys[0], selector, wls[0], pol, "s0")
    assert cache.clear() == 1 and len(cache) == 0

    conc_cache = SelectionCache(max_entries=6, validated_buckets=buckets)
    conc_selector = OperatorSelector(catalog)
    barrier = threading.Barrier(8)

    def _worker(tid: int) -> list[str]:
        barrier.wait()
        selected: list[str] = []
        for step in range(25):
            idx = (tid + step) % len(shapes)
            wl = _wl(shape=shapes[idx])
            key = _kf(wl, f"b{idx}", pol)
            res = conc_cache.get_or_select(
                key, conc_selector, workload=wl, requirements=_reqs(),
                policy=pol, site_id=f"site_{idx % 4}",
            )
            selected.append(res.decision.selected_backend_id)
        return selected

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(8)))
    assert all(all(bid == "ascend_ok" for bid in ids) for ids in results)
    assert len(conc_cache) == 6
    stats = conc_cache.stats()
    assert stats["entries"] == 6
    assert stats["evictions"] > 0
    assert stats["hits"] + stats["misses"] == 8 * 25


def test_bounded_site_history_and_post_eviction_invalidation():
    """R2-3 regression: site/bucket history is bounded to max_entries and cleared on invalidate."""
    wl, pol = _wl(), SelectionPolicy(ExecutionPhase.PREFILL)
    key, reqs = _kf(wl, "b128", pol), _reqs()
    sel = OperatorSelector(SemanticOperatorCatalog([_desc("selected_backend")]))
    bounded = SelectionCache(max_entries=1, max_audit_records=2, validated_buckets=(_b(),))
    last_res = None
    for i in range(50):
        last_res = bounded.get_or_select(
            key, sel, workload=wl, requirements=reqs, policy=pol, site_id=f"s{i}"
        )
    assert last_res is not None
    assert len(bounded) == 1
    assert len(bounded._last_by_site) == 1
    assert len(bounded._last_by_site_bucket) == 1
    assert list(bounded._last_by_site.keys()) == ["s49"]
    assert list(bounded._last_by_site_bucket.keys()) == [("s49", "b128")]
    assert bounded._last_by_site["s49"] == last_res.cache_key
    assert bounded._last_by_site_bucket[("s49", "b128")] == last_res.cache_key

    wl_other = replace(wl, device_model="Ascend910C")
    key_other = _kf(wl_other, "b128", pol)
    ev_cache = SelectionCache(max_entries=2, validated_buckets=(_b(),))
    for sid, k, w in (("s0", key, wl), ("s1", key, wl), ("s1", key_other, wl_other)):
        ev_cache.get_or_select(k, sel, workload=w, requirements=reqs, policy=pol, site_id=sid)
    assert "s0" in ev_cache._last_by_site and ev_cache.invalidate(site_id="s0") == 0
    assert "s0" not in ev_cache._last_by_site
    assert all(s != "s0" for s, _ in ev_cache._last_by_site_bucket)


def test_store_mutation_invalidates_cached_decision():
    """New or updated PerformanceStore measurements must invalidate cached untuned/tuned entries."""
    wl = _wl()
    reqs = _reqs()
    d_slow = _desc("ascend_slow", ws=1024)
    d_fast = _desc("ascend_fast", ws=2048)
    catalog = SemanticOperatorCatalog([d_slow, d_fast])
    store = PerformanceStore()
    selector = _CountingSelector(catalog, store)
    pol = SelectionPolicy(
        ExecutionPhase.PREFILL,
        SelectionObjective.MIN_LATENCY,
        default_backend_id="ascend_slow",
        implementation_fingerprints={"ascend_slow": "impl_v1", "ascend_fast": "impl_v1"},
    )
    cache = SelectionCache(validated_buckets=(_b(),))
    key = _kf(wl, "b128", pol, "impl_v1")

    r_untuned = _select(cache, key, selector, wl, pol, "gemm", reqs)
    assert not r_untuned.hit and r_untuned.decision.status is SelectionStatus.UNTUNED
    assert r_untuned.decision.selected_backend_id == "ascend_slow"
    assert _select(cache, key, selector, wl, pol, "gemm", reqs).hit
    assert selector.calls == 1

    # Add warmed-up measurements favoring ascend_fast -> cached untuned decision must invalidate.
    store.add_operator_record(_perf(wl, d_slow, 3.5, 1024))
    store.add_operator_record(_perf(wl, d_fast, 0.9, 2048))
    assert cache.lookup(
        key, site_id="gemm", workload=wl, policy=pol, requirements=reqs, selector=selector
    ) is None
    with pytest.raises(SelectionCacheError, match="store_fingerprint"):
        cache.lookup(r_untuned.cache_key, site_id="gemm", selector=selector)

    r_tuned = _select(cache, key, selector, wl, pol, "gemm", reqs)
    assert not r_tuned.hit and selector.calls == 2
    assert r_tuned.decision.status is SelectionStatus.TUNED
    assert r_tuned.decision.selected_backend_id == "ascend_fast"
    assert r_tuned.invalidated_fields == ("performance_store",)
    assert r_tuned.reason == "invalidated:performance_store"
    assert _select(cache, key, selector, wl, pol, "gemm", reqs).hit

    # Updating an existing record in place must also invalidate and switch winner.
    store.add_operator_record(_perf(wl, d_slow, 0.4, 1024), replace=True)
    r_updated = _select(cache, key, selector, wl, pol, "gemm", reqs)
    assert not r_updated.hit and selector.calls == 3
    assert r_updated.decision.selected_backend_id == "ascend_slow"
    assert r_updated.invalidated_fields == ("performance_store",)


def test_key_workload_consistency_and_lookup_canonicalization():
    """Mismatched key/workload fields and conflicting lookup fingerprints must fail closed."""
    pol = SelectionPolicy(ExecutionPhase.PREFILL)
    alt_pol = SelectionPolicy(ExecutionPhase.PREFILL, SelectionObjective.MIN_WORKSPACE)
    wl = _wl(numerical_contract_id="contract.v1")
    reqs = _reqs(contract="contract.v1")
    sel = _CountingSelector(SemanticOperatorCatalog([_desc("ascend_v1", contract="contract.v1")]))
    cache = SelectionCache(validated_buckets=(_b(),))

    # from_workload rejects contradictory chip, software_versions, topology, and numerical_rules.
    for bad_kw, match in (
        ({"chip": "npu:Ascend910C"}, "chip"),
        ({"software_versions": {"runtime": "CANN-8.1"}}, "software_versions"),
        ({"software_versions": {"cann": "8.0"}}, "software_versions"),
        ({"topology": {"tp_size": 4, "cp_size": 1}}, "topology"),
        ({"numerical_rules": "contract.v2"}, "numerical_rules"),
    ):
        with pytest.raises(SelectionCacheError, match=match):
            SelectionCacheKey.from_workload(
                wl, bucket_id="b128", implementation_fingerprint="v1", policy=pol, **bad_kw
            )

    # Complete canonical key built via from_workload hits directly in lookup().
    complete_key = SelectionCacheKey.from_workload(
        wl,
        bucket_id="b128",
        implementation_fingerprint="v1",
        policy=pol,
        requirements=reqs,
        selector=sel,
    )
    res = _select(cache, complete_key, sel, wl, pol, "s", reqs)
    assert not res.hit and res.cache_key == complete_key
    assert cache.lookup(complete_key, site_id="s") is not None
    assert (
        cache.lookup(
            complete_key, site_id="s", workload=wl, policy=pol, requirements=reqs, selector=sel
        )
        is not None
    )

    # Mismatched chip, software_versions, topology, and contract fail closed in get_or_select.
    base_key = _kf(wl, "b128", pol)
    for bad_key, match in (
        (replace(base_key, chip="npu:Ascend910C"), "chip"),
        (replace(base_key, software_versions={"runtime": "CANN-8.1"}), "software_versions"),
        (replace(base_key, topology=TopologyKey(tp_size=4, cp_size=1)), "topology"),
        (replace(base_key, numerical_rules="contract.v10"), "numerical_rules"),
    ):
        with pytest.raises(SelectionCacheError, match=match):
            _select(cache, bad_key, sel, wl, pol, "s", reqs)
        with pytest.raises(SelectionCacheError, match=match):
            cache.lookup(bad_key, site_id="s", workload=wl)

    # lookup() fails closed on conflicting requirements, candidate_backends, store, and policy fps.
    other_reqs = _reqs(contract="contract.v1", dtype="float16")
    with pytest.raises(SelectionCacheError, match="requirements_fingerprint"):
        cache.lookup(complete_key, site_id="s", requirements=other_reqs)
    with pytest.raises(SelectionCacheError, match="candidate_backends_fingerprint"):
        cache.lookup(complete_key, site_id="s", selector=sel, candidate_backends=("ascend_v1",))
    with pytest.raises(SelectionCacheError, match="policy_fingerprint"):
        cache.lookup(complete_key, site_id="s", policy=alt_pol)
    alt_store = PerformanceStore(
        operator_records=[_perf(wl, _desc("ascend_v1", contract="contract.v1"), 1.0)]
    )
    wrong_store_key = replace(
        complete_key,
        store_fingerprint=compute_store_fingerprint(alt_store, workload=wl),
    )
    with pytest.raises(SelectionCacheError, match="store_fingerprint"):
        cache.lookup(wrong_store_key, site_id="s", selector=sel)
    assert sel.calls == 1


def test_ocr_cache_regressions_topology_contract_and_hit_history():
    """Regressions for OCR-2 (strict topology), OCR-3 (exact contract), and OCR-5 (hit history)."""
    pol = SelectionPolicy(ExecutionPhase.PREFILL)
    wl = _wl(numerical_contract_id="contract.v1")
    reqs = _reqs(contract="contract.v1")
    key = _kf(wl, "b128", pol)

    # OCR-2 (High): from_workload rejects unknown custom topology axes instead of dropping them.
    wl_custom_topo = _wl(topology={"tp_size": 2, "custom_ring_axis": 4})
    with pytest.raises(ValueError, match="unsupported topology key"):
        SelectionCacheKey.from_workload(
            wl_custom_topo, bucket_id="b128", implementation_fingerprint="v1", policy=pol
        )

    # OCR-3 (High): contract ID matching is exact; "contract.v1" must never match "contract.v10".
    sel = _CountingSelector(SemanticOperatorCatalog([_desc("ascend_v1", contract="contract.v1")]))
    cache = SelectionCache(validated_buckets=(_b(),))
    key_v10 = replace(key, numerical_rules="contract.v10")
    with pytest.raises(SelectionCacheError, match="numerical_rules"):
        cache.get_or_select(key_v10, sel, workload=wl, requirements=reqs, policy=pol, site_id="c")
    assert sel.calls == 0 and len(cache) == 0

    # OCR-5 (Low): cache hit refreshes _last_by_site and _last_by_site_bucket (within max_entries).
    hist_cache = SelectionCache(max_entries=2, validated_buckets=(_b(),))
    wl_b = replace(wl, device_model="Ascend910C")
    wl_c = replace(wl, software_version="CANN-8.1")
    k_a = key
    k_b = _kf(wl_b, "b128", pol)
    k_c = _kf(wl_c, "b128", pol)
    r_a = _select(hist_cache, k_a, sel, wl, pol, "h", reqs)
    r_b = _select(hist_cache, k_b, sel, wl_b, pol, "h", reqs)
    assert not r_a.hit and not r_b.hit and r_b.invalidated_fields == ("chip",)
    r_hit_a = _select(hist_cache, k_a, sel, wl, pol, "h", reqs)
    assert r_hit_a.hit
    r_c = _select(hist_cache, k_c, sel, wl_c, pol, "h", reqs)
    assert not r_c.hit
    assert r_c.invalidated_fields == ("software_versions",)
    assert r_c.previous_digest == r_a.cache_digest
    assert len(hist_cache._last_by_site) == 1 and len(hist_cache._last_by_site_bucket) == 1
