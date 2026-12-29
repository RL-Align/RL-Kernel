# SPDX-License-Identifier: Apache-2.0
"""Qwen4 runtime provenance tests: test_split_policy."""

from __future__ import annotations

from dataclasses import replace

from rl_engine.runtime.provenance import qwen4 as q4
from rl_engine.runtime.provenance import readback as rb
from rl_engine.runtime.provenance.qwen4 import common as q4_common

from ._helpers import (
    _OMIT,
    _assert_entry_code,
    _bind_make_readback,
    _codes,
    _complete_fixture,
    _disabled_split,
    _dispatch,
    _dispatch_kwargs,
    _kv_split_policy,
    _make_readback,
    _qsa_aux,
    _qsa_source,
    _raises_dispatch,
    _raises_readback,
    _raises_value_error,
    _readback,
    _readback_kwargs,
    _readback_payload,
    _review5_gemm_bundle,
    _review7_assert_four_path_accept,
    _review7_assert_four_path_reject,
    _set_entry,
    _split_plan,
    _strict,
    _with_aux,
)


def test_split_raw_negatives(monkeypatch, fixture_catalog, fixture_prov):
    key = "gemm"
    base = fixture_prov.operators[key]

    def validate_split(split, aux_extra=None):
        aux = dict(base.auxiliary_evidence)
        if aux_extra:
            aux.update(aux_extra)
        entry = replace(base, split_policy=split, auxiliary_evidence=aux)
        return _strict(_set_entry(fixture_prov, key, entry))

    missing = replace(_disabled_split(), requested_mode=None)
    assert q4.OPERATOR_SPLIT_REQUESTED_MISSING in _codes(validate_split(missing))
    auto = replace(_disabled_split(), requested_mode="auto")
    assert q4.OPERATOR_SPLIT_AUTO in _codes(validate_split(auto))
    bad_none = replace(_disabled_split(), requested_mode="fixed", requested_split_size=2)
    assert q4.OPERATOR_SPLIT_KIND_MISMATCH in _codes(validate_split(bad_none))
    bad_boundary = rb.SplitPolicyReadback(
        split_kind="reduction_k",
        requested_mode="fixed",
        requested_split_size=2,
        actual_mode="fixed",
        actual_split_size=2,
        splits=2,
        boundaries=((0, 1), (1, 5)),
        total_units=5,
        merge_order="k_ascending",
        downcast_at="final_write",
        source="contract_exact",
        fallback=False,
        fallback_reasons=(),
    )
    canonical = f"rlkernel.qwen4.split.{key}.v1"
    monkeypatch.setattr(
        q4_common, "QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS", {"cuda": (canonical,), "rocm": ()}
    )
    verdict = validate_split(bad_boundary, {"split.plan_backend": canonical})
    assert q4.OPERATOR_SPLIT_BOUNDARIES in _codes(verdict)
    good = replace(bad_boundary, boundaries=((0, 2), (2, 4)), total_units=4)
    assert q4.OPERATOR_SPLIT_BOUNDARIES not in _codes(
        validate_split(good, {"split.plan_backend": canonical})
    )
    forbidden = replace(good)
    verdict = validate_split(forbidden, {"split.plan_backend": "flashinfer_requested_only"})
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(verdict)
    verdict = validate_split(forbidden, {"split.plan_backend": "requested_only"})
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(verdict)
    # No allowlist -> profile unsupported.
    monkeypatch.setattr(q4_common, "QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS", {"cuda": (), "rocm": ()})
    verdict = validate_split(good, {"split.plan_backend": canonical})
    assert q4.PROFILE_UNSUPPORTED_V1 in _codes(verdict)
    downcast = replace(good, downcast_at=None)
    monkeypatch.setattr(
        q4_common, "QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS", {"cuda": (canonical,), "rocm": ()}
    )
    assert q4.OPERATOR_SPLIT_DOWNCAST in _codes(
        validate_split(downcast, {"split.plan_backend": canonical})
    )
    source = replace(good, source="reference")
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(
        validate_split(source, {"split.plan_backend": canonical})
    )


def test_default_aten_positive_and_split_forbidden_variants(
    monkeypatch, fixture_catalog, fixture_prov
):
    catalog = dict(fixture_catalog)
    catalog["ple.hash"] = q4._base_qualified_catalog()["ple.hash"]
    monkeypatch.setattr(q4_common, "QWEN4_QUALIFIED_OPERATOR_IDS", catalog)
    prov = _complete_fixture(catalog=catalog)
    verdict = _strict(prov)
    assert verdict.passed, verdict.issues

    # Forbidden plan backend variants take precedence even if allowlisted.
    base = fixture_prov.operators["gemm"]
    split = rb.SplitPolicyReadback(
        split_kind="reduction_k",
        requested_mode="fixed",
        requested_split_size=2,
        actual_mode="fixed",
        actual_split_size=2,
        splits=2,
        boundaries=((0, 2), (2, 4)),
        total_units=4,
        merge_order="k_ascending",
        downcast_at="final_write",
        source="contract_exact",
        fallback=False,
        fallback_reasons=(),
    )
    for bad_backend in ("deterministic_cp_fallback", "contract_reference"):
        monkeypatch.setattr(
            q4_common, "QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS", {"cuda": (bad_backend,), "rocm": ()}
        )
        aux = dict(base.auxiliary_evidence)
        aux["split.plan_backend"] = bad_backend
        _assert_entry_code(
            fixture_prov,
            "gemm",
            replace(base, split_policy=split, auxiliary_evidence=aux),
            q4.OPERATOR_SPLIT_MISMATCH,
        )


def test_review39_p1_1_split_plan_cross_check(monkeypatch, fixture_catalog, fixture_prov):
    from rl_engine.contracts.operators.attention import (
        DowncastPoint,
        ReductionOrder,
        SplitKVExecutionPlan,
        SplitKVMode,
    )

    role = "qsa.attention.decode"
    key = "qsa.attention.decode@phase=decode"
    base = fixture_prov.operators[key]
    active_plan = _split_plan(active=True)
    plan_dict = active_plan.to_dict()
    payload = _qsa_source(base, split_kv=plan_dict)
    dispatch_kwargs = _dispatch_kwargs(
        base,
        split_policy=_OMIT,
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        provenance_source="registry",
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )
    # Actual fixed split evidence cannot be overridden by a caller-declared disabled policy.
    _raises_dispatch(payload, {"split_policy": _disabled_split(), **dispatch_kwargs})
    # OperatorReadback adapter applies the same cross-check.
    readback = _make_readback(
        _readback_payload(base, split_kv=plan_dict), backend_id=base.actual_backend
    )
    _raises_value_error(
        q4.operator_backend_from_operator_readback,
        readback,
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )

    # Serialized records also fail when auxiliary split-plan evidence contradicts
    # the structured split policy.
    plan_flat = rb.flatten_provenance({"split_kv": plan_dict}, source="registry")
    serialized_aux = {**base.auxiliary_evidence, **plan_flat}
    verdict = _strict(
        _set_entry(
            fixture_prov,
            key,
            replace(base, split_policy=_disabled_split(), auxiliary_evidence=serialized_aux),
        )
    )
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(verdict)
    assert not verdict.passed

    # A consistent active policy matches the source plan and synthesizes plan backend.
    monkeypatch.setattr(
        q4_common,
        "QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS",
        {"cuda": ("rlkernel.qwen4.split.qsa.v1",), "rocm": ()},
    )
    active_split = _kv_split_policy()
    record = _dispatch(payload, {"split_policy": active_split, **dispatch_kwargs})
    assert record.entry.auxiliary_evidence["split.plan_backend"] == ("rlkernel.qwen4.split.qsa.v1")
    verdict = _strict(_set_entry(fixture_prov, key, record.entry))
    assert verdict.passed, verdict.issues

    # Matching mode/size/count but different boundaries is still rejected.
    bad_boundary_plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.FIXED,
        requested_split_size=2,
        actual_mode=SplitKVMode.FIXED,
        actual_split_size=2,
        boundaries=((0, 2), (2, 3)),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="rlkernel.qwen4.split.qsa.v1",
        source="contract_exact",
        fallback=False,
    ).to_dict()
    _raises_dispatch(
        {**payload, "split_kv": bad_boundary_plan},
        {"split_policy": active_split, **dispatch_kwargs},
    )
    # Multi-plan and plan-set evidence is rejected before strict entry construction.
    _raises_dispatch(
        {**payload, "actual_split_kv_plans": [plan_dict, plan_dict]},
        {"split_policy": active_split, **dispatch_kwargs},
    )
    _raises_dispatch(
        {**payload, "actual_split_kv_plan_set": {"entries": [plan_dict], "batch_size": 1}},
        {"split_policy": active_split, **dispatch_kwargs},
    )
    unverified_aux = {**base.auxiliary_evidence, "vllm.actual_split_kv_plans_sha256": "ab" * 32}
    _assert_entry_code(
        fixture_prov,
        key,
        replace(base, split_policy=_disabled_split(), auxiliary_evidence=unverified_aux),
        q4.OPERATOR_SPLIT_MISMATCH,
    )


def test_review4_p1_1_split_numeric_evidence_and_boundary_digest(
    monkeypatch, fixture_catalog, fixture_prov
):

    role = "qsa.attention.decode"
    key = "qsa.attention.decode@phase=decode"
    base = fixture_prov.operators[key]
    active_plan = _split_plan(active=True)
    active_split = _kv_split_policy()
    monkeypatch.setattr(
        q4_common,
        "QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS",
        {"cuda": ("rlkernel.qwen4.split.qsa.v1",), "rocm": ()},
    )
    dispatch_kwargs = _dispatch_kwargs(
        base,
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        split_policy=active_split,
        provenance_source="registry",
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )
    readback_kwargs = _readback_kwargs(
        base,
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        split_policy=active_split,
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )

    make_readback = _bind_make_readback(base)

    base_payload = _qsa_source(base, actual_split_kv_plans=[active_plan.to_dict()])
    readback_base = {k: v for k, v in base_payload.items() if k != "requested_backend"}

    # Sibling accumulator-dtype evidence (including case/dotted/nested aliases)
    # must participate in split-plan conflict detection instead of being stripped.
    for extra in (
        {"split_kv": {"split_kv_accum_dtype": "float16"}},
        {"split_kv": {"Split_KV_Accum_Dtype": "FP16"}},
        {"Split_KV": {"split_kv_accum_dtype": "FLOAT16"}},
        {"split_kv.split_kv_accum_dtype": "float16"},
        {"meta": {"split_kv": {"SPLIT_KV_ACCUM_DTYPE": "float16"}}},
        {
            "actual_split_kv_plans": [active_plan.to_dict()],
            "split.kv": {"split_kv_accum_dtype": "float16"},
        },
    ):
        payload = {**base_payload, **extra}
        _raises_dispatch(payload, dispatch_kwargs, match="split|float32|accum")
        _raises_readback(
            make_readback,
            {k: v for k, v in payload.items() if k != "requested_backend"},
            readback_kwargs,
            match="split|float32|accum",
        )

    # Malformed dotted boundary-digest suffixes fail closed even when the digest
    # value happens to match the plan boundaries.
    good_plan_digest = rb.sha256_hex([[0, 2], [2, 4]])
    for extra in (
        {"actual_split_boundaries_sha256.note": good_plan_digest},
        {"meta": {"actual_split_boundaries_sha256.note": good_plan_digest}},
    ):
        payload = {**base_payload, **extra}
        _raises_dispatch(payload, dispatch_kwargs, match="split|digest|malformed")
        _raises_readback(
            make_readback,
            {k: v for k, v in payload.items() if k != "requested_backend"},
            readback_kwargs,
            match="split|digest|malformed",
        )

    # Consistent float32 sibling evidence remains accepted by both adapters and strict.
    for extra in (
        {"split_kv": {"split_kv_accum_dtype": "float32"}},
        {"split_kv": {"Split_KV_Accum_Dtype": "FLOAT32"}},
    ):
        dispatch_record = _dispatch({**base_payload, **extra}, dispatch_kwargs)
        verdict = _strict(_set_entry(fixture_prov, key, dispatch_record.entry))
        assert verdict.passed, verdict.issues
        readback_record = _readback(make_readback, {**readback_base, **extra}, readback_kwargs)
        verdict = _strict(_set_entry(fixture_prov, key, readback_record.entry))
        assert verdict.passed, verdict.issues

    # Serialized plans with both structured boundaries and a boundary digest must
    # validate the digest independently instead of masking it with an elif branch.
    split_fields = {
        "registry.split_kv.actual_split_kv_policy": "fixed",
        "registry.split_kv.actual_split_kv_size": "2",
        "registry.split_kv.actual_split_kv_count": "2",
        "registry.split_kv.actual_split_boundaries": "[[0,2],[2,4]]",
        "registry.split_kv.split_kv_merge_order": "global_block_index",
        "registry.split_kv.split_kv_downcast_at": "final_write",
        "registry.split_kv.split_kv_backend": "rlkernel.qwen4.split.qsa.v1",
        "registry.split_kv.split_kv_plan_source": "contract_exact",
        "registry.split_kv.split_kv_fallback": "false",
        "registry.split_kv.split_kv_accum_dtype": "float32",
        "split.plan_backend": "rlkernel.qwen4.split.qsa.v1",
    }
    good_boundary_hash = rb.sha256_hex([[0, 2], [2, 4]])

    def serialized_verdict(extra_fields):
        aux = {**base.auxiliary_evidence, **split_fields, **extra_fields}
        return _strict(
            _set_entry(
                fixture_prov, key, replace(base, split_policy=active_split, auxiliary_evidence=aux)
            )
        )

    wrong_digest = serialized_verdict(
        {"registry.split_kv.actual_split_boundaries_sha256": "ab" * 32}
    )
    assert not wrong_digest.passed
    assert q4.OPERATOR_SPLIT_BOUNDARIES in _codes(wrong_digest)
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(wrong_digest)
    case_alias_wrong = serialized_verdict(
        {"Registry.Split_KV.Actual_Split_Boundaries_SHA256": "cd" * 32}
    )
    assert not case_alias_wrong.passed
    assert q4.OPERATOR_SPLIT_BOUNDARIES in _codes(case_alias_wrong)
    correct = serialized_verdict(
        {"registry.split_kv.actual_split_boundaries_sha256": good_boundary_hash}
    )
    assert correct.passed, correct.issues
    conflicting_backend_alias = serialized_verdict({"Split.Plan_Backend": "rlkernel.other.v1"})
    assert not conflicting_backend_alias.passed
    assert q4.OPERATOR_POLICY_INVALID in _codes(
        conflicting_backend_alias
    ) or q4.OPERATOR_SPLIT_MISMATCH in _codes(conflicting_backend_alias)
    split_mode_alias = serialized_verdict({"Split.Mode": "fixed"})
    assert not split_mode_alias.passed
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(split_mode_alias)

    # Disabled serialized plans also validate a supplied digest against their own
    # structured boundaries (no policy boundary list is present for kind none).
    disabled_plan = _split_plan(disabled=True)
    disabled_aux = {
        **base.auxiliary_evidence,
        **rb.flatten_provenance({"split_kv": disabled_plan.to_dict()}, source="registry"),
        "registry.split_kv.actual_split_boundaries": "[[0,8]]",
        "registry.split_kv.actual_split_boundaries_sha256": "ab" * 32,
    }
    _assert_entry_code(
        fixture_prov,
        key,
        replace(base, split_policy=_disabled_split(), auxiliary_evidence=disabled_aux),
        q4.OPERATOR_SPLIT_BOUNDARIES,
    )

    # A disabled serialized plan with an unverifiable boundary digest and no
    # structured boundaries must also fail closed.
    unverifiable_disabled_aux = {
        **base.auxiliary_evidence,
        **rb.flatten_provenance({"split_kv": disabled_plan.to_dict()}, source="registry"),
    }
    unverifiable_disabled_aux.pop("registry.split_kv.actual_split_boundaries", None)
    _assert_entry_code(
        fixture_prov,
        key,
        replace(base, split_policy=_disabled_split(), auxiliary_evidence=unverifiable_disabled_aux),
        q4.OPERATOR_SPLIT_BOUNDARIES,
    )


def test_review5_p2_split_dtype_and_topology_space_equivalence(fixture_catalog, fixture_prov):

    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )

    def both_records(payload, *, dk=None, rk=None):
        dispatch_record = _dispatch(payload, {**dispatch_kwargs, **(dk or {})})
        readback_record = _readback(
            make_readback,
            {k: v for k, v in payload.items() if k != "requested_backend"},
            {**readback_kwargs, **(rk or {})},
        )
        return dispatch_record, readback_record

    plan = _split_plan(disabled=True)
    assert plan.to_dict()["split_kv_accum_dtype"] == "fp32"
    plan_float32 = {**plan.to_dict(), "split_kv_accum_dtype": "float32"}
    for plan_entry in (plan.to_dict(), plan_float32):
        base_split_payload = {**base_payload, "actual_split_kv_plans": [plan_entry]}
        for extra in (
            {"split_kv": {"split_kv_accum_dtype": "float32"}},
            {"split_kv.split_kv_accum_dtype": "float32"},
            {"split_kv": {"split_kv_accum_dtype": "fp32"}},
            {"Split_KV.Split_KV_Accum_Dtype": "FLOAT32"},
            {"split_kv": {"Split_KV_Accum_Dtype": "float32"}},
        ):
            payload = {**base_split_payload, **extra}
            for record in both_records(payload):
                assert record.operator_key == "gemm"
                verdict = _strict(_set_entry(fixture_prov, "gemm", record.entry))
                assert verdict.passed, verdict.issues
        conflict_payload = {**base_split_payload, "split_kv.split_kv_accum_dtype": "float16"}
        _raises_dispatch(conflict_payload, dispatch_kwargs, match="split|dtype|float32")
        _raises_readback(
            make_readback,
            {k: v for k, v in conflict_payload.items() if k != "requested_backend"},
            readback_kwargs,
            match="split|dtype|float32",
        )

    # Topology keys with surrounding whitespace are normalized when lifted into aux.
    spaced_cases = (
        {"topology": {" TP_World_Size ": 1}},
        {"execution": {" TP_World_Size ": 1}},
        {" TP_World_Size ": 1},
        {"execution": {"operator": {"core": {" TP_World_Size ": 1}}}},
    )
    for extra in spaced_cases:
        payload = {**base_payload, **extra}
        for record in both_records(payload):
            verdict = _strict(_set_entry(fixture_prov, "gemm", record.entry))
            assert verdict.passed, (extra, verdict.issues)
            aux = record.entry.auxiliary_evidence
            assert all(segment == segment.strip() for key in aux for segment in key.split("."))
            matching = [key for key in aux if rb.normalize_field_key(key).endswith("tp_world_size")]
            assert matching, (extra, aux)
            assert all(aux[key] == "1" for key in matching)
    for extra in ({"execution": {" TP_World_Size ": 4}}, {" TP_World_Size ": 4}):
        payload = {**base_payload, **extra}
        for record in both_records(payload):
            verdict = _strict(_set_entry(fixture_prov, "gemm", record.entry))
            assert q4.TOPOLOGY_MEMBERSHIP in _codes(verdict), (extra, verdict.issues)
            assert not verdict.passed


def test_review6_p1_4_split_alias_type_order_invariance(fixture_catalog, fixture_prov):

    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    plan = _split_plan(disabled=True)
    plan_dict = plan.to_dict()

    def plan_entry_with(pairs):
        entry = dict(plan_dict)
        for existing in list(entry):
            if any(existing.lower() == key.lower() for key, _ in pairs):
                entry.pop(existing)
        for key, value in pairs:
            entry[key] = value
        return entry

    def both_records(payload):
        return (
            _dispatch(payload, dispatch_kwargs),
            _readback(
                make_readback,
                {k: v for k, v in payload.items() if k != "requested_backend"},
                readback_kwargs,
            ),
        )

    # Python-equivalent invalid values (True == 1, 0 == False, [False, 4] == [0, 4])
    # must not be masked by insertion order; each occurrence is type-validated first.
    invalid_alias_cases = (
        (("actual_split_kv_count", True), ("Actual_Split_KV_Count", 1)),
        (("split_kv_fallback", 0), ("Split_KV_Fallback", False)),
        (("actual_split_boundaries", [[False, 4]]), ("Actual_Split_Boundaries", [[0, 4]])),
    )
    for first, second in invalid_alias_cases:
        for ordered in ((first, second), (second, first)):
            entry = plan_entry_with(ordered)
            payload = {**base_payload, "actual_split_kv_plans": [entry]}
            _raises_dispatch(payload, dispatch_kwargs)
            _raises_readback(
                make_readback,
                {k: v for k, v in payload.items() if k != "requested_backend"},
                readback_kwargs,
            )

    # Valid matching aliases in both orders remain accepted across all paths.
    valid_alias_cases = (
        (("actual_split_kv_count", 1), ("Actual_Split_KV_Count", 1)),
        (("split_kv_fallback", False), ("Split_KV_Fallback", False)),
        (("actual_split_boundaries", [[0, 8]]), ("Actual_Split_Boundaries", [[0, 8]])),
    )
    for first, second in valid_alias_cases:
        for ordered in ((first, second), (second, first)):
            entry = plan_entry_with(ordered)
            payload = {**base_payload, "actual_split_kv_plans": [entry]}
            for record in both_records(payload):
                verdict = _strict(_set_entry(fixture_prov, "gemm", record.entry))
                assert verdict.passed, (ordered, verdict.issues)
                serialized = q4.Qwen4RuntimeProvenance.from_json(
                    _set_entry(fixture_prov, "gemm", record.entry).to_json()
                )
                assert _strict(serialized).passed
                aggregate = q4.aggregate_role_readbacks(
                    "gemm", {"gemm": record.entry}, observed_phases=("decode",)
                )
                assert _strict(_set_entry(fixture_prov, "gemm", aggregate)).passed


def test_review8_p2_requested_only_split_size_requires_positive_integer(
    fixture_catalog, fixture_prov
):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    readback_payload = {k: v for k, v in base_payload.items() if k != "requested_backend"}

    for aux_key in (
        "vllm.requested_split_kv_size",
        "vllm.split_kv.requested_split_kv_size",
        "VLLM.Split_KV.Requested_Split_KV_Size",
    ):
        for size in ("0", "-1"):
            _review7_assert_four_path_reject(
                fixture_prov,
                base,
                {aux_key: size},
                q4.OPERATOR_SPLIT_MISMATCH,
                base_payload=base_payload,
                dispatch_kwargs=dispatch_kwargs,
                readback_kwargs=readback_kwargs,
                make_readback=make_readback,
            )

    for raw_key in ("requested_split_kv_size", "split_kv.requested_split_kv_size"):
        for size in (0, -1):
            payload = {**base_payload, raw_key: size}
            _raises_dispatch(payload, dispatch_kwargs, match="positive int")
            _raises_readback(
                make_readback,
                {k: v for k, v in payload.items() if k != "requested_backend"},
                readback_kwargs,
                match="positive int",
            )

    for aux_extra in (
        {"vllm.requested_split_kv_size": "2"},
        {"vllm.split_kv.requested_split_kv_size": "8"},
    ):
        good_entry = _with_aux(base, {**aux_extra})
        _review7_assert_four_path_accept(fixture_prov, good_entry)
        for record in (
            _dispatch(base_payload, {**dispatch_kwargs, "auxiliary_evidence": aux_extra}),
            _readback(
                make_readback,
                readback_payload,
                {**readback_kwargs, "auxiliary_evidence": aux_extra},
            ),
        ):
            _review7_assert_four_path_accept(fixture_prov, record.entry)
