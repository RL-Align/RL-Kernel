# SPDX-License-Identifier: Apache-2.0
"""Qwen4 runtime provenance tests: test_aggregation."""

from __future__ import annotations

from dataclasses import replace

from rl_engine.runtime.provenance import qwen4 as q4
from rl_engine.runtime.provenance import readback as rb

from ._helpers import (
    _assert_code,
    _assert_entry_code,
    _codes,
    _disabled_split,
    _dispatch,
    _dispatch_kwargs,
    _entry,
    _make_readback,
    _qsa_aux,
    _raises_value_error,
    _readback_payload,
    _registry_payload,
    _resign,
    _set_entry,
    _strict,
    _topology,
    _with_aux,
)


def test_phase_coverage_callsite_and_aggregate(monkeypatch, fixture_catalog, fixture_prov):
    # Removing a required role yields ROLE_MISSING and complete false.
    operators = dict(fixture_prov.operators)
    operators.pop("final_norm")
    bad = _resign(fixture_prov, operators=operators)
    verdict = _strict(bad)
    assert q4.OPERATOR_ROLE_MISSING in _codes(verdict)
    assert not verdict.complete

    # Phase-suffixed role with phase_scope all is forbidden.
    key = "gdn.conv.decode@phase=decode"
    entry = fixture_prov.operators[key]
    bad_entry = replace(entry, phase_scope="all")
    _assert_entry_code(fixture_prov, key, bad_entry, q4.OPERATOR_PHASE_MISMATCH)

    # Phase-agnostic entry carrying a single-phase aux marker is rejected.
    key = "gemm"
    entry = fixture_prov.operators[key]

    _assert_entry_code(
        fixture_prov,
        key,
        _with_aux(entry, {"dispatch.attention_phase": "decode"}),
        q4.OPERATOR_PHASE_MISMATCH,
    )

    # HC callsite partition vs homogeneous all and mixing conflict.
    hc_role = "hc.combine_norm"
    catalog = fixture_catalog
    all_entry = fixture_prov.operators[hc_role]
    attention_entry = _entry(
        hc_role,
        layer_scope="all_layers",
        phase_scope="all",
        callsite_scope="callsite:attention",
        catalog=catalog,
    )
    moe_entry = _entry(
        hc_role,
        layer_scope="all_layers",
        phase_scope="all",
        callsite_scope="callsite:moe",
        catalog=catalog,
    )
    operators = dict(fixture_prov.operators)
    operators.pop(hc_role)
    operators["hc.combine_norm@callsite=attention"] = attention_entry
    operators["hc.combine_norm@callsite=moe"] = moe_entry
    prov_part = _resign(fixture_prov, operators=operators)
    assert _strict(prov_part).passed
    operators["hc.combine_norm"] = all_entry
    prov_mixed = _resign(fixture_prov, operators=operators)
    _assert_code(prov_mixed, q4.OPERATOR_ROLE_CONFLICT)

    # Aggregate full partition + fallback merge + selector-dependent aux omission.
    agg_entries = {
        "gemm@layer=0": _entry(
            "gemm", layer_scope="layer:0", phase_scope="phase:decode", catalog=catalog
        ),
        "gemm@layer=1": _entry(
            "gemm", layer_scope="layer:1", phase_scope="phase:decode", catalog=catalog
        ),
    }
    # Canvas for role gemm is all 40 layers, so partial partition must fail.
    _raises_value_error(
        q4.aggregate_role_readbacks, "gemm", agg_entries, observed_phases=("decode",)
    )
    _raises_value_error(
        q4.aggregate_role_readbacks, "gdn.conv.decode", agg_entries, observed_phases=("decode",)
    )
    # Build a tiny full partition by using a non-suffixed role with one-layer scope:
    # ple.gate_conv uses ple_layers = (2,) and observed phase decode.
    e = _entry("ple.gate_conv", phase_scope="all", catalog=catalog)
    agg = q4.aggregate_role_readbacks(
        "ple.gate_conv", {"ple.gate_conv": e}, observed_phases=("decode",)
    )
    assert agg.layer_scope == "ple_layers"
    assert agg.phase_scope == "all" and agg.callsite_scope == "all"

    # Aggregate execution_mode difference is a semantic divergence, not excluded.
    att = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="all",
        callsite_scope="callsite:attention",
        auxiliary_evidence={**e.auxiliary_evidence, "operator_readback.execution_mode": "eager"},
        catalog=catalog,
    )
    moe = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="all",
        callsite_scope="callsite:moe",
        auxiliary_evidence={
            **e.auxiliary_evidence,
            "operator_readback.execution_mode": "compiled_cuda_graph",
        },
        catalog=catalog,
    )
    _raises_value_error(
        q4.aggregate_role_readbacks,
        "hc.combine_norm",
        {"hc.combine_norm@callsite=attention": att, "hc.combine_norm@callsite=moe": moe},
        observed_phases=("decode",),
    )


def test_aggregate_merge_and_plan_cp_gate(monkeypatch, fixture_catalog, fixture_prov):
    # Aggregate selector-dependent aux omitted and fallback reasons merged by OR.
    att = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        callsite_scope="callsite:attention",
        fallback=True,
        fallback_reasons=("attn fallback",),
        auxiliary_evidence={
            "dispatch.actual_backend_source": "actual_backend",
            "dispatch.attention_phase": "decode",
            "note": "same",
        },
        catalog=fixture_catalog,
    )
    moe = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        callsite_scope="callsite:moe",
        fallback=False,
        fallback_reasons=(),
        prior_rejections=("prior",),
        auxiliary_evidence={
            "dispatch.actual_backend_source": "execution.actual_backend",
            "dispatch.attention_phase": "decode",
            "note": "same",
        },
        catalog=fixture_catalog,
    )
    agg = q4.aggregate_role_readbacks(
        "hc.combine_norm",
        {
            "hc.combine_norm@phase=decode@callsite=attention": att,
            "hc.combine_norm@phase=decode@callsite=moe": moe,
        },
        observed_phases=("decode",),
    )
    assert agg.fallback is True
    assert agg.fallback_reasons == ("attn fallback",)
    assert agg.prior_rejections == ("prior",)
    assert "dispatch.actual_backend_source" not in agg.auxiliary_evidence
    assert "dispatch.attention_phase" not in agg.auxiliary_evidence
    assert agg.auxiliary_evidence["note"] == "same"

    # Plan adapter: active kv_tokens at CP>1 raw entry is profile unsupported.
    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["cp"] = rb.TopologyAxisReadback(2, 0, "nccl", (0, 1))
    topology = _topology(world_size=2, rank=0, initialized=True, axes=axes)
    cp_prov = _resign(fixture_prov, topology=topology)
    key = "qsa.attention.decode@phase=decode"
    base = cp_prov.operators[key]
    active_split = rb.SplitPolicyReadback(
        split_kind="kv_tokens",
        requested_mode="disabled",
        requested_split_size=None,
        actual_mode="disabled",
        actual_split_size=None,
        splits=1,
        boundaries=((0, 8),),
        total_units=8,
        merge_order=None,
        downcast_at="final_write",
        source="contract_exact",
        fallback=False,
        fallback_reasons=(),
    )
    _assert_entry_code(
        cp_prov, key, replace(base, split_policy=active_split), q4.PROFILE_UNSUPPORTED_V1
    )

    # Split fallback raw record emits OPERATOR_FALLBACK and fallback_free false.
    fb_split = replace(active_split, fallback=True, fallback_reasons=("split fallback",))
    entry = replace(
        base, split_policy=fb_split, fallback=True, fallback_reasons=("split fallback",)
    )
    verdict = _strict(_set_entry(fixture_prov, key, entry))
    assert q4.OPERATOR_FALLBACK in _codes(verdict)
    assert verdict.fallback_free is False


def test_review39_p1_4_aggregate_preserves_strict_failures(fixture_catalog, fixture_prov):
    # A. Missing required QSA auxiliary evidence cannot be filled by another layer.
    entries = {}
    for index, layer_id in enumerate(q4.QSA_LAYER_IDS):
        aux = _qsa_aux("qsa.mrope") if index == 0 else {}
        entries[f"qsa.mrope@layer={layer_id}"] = _entry(
            "qsa.mrope",
            layer_scope=f"layer:{layer_id}",
            phase_scope="all",
            auxiliary_evidence=aux,
            catalog=fixture_catalog,
        )
    operators = dict(fixture_prov.operators)
    operators.pop("qsa.mrope")
    operators.update(entries)
    raw = _resign(fixture_prov, operators=operators)
    _assert_code(raw, q4.OPERATOR_QSA_EVIDENCE)

    _raises_value_error(
        q4.aggregate_role_readbacks, "qsa.mrope", entries, observed_phases=("decode",)
    )

    # B. Illegal fallback evidence cannot be silently discarded during aggregation.
    key = "ple.gate_conv"
    base = fixture_prov.operators[key]
    illegal_fallback = _entry(
        "ple.gate_conv",
        phase_scope="all",
        fallback=False,
        fallback_reasons=("backend failed",),
        catalog=fixture_catalog,
    )
    _assert_entry_code(fixture_prov, key, illegal_fallback, q4.OPERATOR_FALLBACK)

    _raises_value_error(
        q4.aggregate_role_readbacks, key, {key: illegal_fallback}, observed_phases=("decode",)
    )
    missing_reason = _entry(
        "ple.gate_conv",
        phase_scope="all",
        fallback=True,
        fallback_reasons=(),
        catalog=fixture_catalog,
    )
    _raises_value_error(
        q4.aggregate_role_readbacks, key, {key: missing_reason}, observed_phases=("decode",)
    )
    split_fb = replace(_disabled_split(), fallback=True, fallback_reasons=("split fallback",))
    bad_split_fallback = replace(base, split_policy=split_fb, fallback=False, fallback_reasons=())
    _raises_value_error(
        q4.aggregate_role_readbacks, key, {key: bad_split_fallback}, observed_phases=("decode",)
    )

    # Phase-dependent evidence is validated before selector-dependent aux is dropped.
    phase_bad = _entry(
        "ple.gate_conv",
        phase_scope="all",
        auxiliary_evidence={"dispatch.attention_phase": "decode", "note": "same"},
        catalog=fixture_catalog,
    )
    _assert_entry_code(fixture_prov, key, phase_bad, q4.OPERATOR_PHASE_MISMATCH)
    _raises_value_error(
        q4.aggregate_role_readbacks, key, {key: phase_bad}, observed_phases=("decode",)
    )

    # Active non-fallback split entry missing split.plan_backend cannot be filled.
    active_split = rb.SplitPolicyReadback(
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
    missing_plan_backend = replace(base, split_policy=active_split)
    _raises_value_error(
        q4.aggregate_role_readbacks, key, {key: missing_plan_backend}, observed_phases=("decode",)
    )


def test_review4_p1_4_aggregate_preserves_aux_policy_failures(fixture_catalog, fixture_prov):
    def aggregate_entries(att_aux):
        att = _entry(
            "hc.combine_norm",
            layer_scope="all_layers",
            phase_scope="phase:decode",
            callsite_scope="callsite:attention",
            auxiliary_evidence=att_aux,
            catalog=fixture_catalog,
        )
        moe = _entry(
            "hc.combine_norm",
            layer_scope="all_layers",
            phase_scope="phase:decode",
            callsite_scope="callsite:moe",
            catalog=fixture_catalog,
        )
        return {
            "hc.combine_norm@phase=decode@callsite=attention": att,
            "hc.combine_norm@phase=decode@callsite=moe": moe,
        }

    failure_cases = (
        ("vllm.reference_only.mode", "true", q4.OPERATOR_POLICY_INVALID),
        ("VLLM.Reference_Only.Mode", "true", q4.OPERATOR_POLICY_INVALID),
        ("vllm.reference_only.phase", "decode", q4.OPERATOR_POLICY_INVALID),
        ("actual_backend.mode", "x", q4.OPERATOR_POLICY_INVALID),
        ("Actual_Backend.Phase", "x", q4.OPERATOR_POLICY_INVALID),
        ("capability.implementation_kind.mode", "x", q4.OPERATOR_POLICY_INVALID),
        ("Capability.Implementation_Kind.Phase", "x", q4.OPERATOR_POLICY_INVALID),
        ("profile_only.mode", "true", q4.OPERATOR_POLICY_MISMATCH),
    )
    for aux_key, aux_value, expected_code in failure_cases:
        entries = aggregate_entries({aux_key: aux_value})
        operators = dict(fixture_prov.operators)
        operators.pop("hc.combine_norm")
        operators.update(entries)
        _assert_code(_resign(fixture_prov, operators=operators), expected_code)

        _raises_value_error(
            q4.aggregate_role_readbacks,
            "hc.combine_norm",
            entries,
            observed_phases=("decode",),
            match="strict entry invariants",
        )

    # Case-normalized selector-dependent metadata remains aggregatable/droppable.
    att = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        callsite_scope="callsite:attention",
        auxiliary_evidence={
            "vime.request.Mode": "rollout_a",
            "vime.contract.split_kv.mode": "split_a",
        },
        catalog=fixture_catalog,
    )
    moe = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        callsite_scope="callsite:moe",
        auxiliary_evidence={
            "Vime.Request.Mode": "rollout_b",
            "vime.contract.split_kv.mode": "split_b",
        },
        catalog=fixture_catalog,
    )
    entries = {
        "hc.combine_norm@phase=decode@callsite=attention": att,
        "hc.combine_norm@phase=decode@callsite=moe": moe,
    }
    operators = dict(fixture_prov.operators)
    operators.pop("hc.combine_norm")
    operators.update(entries)
    raw_verdict = _strict(_resign(fixture_prov, operators=operators))
    assert raw_verdict.passed, raw_verdict.issues
    aggregate = q4.aggregate_role_readbacks("hc.combine_norm", entries, observed_phases=("decode",))
    assert all(
        not rb.is_selector_dependent_aux_key(key) or key not in aggregate.auxiliary_evidence
        for key in ("vime.request.Mode", "Vime.Request.Mode", "vime.contract.split_kv.mode")
    )


def test_review4_p2_case_insensitive_phase_selector_and_aggregation(fixture_catalog, fixture_prov):
    base = fixture_prov.operators["gemm"]
    dispatch_kwargs = _dispatch_kwargs(
        base, phase_scope="phase:decode", production_ready=True, reference_only=False
    )
    base_payload = _registry_payload(base)
    marker_shapes = (
        {"attention_phase": "decode"},
        {"Attention_Phase": "decode"},
        {"ATTENTION_PHASE": "decode"},
        {"execution": {"Attention_Phase": "decode"}},
        {"dispatch.Attention_Phase": "decode"},
        {
            "Attention_Phase": "decode",
            "execution": {
                "sequences": [
                    {
                        "operator": {
                            "actual_backend": base.actual_backend,
                            "Attention_Phase": "decode",
                        }
                    }
                ]
            },
        },
    )
    for marker in marker_shapes:
        payload = {**base_payload, **marker}
        record = _dispatch(payload, dispatch_kwargs)
        assert record.operator_key == "gemm@phase=decode"
        raw_record_operators = dict(fixture_prov.operators)
        raw_record_operators.pop("gemm")
        raw_record_operators[record.operator_key] = record.entry
        raw_verdict = _strict(_resign(fixture_prov, operators=raw_record_operators))
        assert raw_verdict.passed, (marker, raw_verdict.issues)
        aggregate = q4.aggregate_role_readbacks(
            "gemm", {record.operator_key: record.entry}, observed_phases=("decode",)
        )
        assert not any(
            rb.is_selector_dependent_aux_key(key) for key in aggregate.auxiliary_evidence
        )
        aggregate_operators = dict(fixture_prov.operators)
        aggregate_operators["gemm"] = aggregate
        aggregate_verdict = _strict(_resign(fixture_prov, operators=aggregate_operators))
        assert aggregate_verdict.passed, (marker, aggregate_verdict.issues)

    # OperatorReadback case-alias phase markers follow the same raw/aggregate rule.
    readback_phase = _make_readback(
        _readback_payload(base, Attention_Phase="decode"), backend_id=base.actual_backend
    )
    readback_record = q4.operator_backend_from_operator_readback(
        readback_phase,
        role="gemm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )
    raw_operators = dict(fixture_prov.operators)
    raw_operators.pop("gemm")
    raw_operators[readback_record.operator_key] = readback_record.entry
    assert _strict(_resign(fixture_prov, operators=raw_operators)).passed
    readback_aggregate = q4.aggregate_role_readbacks(
        "gemm", {readback_record.operator_key: readback_record.entry}, observed_phases=("decode",)
    )
    assert not any(
        rb.is_selector_dependent_aux_key(key) for key in readback_aggregate.auxiliary_evidence
    )
    aggregate_operators = dict(fixture_prov.operators)
    aggregate_operators["gemm"] = readback_aggregate
    assert _strict(_resign(fixture_prov, operators=aggregate_operators)).passed


def test_review4_round1_aggregate_malformed_and_alias_preservation(fixture_catalog, fixture_prov):
    def aggregate_entries(att_aux, moe_aux):
        att = _entry(
            "hc.combine_norm",
            layer_scope="all_layers",
            phase_scope="phase:decode",
            callsite_scope="callsite:attention",
            auxiliary_evidence=att_aux,
            catalog=fixture_catalog,
        )
        moe = _entry(
            "hc.combine_norm",
            layer_scope="all_layers",
            phase_scope="phase:decode",
            callsite_scope="callsite:moe",
            auxiliary_evidence=moe_aux,
            catalog=fixture_catalog,
        )
        return {
            "hc.combine_norm@phase=decode@callsite=attention": att,
            "hc.combine_norm@phase=decode@callsite=moe": moe,
        }

    malformed_entries = aggregate_entries({"operator..actual_backend": "rlkernel.other.v1"}, {})
    _raises_value_error(
        q4.aggregate_role_readbacks,
        "hc.combine_norm",
        malformed_entries,
        observed_phases=("decode",),
        match="strict entry invariants",
    )
    for att_aux, moe_aux in (
        ({"vime.request.mode": "a"}, {"Vime.Request.Mode": "b"}),
        ({"vime.request.mode": "a"}, {"vime.request.Mode": "b"}),
    ):
        entries = aggregate_entries(att_aux, moe_aux)
        aggregate = q4.aggregate_role_readbacks(
            "hc.combine_norm", entries, observed_phases=("decode",)
        )
        assert "vime.request.mode" not in aggregate.auxiliary_evidence
        assert "Vime.Request.Mode" not in aggregate.auxiliary_evidence
        assert "vime.request.Mode" not in aggregate.auxiliary_evidence
