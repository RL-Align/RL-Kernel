# SPDX-License-Identifier: Apache-2.0
"""Qwen4 runtime provenance tests: test_aux_policy."""

from __future__ import annotations

import itertools
from dataclasses import replace
from enum import Enum
from types import SimpleNamespace

import pytest

from rl_engine.runtime.provenance import qwen4 as q4
from rl_engine.runtime.provenance import readback as rb
from rl_engine.runtime.provenance.qwen4 import common as q4_common

from ._helpers import (
    _assert_agg_raise,
    _assert_code,
    _assert_entry_code,
    _bind_make_readback,
    _bundle_ctx,
    _codes,
    _Ctx,
    _disabled_split,
    _dispatch,
    _dispatch_kwargs,
    _entry,
    _four_path_reject_bundle,
    _make_readback,
    _qsa_aux,
    _qsa_ctx,
    _qsa_dispatch_kwargs,
    _qsa_readback_kwargs,
    _qsa_source,
    _raises_dispatch,
    _raises_readback,
    _raises_value_error,
    _readback,
    _readback_kwargs,
    _registry_payload,
    _replace_aux,
    _resign,
    _resolve_case_value,
    _review5_gemm_bundle,
    _review7_assert_four_path_accept,
    _review7_assert_four_path_reject,
    _review7_nested_mapping,
    _review7_strict_entry,
    _serialized,
    _serialized_code,
    _set_entry,
    _split_plan,
    _strict,
    _topology,
    _with_aux,
)

_MALFORMED_SUFFIX_CASES = (
    ("semantic_instance.kernel_id.accumulator_dtype", "float32"),
    ("semantic_instance.accumulator_dtype.kernel_id", "@kernel_id"),
    ("semantic_instance.requested_backend.requested_backend", "@actual_backend"),
    ("semantic_instance.schedule_id.kernel_id", "@kernel_id"),
    ("semantic_instance.kernel_id.schedule_id", "@schedule_id"),
    ("execution.operator.kernel_id.schedule_id", "@schedule_id"),
    ("execution.operator.schedule_id.kernel_id", "@kernel_id"),
    ("execution.operator.accumulator_dtype.schedule_id", "@schedule_id"),
    ("execution.operator.requested_backend.kernel_id", "@kernel_id"),
    ("semantic_instance.details.kernel_id.accumulator_dtype", "float32"),
    ("execution.operator.details.kernel_id.accumulator_dtype", "float32"),
    ("execution.operator.backend_id.semantic_op", "attention"),
    ("execution.operator.semantic_op.backend_id", "qwen4.qsa.attention"),
    ("execution.operator.framework_layout.note", "vllm_paged_kv"),
    ("capability.implementation_kind.note", "production"),
    ("production_ready.note", "true"),
    ("execution.operator.tp_world_size.note", "1"),
    ("execution.world_size.note", "4"),
    ("world_size.note", "4"),
    ("execution.rank.note", "4"),
    ("execution.operator.attention_phase.note", "decode"),
    ("execution.operator.mode.note", "prefill"),
    ("mode.note", "prefill"),
    ("semantic_instance.operator.note", "rlkernel.attention.reference.v1"),
    ("execution.operator.operator.note", "rlkernel.attention.reference.v1"),
    ("capability.kernel_id.note", "rlkernel.attention.reference.v1"),
    ("qsa.producer.note", "qwen4_qsa_runtime"),
    ("logp.fused_lm_head.note", "false"),
    ("operator_readback.implementation.note", "rl_kernel"),
    ("operator_readback.platform_source.note", "authored_platform"),
    ("execution.platform.note", "cuda"),
    ("execution.target.note", "training"),
    ("profile_only.note", "false"),
    ("dispatch.provenance_source.note", "megatron"),
    ("execution.sequences.0.operator.mode.note", "decode"),
    ("foo.bar.accumulator_dtype.note", "bad"),
    ("foo.bar.accumulator_dtype.kernel_id", "@kernel_id"),
    ("foo.bar.accumulator_dtype.requested_backend", "@actual_backend"),
    ("capability.accumulator_dtype.note", "bad"),
    ("capability.accumulator_dtype.kernel_id", "@kernel_id"),
    ("operator_readback.actual_backend_source.note", "execution.operator"),
    ("operator_readback.provenance.case_id.note", "c"),
    ("operator_readback.provenance.implementation.note", "rl_kernel"),
    ("operator_readback.provenance.framework.note", "vime"),
    ("operator_readback.provenance.platform_source.note", "authored_platform"),
)

_SEMANTIC_EVIDENCE_CONVERGENCE_CASES = (
    (
        "accumulator_dtype_conflict",
        q4.OPERATOR_ACCUMULATOR_DTYPE,
        (
            {"execution": {"operator": {"accumulator_dtype": "float16"}}},
            {"Execution": {"Operator": {"Accumulator_DType": "FLOAT16"}}},
            {"execution.operator.accumulator_dtype": "float16"},
            {"semantic_instance": {"accumulator_dtype": "float16"}},
            {"semantic_instance.acc_dtype": "fp16"},
            {"execution": {"operator": {"details": {"accumulator_dtype": "float16"}}}},
            {"execution.operator.details.accumulator_dtype": "float16"},
            {"deterministic_projection": {"accum_dtype": "fp16"}},
            {
                "execution": {"operator": {"accumulator_dtype": "float16"}},
                "Accumulator_DType": "float16",
            },
        ),
        (
            {"vllm.execution.operator.accumulator_dtype": "float16"},
            {"vllm.semantic_instance.acc_dtype": "fp16"},
            {"vllm.execution.operator.details.accumulator_dtype": "float16"},
            {"operator_readback.provenance.semantic_instance.accumulator_dtype": "float16"},
            {"vllm.deterministic_projection.accum_dtype": "fp16"},
            {
                "vllm.execution.operator.accumulator_dtype": "float16",
                "VLLM.ACCUMULATOR_DTYPE": "fp16",
            },
        ),
        "float32",
    ),
    (
        "kernel_id_conflict",
        q4.OPERATOR_POLICY_MISMATCH,
        (
            {"execution": {"operator": {"kernel_id": "kernel.other.v1"}}},
            {"Execution": {"Operator": {"Kernel_ID": "kernel.other.v1"}}},
            {"semantic_instance": {"kernel_id": "kernel.other.v1"}},
            {"deterministic_projection": {"strict_core_id": "kernel.other.v1"}},
            {"execution": {"operator": {"details": {"core_id": "kernel.other.v1"}}}},
            {
                "execution": {"operator": {"kernel_id": "kernel.other.v1"}},
                "Kernel_ID": "kernel.other.v1",
            },
        ),
        (
            {"vllm.execution.operator.kernel_id": "kernel.other.v1"},
            {"vllm.semantic_instance.kernel_id": "kernel.other.v1"},
            {"vllm.execution.operator.details.core_id": "kernel.other.v1"},
            {
                "operator_readback.provenance.deterministic_projection."
                "strict_core_id": "kernel.other.v1"
            },
            {
                "vllm.execution.operator.kernel_id": "kernel.other.v1",
                "VLLM.SEMANTIC_INSTANCE.KERNEL_ID": "kernel.other.v1",
            },
        ),
        None,
    ),
    (
        "requested_backend_conflict",
        q4.OPERATOR_POLICY_MISMATCH,
        (
            {"execution": {"operator": {"requested_backend": "rl_kernel"}}},
            {"semantic_instance": {"requested_backend": "rl_kernel"}},
            {"deterministic_projection": {"requested_backend": "rl_kernel"}},
            {"execution.operator.requested_backend": "rl_kernel"},
            {
                "execution": {"operator": {"requested_backend": "rl_kernel"}},
                "Requested_Backend": "rl_kernel",
            },
        ),
        (
            {"vllm.execution.operator.requested_backend": "rl_kernel"},
            {"vllm.semantic_instance.requested_backend": "rl_kernel"},
            {"vllm.deterministic_projection.requested_backend": "rl_kernel"},
            {
                "vllm.execution.operator.requested_backend": "rl_kernel",
                "VLLM.REQUESTED_BACKEND": "rl_kernel",
            },
        ),
        None,
    ),
)


def test_operator_policy_domain_fallback_negatives(monkeypatch, fixture_catalog, fixture_prov):
    key = "gemm"
    base = fixture_prov.operators[key]
    for aux, code in (
        ({"attention.readback_domain": "standard_softmax"}, q4.OPERATOR_DOMAIN_MISMATCH),
        ({"fallback": "true"}, q4.OPERATOR_FALLBACK),
        ({"x": "fallback_used"}, q4.OPERATOR_FALLBACK),
        ({"operator_readback.implementation": "production"}, q4.OPERATOR_ROUTE_MISMATCH),
        ({"semantic.target": "rollout"}, q4.OPERATOR_ROUTE_MISMATCH),
    ):
        merged = dict(base.auxiliary_evidence)
        merged.update(aux)
        bad = _set_entry(fixture_prov, key, _replace_aux(base, merged))
        _assert_code(bad, code)

    bad_entry = replace(base, requested_backend="none")
    _assert_code(_set_entry(fixture_prov, key, bad_entry), q4.OPERATOR_POLICY_INVALID)
    bad_entry = replace(base, requested_backend="other.backend")
    _assert_code(_set_entry(fixture_prov, key, bad_entry), q4.OPERATOR_POLICY_MISMATCH)
    bad_entry = replace(
        base, actual_backend="torch.reference.kernel", requested_backend="torch.reference.kernel"
    )
    _assert_entry_code(fixture_prov, key, bad_entry, q4.OPERATOR_REFERENCE_ONLY)

    bad_entry = replace(base, actual_backend="unknown.kernel")
    _assert_entry_code(fixture_prov, key, bad_entry, q4.OPERATOR_PLACEHOLDER)

    bad_entry = replace(base, accumulator_dtype="bfloat16")
    _assert_code(_set_entry(fixture_prov, key, bad_entry), q4.OPERATOR_ACCUMULATOR_DTYPE)
    # QSA producer is required independently of catalog required_aux.
    qkey = "qsa.qk_norm"
    qbase = fixture_prov.operators[qkey]
    relaxed = dict(fixture_catalog)
    qidentity = relaxed[qkey][0]
    relaxed[qkey] = (
        replace(
            qidentity,
            required_aux={
                key: value for key, value in qidentity.required_aux.items() if key != "qsa.producer"
            },
        ),
    )
    monkeypatch.setattr(q4_common, "QWEN4_QUALIFIED_OPERATOR_IDS", relaxed)
    assert _strict(fixture_prov).passed
    aux = dict(qbase.auxiliary_evidence)
    aux.pop("qsa.producer")
    bad = _set_entry(fixture_prov, qkey, _replace_aux(qbase, aux))
    verdict = _strict(bad)
    assert any(
        issue.code == q4.OPERATOR_QSA_EVIDENCE and "qsa.producer" in issue.path
        for issue in verdict.issues
    )
    # A catalog-pinned producer value mismatch is also rejected.
    monkeypatch.setattr(q4_common, "QWEN4_QUALIFIED_OPERATOR_IDS", fixture_catalog)

    bad = _set_entry(fixture_prov, qkey, _with_aux(qbase, {"qsa.producer": "other_qsa_producer"}))
    _assert_code(bad, q4.OPERATOR_QSA_EVIDENCE)


def test_phase_attestation_helper_rules():
    decode_payload = {"execution": {"attention_phase": "decode"}}
    assert q4._extract_phase_attestation(decode_payload, phase_scope="phase:decode") == {
        "dispatch.attention_phase": "decode"
    }
    _raises_value_error(q4._extract_phase_attestation, decode_payload, phase_scope="phase:prefill")
    _raises_value_error(q4._extract_phase_attestation, decode_payload, phase_scope="all")
    _raises_value_error(
        q4._extract_phase_attestation, {"attention_phase": "mixed"}, phase_scope="phase:decode"
    )
    _raises_value_error(
        q4._extract_phase_attestation, {"attention_phase": "prefill"}, phase_scope="phase:prefill"
    )
    assert q4._extract_phase_attestation(
        {"attention_phase": "chunked_prefill", "chunked_prefill_attested": True},
        phase_scope="phase:chunked_prefill",
    ) == {
        "dispatch.attention_phase": "chunked_prefill",
        "dispatch.chunked_prefill_attested": "true",
    }
    pcp = {
        "execution": {
            "attention_phase": "decode",
            "framework_layout": "vllm_pcp_interleaved_kv",
            "cp_world_size": 2,
            "cp_rank": 1,
            "kv_storage": "token_sharded",
            "attention_queries": "disjoint_cp_partitions",
            "attention_merge": "rank_ordered_output_gather_no_reduction",
        }
    }
    aux = q4._extract_phase_attestation(pcp, phase_scope="phase:decode")
    assert aux["dispatch.attention_phase"] == "decode"
    assert aux["dispatch.pcp_cp_world_size"] == "2"
    assert aux["dispatch.pcp_cp_rank"] == "1"
    incomplete = {"execution": {**pcp["execution"]}}
    incomplete["execution"].pop("attention_merge")
    _raises_value_error(q4._extract_phase_attestation, incomplete, phase_scope="phase:decode")
    _raises_value_error(
        q4._extract_phase_attestation,
        {"prefill_request_count": 1, "decode_request_count": 1},
        phase_scope="phase:decode",
    )
    assert (
        q4._extract_phase_attestation(
            {"framework_layout": "vllm_paged_kv", "fallback": False}, phase_scope="all"
        )
        == {}
    )
    assert q4._extract_phase_attestation(
        {
            "execution": {
                "attention_phase": "decode",
                "captured_attention_phases": ["decode", "prefill"],
            }
        },
        phase_scope="phase:decode",
    ) == {"dispatch.attention_phase": "decode"}
    _raises_value_error(
        q4._extract_phase_attestation,
        {"execution": {"captured_attention_phases": ["decode", "prefill"]}},
        phase_scope="phase:decode",
    )


def test_round27_edge_cases(fixture_catalog, fixture_prov):
    # Flatten: empty fallback_reason string omitted, None list entries are JSON null.
    flat = rb.flatten_provenance(
        {"fallback_reason": "", "fallback_reasons": [], "query_position_range": [None, None]},
        source="vllm",
    )
    assert "vllm.fallback_reason" not in flat
    assert "vllm.fallback_reasons" not in flat
    assert flat["vllm.query_position_range"] == "[null,null]"
    assert rb.is_reference_like(
        "rl_engine.backends.cuda.attention.deterministic_attn.DeterministicAttentionOp"
    )

    # attention_mode can attest a phase (and maps to dispatch.attention_phase).
    assert q4._extract_phase_attestation(
        {"attention_mode": "prefill", "chunked_prefill_attested": "false"},
        phase_scope="phase:prefill",
    ) == {"dispatch.attention_phase": "prefill", "dispatch.chunked_prefill_attested": "false"}

    # Explicit size-1 SP group with a non-None sp_layout is rejected.
    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["sp"] = rb.TopologyAxisReadback(1, 0, "gloo", (0,))
    bad_layout = rb.SpLayoutReadback(
        sp_rank=0,
        sp_size=1,
        total_tokens=1,
        shard_lengths=(1,),
        local_token_start=0,
        local_token_end=1,
        cross_rank_sha256="a1" * 32,
    )
    topology = _topology(world_size=1, rank=0, initialized=True, axes=axes, sp_layout=bad_layout)
    bad = _resign(fixture_prov, topology=topology)
    _assert_code(bad, q4.TOPOLOGY_SP_LAYOUT)

    # Flattened provenance target paths are route-checked.
    key = "gemm"
    base = fixture_prov.operators[key]

    bad_entry = _with_aux(base, {"operator_readback.provenance.linear_logp.target": "rollout"})
    _assert_code(_set_entry(fixture_prov, key, bad_entry), q4.OPERATOR_ROUTE_MISMATCH)

    # Operator-readback target disagreement with provenance raises before record.
    readback = _make_readback(
        {
            "platform": "cuda",
            "target": "rollout",
            "execution": {"actual_backend": base.actual_backend},
            "fallback": False,
        },
        backend_id=base.actual_backend,
    )
    _raises_value_error(
        q4.operator_backend_from_operator_readback,
        readback,
        role=key,
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )

    # Non-empty explicit fallback_reason sets fallback true even when scan is false.
    payload = _registry_payload(base)
    record = _dispatch(
        payload,
        _dispatch_kwargs(
            base, role=key, fallback_reason="caller reported fallback", provenance_source="registry"
        ),
    )
    assert record.entry.fallback is True
    assert record.entry.fallback_reasons == ("caller reported fallback",)

    # Fallback reason invariants.
    bad_entry = replace(base, fallback=False, fallback_reasons=("unexpected reason",))
    _assert_code(_set_entry(fixture_prov, key, bad_entry), q4.OPERATOR_FALLBACK)
    split_false_reason = replace(_disabled_split(), fallback_reasons=("bad",))
    bad_entry = replace(base, split_policy=split_false_reason)
    _assert_code(_set_entry(fixture_prov, key, bad_entry), q4.OPERATOR_SPLIT_MISMATCH)


def test_round28_semantic_target_fallback_prior_and_vime_linear(fixture_catalog, fixture_prov):
    # Dispatch/operator-readback extract semantic_instance.target real shape.
    base = fixture_prov.operators["gemm"]
    payload = _registry_payload(base, semantic_instance={"target": "training"})
    record = _dispatch(payload, _dispatch_kwargs(base, provenance_source="registry"))
    assert record.entry.auxiliary_evidence["dispatch.target"] == "training"

    readback = _make_readback(
        {
            "platform": "cuda",
            "execution": {"actual_backend": base.actual_backend},
            "semantic_instance": {"target": "rollout"},
            "fallback": False,
            "prior_rejections": ["skipped by requested policy"],
        },
        backend_id=base.actual_backend,
    )
    _raises_value_error(
        q4.operator_backend_from_operator_readback,
        readback,
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )
    # Non-fallback prior_rejections do not populate fallback_reasons.
    readback_ok = SimpleNamespace(
        **{
            **vars(readback),
            "provenance": {
                "platform": "cuda",
                "execution": {"actual_backend": base.actual_backend},
                "semantic_instance": {"target": "training"},
                "fallback": False,
                "prior_rejections": ["skipped by requested policy"],
            },
        }
    )
    ok_record = q4.operator_backend_from_operator_readback(
        readback_ok,
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )
    assert ok_record.entry.fallback is False
    assert ok_record.entry.fallback_reasons == ()
    assert ok_record.entry.prior_rejections == ("skipped by requested policy",)

    # Vime linear-provider branch provenance matches no inference rule and
    # requires explicit provenance_source='vime'.
    linear_payload = {
        "actual_backend": base.actual_backend,
        "target": "training",
        "runtime_platform": "cuda",
        "fallback": False,
        "execution": {"role": "vime_training_linear_logp"},
        "request": {"tp_world_size": 1},
    }
    _raises_dispatch(
        linear_payload,
        {
            "role": "logp",
            "layer_scope": "output",
            "phase_scope": "all",
            "platform": "cuda",
            "kernel_id": "kernel.logp.v1",
            "schedule_id": "schedule.logp.v1",
            "accumulator_dtype": "float32",
            "split_policy": _disabled_split(),
            "requested_backend": "auto",
            "production_ready": True,
            "reference_only": False,
            "auxiliary_evidence": {"logp.fused_lm_head": "false"},
        },
    )
    linear_record = _dispatch(
        linear_payload,
        {
            "role": "logp",
            "layer_scope": "output",
            "phase_scope": "all",
            "platform": "cuda",
            "kernel_id": "kernel.logp.v1",
            "schedule_id": "schedule.logp.v1",
            "accumulator_dtype": "float32",
            "split_policy": _disabled_split(),
            "provenance_source": "vime",
            "requested_backend": "auto",
            "production_ready": True,
            "reference_only": False,
            "auxiliary_evidence": {"logp.fused_lm_head": "false"},
        },
    )
    assert linear_record.entry.auxiliary_evidence["vime.execution.role"] == (
        "vime_training_linear_logp"
    )

    # Existing reference-named logp backend stays reference-like/fail-closed.
    key = "logp"
    logp_entry = fixture_prov.operators[key]
    bad_logp = replace(
        logp_entry,
        actual_backend="pytorch-vocab-parallel-logp-ws2",
        requested_backend="pytorch-vocab-parallel-logp-ws2",
    )
    _assert_entry_code(fixture_prov, key, bad_logp, q4.OPERATOR_REFERENCE_ONLY)

    # Forbidden split.* aux keys other than split.plan_backend are rejected.
    entry = fixture_prov.operators["gemm"]

    codes = _codes(
        _strict(
            _set_entry(
                fixture_prov, "gemm", _with_aux(entry, {"split.plan_source": "contract_exact"})
            )
        )
    )
    assert q4.OPERATOR_SPLIT_MISMATCH in codes

    # attention_mode single-phase marker on a phase-agnostic entry raises.
    _raises_value_error(
        q4._extract_phase_attestation, {"attention_mode": "decode"}, phase_scope="all"
    )


def test_review39_p2_metadata_flag_and_plural_fallback(fixture_prov):
    for bad_flag in ("false", "true", 1, 0, None, []):
        _raises_value_error(_strict, fixture_prov, allow_metadata_only=bad_flag)
        _raises_value_error(
            q4.assert_qwen4_runtime_provenance, fixture_prov, allow_metadata_only=bad_flag
        )
    assert _strict(fixture_prov).passed

    payload = {
        "requested_backend": "auto",
        "actual_backend": "rlkernel.qwen4.gemm.v1",
        "platform": "cuda",
        "fallback": False,
        "fallback_reasons": ["backend failed"],
        "capability": {"backend_id": "rlkernel.qwen4.gemm.v1", "implementation_kind": "production"},
        "contract": {},
    }
    record = _dispatch(
        payload,
        {
            "role": "gemm",
            "layer_scope": "all_layers",
            "phase_scope": "all",
            "platform": "cuda",
            "kernel_id": "kernel.gemm.v1",
            "schedule_id": "schedule.gemm.v1",
            "accumulator_dtype": "float32",
            "split_policy": _disabled_split(),
            "provenance_source": "registry",
        },
    )
    assert record.entry.fallback is True
    assert "backend failed" in record.entry.fallback_reasons


def test_review4_p1_2_packed_sequence_backend_alias_matrix(fixture_catalog, fixture_prov):
    base = fixture_prov.operators["gemm"]
    base_payload = _registry_payload(base)
    dispatch_kwargs = _dispatch_kwargs(base, production_ready=True, reference_only=False)
    readback_kwargs = _readback_kwargs(base, production_ready=True, reference_only=False)

    make_readback = _bind_make_readback(base)

    conflict = "rlkernel.other.v1"

    def check_both_raise(payload, match="backend|conflict|malformed"):
        _raises_dispatch(payload, dispatch_kwargs, match=match)
        _raises_readback(
            make_readback,
            {k: v for k, v in payload.items() if k != "requested_backend"},
            readback_kwargs,
            match=match,
        )

    sequence_shapes = (
        {"operator": {"actual_backend": conflict}},
        {"operator": {"Actual_Backend": conflict}},
        {"operator": {"ACTUAL_BACKEND": conflict}},
        {"Operator": {"Actual_Backend": conflict}},
        {"operator.actual_backend": conflict},
        {"Operator.Actual_Backend": conflict},
        {"Actual_Backend": conflict},
        {"operator..actual_backend": conflict},
        {".operator.actual_backend": conflict},
        {"operator": {"actual_backend": base.actual_backend, "Actual_Backend": conflict}},
        {"operator": {"actual_backend": base.actual_backend}, "operator.actual_backend": conflict},
        {"operator": {"actual_backend": base.actual_backend}, "Actual_Backend": conflict},
    )
    for sequence in sequence_shapes:
        payload = {
            **base_payload,
            "execution": {"actual_backend": base.actual_backend, "sequences": [sequence]},
        }
        check_both_raise(payload)

    # Alias conflict across multiple packed sequences is rejected too.
    multi_sequence = {
        **base_payload,
        "execution": {
            "actual_backend": base.actual_backend,
            "sequences": [
                {"operator": {"actual_backend": conflict}},
                {"operator.actual_backend": conflict},
            ],
        },
    }
    check_both_raise(multi_sequence)

    # Malformed dotted suffixes fail closed.
    malformed = {
        **base_payload,
        "execution": {
            "actual_backend": base.actual_backend,
            "sequences": [{"operator.actual_backend.note": conflict}],
        },
    }
    check_both_raise(malformed, match="malformed|backend")

    # Consistent case/dotted aliases and matching direct aliases remain accepted.
    for sequence in (
        {
            "operator": {
                "actual_backend": base.actual_backend,
                "Actual_Backend": base.actual_backend,
            }
        },
        {"operator.actual_backend": base.actual_backend},
        {"Operator.Actual_Backend": base.actual_backend},
        {"operator": {"actual_backend": base.actual_backend}, "Actually_Unrelated": "x"},
    ):
        payload = {
            **base_payload,
            "execution": {"actual_backend": base.actual_backend, "sequences": [sequence]},
        }
        dispatch_record = _dispatch(payload, dispatch_kwargs)
        verdict = _strict(_set_entry(fixture_prov, "gemm", dispatch_record.entry))
        assert verdict.passed, verdict.issues
        readback_record = _readback(
            make_readback,
            {k: v for k, v in payload.items() if k != "requested_backend"},
            readback_kwargs,
        )
        verdict = _strict(_set_entry(fixture_prov, "gemm", readback_record.entry))
        assert verdict.passed, verdict.issues


def test_review4_round1_aux_alias_lookups_and_malformed_paths(fixture_catalog, fixture_prov):
    base = fixture_prov.operators["gemm"]
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]

    split_mode_aux = {**base.auxiliary_evidence, "Split.Mode": "fixed"}
    _assert_entry_code(
        fixture_prov, "gemm", _replace_aux(base, split_mode_aux), q4.OPERATOR_SPLIT_MISMATCH
    )

    split_backend_aux = {**base.auxiliary_evidence, "Split.Plan_Backend": "rlkernel.other.v1"}
    verdict = _strict(_set_entry(fixture_prov, "gemm", _replace_aux(base, split_backend_aux)))
    assert not verdict.passed

    logp_key = "logp"
    logp_base = fixture_prov.operators[logp_key]
    canonical_fused = logp_base.auxiliary_evidence["logp.fused_lm_head"]
    conflicting_fused = "true" if canonical_fused == "false" else "false"
    logp_conflict_aux = {**logp_base.auxiliary_evidence, "Logp.Fused_LM_Head": conflicting_fused}
    _assert_entry_code(
        fixture_prov,
        logp_key,
        _replace_aux(logp_base, logp_conflict_aux),
        q4.OPERATOR_POLICY_INVALID,
    )

    logp_alias_aux = {
        key: value
        for key, value in logp_base.auxiliary_evidence.items()
        if key != "logp.fused_lm_head"
    }
    logp_alias_aux["Logp.Fused_LM_Head"] = canonical_fused
    verdict = _strict(_set_entry(fixture_prov, logp_key, _replace_aux(logp_base, logp_alias_aux)))
    assert verdict.passed, verdict.issues

    for aux_key, aux_value, expected_code in (
        ("QSA.Readback_Domain", "standard_softmax", q4.OPERATOR_POLICY_INVALID),
        ("Attention.Readback_Domain", "x", q4.OPERATOR_DOMAIN_MISMATCH),
        ("Operator_Readback.Implementation", "production", q4.OPERATOR_ROUTE_MISMATCH),
        ("Operator_Readback.Platform_Source", "bogus", q4.OPERATOR_PLATFORM_MISMATCH),
        ("operator..actual_backend", qsa_base.actual_backend, q4.OPERATOR_POLICY_INVALID),
        ("actual..backend_id", qsa_base.actual_backend, q4.OPERATOR_POLICY_INVALID),
        ("dispatch..attention_phase", "prefill", q4.OPERATOR_POLICY_INVALID),
    ):
        aux = {**qsa_base.auxiliary_evidence, aux_key: aux_value}
        _assert_entry_code(fixture_prov, qsa_key, _replace_aux(qsa_base, aux), expected_code)

    # Case-alias required QSA evidence satisfies normalized lookups.
    qsa_alias_aux = {
        key: value
        for key, value in qsa_base.auxiliary_evidence.items()
        if key != "qsa.readback_domain"
    }
    qsa_alias_aux["QSA.Readback_Domain"] = "qwen4_qsa"
    verdict = _strict(_set_entry(fixture_prov, qsa_key, _replace_aux(qsa_base, qsa_alias_aux)))
    assert verdict.passed, verdict.issues


def test_review4_round2_backend_domain_core_whitespace_and_pcp_aliases(
    fixture_catalog, fixture_prov
):
    bundle, ctx = _bundle_ctx(fixture_prov)
    base = ctx.base
    base_payload = _registry_payload(base)
    for extra in (
        {"execution": {"operator": {"backend_id.note": "torch.reference"}}},
        {"meta": {"operator.actual_backend.note": "torch.reference"}},
        {"execution": {"operator": {"implementation_reference.note": "torch.reference"}}},
        {"execution": {"operator": {"concrete_implementation.note": "torch.reference"}}},
    ):
        ctx.reject_both({**base_payload, **extra}, match="malformed|backend")
    for aux_key in (
        "vllm.execution.operator.backend_id.note",
        "vllm.execution.operator.implementation_reference.note",
        "vllm.core_actual_backends.note",
    ):
        ctx.aux_code({aux_key: "torch.reference"}, q4.OPERATOR_POLICY_INVALID)

    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    qsa_payload = _qsa_source(qsa_base)
    qsa_ctx = _Ctx(
        fixture_prov,
        qsa_base,
        key=qsa_key,
        dk=_qsa_dispatch_kwargs(
            qsa_base,
            provenance_source="megatron",
            production_ready=True,
            reference_only=False,
            include_aux=False,
        ),
        rk=_qsa_readback_kwargs(
            qsa_base, production_ready=True, reference_only=False, include_aux=False
        ),
    )
    for extra in (
        {"Attention_Backend": "flashinfer"},
        {"Framework_Layout": "vllm_paged_kv"},
        {"Semantic_Op": "attention"},
        {"Semantic.Op": "attention"},
        {"execution": {"Framework_Layout": "vllm_paged_kv"}},
        {"semantic": {"operator": "standard_softmax_attention"}},
    ):
        qsa_ctx.reject_both({**qsa_payload, **extra}, match="standard-softmax")

    for extra in (
        {
            "execution": {
                "actual_backend": base.actual_backend,
                "sequences": [
                    {
                        "operator": {
                            "actual_backend": base.actual_backend,
                            "core_actual_backends": [base.actual_backend],
                        }
                    },
                    {
                        "operator": {
                            "actual_backend": base.actual_backend,
                            "core_actual_backends": ["rlkernel.other.v1"],
                        }
                    },
                ],
            }
        },
        {
            "execution": {
                "actual_backend": base.actual_backend,
                "operator": {"core_actual_backends": [base.actual_backend]},
                "sequences": [
                    {
                        "operator": {
                            "actual_backend": base.actual_backend,
                            "core_actual_backends": ["rlkernel.other.v1"],
                        }
                    }
                ],
            }
        },
        {
            "operator": {"core_actual_backends": [base.actual_backend]},
            "execution": {
                "actual_backend": base.actual_backend,
                "operator": {"core_actual_backends": ["rlkernel.other.v1"]},
            },
        },
        {
            "meta": {"deep": {"core_actual_backends": [base.actual_backend]}},
            "execution": {
                "actual_backend": base.actual_backend,
                "operator": {"core_actual_backends": ["rlkernel.other.v1"]},
            },
        },
    ):
        ctx.reject_both({**base_payload, **extra}, match="core_actual_backends")

    ctx.code(
        _with_aux(
            base,
            {
                "vllm.execution.operator.core_actual_backends": f'["{base.actual_backend}"]',
                "vime.execution.sequences.core_actual_backends": '["rlkernel.other.v1"]',
            },
        ),
        q4.OPERATOR_POLICY_MISMATCH,
    )

    spaced_payload = {
        " requested_backend ": "auto",
        " actual_backend ": base.actual_backend,
        " platform ": "cuda",
        "fallback": False,
        " capability ": {
            " backend_id ": base.actual_backend,
            " implementation_kind ": "production",
        },
        " contract ": {},
    }
    ctx.passed(ctx.dispatch(spaced_payload).entry)
    ctx.passed(
        ctx.readback(
            {k: v for k, v in spaced_payload.items() if k.strip() != "requested_backend"}
        ).entry
    )

    for extra in (
        {"actual_split_boundaries_sha256.note": None},
        {"split_kv_accum_dtype.note": None},
        {"meta": {"actual_split_kv_plans_sha256.note": None}},
    ):
        ctx.reject_both({**base_payload, **extra}, match="split|digest")

    pcp_payload = {
        "Attention_Phase": "decode",
        "Framework_Layout": "vllm_pcp_interleaved_kv",
        "Execution": {
            "CP_World_Size": 2,
            "CP_Rank": 1,
            "KV_Storage": "token_sharded",
            "Attention_Queries": "disjoint_cp_partitions",
            "Attention_Merge": "rank_ordered_output_gather_no_reduction",
        },
    }
    pcp_aux = q4._extract_phase_attestation(pcp_payload, phase_scope="phase:decode")
    assert pcp_aux["dispatch.pcp_cp_world_size"] == "2"
    assert pcp_aux["dispatch.pcp_cp_rank"] == "1"
    dotted_pcp = {
        "Attention_Phase": "decode",
        "Framework_Layout": "vllm_pcp_interleaved_kv",
        "Execution.CP_World_Size": 2,
        "Execution.CP_Rank": 1,
        "Execution.KV_Storage": "token_sharded",
        "Execution.Attention_Queries": "disjoint_cp_partitions",
        "Execution.Attention_Merge": "rank_ordered_output_gather_no_reduction",
    }
    assert (
        q4._extract_phase_attestation(dotted_pcp, phase_scope="phase:decode")[
            "dispatch.pcp_cp_rank"
        ]
        == "1"
    )

    infer_payload = {
        "Capability": {"backend_id": base.actual_backend, "implementation_kind": "production"},
        "Contract": {},
        "Actual_Backend": base.actual_backend,
        "Requested_Backend": "auto",
        "Platform": "cuda",
        "fallback": False,
    }
    infer_kwargs = {k: v for k, v in ctx.dk.items() if k != "provenance_source"}
    infer_record = _dispatch(infer_payload, infer_kwargs)
    assert infer_record.entry.actual_backend == base.actual_backend


def test_review5_p1_1_evidence_parity_raw_aux_serialized_aggregate(fixture_catalog, fixture_prov):
    bundle, ctx = _bundle_ctx(fixture_prov)
    base = ctx.base
    base_payload = bundle[1]
    ACC = q4.OPERATOR_ACCUMULATOR_DTYPE
    REF = q4.OPERATOR_REFERENCE_ONLY
    POL = q4.OPERATOR_POLICY_MISMATCH
    aux_cases = (
        ("vllm.execution.operator.accumulator_dtype", "float16", ACC, "float32"),
        ("vllm.execution.operator.accumulator_dtype", "fp16", ACC, "FLOAT32"),
        (
            "vllm.execution.operator.implementation_reference",
            "torch.reference",
            REF,
            "rlkernel.qwen4.gemm.impl.v1",
        ),
        (
            "vllm.execution.operator.concrete_implementation",
            "torch.reference",
            REF,
            "rlkernel.qwen4.gemm.concrete.v1",
        ),
        (
            "vllm.execution.operator.factory_reference",
            "torch.reference",
            REF,
            "rlkernel.qwen4.gemm.factory.v1",
        ),
        (
            "vllm.execution.operator.concrete_backend",
            "torch.reference",
            REF,
            "rlkernel.qwen4.gemm.concrete_backend.v1",
        ),
        ("vllm.execution.operator.kernel_id", "kernel.other.v1", POL, base.kernel_id),
        ("vllm.execution.operator.schedule_id", "schedule.other.v1", POL, base.schedule_id),
        ("vllm.execution.operator.requested_backend", "rl_kernel", POL, base.requested_backend),
        (
            "vllm.execution.sequences.0.actual_backend",
            "rlkernel.other.v1",
            POL,
            base.actual_backend,
        ),
    )
    for aux_key, bad_value, expected_code, good_value in aux_cases:
        bad_entry = _with_aux(base, {aux_key: bad_value})
        verdict = ctx.strict(bad_entry)
        assert not verdict.passed
        assert expected_code in _codes(verdict), (aux_key, verdict.issues)
        _serialized_code(fixture_prov, "gemm", bad_entry, expected_code)
        for record in ctx.both(base_payload, auxiliary_evidence={aux_key: bad_value}):
            candidate_verdict = ctx.strict(record.entry)
            assert not candidate_verdict.passed, (aux_key, candidate_verdict.issues)
            assert expected_code in _codes(candidate_verdict)
            _assert_agg_raise("gemm", {"gemm": record.entry}, match=expected_code)
        _assert_agg_raise("gemm", {"gemm": bad_entry}, match=expected_code)
        good_entry = _with_aux(base, {aux_key: good_value})
        ctx.passed(good_entry)
        assert _strict(_serialized(fixture_prov, "gemm", good_entry)).passed
        for record in ctx.both(base_payload, auxiliary_evidence={aux_key: good_value}):
            ctx.passed(record.entry)
        aggregate = q4.aggregate_role_readbacks(
            "gemm", {"gemm": good_entry}, observed_phases=("decode",)
        )
        ctx.passed(aggregate)

    raw_bad = (
        {"execution": {"operator": {"accumulator_dtype": "float16"}}},
        {"execution": {"operator": {"implementation_reference": "torch.reference"}}},
        {"execution": {"operator": {"kernel_id": "kernel.other.v1"}}},
        {"execution": {"operator": {"schedule_id": "schedule.other.v1"}}},
        {"execution": {"operator": {"requested_backend": "rl_kernel"}}},
        {"execution": {"sequences": [{"actual_backend": "rlkernel.other.v1"}]}},
    )
    for extra in raw_bad:
        ctx.reject_both({**base_payload, **extra})
    raw_good = {
        "execution": {
            "operator": {
                "accumulator_dtype": "FLOAT32",
                "implementation_reference": "rlkernel.qwen4.gemm.impl.v1",
                "kernel_id": base.kernel_id,
                "schedule_id": base.schedule_id,
                "requested_backend": base.actual_backend,
            },
            "sequences": [{"actual_backend": base.actual_backend}],
        }
    }
    for record in ctx.both({**base_payload, **raw_good}):
        ctx.passed(record.entry)


def test_review5_p1_2_scalar_backend_alias_order_deterministic(fixture_prov):
    base = fixture_prov.operators["gemm"]
    dispatch_kwargs = _dispatch_kwargs(base, production_ready=True, reference_only=False)
    readback_kwargs = _readback_kwargs(base, production_ready=True, reference_only=False)

    make_readback = _bind_make_readback(base)

    def make_payload(execution_items):
        return {
            "requested_backend": base.actual_backend,
            "platform": "cuda",
            "fallback": False,
            "capability": {"implementation_kind": "production"},
            "execution": dict(execution_items),
        }

    conflicting_items = (
        ("operator", base.actual_backend),
        ("Operator", "torch.reference"),
        ("meta", {"note": 1}),
    )
    for order in itertools.permutations(conflicting_items):
        payload = make_payload(order)
        _raises_dispatch(payload, dispatch_kwargs, match="conflicting scalar actual backend")
        readback_payload = {k: v for k, v in payload.items() if k != "requested_backend"}
        _raises_readback(
            make_readback,
            readback_payload,
            readback_kwargs,
            match="conflicting scalar actual backend",
        )

    matching_items = (
        ("operator", base.actual_backend),
        ("Operator", base.actual_backend),
        ("meta", {"note": 1}),
    )
    for order in itertools.permutations(matching_items):
        payload = make_payload(order)
        dispatch_record = _dispatch(payload, dispatch_kwargs)
        assert dispatch_record.entry.actual_backend == base.actual_backend
        assert (
            dispatch_record.entry.auxiliary_evidence["dispatch.actual_backend_source"]
            == "execution.operator"
        )
        readback_payload = {k: v for k, v in payload.items() if k != "requested_backend"}
        readback_record = _readback(make_readback, readback_payload, readback_kwargs)
        assert readback_record.entry.actual_backend == base.actual_backend


def test_review5_p1_3_qsa_descriptor_and_merged_aux_domain(fixture_catalog, fixture_prov):
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    qsa_payload = _qsa_source(qsa_base)
    required_aux = _qsa_aux("qsa.attention.decode", include_generated=False)
    qsa_dispatch_kwargs = dict(
        role="qsa.attention.decode",
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=qsa_base.kernel_id,
        schedule_id=qsa_base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="megatron",
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=required_aux,
    )
    qsa_readback_kwargs = dict(
        role="qsa.attention.decode",
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=qsa_base.kernel_id,
        schedule_id=qsa_base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=qsa_base.actual_backend,
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=required_aux,
    )

    def make_qsa_readback(prov):
        return _make_readback(prov, backend_id=qsa_base.actual_backend)

    def qsa_readback_payload(payload):
        return {k: v for k, v in payload.items() if k != "requested_backend"}

    def both_qsa_raise(payload, match):
        _raises_dispatch(payload, qsa_dispatch_kwargs, match=match)
        _raises_readback(
            make_qsa_readback, qsa_readback_payload(payload), qsa_readback_kwargs, match=match
        )

    non_qsa_sequence = {"operator": {"semantic_op": "attention"}}
    qsa_sequence = {"operator": {"backend_id": "qwen4.qsa.attention"}}
    mixed_payloads = (
        {"execution": {"sequences": [non_qsa_sequence]}},
        {"execution": {"sequences": [non_qsa_sequence, qsa_sequence]}},
        {"execution": {"sequences": [qsa_sequence, non_qsa_sequence]}},
        {
            "execution": {
                "sequences": [
                    {"operator": {"semantic_op": "attention", "backend_id": "qwen4.qsa.attention"}},
                    non_qsa_sequence,
                ]
            }
        },
    )
    for extra in mixed_payloads:
        payload = {**qsa_payload, **extra}
        assert q4._detect_standard_attention(payload)
        both_qsa_raise(payload, "standard-softmax")
    assert q4._detect_standard_attention(
        {
            "execution.sequences.0.operator.semantic_op": "attention",
            "execution.sequences.1.operator.backend_id": "qwen4.qsa.attention",
        }
    )
    assert not q4._detect_standard_attention(
        {"semantic.op": "attention", "semantic.backend_id": "qwen4.qsa.attention"}
    )
    assert q4._detect_standard_attention(
        {"semantic_op": "attention", "capability": {"backend_id": "qwen4.qsa.attention"}}
    )

    qsa_descriptor = {
        "semantic_instance": {
            "backend_id": "qwen4.qsa.attention",
            "semantic_op": "attention",
            "implementation_reference": "qwen4.qsa.attention.op",
        }
    }
    descriptor_payload = {**qsa_payload, **qsa_descriptor}
    for record in (
        _dispatch(descriptor_payload, qsa_dispatch_kwargs),
        _readback(make_qsa_readback, qsa_readback_payload(descriptor_payload), qsa_readback_kwargs),
    ):
        verdict = _strict(_set_entry(fixture_prov, qsa_key, record.entry))
        assert verdict.passed, verdict.issues

    # Standard-attention indicators carried by merged auxiliary evidence must be
    # rejected on strict, serialized, adapter, and aggregate paths alike.
    standard_aux_cases = (
        ("vllm.execution.operator.attention_backend", "flashinfer"),
        ("vllm.execution.operator.attention_backend", "single_batch_fa4_kernel_sm100_no_splitkv"),
        ("vllm.Framework_Layout", "vllm_paged_kv"),
        ("vllm.semantic_operator", "standard_softmax_attention"),
        ("vllm.execution.operator.semantic_op", "attention"),
        ("vllm.execution.sequences.0.semantic_op", "attention"),
    )
    for aux_key, aux_value in standard_aux_cases:
        aux = {**qsa_base.auxiliary_evidence, aux_key: aux_value}
        bad_entry = _replace_aux(qsa_base, aux)
        verdict = _strict(_set_entry(fixture_prov, qsa_key, bad_entry))
        assert q4.OPERATOR_DOMAIN_MISMATCH in _codes(verdict), (aux_key, verdict.issues)
        assert not verdict.passed
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, qsa_key, bad_entry).to_json()
        )
        _assert_code(serialized, q4.OPERATOR_DOMAIN_MISMATCH)
        _raises_dispatch(
            qsa_payload,
            {**qsa_dispatch_kwargs, "auxiliary_evidence": {**required_aux, aux_key: aux_value}},
            match="standard-softmax",
        )
        _raises_readback(
            make_qsa_readback,
            qsa_readback_payload(qsa_payload),
            {**qsa_readback_kwargs, "auxiliary_evidence": {**required_aux, aux_key: aux_value}},
            match="standard-softmax",
        )
        qnorm = fixture_prov.operators["qsa.qk_norm"]
        qnorm_bad = _with_aux(qnorm, {aux_key: aux_value})
        _assert_entry_code(fixture_prov, "qsa.qk_norm", qnorm_bad, q4.OPERATOR_DOMAIN_MISMATCH)
        _raises_value_error(
            q4.aggregate_role_readbacks,
            "qsa.qk_norm",
            {"qsa.qk_norm": qnorm_bad},
            observed_phases=("decode",),
            match="OPERATOR_DOMAIN_MISMATCH",
        )

    # A QSA-prefixed descriptor in merged auxiliary evidence still exempts its
    # own semantic_op=attention.
    qsa_aux_descriptor = {
        "vllm.semantic_instance.backend_id": "qwen4.qsa.attention",
        "vllm.semantic_instance.semantic_op": "attention",
    }
    for record in (
        _dispatch(
            qsa_payload,
            {**qsa_dispatch_kwargs, "auxiliary_evidence": {**required_aux, **qsa_aux_descriptor}},
        ),
        _readback(
            make_qsa_readback,
            qsa_readback_payload(qsa_payload),
            {**qsa_readback_kwargs, "auxiliary_evidence": {**required_aux, **qsa_aux_descriptor}},
        ),
    ):
        verdict = _strict(_set_entry(fixture_prov, qsa_key, record.entry))
        assert verdict.passed, verdict.issues


def test_review5_round1_scope_hashed_and_provider_parity(fixture_catalog, fixture_prov):
    bundle, ctx = _bundle_ctx(fixture_prov)
    base = ctx.base
    base_payload = bundle[1]
    provider_payload = {
        **base_payload,
        "requested_backend": "auto",
        "provider": {
            "requested_backend": base.actual_backend,
            "actual_backend": base.actual_backend,
            "strict_core_id": "core.other.v1",
            "strict_schedule": "schedule.other.v1",
            "accum_dtype": "float16",
            "details": {"accumulator_dtype": "float16"},
        },
    }
    for record in (
        ctx.dispatch(provider_payload),
        ctx.readback(provider_payload, requested_backend="auto"),
    ):
        ctx.passed(record.entry)

    for extra in (
        {"semantic_instance": {"kernel_id": "kernel.other.v1"}},
        {"semantic_instance": {"schedule_id": "schedule.other.v1"}},
        {"semantic_instance": {"accum_dtype": "float16"}},
        {"semantic_instance": {"requested_backend": "rl_kernel"}},
        {"execution": {"operator": {"details": {"accumulator_dtype": "float16"}}}},
        {"deterministic_projection": {"requested_backend": "rl_kernel"}},
    ):
        ctx.reject_both({**base_payload, **extra})
    for extra in (
        {
            "semantic_instance": {
                "kernel_id": base.kernel_id,
                "schedule_id": base.schedule_id,
                "accumulator_dtype": "float32",
                "requested_backend": base.actual_backend,
            }
        },
        {"execution": {"operator": {"details": {"accumulator_dtype": "float32"}}}},
        {"deterministic_projection": {"requested_backend": base.actual_backend}},
    ):
        for record in ctx.both({**base_payload, **extra}):
            ctx.passed(record.entry)

    aux_scoped_cases = (
        (
            "vllm.semantic_instance.kernel_id",
            "kernel.other.v1",
            q4.OPERATOR_POLICY_MISMATCH,
            base.kernel_id,
        ),
        (
            "vllm.semantic_instance.schedule_id",
            "schedule.other.v1",
            q4.OPERATOR_POLICY_MISMATCH,
            base.schedule_id,
        ),
        ("vllm.semantic_instance.accum_dtype", "float16", q4.OPERATOR_ACCUMULATOR_DTYPE, "float32"),
        (
            "vllm.semantic_instance.requested_backend",
            "rl_kernel",
            q4.OPERATOR_POLICY_MISMATCH,
            base.requested_backend,
        ),
        (
            "vllm.execution.operator.details.accumulator_dtype",
            "float16",
            q4.OPERATOR_ACCUMULATOR_DTYPE,
            "float32",
        ),
        (
            "vllm.deterministic_projection.requested_backend",
            "rl_kernel",
            q4.OPERATOR_POLICY_MISMATCH,
            base.requested_backend,
        ),
    )
    for aux_key, bad_value, expected_code, good_value in aux_scoped_cases:
        bad_entry = _with_aux(base, {aux_key: bad_value})
        assert expected_code in _codes(ctx.strict(bad_entry))
        _serialized_code(fixture_prov, "gemm", bad_entry, expected_code)
        for record in (
            ctx.dispatch(base_payload, auxiliary_evidence={aux_key: bad_value}),
            ctx.readback(base_payload, auxiliary_evidence={aux_key: bad_value}),
        ):
            assert expected_code in _codes(ctx.strict(record.entry))
        _assert_agg_raise("gemm", {"gemm": bad_entry}, match=expected_code)
        good_entry = _with_aux(base, {aux_key: good_value})
        ctx.passed(good_entry)
        for record in (
            ctx.dispatch(base_payload, auxiliary_evidence={aux_key: good_value}),
            ctx.readback(base_payload, auxiliary_evidence={aux_key: good_value}),
        ):
            ctx.passed(record.entry)

    for descriptor in (
        {"semantic_op": "attention", "backend_id": "qwen4.qsa.attention"},
        {"semantic.op": "attention", "backend_id": "qwen4.qsa.attention"},
        {"semantic_op": "attention", "semantic.backend_id": "qwen4.qsa.attention"},
        {"semantic.op": "attention", "semantic.backend_id": "qwen4.qsa.attention"},
    ):
        assert not q4._detect_standard_attention(descriptor), descriptor
    for bypass in (
        {"semantic.op": "attention", "semantic": {"x": {"backend_id": "qwen4.qsa.attention"}}},
        {"semantic_op": "attention", "semantic": {"x": {"backend_id": "qwen4.qsa.attention"}}},
        {"semantic_op": "attention", "semantic_instance": {"backend_id": "qwen4.qsa.attention"}},
        {
            "execution": {
                "semantic_op": "attention",
                "semantic_instance": {"backend_id": "qwen4.qsa.attention"},
            }
        },
        {
            "execution.semantic_op": "attention",
            "execution.semantic_instance.backend_id": "qwen4.qsa.attention",
        },
    ):
        assert q4._detect_standard_attention(bypass), bypass

    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    qsa_payload = _qsa_source(qsa_base)
    required_aux = _qsa_aux("qsa.attention.decode", include_generated=False)
    qsa_ctx = _Ctx(
        fixture_prov,
        qsa_base,
        key=qsa_key,
        dk=_qsa_dispatch_kwargs(
            qsa_base, provenance_source="megatron", production_ready=True, reference_only=False
        ),
        rk=_qsa_readback_kwargs(qsa_base, production_ready=True, reference_only=False),
    )
    bypass_aux = {
        "vime.semantic_op": "attention",
        "vime.semantic_instance.backend_id": "qwen4.qsa.attention",
    }
    for payload in (
        {"semantic_op": "attention", "semantic_instance": {"backend_id": "qwen4.qsa.attention"}},
        {
            "execution": {
                "semantic_op": "attention",
                "semantic_instance": {"backend_id": "qwen4.qsa.attention"},
            }
        },
        {
            "execution.semantic_op": "attention",
            "execution.semantic_instance.backend_id": "qwen4.qsa.attention",
        },
    ):
        qsa_ctx.reject_both({**qsa_payload, **payload}, match="standard-softmax")
    qsa_ctx.reject_dispatch(
        qsa_payload, match="standard-softmax", auxiliary_evidence={**required_aux, **bypass_aux}
    )
    qsa_ctx.reject_readback(
        qsa_payload, match="standard-softmax", auxiliary_evidence={**required_aux, **bypass_aux}
    )
    bypass_entry = _with_aux(qsa_base, bypass_aux)
    qsa_ctx.code(bypass_entry, q4.OPERATOR_DOMAIN_MISMATCH)
    _serialized_code(fixture_prov, qsa_key, bypass_entry, q4.OPERATOR_DOMAIN_MISMATCH)
    qnorm_bypass = _with_aux(fixture_prov.operators["qsa.qk_norm"], bypass_aux)
    _assert_agg_raise(
        "qsa.qk_norm", {"qsa.qk_norm": qnorm_bypass}, match="OPERATOR_DOMAIN_MISMATCH"
    )


def test_review5_round2_aux_anchor_numeric_and_sequence_scope(fixture_catalog, fixture_prov):
    bundle, ctx = _bundle_ctx(fixture_prov)
    base = ctx.base
    base_payload = bundle[1]
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    qsa_payload = _qsa_source(qsa_base)
    required_aux = _qsa_aux("qsa.attention.decode", include_generated=False)
    qsa_ctx = _Ctx(
        fixture_prov,
        qsa_base,
        key=qsa_key,
        dk=_qsa_dispatch_kwargs(
            qsa_base, provenance_source="megatron", production_ready=True, reference_only=False
        ),
        rk=_qsa_readback_kwargs(qsa_base, production_ready=True, reference_only=False),
    )

    for extra in (
        {
            "semantic_instance": {"backend_id": "qwen4.qsa.attention"},
            "semantic_instance.semantic_op": "attention",
        },
        {
            "semantic_instance": {"semantic_op": "attention"},
            "semantic_instance.backend_id": "qwen4.qsa.attention",
        },
        {
            "semantic_instance.backend_id": "qwen4.qsa.attention",
            "semantic_instance.semantic_op": "attention",
        },
        {"semantic_instance": {"backend_id": "qwen4.qsa.attention", "semantic_op": "attention"}},
    ):
        payload = {**qsa_payload, **extra}
        assert not q4._detect_standard_attention(payload), extra
        for record in qsa_ctx.both(payload):
            qsa_ctx.passed(record.entry)
            assert _strict(_serialized(fixture_prov, qsa_key, record.entry)).passed

    deep_payload = {
        **base_payload,
        "execution": {"operator": {"details": {"backend_id": "qwen4.qsa.attention"}}},
        "execution.operator.details.semantic_op": "attention",
    }
    assert not q4._detect_standard_attention(deep_payload)
    for record in ctx.both(deep_payload):
        ctx.passed(record.entry)
        aggregate = q4.aggregate_role_readbacks(
            "gemm", {"gemm": record.entry}, observed_phases=("decode",)
        )
        ctx.passed(aggregate)

    for dotted_key, value, expected_code in (
        ("provider.details.0.kernel_id", "kernel.other.v1", q4.OPERATOR_POLICY_MISMATCH),
        ("provider.details.0.requested_backend", "rl_kernel", q4.OPERATOR_POLICY_MISMATCH),
    ):
        payload = {**base_payload, dotted_key: value}
        ctx.reject_both(payload)
        flat = rb.flatten_provenance({dotted_key: value}, source="megatron")
        assert len(flat) == 1
        aux_key, aux_value = next(iter(flat.items()))
        bad_entry = _with_aux(base, {aux_key: aux_value})
        assert expected_code in _codes(ctx.strict(bad_entry))
        _serialized_code(fixture_prov, "gemm", bad_entry, expected_code)
        _assert_agg_raise("gemm", {"gemm": bad_entry}, match=expected_code)

    zero_index_payload = {**base_payload, "execution": {"0": {"kernel_id": "kernel.other.v1"}}}
    for record in ctx.both(zero_index_payload):
        ctx.passed(record.entry)
    zero_flat = rb.flatten_provenance(
        {"execution": {"0": {"kernel_id": "kernel.other.v1"}}}, source="megatron"
    )
    zero_key, zero_value = next(iter(zero_flat.items()))
    ctx.passed(_with_aux(base, {zero_key: zero_value}))

    nested_sequence_payload = {
        **base_payload,
        "execution": {
            "sequences": [
                {
                    "operator": {
                        "actual_backend": base.actual_backend,
                        "core": {"actual_backend": "rlkernel.other.v1"},
                    }
                }
            ]
        },
    }
    for record in ctx.both(nested_sequence_payload):
        ctx.passed(record.entry)
    ctx.passed(
        _with_aux(
            base, {"vllm.execution.sequences.0.operator.core.actual_backend": "rlkernel.other.v1"}
        )
    )
    provider_sequences_payload = {
        **base_payload,
        "provider": {"sequences": {"actual_backend": "rlkernel.other.v1"}},
    }
    for record in ctx.both(provider_sequences_payload):
        ctx.passed(record.entry)
    ctx.passed(_with_aux(base, {"vllm.command.sequences.actual_backend": "rlkernel.other.v1"}))
    for bad_aux_key in (
        "vllm.execution.sequences.0.actual_backend",
        "vllm.execution.sequences.0.operator.actual_backend",
    ):
        assert q4.OPERATOR_POLICY_MISMATCH in _codes(
            ctx.strict(_with_aux(base, {bad_aux_key: "rlkernel.other.v1"}))
        )

    split_prefix_payload = {**qsa_payload, "semantic_instance.backend_id": "qwen4.qsa.attention"}
    assert not q4._detect_standard_attention(split_prefix_payload)
    for extra_aux in (
        {"semantic_instance.semantic_op": "attention"},
        {"megatron.semantic_instance.semantic_op": "attention"},
    ):
        for record in qsa_ctx.both(
            split_prefix_payload, auxiliary_evidence={**required_aux, **extra_aux}
        ):
            qsa_ctx.passed(record.entry)


def test_review6_p1_3_independent_descriptor_scope_isolation(fixture_catalog, fixture_prov):
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    qsa_payload = _qsa_source(qsa_base)
    qsa_ctx = _Ctx(
        fixture_prov,
        qsa_base,
        key=qsa_key,
        dk=_qsa_dispatch_kwargs(
            qsa_base, provenance_source="megatron", production_ready=True, reference_only=False
        ),
        rk=_qsa_readback_kwargs(qsa_base, production_ready=True, reference_only=False),
    )
    for extra in (
        {
            "execution.operator.semantic_op": "attention",
            "semantic.execution.operator.backend_id": "qwen4.qsa.attention",
        },
        {
            "execution.operator.semantic_op": "attention",
            "other.execution.operator.backend_id": "qwen4.qsa.attention",
        },
        {
            "execution": {"operator": {"semantic_op": "attention"}},
            "semantic": {"execution": {"operator": {"backend_id": "qwen4.qsa.attention"}}},
        },
    ):
        payload = {**qsa_payload, **extra}
        assert q4._detect_standard_attention(payload), extra
        qsa_ctx.reject_both(payload, match="standard-softmax")

    qnorm = fixture_prov.operators["qsa.qk_norm"]
    for aux_extra in (
        {
            "vllm.execution.operator.semantic_op": "attention",
            "vllm.semantic.execution.operator.backend_id": "qwen4.qsa.attention",
        },
        {
            "execution.operator.semantic_op": "attention",
            "semantic.execution.operator.backend_id": "qwen4.qsa.attention",
        },
        {
            "execution.operator.semantic_op": "attention",
            "other.execution.operator.backend_id": "qwen4.qsa.attention",
        },
    ):
        bad_entry = _with_aux(qsa_base, aux_extra)
        qsa_ctx.code(bad_entry, q4.OPERATOR_DOMAIN_MISMATCH)
        _serialized_code(fixture_prov, qsa_key, bad_entry, q4.OPERATOR_DOMAIN_MISMATCH)
        _assert_agg_raise(
            "qsa.qk_norm",
            {"qsa.qk_norm": _with_aux(qnorm, aux_extra)},
            match="OPERATOR_DOMAIN_MISMATCH",
        )

    same_descriptor_cases = (
        (
            {
                "execution.operator.semantic_op": "attention",
                "execution.operator.backend_id": "qwen4.qsa.attention",
            },
            {
                "vllm.execution.operator.semantic_op": "attention",
                "vllm.execution.operator.backend_id": "qwen4.qsa.attention",
            },
        ),
        (
            {"semantic.op": "attention", "semantic.backend_id": "qwen4.qsa.attention"},
            {"vllm.semantic.op": "attention", "vllm.semantic.backend_id": "qwen4.qsa.attention"},
        ),
        (
            {
                "execution.operator.semantic.op": "attention",
                "execution.operator.semantic.backend_id": "qwen4.qsa.attention",
            },
            {
                "vllm.execution.operator.semantic.op": "attention",
                "vllm.execution.operator.semantic.backend_id": "qwen4.qsa.attention",
            },
        ),
        (
            {
                "semantic_instance": {
                    "semantic_op": "attention",
                    "backend_id": "qwen4.qsa.attention",
                }
            },
            {
                "vllm.semantic_instance.semantic_op": "attention",
                "vllm.semantic_instance.backend_id": "qwen4.qsa.attention",
            },
        ),
    )
    for extra, flat_aux in same_descriptor_cases:
        payload = {**qsa_payload, **extra}
        assert not q4._detect_standard_attention(payload), extra
        for record in qsa_ctx.both(payload):
            qsa_ctx.passed(record.entry)
            assert _strict(_serialized(fixture_prov, qsa_key, record.entry)).passed
        qnorm_entry = _with_aux(qnorm, flat_aux)
        qsa_ctx.passed(qnorm_entry, key="qsa.qk_norm")
        aggregate = q4.aggregate_role_readbacks(
            "qsa.qk_norm", {"qsa.qk_norm": qnorm_entry}, observed_phases=("decode",)
        )
        qsa_ctx.passed(aggregate, key="qsa.qk_norm")


def test_review6_p2_equivalent_dtype_aliases_across_paths(fixture_catalog, fixture_prov):
    bundle, ctx = _bundle_ctx(fixture_prov)
    base = ctx.base
    plan = _split_plan(disabled=True)
    plan_payload = {**bundle[1], "actual_split_kv_plans": [plan.to_dict()]}
    records = ctx.both(plan_payload)
    equivalent_alias_cases = (
        (
            "split_kv_accum_dtype",
            {
                "vllm.split_kv.split_kv_accum_dtype": "float32",
                "VLLM.SPLIT_KV.SPLIT_KV_ACCUM_DTYPE": "fp32",
            },
        ),
        (
            "accumulator_dtype",
            {"vllm.accumulator_dtype": "float32", "VLLM.ACCUMULATOR_DTYPE": "fp32"},
        ),
        (
            "split_kv_fallback",
            {
                "vllm.split_kv.split_kv_fallback": "false",
                "VLLM.SPLIT_KV.SPLIT_KV_FALLBACK": "False",
            },
        ),
        (
            "split_kv_count",
            {
                "vllm.split_kv.actual_split_kv_count": "1",
                "VLLM.SPLIT_KV.ACTUAL_SPLIT_KV_COUNT": "01",
            },
        ),
        (
            "split_boundaries",
            {
                "vllm.split_kv.actual_split_boundaries": "[[0,8]]",
                "VLLM.SPLIT_KV.ACTUAL_SPLIT_BOUNDARIES": "[[0, 8]]",
            },
        ),
    )
    for record in records:
        ctx.passed(record.entry)
        for _label, extra_aux in equivalent_alias_cases:
            entry = _with_aux(record.entry, extra_aux)
            ctx.passed(entry)
            assert _strict(_serialized(fixture_prov, "gemm", entry)).passed
            aggregate = q4.aggregate_role_readbacks(
                "gemm", {"gemm": entry}, observed_phases=("decode",)
            )
            ctx.passed(aggregate)
        conflict_entry = _with_aux(
            record.entry,
            {
                "vllm.split_kv.split_kv_accum_dtype": "float16",
                "VLLM.SPLIT_KV.SPLIT_KV_ACCUM_DTYPE": "fp32",
            },
        )
        conflict_verdict = ctx.strict(conflict_entry)
        assert not conflict_verdict.passed
        assert q4.OPERATOR_POLICY_INVALID in _codes(conflict_verdict)
        _assert_agg_raise("gemm", {"gemm": conflict_entry}, match="OPERATOR_POLICY_INVALID")

    for malformed_boundaries in ("[NaN, 8]", "[Infinity, 8]", "[-Infinity, 8]", "[[0, 1e400]]"):
        for aux_key in ("vllm.split_kv.actual_split_boundaries", "foo.actual_split_boundaries"):
            entry = _with_aux(records[0].entry, {aux_key: malformed_boundaries})
            verdict = ctx.strict(entry)
            assert not verdict.passed
            assert q4.OPERATOR_SPLIT_MISMATCH in _codes(verdict)
            _serialized_code(fixture_prov, "gemm", entry, q4.OPERATOR_SPLIT_MISMATCH)
            _assert_agg_raise("gemm", {"gemm": entry}, match="OPERATOR_SPLIT_MISMATCH")

    vllm_split_aux = {
        "vllm.split_kv.requested_split_kv_policy": "disabled",
        "vllm.split_kv.actual_split_kv_policy": "disabled",
        "vllm.split_kv.actual_split_kv_count": "1",
        "vllm.split_kv.actual_split_boundaries": "[[0,8]]",
        "vllm.split_kv.actual_split_boundaries_sha256": rb.sha256_hex([[0, 8]]),
        "vllm.split_kv.split_kv_merge_order": "global_block_index",
        "vllm.split_kv.split_kv_downcast_at": "final_write",
        "vllm.split_kv.split_kv_backend": "reference",
        "vllm.split_kv.split_kv_plan_source": "contract_exact",
        "vllm.split_kv.split_kv_fallback": "false",
        "vllm.split_kv.split_kv_accum_dtype": "float32",
        "VLLM.SPLIT_KV.SPLIT_KV_ACCUM_DTYPE": "fp32",
    }
    serialized_entry = _with_aux(base, vllm_split_aux)
    ctx.passed(serialized_entry)
    assert _strict(_serialized(fixture_prov, "gemm", serialized_entry)).passed
    aggregated = q4.aggregate_role_readbacks(
        "gemm", {"gemm": serialized_entry}, observed_phases=("decode",)
    )
    ctx.passed(aggregated)

    callsite_entries = {
        "hc.combine_norm@phase=decode@callsite=attention": _entry(
            "hc.combine_norm",
            layer_scope="all_layers",
            phase_scope="phase:decode",
            callsite_scope="callsite:attention",
            auxiliary_evidence={
                **_qsa_aux("hc.combine_norm", include_generated=False),
                "vllm.accumulator_dtype": "float32",
            },
            catalog=fixture_catalog,
        ),
        "hc.combine_norm@phase=decode@callsite=moe": _entry(
            "hc.combine_norm",
            layer_scope="all_layers",
            phase_scope="phase:decode",
            callsite_scope="callsite:moe",
            auxiliary_evidence={
                **_qsa_aux("hc.combine_norm", include_generated=False),
                "VLLM.ACCUMULATOR_DTYPE": "fp32",
            },
            catalog=fixture_catalog,
        ),
    }
    merged_callsites = q4.aggregate_role_readbacks(
        "hc.combine_norm", callsite_entries, observed_phases=("decode",)
    )
    ctx.passed(merged_callsites, key="hc.combine_norm")

    raw_equivalent_payload = {
        **plan_payload,
        "split_kv": {"split_kv_accum_dtype": "float32"},
        "Split_KV.Split_KV_Accum_Dtype": "fp32",
    }
    for record in ctx.both(raw_equivalent_payload):
        ctx.passed(record.entry)
        assert _strict(_serialized(fixture_prov, "gemm", record.entry)).passed
        aggregate = q4.aggregate_role_readbacks(
            "gemm", {"gemm": record.entry}, observed_phases=("decode",)
        )
        ctx.passed(aggregate)


def test_review7_p1_1_malformed_suffix_four_path_matrix(fixture_catalog, fixture_prov):
    bundle, ctx = _bundle_ctx(fixture_prov)
    base = ctx.base
    base_payload = bundle[1]

    for aux_key, value in (
        ("vllm.split_kv.actual_split_kv_count.split_kv_fallback", "false"),
        ("vllm.split_kv.split_kv_fallback.actual_split_kv_count", "1"),
        ("vllm.split_kv.actual_split_boundaries_sha256.note", "ab" * 32),
    ):
        _four_path_reject_bundle(fixture_prov, bundle, {aux_key: value}, q4.OPERATOR_SPLIT_MISMATCH)
        relative = aux_key.split(".", 1)[1]
        ctx.reject_both({**base_payload, relative: value})

    good_nested = {
        "semantic_instance": {
            "kernel_id": base.kernel_id,
            "schedule_id": base.schedule_id,
            "accumulator_dtype": "float32",
            "requested_backend": base.actual_backend,
        }
    }
    good_dotted = {
        "semantic_instance.Kernel_ID": base.kernel_id,
        "semantic_instance.Schedule_ID": base.schedule_id,
        "semantic_instance.Accumulator_DType": "FLOAT32",
        "semantic_instance.Requested_Backend": base.actual_backend,
        "execution.operator.details.accumulator_dtype": "fp32",
    }
    for extra in (good_nested, good_dotted):
        for record in ctx.both({**base_payload, **extra}):
            _review7_assert_four_path_accept(fixture_prov, record.entry)
    good_aux = {
        "vllm.semantic_instance.kernel_id": base.kernel_id,
        "vllm.semantic_instance.schedule_id": base.schedule_id,
        "vllm.semantic_instance.accumulator_dtype": "float32",
        "vllm.semantic_instance.requested_backend": base.actual_backend,
        "vllm.execution.operator.details.accumulator_dtype": "fp32",
    }
    _review7_assert_four_path_accept(fixture_prov, _with_aux(base, good_aux))
    for record in ctx.both(base_payload, auxiliary_evidence=good_aux):
        _review7_assert_four_path_accept(fixture_prov, record.entry)


def test_review7_round1_pcp_aux_malformed_suffix_fails_closed(fixture_catalog, fixture_prov):
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    pcp_aux = {
        "dispatch.attention_phase": "decode",
        "dispatch.chunked_prefill_attested": "false",
        "dispatch.pcp_cp_world_size": "1",
        "dispatch.pcp_cp_rank": "0",
        "dispatch.pcp_kv_storage": "token_sharded",
        "dispatch.pcp_attention_queries": "disjoint_cp_partitions",
        "dispatch.pcp_attention_merge": ("rank_ordered_output_gather_no_reduction"),
    }
    good_entry = _with_aux(qsa_base, {**pcp_aux})
    good_verdict = _review7_strict_entry(
        fixture_prov, good_entry, role="qsa.attention.decode", key=qsa_key
    )
    assert good_verdict.passed, good_verdict.issues
    for bad_key in (
        "dispatch.pcp_cp_world_size.note",
        "dispatch.pcp_cp_rank.note",
        "dispatch.pcp_kv_storage.note",
        "dispatch.pcp_attention_queries.note",
        "dispatch.pcp_attention_merge.note",
        "dispatch.pcp_unknown",
    ):
        bad_entry = _with_aux(qsa_base, {**pcp_aux, bad_key: "99"})
        verdict = _review7_strict_entry(
            fixture_prov, bad_entry, role="qsa.attention.decode", key=qsa_key
        )
        assert not verdict.passed, (bad_key, verdict.issues)
        assert q4.OPERATOR_POLICY_INVALID in _codes(verdict), (bad_key, verdict.issues)
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, qsa_key, bad_entry).to_json()
        )
        _assert_code(serialized, q4.OPERATOR_POLICY_INVALID)

    raw_payload = _qsa_source(qsa_base, **{"execution.cp_world_size.note": 1})
    _raises_dispatch(raw_payload, _qsa_dispatch_kwargs(qsa_base, provenance_source="megatron"))


def test_review7_p1_2_scalar_backend_alias_four_path_matrix(fixture_catalog, fixture_prov):
    bundle, ctx = _bundle_ctx(fixture_prov)
    base = ctx.base
    base_payload = bundle[1]
    conflicting_aux_cases = (
        {
            "megatron.operator": base.actual_backend,
            "megatron.execution.operator": "torch.reference",
        },
        {
            "megatron.Operator": base.actual_backend,
            "MEGATRON.Execution.Operator": "torch.reference",
        },
        {"vime.operator": base.actual_backend, "vime.execution.operator": "torch.reference"},
        {
            "operator_readback.provenance.operator": base.actual_backend,
            "operator_readback.provenance.execution.operator": "torch.reference",
        },
    )
    for aux_extra in conflicting_aux_cases:
        for ordered in (aux_extra, dict(reversed(list(aux_extra.items())))):
            _four_path_reject_bundle(fixture_prov, bundle, ordered, q4.OPERATOR_POLICY_INVALID)
    for aux_extra in (
        {"megatron.execution.operator": "   "},
        {"vime.operator": "  "},
        {"operator_readback.provenance.execution.operator": "  "},
    ):
        _four_path_reject_bundle(fixture_prov, bundle, aux_extra, q4.OPERATOR_POLICY_INVALID)

    for extra, match in (
        (
            {"operator": base.actual_backend, "execution": {"operator": "torch.reference"}},
            "conflicting scalar actual backend",
        ),
        (
            {
                "Operator": base.actual_backend,
                "Execution": {"Operator": "torch.reference", "meta.note": 1},
            },
            "conflicting scalar actual backend",
        ),
        ({"execution": {"operator": "   "}}, "invalid scalar backend"),
        ({"execution": {"Operator": "", "meta.note": 1}}, "invalid scalar backend"),
    ):
        payload = {**base_payload, **extra}
        ctx.reject_both(payload, match=match)
        _raises_value_error(rb.extract_actual_backend, payload, role="gemm", match=match)

    for aux_extra in (
        {
            "megatron.operator": base.actual_backend,
            "megatron.execution.operator": base.actual_backend,
        },
        {"vime.operator": "vime.backend"},
    ):
        _review7_assert_four_path_accept(fixture_prov, _with_aux(base, aux_extra))
    matching_raw = {
        **base_payload,
        "operator": base.actual_backend,
        "execution": {"operator": base.actual_backend, "meta.note": 1},
    }
    for record in ctx.both(matching_raw):
        _review7_assert_four_path_accept(fixture_prov, record.entry)
    matching_aux = {
        "megatron.operator": base.actual_backend,
        "megatron.execution.operator": base.actual_backend,
    }
    for record in ctx.both(base_payload, auxiliary_evidence=matching_aux):
        _review7_assert_four_path_accept(fixture_prov, record.entry)


def test_review7_p1_3_descriptor_alias_consistency_before_hash_and_aux(
    fixture_catalog, fixture_prov
):
    bundle, ctx = _bundle_ctx(fixture_prov)
    base = ctx.base
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    qsa_payload = _qsa_source(qsa_base)
    qsa_ctx = _Ctx(
        fixture_prov,
        qsa_base,
        key=qsa_key,
        dk=_qsa_dispatch_kwargs(
            qsa_base, provenance_source="megatron", production_ready=True, reference_only=False
        ),
        rk=_qsa_readback_kwargs(qsa_base, production_ready=True, reference_only=False),
    )

    for extra in (
        {
            "execution": {
                "operator": {
                    "semantic_op": "attention",
                    "backend_id": "qwen4.qsa.attention",
                    "Backend_ID": "other.v1",
                }
            }
        },
        {
            "execution": {
                "operator": {
                    "semantic_op": "attention",
                    "backend_id": "qwen4.qsa.attention",
                    "Backend_ID": "other.v1",
                    "meta.note": 1,
                }
            }
        },
        {
            "execution": {
                "operator": {
                    "semantic_op": "attention",
                    "backend_id": "qwen4.qsa.attention",
                    "Backend_ID": "other.v1",
                    "meta": {"note": 1},
                }
            }
        },
        {"execution": {"operator": {"semantic_op": "attention", "semantic.op": "qsa_attention"}}},
        {
            "execution": {
                "operator": {
                    "semantic_op": "attention",
                    "semantic.op": "qsa_attention",
                    "meta.note": 1,
                }
            }
        },
        {"semantic_op": "attention", "semantic.op": "qsa_attention"},
        {
            "semantic_instance": {
                "backend_id": "qwen4.qsa.attention",
                "Backend_ID": "other.v1",
                "meta.note": 1,
            }
        },
        {
            "semantic_instance": {
                "semantic_op": "attention",
                "semantic.op": "qsa_attention",
                "meta.note": 1,
            }
        },
    ):
        qsa_ctx.reject_both({**qsa_payload, **extra}, match="conflicting")
    for meta in ({}, {"meta.note": 1}):
        qsa_ctx.reject_dispatch(
            {
                **qsa_payload,
                "execution": {
                    "operator": {
                        "semantic_op": "attention",
                        "backend_id": "qwen4.qsa.attention",
                        "Backend_ID": "other.v1",
                        **meta,
                    }
                },
            },
            match="conflicting backend_id",
        )

    for aux_extra in (
        {
            "vllm.execution.operator.semantic_op": "attention",
            "vllm.execution.operator.backend_id": "qwen4.qsa.attention",
            "vllm.execution.operator.Backend_ID": "other.v1",
        },
        {
            "vllm.execution.operator.semantic_op": "attention",
            "vllm.execution.operator.backend_id": "qwen4.qsa.attention",
            "vllm.execution.operator.Backend_ID": "other.v1",
            "vllm.execution.operator.meta.note": "1",
        },
        {
            "vllm.execution.operator.semantic_op": "attention",
            "vllm.execution.operator.semantic.op": "qsa_attention",
        },
        {"vllm.semantic_op": "attention", "vllm.semantic.op": "qsa_attention"},
        {
            "operator_readback.provenance.execution.operator.semantic_op": "attention",
            "operator_readback.provenance.execution.operator.backend_id": "qwen4.qsa.attention",
            "operator_readback.provenance.execution.operator.Backend_ID": "other.v1",
        },
        {
            "vllm.semantic_instance.semantic_op": "attention",
            "vllm.semantic_instance.semantic.op": "qsa_attention",
        },
    ):
        _four_path_reject_bundle(fixture_prov, bundle, aux_extra, q4.OPERATOR_POLICY_INVALID)

    for meta in ({}, {"meta.note": 1}):
        payload = {
            **bundle[1],
            "execution": {
                "operator": {
                    "semantic_op": "attention",
                    "backend_id": "qwen4.qsa.attention",
                    "Backend_ID": "qwen4.qsa.attention",
                    **meta,
                }
            },
        }
        for record in ctx.both(payload):
            _review7_assert_four_path_accept(fixture_prov, record.entry)
    good_entry = _with_aux(
        base,
        {
            "vllm.execution.operator.semantic_op": "attention",
            "vllm.execution.operator.backend_id": "qwen4.qsa.attention",
            "vllm.execution.operator.Backend_ID": "qwen4.qsa.attention",
            "vllm.execution.operator.meta.note": "1",
        },
    )
    _review7_assert_four_path_accept(fixture_prov, good_entry)

    qsa_consistent = {
        **qsa_payload,
        "execution": {
            "operator": {
                "semantic_op": "attention",
                "backend_id": "qwen4.qsa.attention",
                "Backend_ID": "qwen4.qsa.attention",
                "meta.note": 1,
            }
        },
    }
    for record in qsa_ctx.both(qsa_consistent):
        qsa_ctx.passed(record.entry)
        assert _strict(_serialized(fixture_prov, qsa_key, record.entry)).passed

    isolated = {
        **qsa_payload,
        "execution.operator.semantic_op": "attention",
        "semantic.execution.operator.backend_id": "qwen4.qsa.attention",
    }
    assert q4._detect_standard_attention(isolated)
    qsa_ctx.reject_both(isolated, match="standard-softmax")
    isolated_entry = _with_aux(
        base,
        {
            "vllm.execution.operator.semantic_op": "attention",
            "vllm.semantic.execution.operator.backend_id": "qwen4.qsa.attention",
        },
    )
    ctx.code(isolated_entry, q4.OPERATOR_DOMAIN_MISMATCH)


def test_review7_p2_oversized_integer_aux_evidence_fails_closed(fixture_catalog, fixture_prov):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    huge = "9" * 4400

    split_cases = (
        ("vllm.split_kv.actual_split_kv_count", q4.OPERATOR_SPLIT_MISMATCH),
        ("vllm.split_kv.requested_split_kv_size", q4.OPERATOR_SPLIT_MISMATCH),
        ("VLLM.Split_KV.Requested_Split_KV_Size", q4.OPERATOR_SPLIT_MISMATCH),
        ("foo.actual_split_kv_count", q4.OPERATOR_SPLIT_MISMATCH),
    )
    for aux_key, expected_code in split_cases:
        aux_extra = {aux_key: huge}
        _review7_assert_four_path_reject(
            fixture_prov,
            base,
            aux_extra,
            expected_code,
            base_payload=base_payload,
            dispatch_kwargs=dispatch_kwargs,
            readback_kwargs=readback_kwargs,
            make_readback=make_readback,
        )
        relative = (
            aux_key.split(".", 1)[1]
            if aux_key.split(".", 1)[0].lower() in {"vllm", "megatron", "vime", "registry"}
            else aux_key
        )
        raw_payload = {**base_payload, relative: huge}
        _raises_dispatch(raw_payload, dispatch_kwargs)
        _raises_readback(
            make_readback,
            {k: v for k, v in raw_payload.items() if k != "requested_backend"},
            readback_kwargs,
        )

    # Oversized digit strings in other aux integer surfaces also return issues
    # instead of raising Python's integer conversion error.
    for aux_key, expected_code in (
        ("vllm.execution.operator.tp_world_size", q4.TOPOLOGY_MEMBERSHIP),
        ("vllm.execution.operator.prefill_request_count", q4.OPERATOR_PHASE_MISMATCH),
        ("dispatch.pcp_cp_world_size", q4.OPERATOR_PHASE_MISMATCH),
    ):
        entry = _with_aux(base, {aux_key: huge})
        verdict = _review7_strict_entry(fixture_prov, entry)
        assert not verdict.passed
        assert expected_code in _codes(verdict), (aux_key, verdict.issues)
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, "gemm", entry).to_json()
        )
        _assert_code(serialized, expected_code)

    # Huge numeric boundary JSON also fails closed via the verdict path,
    # including values beyond the documented 64-digit bound.
    for malformed_boundaries in (
        f"[0,{huge}]",
        f"[[0,{huge}]]",
        f"[[0,{'9' * 65}]]",
        f"[0,{'9' * 65}]",
    ):
        _review7_assert_four_path_reject(
            fixture_prov,
            base,
            {"vllm.split_kv.actual_split_boundaries": malformed_boundaries},
            q4.OPERATOR_SPLIT_MISMATCH,
            base_payload=base_payload,
            dispatch_kwargs=dispatch_kwargs,
            readback_kwargs=readback_kwargs,
            make_readback=make_readback,
        )

    # Oversized serialized @layer keys and matching layer_scope must return
    # verdicts/errors rather than raising Python's int conversion limit.
    huge_key = "gemm@layer=" + huge
    try:
        huge_layer_verdict = _strict(_set_entry(fixture_prov, huge_key, base))
    except ValueError as exc:
        if "Exceeds the limit" in str(exc):
            raise AssertionError(f"serialized @layer leaked int limit: {exc}") from exc
        raise
    assert not huge_layer_verdict.passed
    assert q4.OPERATOR_LAYER_SCOPE in _codes(huge_layer_verdict)
    huge_layer_serialized = q4.Qwen4RuntimeProvenance.from_json(
        _set_entry(fixture_prov, huge_key, base).to_json()
    )
    _assert_code(huge_layer_serialized, q4.OPERATOR_LAYER_SCOPE)
    huge_layer_entry = replace(base, layer_scope="layer:" + huge)
    _raises_value_error(
        q4.aggregate_role_readbacks,
        "gemm",
        {huge_key: huge_layer_entry},
        observed_phases=("decode",),
        match="layer selector",
    )
    _raises_dispatch(
        base_payload,
        {**dispatch_kwargs, "layer_scope": "layer:" + huge},
        match="invalid layer_scope",
    )


@pytest.mark.parametrize(
    "label, expected_code, raw_variants, aux_variants, good_value",
    _SEMANTIC_EVIDENCE_CONVERGENCE_CASES,
    ids=[case[0] for case in _SEMANTIC_EVIDENCE_CONVERGENCE_CASES],
)
def test_review7_scalar_evidence_encoding_hash_and_order_convergence(
    fixture_catalog, fixture_prov, label, expected_code, raw_variants, aux_variants, good_value
):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    readback_payload = {k: v for k, v in base_payload.items() if k != "requested_backend"}

    for extra in raw_variants:
        for order in itertools.permutations(tuple(extra.items())):
            permuted = {**base_payload, **dict(order)}
            _raises_dispatch(permuted, dispatch_kwargs)
            _raises_readback(
                make_readback,
                {k: v for k, v in permuted.items() if k != "requested_backend"},
                readback_kwargs,
            )

    for aux_extra in aux_variants:
        order_signatures = set()
        for order in itertools.permutations(tuple(aux_extra.items())):
            ordered_aux = dict(order)
            entries = [_with_aux(base, {**ordered_aux})]
            for record in (
                _dispatch(base_payload, {**dispatch_kwargs, "auxiliary_evidence": ordered_aux}),
                _readback(
                    make_readback,
                    readback_payload,
                    {**readback_kwargs, "auxiliary_evidence": ordered_aux},
                ),
            ):
                entries.append(record.entry)
            for entry in entries:
                verdict = _review7_strict_entry(fixture_prov, entry)
                assert not verdict.passed, (label, ordered_aux)
                assert expected_code in _codes(verdict), (label, ordered_aux, verdict.issues)
                serialized = q4.Qwen4RuntimeProvenance.from_json(
                    _set_entry(fixture_prov, "gemm", entry).to_json()
                )
                _assert_code(serialized, expected_code)

                _raises_value_error(
                    q4.aggregate_role_readbacks,
                    "gemm",
                    {"gemm": entry},
                    observed_phases=("decode",),
                    match=expected_code,
                )
            base_verdict = _review7_strict_entry(fixture_prov, entries[0])
            order_signatures.add(
                tuple(sorted((issue.code, issue.path) for issue in base_verdict.issues))
            )
        assert len(order_signatures) == 1, (label, aux_extra, order_signatures)

    # Positive equivalents with every encoding remain accepted across all paths.
    good_raw_extras = []
    if good_value is not None:
        good_raw_extras.extend(
            (
                {"execution": {"operator": {"accumulator_dtype": good_value}}},
                {"Execution": {"Operator": {"Accumulator_DType": "FLOAT32"}}},
                {"semantic_instance": {"accumulator_dtype": good_value}},
                {"execution.operator.details.accumulator_dtype": "fp32"},
            )
        )
    elif label == "kernel_id_conflict":
        good_raw_extras.extend(
            (
                {"execution": {"operator": {"kernel_id": base.kernel_id}}},
                {"semantic_instance": {"kernel_id": base.kernel_id}},
                {"execution.operator.details.core_id": base.kernel_id},
                {"Execution": {"Operator": {"Kernel_ID": base.kernel_id}}},
            )
        )
    else:
        good_raw_extras.extend(
            (
                {"execution": {"operator": {"requested_backend": base.actual_backend}}},
                {"semantic_instance": {"requested_backend": base.actual_backend}},
                {"execution.operator.requested_backend": base.actual_backend},
            )
        )
    for extra in good_raw_extras:
        payload = {**base_payload, **extra}
        for record in (
            _dispatch(payload, dispatch_kwargs),
            _readback(
                make_readback,
                {k: v for k, v in payload.items() if k != "requested_backend"},
                readback_kwargs,
            ),
        ):
            _review7_assert_four_path_accept(fixture_prov, record.entry)

    if good_value is not None:
        good_aux = {"vllm.semantic_instance.accumulator_dtype": "FLOAT32"}
    elif label == "kernel_id_conflict":
        good_aux = {"vllm.semantic_instance.kernel_id": base.kernel_id}
    else:
        good_aux = {"vllm.semantic_instance.requested_backend": base.actual_backend}
    good_entry = _with_aux(base, {**good_aux})
    _review7_assert_four_path_accept(fixture_prov, good_entry)


def test_review9_p1_raw_non_string_descriptor_values_conflict_pre_hash(
    fixture_catalog, fixture_prov
):
    class Op(Enum):
        MATMUL = "matmul"
        ATTENTION = "attention"
        LINEAR = "linear"

    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    qsa_payload = _qsa_source(qsa_base)
    required_aux = _qsa_aux("qsa.attention.decode", include_generated=False)
    qsa_ctx = _qsa_ctx(fixture_prov, base=qsa_base)

    def qsa_adapters(raw_extra, caller_aux):
        payload = {**qsa_payload, **raw_extra}
        aux = {**required_aux, **caller_aux}
        return (
            lambda: qsa_ctx.dispatch(payload, auxiliary_evidence=aux),
            lambda: qsa_ctx.readback(payload, auxiliary_evidence=aux),
        )

    qsa_caller_aux = {
        "megatron.execution.operator.Backend_ID": "qwen4.qsa.attention",
        "megatron.execution.operator.semantic.op": "attention",
    }
    qsa_conflict_values = (Op.MATMUL, 1)
    for value in qsa_conflict_values:
        for meta in (False, True):
            meta_fields = {"meta.note": 1} if meta else {}
            for raw_extra in (
                {"execution": {"operator": {"semantic_op": value, **meta_fields}}},
                {"execution": {"operator": {"semantic.op": value, **meta_fields}}},
                {
                    "execution.operator.semantic_op": value,
                    **({"execution.operator.meta.note": 1} if meta else {}),
                },
            ):
                for adapter in qsa_adapters(raw_extra, qsa_caller_aux):
                    _raises_value_error(adapter, match="conflicting semantic_op aliases")

    for aux_value in (Op.MATMUL, 1):
        for meta in (False, True):
            raw_descriptor = {"semantic_op": "attention", "backend_id": "qwen4.qsa.attention"}
            if meta:
                raw_descriptor["meta.note"] = 1
            caller_aux = {
                "megatron.execution.operator.Backend_ID": "qwen4.qsa.attention",
                "megatron.execution.operator.semantic.op": aux_value,
            }
            for adapter in qsa_adapters({"execution": {"operator": raw_descriptor}}, caller_aux):
                _raises_value_error(adapter, match="conflicting semantic_op aliases")

    for unsupported in (object(), {"nested": 1}, [1]):
        for meta in (False, True):
            raw_descriptor = {"semantic_op": unsupported}
            if meta:
                raw_descriptor["meta.note"] = 1
            for adapter in qsa_adapters(
                {"execution": {"operator": raw_descriptor}}, qsa_caller_aux
            ):
                _raises_value_error(adapter, match="unsupported .*value type")

    class StandardAttentionValue(Enum):
        INTERFACE = "vllm.attention.forward"
        LAYOUT = "vllm_paged_kv"
        BACKEND = "flashinfer"
        IDENTITY = "rlkernel.attention.reference.v1"

    standard_indicator_extras = (
        {"execution": {"operator": {"interface": StandardAttentionValue.INTERFACE}}},
        {
            "execution": {
                "operator": {"interface": StandardAttentionValue.INTERFACE, "meta.note": 1}
            }
        },
        {"semantic_instance": {"interface": StandardAttentionValue.INTERFACE}},
        {
            "execution": {
                "operator": {"framework.layout": StandardAttentionValue.LAYOUT, "meta.note": 1}
            }
        },
        {"execution": {"operator": {"attention.backend": StandardAttentionValue.BACKEND}}},
        {"execution": {"operator": {"identity": StandardAttentionValue.IDENTITY, "meta.note": 1}}},
        {"execution": {"operator": {"interface": "vllm.attention.forward", "meta.note": 1}}},
        {"semantic_instance": {"interface": "vllm.attention.forward"}},
    )
    for raw_extra in standard_indicator_extras:
        for adapter in qsa_adapters(raw_extra, qsa_caller_aux):
            _raises_value_error(adapter, match="standard-softmax")

    for semantic_op in (Op.ATTENTION, "attention"):
        for meta in (False, True):
            raw_descriptor = {"semantic_op": semantic_op, "backend_id": "qwen4.qsa.attention"}
            if meta:
                raw_descriptor["meta.note"] = 1
            for adapter in qsa_adapters(
                {"execution": {"operator": raw_descriptor}}, qsa_caller_aux
            ):
                record = adapter()
                qsa_ctx.passed(record.entry)
                assert _strict(_serialized(fixture_prov, qsa_key, record.entry)).passed

    bundle, ctx = _bundle_ctx(fixture_prov)
    base_payload = bundle[1]

    def gemm_adapters(raw_extra, caller_aux):
        payload = {**base_payload, **raw_extra}
        return (
            lambda: ctx.dispatch(payload, auxiliary_evidence=caller_aux),
            lambda: ctx.readback(payload, auxiliary_evidence=caller_aux),
        )

    gemm_caller_aux = {"megatron.execution.operator.semantic.op": "linear"}
    for value in qsa_conflict_values:
        for meta in (False, True):
            meta_fields = {"meta.note": 1} if meta else {}
            for raw_extra in (
                {"execution": {"operator": {"semantic_op": value, **meta_fields}}},
                {"execution": {"operator": {"semantic.op": value, **meta_fields}}},
            ):
                for adapter in gemm_adapters(raw_extra, gemm_caller_aux):
                    _raises_value_error(adapter, match="conflicting semantic_op aliases")

    for raw_value, aux_value in ((Op.LINEAR, "linear"), (1, "1"), ("linear", "linear")):
        for meta in (False, True):
            raw_descriptor = {"semantic_op": raw_value}
            if meta:
                raw_descriptor["meta.note"] = 1
            caller_aux = {"megatron.execution.operator.semantic.op": aux_value}
            for adapter in gemm_adapters({"execution": {"operator": raw_descriptor}}, caller_aux):
                _review7_assert_four_path_accept(fixture_prov, adapter().entry)


def test_review10_aux_scalar_backend_reference_placeholder_and_slot_matrix(
    fixture_catalog, fixture_prov
):
    base = fixture_prov.operators["gemm"]
    for aux_key in (
        "operator",
        "execution.operator",
        "megatron.operator",
        "vime.execution.operator",
        "registry.operator",
        "vllm.execution.operator",
        "operator_readback.provenance.operator",
        "operator_readback.provenance.execution.operator",
    ):
        _review7_assert_four_path_reject(
            fixture_prov, base, {aux_key: "torch.reference"}, q4.OPERATOR_REFERENCE_ONLY
        )
        _review7_assert_four_path_reject(
            fixture_prov, base, {aux_key: "unknown"}, q4.OPERATOR_PLACEHOLDER
        )
        _review7_assert_four_path_reject(
            fixture_prov, base, {aux_key: "   "}, q4.OPERATOR_POLICY_INVALID
        )

    for aux_extra in (
        {"megatron.operator": "other.v1", "megatron.operator.actual_backend": base.actual_backend},
        {
            "vime.execution.operator": "other.v1",
            "vime.execution.operator.actual_backend": base.actual_backend,
        },
        {"operator": "other.v1", "operator.actual_backend": base.actual_backend},
    ):
        _review7_assert_four_path_reject(fixture_prov, base, aux_extra, q4.OPERATOR_POLICY_MISMATCH)

    for aux_extra in (
        {
            "megatron.operator": base.actual_backend,
            "megatron.operator.actual_backend": base.actual_backend,
        },
        {
            "vime.execution.operator": base.actual_backend,
            "vime.execution.operator.actual_backend": base.actual_backend,
        },
        {"vime.operator": "vime.backend"},
    ):
        entry = _with_aux(base, {**aux_extra})
        _review7_assert_four_path_accept(fixture_prov, entry)


def test_review10_aux_fallback_policy_whitelist_and_false_like(fixture_catalog, fixture_prov):
    base = fixture_prov.operators["gemm"]
    policy_true = ("true", "1", "yes", "error", "strict", "forbid")
    false_like = (
        "false",
        "0",
        "no",
        "off",
        "none",
        "null",
        "nil",
        "n/a",
        "na",
        "disabled",
        "disable",
        "unused",
        "not_used",
        "never",
        "not_applicable",
        "[]",
        "{}",
    )
    for key in sorted(rb.FALLBACK_POLICY_KEYS):
        for value in (*policy_true, *false_like):
            entry = _with_aux(base, {key: value})
            verdict = _strict(_set_entry(fixture_prov, "gemm", entry))
            assert q4.OPERATOR_FALLBACK not in _codes(verdict), (key, value, verdict.issues)
            assert verdict.passed, (key, value, verdict.issues)
    for key in (
        "fallback",
        "fallback_used",
        "used_fallback",
        "backend_fallback",
        "fallback_occurred",
    ):
        for value in policy_true:
            entry = _with_aux(base, {key: value})
            _assert_entry_code(fixture_prov, "gemm", entry, q4.OPERATOR_FALLBACK)

        for value in false_like:
            entry = _with_aux(base, {key: value})
            verdict = _strict(_set_entry(fixture_prov, "gemm", entry))
            assert q4.OPERATOR_FALLBACK not in _codes(verdict), (key, value, verdict.issues)
            assert verdict.passed, (key, value, verdict.issues)
    sentinel_entry = _with_aux(base, {"x": "used_fallback"})
    _assert_code(_set_entry(fixture_prov, "gemm", sentinel_entry), q4.OPERATOR_FALLBACK)

    _, base_payload, dispatch_kwargs, _, _ = _review5_gemm_bundle(fixture_prov)
    policy_payload = {
        **base_payload,
        "allow_fallback": True,
        "fallback_policy": "error",
        "no_fallback": "enabled",
    }
    record = _dispatch(policy_payload, dispatch_kwargs)
    assert record.entry.fallback is False
    verdict = _strict(_set_entry(fixture_prov, "gemm", record.entry))
    assert verdict.passed, verdict.issues
    _raises_dispatch(
        {**base_payload, "fallback_policy": {"fallback": True}}, dispatch_kwargs, match="fallback"
    )


def test_review10_route_target_closed_allowlist(fixture_catalog, fixture_prov):
    base = fixture_prov.operators["gemm"]
    metrics_entry = _with_aux(base, {"metrics.target": "rollout"})
    verdict = _strict(_set_entry(fixture_prov, "gemm", metrics_entry))
    assert verdict.passed, verdict.issues
    for key in (
        "semantic.target",
        "dispatch.target",
        "operator_readback.target",
        "vime.provider.target",
        "vime.linear_logp.target",
        "megatron.provider.target",
        "operator_readback.provenance.linear_logp.target",
        "vime.execution.provider_target",
        "semantic_instance.target",
    ):
        entry = _with_aux(base, {key: "rollout"})
        _assert_entry_code(fixture_prov, "gemm", entry, q4.OPERATOR_ROUTE_MISMATCH)


@pytest.mark.parametrize(
    ("dotted_key", "raw_value"),
    _MALFORMED_SUFFIX_CASES,
    ids=[key for key, _ in _MALFORMED_SUFFIX_CASES],
)
def test_review7_p1_1_malformed_suffix_cases(dotted_key, raw_value, fixture_prov):
    bundle, ctx = _bundle_ctx(fixture_prov)
    base_payload = bundle[1]
    value = _resolve_case_value(ctx.base, raw_value)
    for raw_payload in (
        {**base_payload, dotted_key: value},
        {**base_payload, **_review7_nested_mapping(dotted_key, value)},
    ):
        ctx.reject_both(raw_payload)
    for prefix in ("vllm.", "operator_readback.provenance."):
        _four_path_reject_bundle(
            fixture_prov, bundle, {f"{prefix}{dotted_key}": value}, q4.OPERATOR_POLICY_INVALID
        )
