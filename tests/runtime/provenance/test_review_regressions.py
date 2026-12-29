# SPDX-License-Identifier: Apache-2.0
"""Qwen4 runtime provenance tests: test_review_regressions."""

from __future__ import annotations

import itertools
import json
from dataclasses import replace

import pytest

from rl_engine.runtime.provenance import qwen4 as q4
from rl_engine.runtime.provenance import readback as rb
from rl_engine.runtime.provenance.qwen4 import common as q4_common

from ._helpers import (
    _OMIT,
    _assert_code,
    _bind_make_readback,
    _codes,
    _Ctx,
    _disabled_split,
    _dispatch,
    _dispatch_kwargs,
    _entry,
    _kv_split_policy,
    _make_readback,
    _qsa_aux,
    _qsa_dispatch_kwargs,
    _qsa_readback_kwargs,
    _qsa_source,
    _raises_dispatch,
    _raises_readback,
    _raises_value_error,
    _readback,
    _readback_kwargs,
    _readback_payload,
    _ready_ctx,
    _registry_payload,
    _replace_aux,
    _resign,
    _review5_gemm_bundle,
    _review7_assert_four_path_accept,
    _review7_assert_four_path_reject,
    _review7_strict_entry,
    _set_entry,
    _source_payload,
    _split_plan,
    _strict,
    _with_aux,
)

_ROUND1_TOPOLOGY_ALIAS_CASES = (
    ("vime.token_row_ownership.world_size", "4"),
    ("vime.token_row_ownership.rank", "3"),
    ("vime.execution.world_size", "4"),
    ("vime.execution.tensor_parallel_size", "4"),
    ("vime.execution.context_parallel_size", "2"),
)

_ROUND2_CORE_BACKEND_CASES = (
    (
        "vllm.execution.operator.core_actual_backends",
        '["torch.reference"]',
        q4.OPERATOR_REFERENCE_ONLY,
    ),
    (
        "vllm.execution.operator.core_actual_backends",
        '["core.a.v1","core.b.v1"]',
        q4.OPERATOR_POLICY_MISMATCH,
    ),
    ("vime.core.actual_backend", "torch.reference", q4.OPERATOR_REFERENCE_ONLY),
    ("megatron.provider.actual_backend", "torch.reference", q4.OPERATOR_REFERENCE_ONLY),
    ("result.actual_backend", "torch.reference", q4.OPERATOR_REFERENCE_ONLY),
    ("operator_readback.backend_id", "torch.reference", q4.OPERATOR_REFERENCE_ONLY),
)


def _gemm_ctx(fixture_prov):
    base = fixture_prov.operators["gemm"]
    return base, _Ctx(
        fixture_prov,
        base,
        dk=_dispatch_kwargs(base, production_ready=True, reference_only=False),
        rk=_readback_kwargs(base, production_ready=True, reference_only=False),
    )


def _agg_raise(entries, role, match=None, phases=("decode",)):
    _raises_value_error(
        q4.aggregate_role_readbacks, role, entries, observed_phases=phases, match=match
    )


def test_review39_round1_counterexamples(monkeypatch, fixture_catalog, fixture_prov):
    base = fixture_prov.operators["gemm"]
    ctx = _Ctx(fixture_prov, base)
    ctx.passed(
        _with_aux(
            base, {"vime.execution.entropy.backend_id": "rlkernel.strict-lse-metric-entropy.v1"}
        )
    )
    ctx.passed(_with_aux(base, {"vllm.requested_split_kv_policy": "disabled"}))

    qsa_role = "qsa.attention.decode"
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    disabled_plan = _split_plan(disabled=True)
    flash_payload = _qsa_source(
        qsa_base,
        split_kv_policy="disabled",
        requested_split_kv_policy="disabled",
        requested_split_kv_size=None,
        actual_split_kv_plans=[disabled_plan.to_dict()],
        batch_invariant_required=True,
        batch_invariant_claim="strict_runtime_verified",
    )
    flash_kwargs = {
        **_dispatch_kwargs(
            qsa_base,
            split_policy=_OMIT,
            role=qsa_role,
            layer_scope="qsa_layers",
            phase_scope="phase:decode",
            provenance_source="registry",
            readback_domain="qwen4_qsa",
            source_producer="qwen4_qsa_runtime",
            auxiliary_evidence=_qsa_aux(qsa_role, include_generated=False),
        ),
        "split_policy": _disabled_split(),
    }
    ctx.passed(_dispatch(flash_payload, flash_kwargs).entry, key=qsa_key)

    active_plan = _split_plan(active=True)
    active_split = _kv_split_policy()
    active_payload = _qsa_source(qsa_base)
    no_boundaries = active_plan.to_dict()
    no_boundaries.pop("actual_split_boundaries")
    _raises_dispatch(
        {**active_payload, "split_kv": no_boundaries},
        {**flash_kwargs, "split_policy": active_split},
    )
    active_flat = rb.flatten_provenance({"split_kv": active_plan.to_dict()}, source="registry")
    active_flat.pop("registry.split_kv.actual_split_boundaries_sha256", None)
    serialized_aux = {**qsa_base.auxiliary_evidence, **active_flat}
    ctx.code(
        replace(qsa_base, split_policy=active_split, auxiliary_evidence=serialized_aux),
        q4.OPERATOR_SPLIT_MISMATCH,
        key=qsa_key,
    )

    att = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        callsite_scope="callsite:attention",
        requested_backend="rl_kernel",
        auxiliary_evidence={"operator_readback.implementation": "rl_kernel"},
        catalog=fixture_catalog,
    )
    moe = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        callsite_scope="callsite:moe",
        requested_backend="rl_kernel",
        auxiliary_evidence={},
        catalog=fixture_catalog,
    )
    entries = {
        "hc.combine_norm@phase=decode@callsite=attention": att,
        "hc.combine_norm@phase=decode@callsite=moe": moe,
    }
    operators = dict(fixture_prov.operators)
    operators.pop("hc.combine_norm")
    operators.update(entries)
    _assert_code(_resign(fixture_prov, operators=operators), q4.OPERATOR_POLICY_MISMATCH)
    _agg_raise(entries, "hc.combine_norm")

    ctx.passed(_with_aux(base, {"vime.request.tensor_parallel_size": "4"}))


def test_review39_round2_counterexamples(monkeypatch, fixture_catalog, fixture_prov):
    base, ctx = _gemm_ctx(fixture_prov)
    ctx.dk["phase_scope"] = "phase:decode"

    def packed_payload(sequence_operator, *, outer_tp=1):
        return _source_payload(
            base,
            execution={
                "actual_backend": base.actual_backend,
                "attention_phase": "decode",
                "tp_world_size": outer_tp,
                "sequences": [{"operator": sequence_operator}],
            },
        )

    for sequence_operator in (
        {"actual_backend": base.actual_backend, "attention_phase": "prefill"},
        {"actual_backend": base.actual_backend, "attention_mode": "mixed"},
        {"actual_backend": base.actual_backend, "core_actual_backends": ["torch.reference"]},
        {"actual_backend": base.actual_backend, "tp_world_size": 4, "tp_rank": 1},
    ):
        ctx.reject_dispatch(packed_payload(sequence_operator))
    record = ctx.dispatch(
        packed_payload(
            {"actual_backend": base.actual_backend, "attention_phase": "decode", "tp_rank": 1}
        )
    )
    assert record.entry.auxiliary_evidence["megatron.execution.sequences_operator.tp_rank"] == "1"
    operators = dict(fixture_prov.operators)
    operators.pop("gemm")
    operators["gemm@phase=decode"] = record.entry
    _assert_code(_resign(fixture_prov, operators=operators), q4.TOPOLOGY_MEMBERSHIP)

    _raises_readback(
        lambda prov: _make_readback(prov, backend_id="torch.reference"),
        _readback_payload(base, execution={"actual_backend": base.actual_backend}),
        ctx.rk,
    )

    ctx.passed(
        _with_aux(
            base,
            {
                "vime.request.mode": "rollout_logprob",
                "vime.contract.split_kv.mode": "fixed",
                "operator_readback.provenance.split_kv.mode": "disabled",
            },
        )
    )
    spec_record = ctx.readback(
        _readback_payload(
            base,
            execution={"actual_backend": base.actual_backend},
            split_kv={"mode": "disabled", "fixed_split_size": None, "strict_consistency": True},
        ),
        phase_scope="all",
    )
    ctx.passed(spec_record.entry)
    for aux_key, aux_value in (
        ("operator_readback.provenance.world_size", "4"),
        ("operator_readback.provenance.rank", "3"),
    ):
        ctx.aux_code({aux_key: aux_value}, q4.TOPOLOGY_MEMBERSHIP)

    active_plan = _split_plan(active=True)
    active_split = _kv_split_policy()
    monkeypatch.setattr(
        q4_common,
        "QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS",
        {"cuda": ("rlkernel.qwen4.split.qsa.v1",), "rocm": ()},
    )
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    summary_payload = _qsa_source(
        qsa_base,
        requested_split_kv_policy="fixed",
        requested_split_kv_size=2,
        actual_split_kv_policy="fixed",
        actual_split_kv_plans=[active_plan.to_dict()],
    )
    summary_record = _dispatch(
        summary_payload, _qsa_dispatch_kwargs(qsa_base, split_policy=active_split)
    )
    ctx.passed(summary_record.entry, key=qsa_key)


def test_review39_round3_counterexamples(monkeypatch, fixture_catalog, fixture_prov):
    base, ctx = _gemm_ctx(fixture_prov)
    active_plan = _split_plan(active=True)
    disabled_plan = _split_plan(disabled=True)

    nested_split_payload = _registry_payload(
        base, **disabled_plan.to_dict(), actual_split_kv_plans=[{"split_kv": active_plan.to_dict()}]
    )
    ctx.reject_dispatch(nested_split_payload, match="split")
    ctx.reject_readback(
        _readback_payload(
            base,
            **disabled_plan.to_dict(),
            actual_split_kv_plans=[{"split_kv": active_plan.to_dict()}],
        ),
        match="split",
    )

    capability_reference_payload = _registry_payload(base, implementation_kind="reference")
    ctx.reject_dispatch(capability_reference_payload, match="capability")
    reference_readback = _readback_payload(
        base, capability={"backend_id": base.actual_backend, "implementation_kind": "reference"}
    )
    ctx.reject_readback(reference_readback, match="capability")
    reference_record = ctx.readback(reference_readback, production_ready=None, reference_only=None)
    assert reference_record.entry.production_ready is False
    assert reference_record.entry.reference_only is True

    deep_backend_payload = _registry_payload(
        base, execution={"operator": {"core": {"actual_backend": "torch.reference"}}}
    )
    ctx.reject_dispatch(deep_backend_payload, match="reference")
    ctx.reject_readback(
        _readback_payload(
            base, execution={"operator": {"core": {"actual_backend": "torch.reference"}}}
        ),
        match="reference",
    )
    deep_ok_record = ctx.dispatch(
        _registry_payload(
            base,
            execution={"operator": {"core": {"actual_backend": base.actual_backend, "rows": 8}}},
        )
    )
    ctx.passed(deep_ok_record.entry)
    ctx.aux_code({"vllm.capability.implementation_kind": "reference"}, q4.OPERATOR_REFERENCE_ONLY)

    phase_execution = {
        "actual_backend": base.actual_backend,
        "attention_phase": "decode",
        "sequences": [
            {
                "operator": {
                    "actual_backend": base.actual_backend,
                    "captured_attention_phases": [phase],
                }
            }
            for phase in ("decode", "prefill")
        ],
    }
    phase_payload = _source_payload(base, attention_phase="decode", execution=phase_execution)
    phase_kwargs = {"phase_scope": "phase:decode"}
    ctx.reject_dispatch(phase_payload, match="captured_attention_phases", **phase_kwargs)
    ctx.reject_readback(
        _readback_payload(base, attention_phase="decode", execution=phase_execution),
        match="captured_attention_phases",
        **phase_kwargs,
    )
    good_phase_record = ctx.dispatch(
        {
            **phase_payload,
            "execution": {
                **phase_execution,
                "sequences": [
                    {
                        "operator": {
                            "actual_backend": base.actual_backend,
                            "captured_attention_phases": ["decode"],
                        }
                    }
                ]
                * 2,
            },
        },
        **phase_kwargs,
    )
    assert good_phase_record.operator_key == "gemm@phase=decode"

    split_mode_entry = _entry(
        "gemm",
        phase_scope="all",
        auxiliary_evidence={"split.mode": "fixed"},
        catalog=fixture_catalog,
    )
    ctx.code(split_mode_entry, q4.OPERATOR_SPLIT_MISMATCH)
    split_entries = {
        f"gemm@layer={layer_id}@phase=decode": _entry(
            "gemm",
            layer_scope=f"layer:{layer_id}",
            phase_scope="phase:decode",
            auxiliary_evidence={"split.mode": "fixed"} if layer_id == 0 else {},
            catalog=fixture_catalog,
        )
        for layer_id in q4.ALL_LAYER_IDS
    }
    _agg_raise(split_entries, "gemm", match="split")

    deep_topology_payload = _source_payload(
        base, execution={"operator": {"core": {"tp_world_size": 4}}}
    )
    for record, key in (
        (ctx.dispatch(deep_topology_payload), "megatron.execution.operator.core.tp_world_size"),
        (
            ctx.readback(
                _readback_payload(base, execution={"operator": {"core": {"tp_world_size": 4}}})
            ),
            "operator_readback.provenance.execution.operator.core.tp_world_size",
        ),
    ):
        assert record.operator_key == "gemm"
        assert record.entry.auxiliary_evidence[key] == "4"
        ctx.code(record.entry, q4.TOPOLOGY_MEMBERSHIP)
    ctx.reject_dispatch(
        {
            **deep_topology_payload,
            "execution": {"tp_world_size": 1, "operator": {"core": {"tp_world_size": 4}}},
        },
        match="topology",
    )
    ctx.reject_dispatch(
        {**deep_topology_payload, "execution": {"operator": {"core": {"tp_world_size": "4"}}}},
        match="integer",
    )
    requested_topology_payload = {
        **deep_topology_payload,
        "execution": {"operator": {"core": {"request": {"tp_world_size": 4}}}},
    }
    requested_record = ctx.dispatch(requested_topology_payload)
    assert not any(
        key.endswith(".tp_world_size") for key in requested_record.entry.auxiliary_evidence
    )
    ctx.passed(requested_record.entry)

    packed_execution = {
        "actual_backend": base.actual_backend,
        "attention_phase": "decode",
        "tp_world_size": 1,
        "sequences": [
            {
                "operator": {
                    "actual_backend": base.actual_backend,
                    "attention_phase": "decode",
                    "tp_world_size": 1,
                    "tp_rank": 0,
                }
            }
        ],
    }
    packed_record = ctx.dispatch(
        _source_payload(base, execution=packed_execution), phase_scope="phase:decode"
    )
    assert packed_record.operator_key == q4._derive_operator_key(
        "gemm", "all_layers", "phase:decode", "all"
    )
    assert packed_record.operator_key == "gemm@phase=decode"
    assert (
        packed_record.entry.auxiliary_evidence["megatron.execution.sequences_operator.tp_rank"]
        == "0"
    )
    operators = dict(fixture_prov.operators)
    operators.pop("gemm")
    operators[packed_record.operator_key] = packed_record.entry
    ctx.passed_prov(_resign(fixture_prov, operators=operators))
    packed_readback = ctx.readback(
        _readback_payload(base, execution=packed_execution), phase_scope="phase:decode"
    )
    assert packed_readback.operator_key == "gemm@phase=decode"
    assert (
        packed_readback.entry.auxiliary_evidence[
            "operator_readback.provenance.execution.sequences_operator.tp_rank"
        ]
        == "0"
    )
    operators = dict(fixture_prov.operators)
    operators.pop("gemm")
    operators[packed_readback.operator_key] = packed_readback.entry
    ctx.passed_prov(_resign(fixture_prov, operators=operators))

    cuda_identity = fixture_catalog["gemm"][0]
    rocm_identity = replace(
        cuda_identity, platforms=frozenset({"rocm"}), required_aux={"rocm.only.evidence": "rocm-v1"}
    )
    custom_catalog = dict(fixture_catalog)
    custom_catalog["gemm"] = (cuda_identity, rocm_identity)
    monkeypatch.setattr(q4_common, "QWEN4_QUALIFIED_OPERATOR_IDS", custom_catalog)
    ctx.passed_prov(fixture_prov)
    aggregate_entries = {
        f"gemm@layer={layer_id}@phase=decode": _entry(
            "gemm",
            layer_scope=f"layer:{layer_id}",
            phase_scope="phase:decode",
            catalog=custom_catalog,
        )
        for layer_id in q4.ALL_LAYER_IDS
    }
    aggregated = q4.aggregate_role_readbacks("gemm", aggregate_entries, observed_phases=("decode",))
    assert aggregated.actual_backend == cuda_identity.actual_backend
    assert "rocm.only.evidence" not in aggregated.auxiliary_evidence
    cuda_required = replace(cuda_identity, required_aux={"cuda.only.evidence": "cuda-v1"})
    custom_catalog_missing = dict(fixture_catalog)
    custom_catalog_missing["gemm"] = (cuda_required, rocm_identity)
    monkeypatch.setattr(q4_common, "QWEN4_QUALIFIED_OPERATOR_IDS", custom_catalog_missing)
    missing_entries = {
        f"gemm@layer={layer_id}@phase=decode": _entry(
            "gemm",
            layer_scope=f"layer:{layer_id}",
            phase_scope="phase:decode",
            auxiliary_evidence={},
            catalog=custom_catalog_missing,
        )
        for layer_id in q4.ALL_LAYER_IDS
    }
    _agg_raise(missing_entries, "gemm", match="identity")


def test_review39_round3_reviewer_followups(fixture_catalog, fixture_prov):
    base, ctx = _gemm_ctx(fixture_prov)

    for topo_key in ("TP_WORLD_SIZE", "Tp_Rank"):
        value = 4 if "SIZE" in topo_key.upper() else 1
        record = ctx.dispatch(
            _source_payload(base, execution={"operator": {"core": {topo_key: value}}})
        )
        assert record.entry.auxiliary_evidence[
            f"megatron.execution.operator.core.{topo_key}"
        ] == str(value)
        ctx.code(record.entry, q4.TOPOLOGY_MEMBERSHIP)
        readback_record = ctx.readback(
            _readback_payload(base, execution={"operator": {"core": {topo_key: value}}})
        )
        assert readback_record.entry.auxiliary_evidence[
            f"operator_readback.provenance.execution.operator.core.{topo_key}"
        ] == str(value)
        ctx.code(readback_record.entry, q4.TOPOLOGY_MEMBERSHIP)

    for sequence in (
        {"tp_world_size": 4, "operator": {"actual_backend": base.actual_backend}},
        {"operator": {"actual_backend": base.actual_backend}, "meta": {"tp_world_size": 4}},
    ):
        ctx.code(
            ctx.dispatch(_source_payload(base, execution={"sequences": [sequence]})).entry,
            q4.TOPOLOGY_MEMBERSHIP,
        )
        ctx.code(
            ctx.readback(_readback_payload(base, execution={"sequences": [sequence]})).entry,
            q4.TOPOLOGY_MEMBERSHIP,
        )
    ctx.reject_dispatch(
        _source_payload(
            base,
            execution={
                "tp_world_size": 1,
                "sequences": [
                    {"tp_world_size": 4, "operator": {"actual_backend": base.actual_backend}}
                ],
            },
        ),
        match="topology",
    )

    nested_capability = {
        "implementation_kind": "production",
        "sub": {"implementation_kind": "reference"},
    }
    ctx.reject_dispatch(_source_payload(base, capability=nested_capability), match="capability")
    ctx.reject_readback(_readback_payload(base, capability=nested_capability), match="capability")
    ctx.reject_dispatch(
        _source_payload(
            base, execution={"operator": {"capability": {"implementation_kind": "reference"}}}
        ),
        match="capability",
    )
    ctx.reject_readback(
        _readback_payload(base, execution={"capability": {"implementation_kind": "reference"}}),
        match="capability",
    )
    ctx.reject_dispatch(_source_payload(base, capability="production"), match="capability")
    ctx.aux_code(
        {"vllm.capability.sub.implementation_kind": "reference"}, q4.OPERATOR_REFERENCE_ONLY
    )

    for semantic_descriptor in (
        {"actual_backend": "torch.reference"},
        {"backend_id": "torch.reference"},
    ):
        ctx.reject_dispatch(
            _source_payload(base, semantic_instance=semantic_descriptor), match="reference"
        )
        ctx.reject_readback(
            _readback_payload(base, semantic_instance=semantic_descriptor), match="reference"
        )
    ctx.aux_code(
        {"vime.semantic_instance.backend_id": "torch.reference"}, q4.OPERATOR_REFERENCE_ONLY
    )

    deep_phase_execution = {
        "actual_backend": base.actual_backend,
        "attention_phase": "decode",
        "operator": {"core": {"captured_attention_phases": ["prefill"]}},
    }
    phase_kwargs = {"phase_scope": "phase:decode"}
    ctx.reject_dispatch(
        _source_payload(base, attention_phase="decode", execution=deep_phase_execution),
        match="captured_attention_phases",
        **phase_kwargs,
    )
    ctx.reject_readback(
        _readback_payload(base, attention_phase="decode", execution=deep_phase_execution),
        match="captured_attention_phases",
        **phase_kwargs,
    )
    ctx.reject_dispatch(
        _source_payload(
            base,
            attention_phase="decode",
            execution={
                "actual_backend": base.actual_backend,
                "attention_phase": "decode",
                "sequences": [
                    {
                        "operator": {
                            "actual_backend": base.actual_backend,
                            "attention_phase": "decode",
                            "core": {"captured_attention_phases": ["prefill"]},
                        }
                    }
                ],
            },
        ),
        match="captured_attention_phases",
        **phase_kwargs,
    )
    ragged_record = ctx.dispatch(
        _source_payload(
            base,
            attention_phase="decode",
            execution={
                "actual_backend": base.actual_backend,
                "attention_phase": "decode",
                "sequences": [
                    {
                        "mode": "ragged",
                        "operator": {
                            "actual_backend": base.actual_backend,
                            "attention_phase": "decode",
                        },
                    }
                ],
            },
        ),
        **phase_kwargs,
    )
    assert ragged_record.operator_key == "gemm@phase=decode"

    for deep_execution in (
        {"operator": {"core": {"sequences": [{"captured_attention_phases": ["prefill"]}]}}},
        {"operator.core.captured_attention_phases": ["prefill"]},
    ):
        execution = {
            "actual_backend": base.actual_backend,
            "attention_phase": "decode",
            **deep_execution,
        }
        ctx.reject_dispatch(
            _source_payload(base, attention_phase="decode", execution=execution),
            match="captured_attention_phases",
            **phase_kwargs,
        )
        ctx.reject_readback(
            _readback_payload(base, attention_phase="decode", execution=execution),
            match="captured_attention_phases",
            **phase_kwargs,
        )
    operators = dict(fixture_prov.operators)
    operators.pop("gemm")
    operators["gemm@phase=decode"] = replace(
        base,
        phase_scope="phase:decode",
        auxiliary_evidence={
            **base.auxiliary_evidence,
            "vime.execution.operator.core.captured_attention_phases": '["prefill"]',
        },
    )
    _assert_code(_resign(fixture_prov, operators=operators), q4.OPERATOR_PHASE_MISMATCH)

    dotted_split_fields = {
        "split_kv.requested_split_kv_policy": "fixed",
        "split_kv.requested_split_kv_size": 2,
        "split_kv.actual_split_kv_policy": "fixed",
        "split_kv.actual_split_kv_size": 2,
        "split_kv.actual_split_kv_count": 2,
        "split_kv.actual_split_boundaries": [[0, 2], [2, 4]],
        "split_kv.split_kv_merge_order": "global_block_index",
        "split_kv.split_kv_downcast_at": "final_write",
        "split_kv.split_kv_backend": "rlkernel.qwen4.split.qsa.v1",
        "split_kv.split_kv_plan_source": "contract_exact",
        "split_kv.split_kv_fallback": False,
    }
    ctx.reject_dispatch(_source_payload(base, **dotted_split_fields), match="split")
    ctx.reject_readback(_readback_payload(base, **dotted_split_fields), match="split")
    requested_only_record = ctx.dispatch(
        _source_payload(
            base,
            **{
                "split_kv.requested_split_kv_policy": "disabled",
                "split_kv.requested_split_kv_size": None,
            },
        )
    )
    assert requested_only_record.operator_key == "gemm"

    for capability_payload in (
        {"Implementation_Kind": "reference", "backend_id": base.actual_backend},
        {" implementation_kind ": "reference", "backend_id": base.actual_backend},
    ):
        ctx.reject_dispatch(
            _source_payload(base, capability=capability_payload), match="capability"
        )
        ctx.reject_readback(
            _readback_payload(base, capability=capability_payload), match="capability"
        )
    normalized_capability_record = ctx.dispatch(
        _source_payload(
            base,
            capability={"Implementation_Kind": "production", "Backend_ID": base.actual_backend},
        )
    )
    assert normalized_capability_record.entry.production_ready is True

    for semantic_field in (
        "implementation_reference",
        "concrete_implementation",
        "factory_reference",
        "concrete_backend",
    ):
        ctx.reject_dispatch(
            _source_payload(base, semantic_instance={semantic_field: "torch.reference"}),
            match="reference",
        )
        ctx.reject_readback(
            _readback_payload(base, semantic_instance={semantic_field: "torch.reference"}),
            match="reference",
        )
    semantic_raw_path = "rl_engine.ops.ffn.qwen3.Qwen3FFNOp"
    semantic_ok_record = ctx.dispatch(
        _source_payload(
            base,
            semantic_instance={
                "implementation_reference": semantic_raw_path,
                "concrete_implementation": semantic_raw_path,
                "factory_reference": semantic_raw_path,
            },
        )
    )
    ctx.passed(semantic_ok_record.entry)
    nested_mode_record = ctx.dispatch(
        _source_payload(
            base,
            session={"mode": "training"},
            execution={
                "actual_backend": base.actual_backend,
                "operator": {"core": {"mode": "eager"}},
            },
        )
    )
    ctx.passed(nested_mode_record.entry)

    att = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        callsite_scope="callsite:attention",
        auxiliary_evidence={
            "vime.request.mode": "rollout_a",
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
            "vime.request.mode": "rollout_b",
            "vime.contract.split_kv.mode": "split_b",
        },
        catalog=fixture_catalog,
    )
    mode_entries = {
        "hc.combine_norm@phase=decode@callsite=attention": att,
        "hc.combine_norm@phase=decode@callsite=moe": moe,
    }
    operators = dict(fixture_prov.operators)
    operators.pop("hc.combine_norm")
    operators.update(mode_entries)
    ctx.passed_prov(_resign(fixture_prov, operators=operators))
    mode_agg = q4.aggregate_role_readbacks(
        "hc.combine_norm", mode_entries, observed_phases=("decode",)
    )
    assert "vime.request.mode" not in mode_agg.auxiliary_evidence
    assert "vime.contract.split_kv.mode" not in mode_agg.auxiliary_evidence


def test_review39_review3_counterexamples(monkeypatch, fixture_catalog, fixture_prov):
    base, ctx = _gemm_ctx(fixture_prov)
    disabled_plan = _split_plan(disabled=True)
    base_payload = _registry_payload(base)

    plan_entries = [
        disabled_plan.to_dict(),
        {
            key: value
            for key, value in disabled_plan.to_dict().items()
            if key not in {"requested_split_kv_policy", "requested_split_kv_size"}
        },
    ]
    for plan_entry in plan_entries:
        ctx.reject_both(
            {
                **base_payload,
                "requested_split_kv_policy": "fixed",
                "requested_split_kv_size": 2,
                "actual_split_kv_plans": [plan_entry],
            },
            match="split",
        )
    disabled_payload = {
        **base_payload,
        "requested_split_kv_policy": "disabled",
        "requested_split_kv_size": None,
        "actual_split_kv_plans": [disabled_plan.to_dict()],
    }
    disabled_record = ctx.dispatch(disabled_payload)
    assert disabled_record.operator_key == "gemm"
    ctx.passed(disabled_record.entry)
    disabled_readback = ctx.readback(disabled_payload)
    ctx.passed(disabled_readback.entry)

    ctx.reject_both(
        {
            **base_payload,
            **disabled_plan.to_dict(),
            "actual_split_kv_plans": [
                {
                    **disabled_plan.to_dict(),
                    "actual_split_kv_plan_set": {"entries": [disabled_plan.to_dict()]},
                }
            ],
        },
        match="plan set",
    )
    for digest_key in ("actual_split_kv_plans_sha256", "strict_core_row_plans_sha256"):
        ctx.reject_both({**base_payload, digest_key: "ab" * 32}, match="digest")

    for capability in (
        {"Backend_ID": "rlkernel.other.v1", "implementation_kind": "production"},
        {"Backend_ID": "rlkernel.other.v1", "Implementation_Kind": "production"},
    ):
        ctx.reject_both(
            {
                "requested_backend": "auto",
                "platform": "cuda",
                "fallback": False,
                "capability": capability,
                "contract": {},
                "execution": {"operator": {"actual_backend": base.actual_backend}},
            },
            match="backend",
        )
    for execution_extra in (
        {"operator.profile_only": True},
        {"operator.reference_only": True},
        {"operator.production_ready": False},
        {"operator.actual_backend": "rlkernel.other.v1"},
        {"capability.Backend_ID": "rlkernel.other.v1"},
    ):
        ctx.reject_both(
            {**base_payload, "execution": execution_extra},
            match="provenance|backend|reference|production_ready|profile_only",
        )
    ctx.reject_both({**base_payload, "operator.reference_only": True}, match="reference_only")
    for capability in (
        {"Backend_ID": base.actual_backend, "Implementation_Kind": "production"},
        {"backend_id": base.actual_backend, "implementation_kind": "production"},
    ):
        payload = {
            "requested_backend": "auto",
            "platform": "cuda",
            "fallback": False,
            "capability": capability,
            "contract": {},
            "execution": {"operator": {"actual_backend": base.actual_backend}},
        }
        for record in ctx.both(payload):
            ctx.passed(record.entry)
    dotted_ok = ctx.dispatch(
        {
            **base_payload,
            "execution": {
                "operator.actual_backend": base.actual_backend,
                "operator.production_ready": True,
                "operator.reference_only": False,
            },
        }
    )
    ctx.passed(dotted_ok.entry)

    phase_prov = {
        "platform": "cuda",
        "fallback": False,
        "execution": {
            "actual_backend": base.actual_backend,
            "captured_attention_phases": ["decode", "prefill"],
        },
    }
    ctx.reject_readback(phase_prov, match="captured_attention_phases", phase_scope="phase:decode")
    operators = dict(fixture_prov.operators)
    operators.pop("gemm")
    phase_entry = replace(
        base,
        phase_scope="phase:decode",
        auxiliary_evidence={
            **base.auxiliary_evidence,
            "operator_readback.provenance.captured_attention_phases": json.dumps(
                ["decode", "prefill"]
            ),
        },
    )
    operators["gemm@phase=decode"] = phase_entry
    _assert_code(_resign(fixture_prov, operators=operators), q4.OPERATOR_PHASE_MISMATCH)
    operators["gemm@phase=decode"] = replace(
        phase_entry,
        auxiliary_evidence={
            **base.auxiliary_evidence,
            "operator_readback.provenance.execution.attention_phase": "decode",
            "operator_readback.provenance.captured_attention_phases": json.dumps(
                ["decode", "prefill"]
            ),
        },
    )
    ctx.passed_prov(_resign(fixture_prov, operators=operators))
    operators["gemm@phase=decode"] = replace(
        phase_entry,
        auxiliary_evidence={
            **base.auxiliary_evidence,
            "operator_readback.provenance.execution.attention_phase": "decode",
            "operator_readback.provenance.execution.core.captured_attention_phases": json.dumps(
                ["prefill"]
            ),
        },
    )
    _assert_code(_resign(fixture_prov, operators=operators), q4.OPERATOR_PHASE_MISMATCH)

    for topology_payload in (
        {**base_payload, "topology": [{"world_size": 4, "rank": 3}]},
        {**base_payload, "execution": {"topology": [{"world_size": 4, "rank": 3}]}},
    ):
        record = ctx.dispatch(topology_payload)
        assert any(
            key.endswith(".topology.0.world_size") for key in record.entry.auxiliary_evidence
        )
        ctx.code(record.entry, q4.TOPOLOGY_MEMBERSHIP)
        readback_record = ctx.readback(topology_payload)
        ctx.code(readback_record.entry, q4.TOPOLOGY_MEMBERSHIP)

    for legal_config, expect_aux in (
        ({"execution": {"config": [{"tp_world_size": 4}]}}, False),
        ({"execution": {"config": {"tp_world_size": 4}}}, True),
        ({"config": [{"tp_world_size": 4}]}, False),
    ):
        payload = {**base_payload, **legal_config}
        for record in ctx.both(payload):
            assert (
                any(
                    key.endswith("tp_world_size")
                    for key in record.entry.auxiliary_evidence
                    if ".config" in key
                )
                is expect_aux
                if record is ctx.dispatch(payload)
                else True
            )
            ctx.passed(record.entry)


def test_review39_review3_round1_counterexamples(monkeypatch, fixture_catalog, fixture_prov):
    base, ctx = _gemm_ctx(fixture_prov)
    base_payload = _registry_payload(base)
    disabled_plan = _split_plan(disabled=True)
    active_plan = _split_plan(active=True)

    for hidden_value in (
        {"requested_split_kv_policy": active_plan.to_dict()},
        {"requested_split_kv_policy": [active_plan.to_dict()]},
        {"requested_split_kv_size": {"actual_split_kv_plans": [active_plan.to_dict()]}},
    ):
        ctx.reject_both({**base_payload, **hidden_value}, match="split")

    for hidden_value in (
        {
            "execution": [
                {
                    "capability": {
                        "Backend_ID": "rlkernel.other.v1",
                        "Implementation_Kind": "production",
                    }
                }
            ]
        },
        {"execution": [{"operator.actual_backend": "rlkernel.other.v1"}]},
        {
            "execution": {
                "sequences": [
                    {
                        "operator": {
                            "capability": {
                                "backend_id": "rlkernel.other.v1",
                                "implementation_kind": "production",
                            }
                        }
                    }
                ]
            }
        },
        {"capability": {"a.backend_id": "rlkernel.other.v1", "implementation_kind": "production"}},
    ):
        ctx.reject_both({**base_payload, **hidden_value}, match="backend")

    for hidden_value in (
        {"Actual_Split_KV_Plans_SHA256": "ab" * 32},
        {"Split_KV_Plan_Set": {"entries": [disabled_plan.to_dict()]}},
        {key.upper(): value for key, value in active_plan.to_dict().items()},
    ):
        ctx.reject_both({**base_payload, **hidden_value}, match="split")
    uppercase_disabled = {key.upper(): value for key, value in disabled_plan.to_dict().items()}
    uppercase_record = ctx.dispatch({**base_payload, **uppercase_disabled})
    ctx.passed(uppercase_record.entry)
    ctx.aux_code({"vllm.Actual_Split_KV_Plans_SHA256": "ab" * 32}, q4.OPERATOR_SPLIT_MISMATCH)

    for flag_value in ({"reference_only": {"value": True}}, {"production_ready": {"value": False}}):
        ctx.reject_both({**base_payload, **flag_value}, match="bool")
    ctx.code(_with_aux(base, {"megatron.reference_only.value": "true"}), q4.OPERATOR_POLICY_INVALID)

    f5_execution = {
        "actual_backend": base.actual_backend,
        "captured_attention_phases": ["decode", "prefill"],
        "sequences": [
            {"operator": {"attention_phase": "decode", "actual_backend": base.actual_backend}}
        ],
    }
    dispatch_phase = ctx.dispatch(
        {**base_payload, "attention_phase": "decode", "execution": f5_execution},
        phase_scope="phase:decode",
    )
    operators = dict(fixture_prov.operators)
    operators.pop("gemm")
    operators[dispatch_phase.operator_key] = dispatch_phase.entry
    ctx.passed_prov(_resign(fixture_prov, operators=operators))
    ctx.reject_readback(
        {"platform": "cuda", "fallback": False, "execution": f5_execution},
        match="phase",
        phase_scope="phase:decode",
    )
    operators = dict(fixture_prov.operators)
    operators.pop("gemm")
    operators["gemm@phase=decode"] = replace(
        base,
        phase_scope="phase:decode",
        auxiliary_evidence={**base.auxiliary_evidence, "Dispatch.Attention_Phase": "prefill"},
    )
    _assert_code(_resign(fixture_prov, operators=operators), q4.OPERATOR_PHASE_MISMATCH)

    dotted_capability_payload = {
        "requested_backend": "auto",
        "platform": "cuda",
        "fallback": False,
        "capability.backend_id": base.actual_backend,
        "capability.implementation_kind": "reference",
        "execution": {"operator": {"actual_backend": base.actual_backend}},
    }
    dotted_reference = ctx.readback(
        dotted_capability_payload, production_ready=None, reference_only=None
    )
    assert dotted_reference.entry.production_ready is False
    assert dotted_reference.entry.reference_only is True

    sibling_requested = {
        **base_payload,
        "split": {"requested_split_kv_policy": "fixed", "requested_split_kv_size": 2},
        "actual_split_kv_plans": [
            {
                key: value
                for key, value in disabled_plan.to_dict().items()
                if key not in {"requested_split_kv_policy", "requested_split_kv_size"}
            }
        ],
    }
    ctx.reject_both(sibling_requested, match="split")


def test_review39_review3_round2_counterexamples(fixture_prov):
    base = fixture_prov.operators["gemm"]
    base_payload = _registry_payload(base)
    ctx = _ready_ctx(fixture_prov)
    operators = dict(fixture_prov.operators)
    operators.pop("gemm")
    phase_base_aux = {**base.auxiliary_evidence, "dispatch.attention_phase": "decode"}

    for mixed_dispatch in (
        {"dispatch.Attention_Phase": "prefill"},
        {"dispatch.ATTENTION_PHASE": "prefill"},
        {"dispatch.Chunked_Prefill_Attested": "true"},
    ):
        ops = dict(operators)
        ops["gemm@phase=decode"] = replace(
            base,
            phase_scope="phase:decode",
            auxiliary_evidence={**phase_base_aux, **mixed_dispatch},
        )
        _assert_code(_resign(fixture_prov, operators=ops), q4.OPERATOR_PHASE_MISMATCH)

    pcp_entry = replace(
        base,
        phase_scope="all",
        auxiliary_evidence={
            **base.auxiliary_evidence,
            "dispatch.PCP_CP_WORLD_SIZE": "99",
            "dispatch.PCP_CP_RANK": "0",
            "dispatch.PCP_KV_STORAGE": "junk",
            "dispatch.PCP_ATTENTION_QUERIES": "junk",
            "dispatch.PCP_ATTENTION_MERGE": "junk",
        },
    )
    ctx.code(pcp_entry, q4.OPERATOR_PHASE_MISMATCH)
    ctx.reject_dispatch(
        {
            **base_payload,
            "attention_phase": "decode",
            "execution": {
                "attention_phase": "decode",
                "operator": {"actual_backend": base.actual_backend},
            },
        },
        match="phase",
        phase_scope="phase:decode",
        auxiliary_evidence={"dispatch.Chunked_Prefill_Attested": "true"},
    )
    ctx.reject_readback(
        {
            "platform": "cuda",
            "fallback": False,
            "actual_backend": base.actual_backend,
            "attention_phase": "decode",
        },
        match="phase",
        phase_scope="phase:decode",
        auxiliary_evidence={"dispatch.Attention_Phase": "prefill"},
    )

    for suffix_payload in (
        {
            **base_payload,
            "capability": {
                "backend_id.note": "rlkernel.other.v1",
                "implementation_kind": "production",
            },
        },
        {
            **base_payload,
            "capability": {
                "a.backend_id.note": "rlkernel.other.v1",
                "implementation_kind": "production",
            },
        },
        {**base_payload, "execution": {"operator.actual_backend.note": "rlkernel.other.v1"}},
        {**base_payload, "capability.implementation_kind.note": "reference"},
    ):
        ctx.reject_both(suffix_payload, match="malformed|backend|capability")
    ctx.code(
        _with_aux(base, {"megatron.capability.backend_id.note": "rlkernel.other.v1"}),
        q4.OPERATOR_POLICY_INVALID,
    )
    ctx.aux_code(
        {"megatron.capability.implementation_kind.note": "reference"}, q4.OPERATOR_POLICY_INVALID
    )

    for flag_payload in (
        {**base_payload, "production_ready.note": True},
        {**base_payload, "execution": {"production_ready.note": True}},
        {**base_payload, "execution": {"reference_only.note": True}},
        {
            **base_payload,
            "capability": {
                "reference_only.note": True,
                "backend_id": base.actual_backend,
                "implementation_kind": "production",
            },
        },
    ):
        ctx.reject_both(flag_payload, match="malformed|flag")

    for noop_provenance in (
        {"execution": {"CAPTURED_ATTENTION_PHASES": []}},
        {"execution": {"PREFILL_REQUEST_COUNT": 0}},
    ):
        payload = {**base_payload, **noop_provenance}
        for record in ctx.both(payload):
            ctx.passed(record.entry)
    ctx.passed(
        _with_aux(
            base,
            {"megatron.CAPTURED_ATTENTION_PHASES": "[]", "megatron.PREFILL_REQUEST_COUNT": "0"},
        )
    )

    disabled_plan = _split_plan(disabled=True)
    for split_suffix in (
        {"actual_split_kv_plans_sha256.note": "ab" * 32},
        {"actual_split_boundaries_sha256.note": "cd" * 32},
        {"actual_split_kv_plan_set.note": {"entries": [disabled_plan.to_dict()]}},
    ):
        ctx.reject_both({**base_payload, **split_suffix}, match="split|digest")
    for aux_key in (
        "megatron.actual_split_kv_plans_sha256.note",
        "megatron.actual_split_boundaries_sha256.note",
    ):
        ctx.aux_code({aux_key: "ab" * 32}, q4.OPERATOR_SPLIT_MISMATCH)


def test_review5_field_insertion_order_invariance(fixture_catalog, fixture_prov):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    ctx = _Ctx(fixture_prov, base, dk=dispatch_kwargs, rk=readback_kwargs, make=make_readback)
    readback_payload = {k: v for k, v in base_payload.items() if k != "requested_backend"}
    scalar_positive = (("operator", base.actual_backend), ("Operator", base.actual_backend))
    top_items = (
        ("requested_backend", base.actual_backend),
        ("platform", "cuda"),
        ("fallback", False),
        ("execution", dict(scalar_positive)),
    )
    for order in itertools.permutations(top_items):
        payload = dict(order)
        for record in (ctx.dispatch(payload), ctx.readback(payload)):
            assert ctx.strict(record.entry).passed, (order,)
    raw_operator_items = (
        ("accumulator_dtype", "float32"),
        ("implementation_reference", "rlkernel.qwen4.gemm.impl.v1"),
        ("kernel_id", base.kernel_id),
        ("schedule_id", base.schedule_id),
    )
    expected_issue_signature = None
    for order in itertools.permutations(raw_operator_items):
        payload = {**base_payload, "execution": {"operator": dict(order)}}
        for record in (ctx.dispatch(payload), ctx.readback(payload)):
            assert ctx.strict(record.entry).passed, (order,)
        bad_payload = {
            **base_payload,
            "execution": {"operator": {**dict(order), "kernel_id": "kernel.other.v1"}},
        }
        try:
            ctx.dispatch(bad_payload)
            raise AssertionError("expected ValueError")
        except ValueError:
            expected_issue_signature = expected_issue_signature or "raise"
        assert expected_issue_signature == "raise"

    bad_aux_items = (
        ("vllm.execution.operator.kernel_id", "kernel.other.v1"),
        ("vllm.execution.operator.accumulator_dtype", "float16"),
        ("vllm.execution.operator.implementation_reference", "torch.reference"),
    )
    good_aux_items = (
        ("vllm.execution.operator.kernel_id", base.kernel_id),
        ("vllm.execution.operator.accumulator_dtype", "float32"),
        ("vllm.execution.operator.implementation_reference", "rlkernel.qwen4.gemm.impl.v1"),
    )
    expected_bad_issues = None
    for order in itertools.permutations(bad_aux_items):
        aux = dict(order)
        for record in (
            ctx.dispatch(base_payload, auxiliary_evidence=aux),
            ctx.readback(readback_payload, auxiliary_evidence=aux),
        ):
            verdict = ctx.strict(record.entry)
            signature = tuple(sorted((issue.code, issue.path) for issue in verdict.issues))
            assert not verdict.passed
            if expected_bad_issues is None:
                expected_bad_issues = signature
            assert signature == expected_bad_issues
    for order in itertools.permutations(good_aux_items):
        aux = dict(order)
        for record in (
            ctx.dispatch(base_payload, auxiliary_evidence=aux),
            ctx.readback(readback_payload, auxiliary_evidence=aux),
        ):
            assert ctx.strict(record.entry).passed, (order,)


def test_review6_hash_boundary_equivalence(fixture_catalog, fixture_prov):
    base, ctx = _gemm_ctx(fixture_prov)
    ctx = _Ctx(fixture_prov, base, dk=ctx.dk, rk=ctx.rk, make=_bind_make_readback(base))
    cases = (
        (
            "execution.operator.accumulator_dtype",
            {"execution": {"operator": {"accumulator_dtype": "float16"}}},
            "vllm.execution.operator.accumulator_dtype",
            "float16",
            "fp32",
            q4.OPERATOR_ACCUMULATOR_DTYPE,
        ),
        (
            "execution.operator.details.accumulator_dtype",
            {"execution": {"operator": {"details": {"accumulator_dtype": "float16"}}}},
            "vllm.execution.operator.details.accumulator_dtype",
            "float16",
            "fp32",
            q4.OPERATOR_ACCUMULATOR_DTYPE,
        ),
        (
            "semantic_instance.kernel_id",
            {"semantic_instance": {"kernel_id": "kernel.other.v1"}},
            "vllm.semantic_instance.kernel_id",
            "kernel.other.v1",
            base.kernel_id,
            q4.OPERATOR_POLICY_MISMATCH,
        ),
        (
            "execution.operator.details.kernel_id",
            {"execution.operator.details.kernel_id": "kernel.other.v1"},
            "vllm.execution.operator.details.kernel_id",
            "kernel.other.v1",
            base.kernel_id,
            q4.OPERATOR_POLICY_MISMATCH,
        ),
    )
    for label, extra, aux_key, bad_value, good_value, expected_code in cases:
        ctx.reject_both({**_registry_payload(base), **extra})
        bad_entry = _with_aux(base, {aux_key: bad_value})
        verdict = ctx.strict(bad_entry)
        assert not verdict.passed, (label, verdict.issues)
        assert expected_code in _codes(verdict), (label, verdict.issues)
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, "gemm", bad_entry).to_json()
        )
        _assert_code(serialized, expected_code)
        _agg_raise({"gemm": bad_entry}, "gemm", match=expected_code)

        if label == "semantic_instance.kernel_id":
            good_payload = {
                **_registry_payload(base),
                "semantic_instance": {"kernel_id": good_value},
            }
        elif label == "execution.operator.accumulator_dtype":
            good_payload = {
                **_registry_payload(base),
                "execution": {"operator": {"accumulator_dtype": good_value}},
            }
        elif label == "execution.operator.details.accumulator_dtype":
            good_payload = {
                **_registry_payload(base),
                "execution": {"operator": {"details": {"accumulator_dtype": good_value}}},
            }
        else:
            good_payload = {
                **_registry_payload(base),
                "execution.operator.details.kernel_id": good_value,
            }
        for record in ctx.both(good_payload):
            assert ctx.strict(record.entry).passed, (label, record.entry.auxiliary_evidence)
            good_serialized = q4.Qwen4RuntimeProvenance.from_json(
                _set_entry(fixture_prov, "gemm", record.entry).to_json()
            )
            assert _strict(good_serialized).passed
            aggregate = q4.aggregate_role_readbacks(
                "gemm", {"gemm": record.entry}, observed_phases=("decode",)
            )
            assert ctx.strict(aggregate).passed, label


def test_review7_python_equal_alias_types_and_split_evidence_convergence(
    fixture_catalog, fixture_prov
):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    ctx = _Ctx(fixture_prov, base, dk=dispatch_kwargs, rk=readback_kwargs, make=make_readback)
    plan = _split_plan(disabled=True)
    plan_dict = plan.to_dict()

    def plan_with(pairs):
        entry = dict(plan_dict)
        for existing in list(entry):
            if any(existing.lower() == key.lower() for key, _ in pairs):
                entry.pop(existing)
        for key, value in pairs:
            entry[key] = value
        return entry

    invalid_alias_pairs = (
        (("actual_split_kv_count", True), ("Actual_Split_KV_Count", 1)),
        (("actual_split_kv_count", 1), ("Actual_Split_KV_Count", True)),
        (("split_kv_fallback", 0), ("Split_KV_Fallback", False)),
        (("split_kv_fallback", False), ("Split_KV_Fallback", 0)),
        (("actual_split_boundaries", [[False, 4]]), ("Actual_Split_Boundaries", [[0, 4]])),
        (("actual_split_boundaries", [[0, 4]]), ("Actual_Split_Boundaries", [[False, 4]])),
    )
    for first, second in invalid_alias_pairs:
        for ordered in ((first, second), (second, first)):
            ctx.reject_both({**base_payload, "actual_split_kv_plans": [plan_with(ordered)]})

    good_plan_payload = {**base_payload, "actual_split_kv_plans": [plan_dict]}
    plan_records = ctx.both(good_plan_payload)
    for record in plan_records:
        _review7_assert_four_path_accept(fixture_prov, record.entry)

    equivalent_aux = (
        {
            "vllm.split_kv.split_kv_accum_dtype": "float32",
            "VLLM.SPLIT_KV.SPLIT_KV_ACCUM_DTYPE": "fp32",
        },
        {"vllm.split_kv.actual_split_kv_count": "1", "VLLM.SPLIT_KV.ACTUAL_SPLIT_KV_COUNT": "01"},
        {"vllm.split_kv.split_kv_fallback": "false", "VLLM.SPLIT_KV.SPLIT_KV_FALLBACK": "False"},
        {
            "vllm.split_kv.actual_split_boundaries": "[[0,8]]",
            "VLLM.SPLIT_KV.ACTUAL_SPLIT_BOUNDARIES": "[[0, 8]]",
        },
    )
    for aux_extra in equivalent_aux:
        entries = [
            _replace_aux(
                plan_records[0].entry, {**plan_records[0].entry.auxiliary_evidence, **aux_extra}
            )
        ]
        for record in (
            ctx.dispatch(good_plan_payload, auxiliary_evidence=aux_extra),
            ctx.readback(good_plan_payload, auxiliary_evidence=aux_extra),
        ):
            entries.append(record.entry)
        for entry in entries:
            _review7_assert_four_path_accept(fixture_prov, entry)

    _review7_assert_four_path_reject(
        fixture_prov,
        base,
        {
            "vllm.split_kv.split_kv_accum_dtype": "float16",
            "VLLM.SPLIT_KV.SPLIT_KV_ACCUM_DTYPE": "fp32",
        },
        q4.OPERATOR_POLICY_INVALID,
        base_payload=base_payload,
        dispatch_kwargs=dispatch_kwargs,
        readback_kwargs=readback_kwargs,
        make_readback=make_readback,
    )


def test_review8_p1_cross_source_conflicts_reject_before_hash_and_across_paths(
    fixture_catalog, fixture_prov
):
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    qsa_payload = _qsa_source(qsa_base)
    required_aux = _qsa_aux("qsa.attention.decode", include_generated=False)

    def qsa_adapters(raw_extra, caller_aux):
        payload = {**qsa_payload, **raw_extra}
        auxiliary_evidence = {**required_aux, **caller_aux}
        return (
            lambda: _dispatch(
                payload,
                _qsa_dispatch_kwargs(
                    qsa_base, provenance_source="megatron", auxiliary_evidence=auxiliary_evidence
                ),
            ),
            lambda: _readback(
                lambda prov: _make_readback(prov, backend_id=qsa_base.actual_backend),
                {k: v for k, v in payload.items() if k != "requested_backend"},
                _qsa_readback_kwargs(qsa_base, auxiliary_evidence=auxiliary_evidence),
            ),
        )

    raw_descriptor_conflicts = (
        {"execution": {"operator": {"backend_id": "other.v1"}}},
        {"execution": {"operator": {"backend_id": "other.v1", "meta.note": 1}}},
        {"Execution": {"Operator": {"Backend_ID": "other.v1", "meta.note": 1}}},
        {"execution.operator": {"backend_id": "other.v1", "meta.note": 1}},
    )
    caller_descriptor_conflicts = (
        {
            "megatron.execution.operator.Backend_ID": "qwen4.qsa.attention",
            "megatron.execution.operator.semantic_op": "attention",
        },
        {
            "megatron.execution.operator.backend_id": "qwen4.qsa.attention",
            "megatron.execution.operator.semantic.op": "attention",
        },
    )
    for raw_extra in raw_descriptor_conflicts:
        for caller_aux in caller_descriptor_conflicts:
            for adapter in qsa_adapters(raw_extra, caller_aux):
                _raises_value_error(adapter, match="conflicting backend_id")

    for adapter in qsa_adapters(
        {"execution": {"operator": {"backend_id": "qwen4.qsa.attention", "meta.note": 1}}},
        {"megatron.execution.operator.Backend_ID": "other.v1"},
    ):
        _raises_value_error(adapter, match="conflicting backend_id")

    consistent_qsa = {
        "execution": {
            "operator": {
                "backend_id": "qwen4.qsa.attention",
                "semantic_op": "attention",
                "meta.note": 1,
            }
        }
    }
    consistent_qsa_aux = {
        "megatron.execution.operator.Backend_ID": "qwen4.qsa.attention",
        "megatron.execution.operator.semantic_op": "attention",
    }
    for adapter in qsa_adapters(consistent_qsa, consistent_qsa_aux):
        record = adapter()
        verdict = _review7_strict_entry(
            fixture_prov, record.entry, role="qsa.attention.decode", key=qsa_key
        )
        assert verdict.passed, verdict.issues
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, qsa_key, record.entry).to_json()
        )
        assert _strict(serialized).passed

    qsa_conflict_entry = _with_aux(
        qsa_base,
        {
            **required_aux,
            "megatron.execution.operator.backend_id": "other.v1",
            "megatron.execution.operator.Backend_ID": "qwen4.qsa.attention",
            "megatron.execution.operator.semantic_op": "attention",
        },
    )
    qsa_verdict = _review7_strict_entry(
        fixture_prov, qsa_conflict_entry, role="qsa.attention.decode", key=qsa_key
    )
    assert not qsa_verdict.passed
    assert q4.OPERATOR_POLICY_INVALID in _codes(qsa_verdict)
    qsa_serialized = q4.Qwen4RuntimeProvenance.from_json(
        _set_entry(fixture_prov, qsa_key, qsa_conflict_entry).to_json()
    )
    _assert_code(qsa_serialized, q4.OPERATOR_POLICY_INVALID)

    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    readback_payload = {k: v for k, v in base_payload.items() if k != "requested_backend"}

    def gemm_adapters(raw_extra, caller_aux):
        payload = {**base_payload, **raw_extra}
        return (
            lambda: _dispatch(payload, {**dispatch_kwargs, "auxiliary_evidence": caller_aux}),
            lambda: _readback(
                make_readback,
                {
                    **readback_payload,
                    **{k: v for k, v in raw_extra.items() if k != "requested_backend"},
                },
                {**readback_kwargs, "auxiliary_evidence": caller_aux},
            ),
        )

    scalar_conflict_cases = (
        (
            {"execution": {"operator": base.actual_backend}},
            {"megatron.operator": "torch.reference"},
        ),
        (
            {"execution": {"operator": base.actual_backend, "meta.note": 1}},
            {"megatron.operator": "torch.reference"},
        ),
        (
            {"execution": {"operator": "torch.reference", "meta.note": 1}},
            {"megatron.operator": base.actual_backend},
        ),
        (
            {"execution": {"operator": base.actual_backend, "meta.note": 1}},
            {"megatron.execution.operator": "torch.reference"},
        ),
        (
            {"Execution": {"Operator": base.actual_backend, "meta.note": 1}},
            {"vime.operator": "torch.reference"},
        ),
        ({"operator": base.actual_backend}, {"megatron.execution.operator": "torch.reference"}),
    )
    for raw_extra, caller_aux in scalar_conflict_cases:
        for adapter in gemm_adapters(raw_extra, caller_aux):
            _raises_value_error(adapter, match="conflicting scalar actual backend evidence")

    for raw_extra, caller_aux in (
        (
            {"execution": {"operator": base.actual_backend, "meta.note": 1}},
            {"megatron.operator": base.actual_backend},
        ),
        ({"operator": base.actual_backend}, {"megatron.execution.operator": base.actual_backend}),
    ):
        for adapter in gemm_adapters(raw_extra, caller_aux):
            _review7_assert_four_path_accept(fixture_prov, adapter().entry)

    scalar_conflict_entry = _with_aux(
        base,
        {
            "megatron.execution.operator": base.actual_backend,
            "megatron.operator": "torch.reference",
        },
    )
    scalar_verdict = _review7_strict_entry(fixture_prov, scalar_conflict_entry)
    assert not scalar_verdict.passed
    assert q4.OPERATOR_POLICY_INVALID in _codes(scalar_verdict)
    scalar_serialized = q4.Qwen4RuntimeProvenance.from_json(
        _set_entry(fixture_prov, "gemm", scalar_conflict_entry).to_json()
    )
    _assert_code(scalar_serialized, q4.OPERATOR_POLICY_INVALID)
    _agg_raise({"gemm": scalar_conflict_entry}, "gemm", match=q4.OPERATOR_POLICY_INVALID)

    descriptor_conflict_entry = _with_aux(
        base,
        {
            "megatron.execution.operator.backend_id": "other.v1",
            "megatron.execution.operator.Backend_ID": base.actual_backend,
        },
    )
    descriptor_verdict = _review7_strict_entry(fixture_prov, descriptor_conflict_entry)
    assert not descriptor_verdict.passed
    assert q4.OPERATOR_POLICY_INVALID in _codes(descriptor_verdict)
    descriptor_serialized = q4.Qwen4RuntimeProvenance.from_json(
        _set_entry(fixture_prov, "gemm", descriptor_conflict_entry).to_json()
    )
    _assert_code(descriptor_serialized, q4.OPERATOR_POLICY_INVALID)
    _agg_raise({"gemm": descriptor_conflict_entry}, "gemm", match=q4.OPERATOR_POLICY_INVALID)


@pytest.mark.parametrize(
    ("aux_key", "aux_value"),
    _ROUND1_TOPOLOGY_ALIAS_CASES,
    ids=[key.rsplit(".", 1)[-1] for key, _ in _ROUND1_TOPOLOGY_ALIAS_CASES],
)
def test_review39_round1_topology_alias_matrix(aux_key, aux_value, fixture_prov):
    base = fixture_prov.operators["gemm"]
    _Ctx(fixture_prov, base).aux_code({aux_key: aux_value}, q4.TOPOLOGY_MEMBERSHIP)


@pytest.mark.parametrize(
    ("aux_key", "aux_value", "expected_code"),
    _ROUND2_CORE_BACKEND_CASES,
    ids=[
        f"{key.rsplit('.', 1)[-1]}_{i}" for i, (key, _, _) in enumerate(_ROUND2_CORE_BACKEND_CASES)
    ],
)
def test_review39_round2_core_backend_alias_matrix(aux_key, aux_value, expected_code, fixture_prov):
    base = fixture_prov.operators["gemm"]
    _Ctx(fixture_prov, base).aux_code({aux_key: aux_value}, expected_code)
