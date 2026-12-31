# SPDX-License-Identifier: Apache-2.0
"""Qwen4 runtime provenance tests: test_adapters."""

from __future__ import annotations

import itertools
from dataclasses import replace
from types import SimpleNamespace

import pytest

from rl_engine.runtime.provenance import qwen4 as q4
from rl_engine.runtime.provenance import readback as rb
from rl_engine.runtime.provenance.qwen4 import adapters as q4_adapters
from rl_engine.runtime.provenance.qwen4 import common as q4_common

from ._helpers import (
    _assert_code,
    _assert_entry_code,
    _bind_make_readback,
    _codes,
    _complete_fixture,
    _disabled_split,
    _dispatch,
    _dispatch_kwargs,
    _entry,
    _fixture_catalog,
    _make_readback,
    _qsa_aux,
    _qsa_dispatch_kwargs,
    _qsa_source,
    _raises_dispatch,
    _raises_readback,
    _raises_value_error,
    _readback,
    _readback_kwargs,
    _registry_payload,
    _replace_aux,
    _resign,
    _review5_gemm_bundle,
    _set_entry,
    _split_plan,
    _strict,
    _with_aux,
)


def test_dispatch_adapter_shapes_and_errors(monkeypatch, fixture_catalog, fixture_prov):
    role = "qsa.attention.decode"
    key_aux = dict(
        kernel_id="kernel.qsa.attention.decode.v1",
        schedule_id="schedule.qsa.attention.decode.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
    )
    registry_payload = {
        "requested_backend": "auto",
        "actual_backend": "rlkernel.qwen4.qsa.attention.decode.v1",
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "prior_rejections": [],
        "capability": {
            "backend_id": "rlkernel.qwen4.qsa.attention.decode.v1",
            "implementation_kind": "production",
        },
        "contract": {"reduction": {"acc_dtype": "fp32"}},
    }
    record = _dispatch(
        registry_payload,
        {
            "role": role,
            "layer_scope": "qsa_layers",
            "phase_scope": "phase:decode",
            "platform": "cuda",
            "kernel_id": key_aux["kernel_id"],
            "schedule_id": key_aux["schedule_id"],
            "accumulator_dtype": "float32",
            "split_policy": _disabled_split(),
            "provenance_source": "registry",
            "readback_domain": "qwen4_qsa",
            "source_producer": "qwen4_qsa_runtime",
            "auxiliary_evidence": _qsa_aux(role, include_generated=False),
        },
    )
    assert record.operator_key == "qsa.attention.decode@phase=decode"
    assert record.entry.auxiliary_evidence["dispatch.provenance_source"] == "registry"
    assert record.entry.auxiliary_evidence["dispatch.actual_backend_source"] == "actual_backend"
    assert record.entry.auxiliary_evidence["registry.capability_sha256"]
    assert record.entry.auxiliary_evidence["registry.contract_sha256"]
    assert record.entry.requested_backend == "auto"
    validated = _strict(_set_entry(fixture_prov, record.operator_key, record.entry))
    assert validated.passed, validated.issues
    # acc_dtype source cross-check rejects mismatch.
    _raises_dispatch(
        {**registry_payload, "contract": {"reduction": {"acc_dtype": "bf16"}}},
        {
            "role": role,
            "layer_scope": "qsa_layers",
            "phase_scope": "phase:decode",
            "platform": "cuda",
            "kernel_id": key_aux["kernel_id"],
            "schedule_id": key_aux["schedule_id"],
            "accumulator_dtype": "float32",
            "split_policy": _disabled_split(),
            "provenance_source": "registry",
            "readback_domain": "qwen4_qsa",
            "source_producer": "qwen4_qsa_runtime",
            "auxiliary_evidence": _qsa_aux(role, include_generated=False),
        },
    )
    # Real attention execution.operator accum_dtype source cross-check.
    _raises_dispatch(
        {**registry_payload, "execution": {"operator": {"accum_dtype": "bf16"}}},
        {
            "role": role,
            "layer_scope": "qsa_layers",
            "phase_scope": "phase:decode",
            "platform": "cuda",
            "kernel_id": key_aux["kernel_id"],
            "schedule_id": key_aux["schedule_id"],
            "accumulator_dtype": "float32",
            "split_policy": _disabled_split(),
            "provenance_source": "registry",
            "readback_domain": "qwen4_qsa",
            "source_producer": "qwen4_qsa_runtime",
            "auxiliary_evidence": _qsa_aux(role, include_generated=False),
        },
    )
    # Platform mismatch in source provenance raises.
    _raises_dispatch(
        {**registry_payload, "platform": "rocm"},
        {
            "role": role,
            "layer_scope": "qsa_layers",
            "phase_scope": "phase:decode",
            "platform": "cuda",
            "kernel_id": key_aux["kernel_id"],
            "schedule_id": key_aux["schedule_id"],
            "accumulator_dtype": "float32",
            "split_policy": _disabled_split(),
            "provenance_source": "registry",
            "readback_domain": "qwen4_qsa",
            "source_producer": "qwen4_qsa_runtime",
            "auxiliary_evidence": _qsa_aux(role, include_generated=False),
        },
    )
    # attention_mode decode attests phase and maps to dispatch.attention_phase.
    mode_record = _dispatch(
        {**registry_payload, "attention_mode": "decode"},
        {
            "role": role,
            "layer_scope": "qsa_layers",
            "phase_scope": "phase:decode",
            "platform": "cuda",
            "kernel_id": key_aux["kernel_id"],
            "schedule_id": key_aux["schedule_id"],
            "accumulator_dtype": "float32",
            "split_policy": _disabled_split(),
            "provenance_source": "registry",
            "readback_domain": "qwen4_qsa",
            "source_producer": "qwen4_qsa_runtime",
            "auxiliary_evidence": _qsa_aux(role, include_generated=False),
        },
    )
    assert mode_record.entry.auxiliary_evidence["dispatch.attention_phase"] == "decode"
    # Direct Vime ProviderResult matches both registry and vime inference and
    # therefore requires explicit provenance_source="vime".
    vime_payload = {
        "requested_backend": "auto",
        "actual_backend": "rlkernel.qwen4.qsa.attention.decode.v1",
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "capability": {"backend_id": "rlkernel.qwen4.qsa.attention.decode.v1"},
        "contract": {"x": 1},
        "request": {"tp_world_size": 1},
        "execution": {"role": "vime_training_selected_logprob"},
        "cp_row_ownership": {"layout": "x"},
        "num_vocab_tiles": 1,
    }
    _raises_dispatch(
        vime_payload,
        {
            "role": role,
            "layer_scope": "qsa_layers",
            "phase_scope": "phase:decode",
            "platform": "cuda",
            "kernel_id": key_aux["kernel_id"],
            "schedule_id": key_aux["schedule_id"],
            "accumulator_dtype": "float32",
            "split_policy": _disabled_split(),
            "readback_domain": "qwen4_qsa",
            "source_producer": "qwen4_qsa_runtime",
            "auxiliary_evidence": _qsa_aux(role, include_generated=False),
        },
    )
    vime_record = _dispatch(
        vime_payload,
        {
            "role": role,
            "layer_scope": "qsa_layers",
            "phase_scope": "phase:decode",
            "platform": "cuda",
            "kernel_id": key_aux["kernel_id"],
            "schedule_id": key_aux["schedule_id"],
            "accumulator_dtype": "float32",
            "split_policy": _disabled_split(),
            "provenance_source": "vime",
            "production_ready": True,
            "reference_only": False,
            "readback_domain": "qwen4_qsa",
            "source_producer": "qwen4_qsa_runtime",
            "auxiliary_evidence": _qsa_aux(role, include_generated=False),
        },
    )
    assert vime_record.entry.auxiliary_evidence["vime.execution.role"] == (
        "vime_training_selected_logprob"
    )
    assert vime_record.entry.auxiliary_evidence["dispatch.actual_backend_source"] == (
        "actual_backend"
    )

    # QSA-prefixed descriptor using semantic_op=attention is not standard,
    # whereas a standard attention ID is rejected for a qsa role.
    qsa_descriptor = {
        "interface": "vllm.attention.forward",
        "requested_backend": "auto",
        "actual_backend": "rlkernel.qwen4.qsa.attention.decode.v1",
        "platform": "cuda",
        "fallback": False,
        "semantic_instance": {
            "backend_id": "qwen4.qsa.attention",
            "semantic_op": "attention",
            "implementation_reference": "qwen4.qsa.attention.op",
        },
        "capability": {"backend_id": "rlkernel.qwen4.qsa.attention.decode.v1"},
        "contract": {},
    }
    _raises_dispatch(
        {**qsa_descriptor, "actual_backend": "single_batch_fa4_kernel_sm100_no_splitkv"},
        {
            "role": role,
            "layer_scope": "qsa_layers",
            "phase_scope": "phase:decode",
            "platform": "cuda",
            "kernel_id": key_aux["kernel_id"],
            "schedule_id": key_aux["schedule_id"],
            "accumulator_dtype": "float32",
            "split_policy": _disabled_split(),
            "provenance_source": "vllm",
            "readback_domain": "qwen4_qsa",
            "source_producer": "qwen4_qsa_runtime",
            "auxiliary_evidence": _qsa_aux(role, include_generated=False),
        },
    )


def test_operator_readback_adapter_rocm_platform_and_validator(
    monkeypatch, fixture_catalog, fixture_prov
):
    role = "gemm"
    readback = _make_readback(
        {
            "platform": "rocm",
            "runtime_platform": "cuda",
            "execution": {"actual_backend": "rlkernel.qwen4.gemm.v1"},
            "fallback": False,
        },
        backend_id="rlkernel.qwen4.gemm.v1",
    )
    record = q4.operator_backend_from_operator_readback(
        readback,
        role=role,
        layer_scope="all_layers",
        phase_scope="all",
        platform="rocm",
        kernel_id="kernel.gemm.v1",
        schedule_id="schedule.gemm.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend="rlkernel.qwen4.gemm.v1",
        production_ready=True,
        reference_only=False,
    )
    aux = record.entry.auxiliary_evidence
    assert aux["operator_readback.platform_source"] == "authored_platform"
    assert "operator_readback.provenance.runtime_platform" not in aux
    assert "operator_readback.provenance.execution.runtime_platform" not in aux

    # Nested execution.runtime_platform is accepted as authored platform source.
    readback2 = SimpleNamespace(
        **{
            **vars(readback),
            "provenance": {
                "execution": {
                    "actual_backend": "rlkernel.qwen4.gemm.v1",
                    "runtime_platform": "rocm",
                },
                "fallback": False,
            },
        }
    )
    record2 = q4.operator_backend_from_operator_readback(
        readback2,
        role=role,
        layer_scope="all_layers",
        phase_scope="all",
        platform="rocm",
        kernel_id="kernel.gemm.v1",
        schedule_id="schedule.gemm.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend="rlkernel.qwen4.gemm.v1",
        production_ready=True,
        reference_only=False,
    )
    assert (
        record2.entry.auxiliary_evidence["operator_readback.platform_source"] == "runtime_platform"
    )
    # Helper-injected top-level runtime_platform on ROCm is accepted and omitted.
    readback3 = SimpleNamespace(
        **{
            **vars(readback),
            "provenance": {
                "runtime_platform": "cuda",
                "execution": {"actual_backend": "rlkernel.qwen4.gemm.v1"},
                "fallback": False,
            },
        }
    )
    record3 = q4.operator_backend_from_operator_readback(
        readback3,
        role=role,
        layer_scope="all_layers",
        phase_scope="all",
        platform="rocm",
        kernel_id="kernel.gemm.v1",
        schedule_id="schedule.gemm.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend="rlkernel.qwen4.gemm.v1",
        production_ready=True,
        reference_only=False,
    )
    assert record3.entry.auxiliary_evidence["operator_readback.platform_source"] == (
        "helper_injected_runtime_platform"
    )
    assert "operator_readback.provenance.runtime_platform" not in record3.entry.auxiliary_evidence

    # Wrong authored platform raises.
    _raises_value_error(
        q4.operator_backend_from_operator_readback,
        readback,
        role=role,
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id="kernel.gemm.v1",
        schedule_id="schedule.gemm.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend="rlkernel.qwen4.gemm.v1",
        production_ready=True,
        reference_only=False,
    )


def test_gemm_adapter_probes_and_fallback(monkeypatch):
    from rl_engine.ops.gemm import det_gemm as gemm_mod

    role = "gemm"

    def call(**overrides):
        kwargs = dict(
            role=role,
            layer_scope="all_layers",
            phase_scope="all",
            platform="cuda",
            kernel_id="kernel.gemm.v1",
            schedule_id="schedule.gemm.v1",
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            requested_backend="auto",
            fallback=False,
            fallback_reasons=(),
            production_ready=True,
            reference_only=False,
        )
        kwargs.update(overrides)
        return q4.operator_backend_from_gemm_backend(**kwargs)

    monkeypatch.setattr(gemm_mod, "det_gemm_backend_id", lambda: "rlkernel.det_gemm.sm90.v1")
    monkeypatch.setattr(
        gemm_mod,
        "det_gemm_fallback_reason",
        lambda: "cuBLASLt no-split-K startup contract is unavailable",
    )
    record = call(gemm_sm90_probe=lambda: True)
    assert record.entry.fallback is True
    assert "cuBLASLt no-split-K startup contract is unavailable" in record.entry.fallback_reasons

    monkeypatch.setattr(gemm_mod, "det_gemm_fallback_reason", lambda: None)
    record = call(gemm_sm90_probe=lambda: True)
    assert record.entry.fallback is False
    _raises_value_error(call, gemm_sm90_probe=lambda: False)
    # Unconfigured/default sm90 probe is fail-closed (host-independent).
    monkeypatch.setattr(q4_adapters, "_default_sm90_probe", lambda: False)
    _raises_value_error(call)

    monkeypatch.setattr(
        gemm_mod, "det_gemm_backend_id", lambda: "rlkernel.det_gemm.cublaslt_nosplitk.v1"
    )
    record = call(gemm_contract_probe=lambda: True)
    assert record.entry.actual_backend == "rlkernel.det_gemm.cublaslt_nosplitk.v1"
    _raises_value_error(call, gemm_contract_probe=lambda: False)

    monkeypatch.setattr(
        gemm_mod, "det_gemm_backend_id", lambda: "rlkernel.det_gemm.triton_mfma_rocm.v1"
    )
    assert (
        call(platform="rocm", gemm_rocm_mfma_probe=lambda: True).entry.actual_backend
        == "rlkernel.det_gemm.triton_mfma_rocm.v1"
    )
    _raises_value_error(call, platform="rocm", gemm_rocm_mfma_probe=lambda: False)


def test_attention_plan_adapter(monkeypatch, fixture_catalog, fixture_prov):
    from rl_engine.contracts.operators.attention import (
        DowncastPoint,
        ReductionOrder,
        SplitKVExecutionPlan,
        SplitKVMode,
    )

    role = "qsa.attention.decode"
    plan = _split_plan(disabled=True)
    record = q4.operator_backend_from_attention_plan(
        plan,
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id="kernel.qsa.attention.decode.v1",
        schedule_id="schedule.qsa.attention.decode.v1",
        actual_backend="rlkernel.qwen4.qsa.attention.decode.v1",
        requested_backend="rlkernel.qwen4.qsa.attention.decode.v1",
        production_ready=True,
        reference_only=False,
        accumulator_dtype="float32",
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )
    assert record.entry.split_policy.split_kind == "none"
    assert "split.plan_backend" not in record.entry.auxiliary_evidence
    plan_validated = _strict(_set_entry(fixture_prov, record.operator_key, record.entry))
    assert plan_validated.passed, plan_validated.issues
    _raises_value_error(
        q4.operator_backend_from_attention_plan,
        plan,
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id="kernel.qsa.attention.decode.v1",
        schedule_id="schedule.qsa.attention.decode.v1",
        actual_backend="rlkernel.qwen4.qsa.attention.decode.v1",
        requested_backend="rlkernel.qwen4.qsa.attention.decode.v1",
        production_ready=True,
        reference_only=False,
        accumulator_dtype="bfloat16",
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )

    active = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.FIXED,
        requested_split_size=4,
        actual_mode=SplitKVMode.FIXED,
        actual_split_size=4,
        boundaries=((0, 4), (4, 8)),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="rlkernel.qwen4.split.qsa.v1",
        source="contract_exact",
        fallback=False,
    )
    monkeypatch.setattr(
        q4_common,
        "QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS",
        {"cuda": ("rlkernel.qwen4.split.qsa.v1",), "rocm": ()},
    )
    active_record = q4.operator_backend_from_attention_plan(
        active,
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id="kernel.qsa.attention.decode.v1",
        schedule_id="schedule.qsa.attention.decode.v1",
        actual_backend="rlkernel.qwen4.qsa.attention.decode.v1",
        requested_backend="rlkernel.qwen4.qsa.attention.decode.v1",
        production_ready=True,
        reference_only=False,
        accumulator_dtype="float32",
        expected_fallback=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )
    assert active_record.entry.split_policy.split_kind == "kv_tokens"
    assert active_record.entry.split_policy.total_units == 8
    assert active_record.entry.auxiliary_evidence["split.plan_backend"] == (
        "rlkernel.qwen4.split.qsa.v1"
    )
    _raises_value_error(
        q4.operator_backend_from_attention_plan,
        active,
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id="kernel.qsa.attention.decode.v1",
        schedule_id="schedule.qsa.attention.decode.v1",
        actual_backend="rlkernel.qwen4.qsa.attention.decode.v1",
        requested_backend="rlkernel.qwen4.qsa.attention.decode.v1",
        production_ready=True,
        reference_only=False,
        expected_fallback=True,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )
    fallback_plan = replace(
        active, fallback=True, fallback_reason="fallback to safe path", backend="reference"
    )
    fb_record = q4.operator_backend_from_attention_plan(
        fallback_plan,
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id="kernel.qsa.attention.decode.v1",
        schedule_id="schedule.qsa.attention.decode.v1",
        actual_backend="rlkernel.qwen4.qsa.attention.decode.v1",
        requested_backend="rlkernel.qwen4.qsa.attention.decode.v1",
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )
    assert fb_record.entry.fallback is True
    assert fb_record.entry.auxiliary_evidence["split.plan_backend"] == "reference"


def test_semantic_adapter_relations_and_flags():
    from rl_engine.runtime.semantic_registry import (
        OperatorBackendDescriptor,
        OperatorInstanceProvenance,
        OperatorRequirements,
        OperatorResolution,
        OperatorResolutionTrace,
    )

    descriptor = OperatorBackendDescriptor(
        semantic_op="ffn",
        backend_id="rlkernel.qwen4.ffn.test.v1",
        supported_targets=frozenset({"training"}),
        supported_devices=frozenset({"cpu"}),
        supported_dtypes=frozenset({"float32"}),
        supported_topologies={},
        determinism_or_alignment_properties={"strict_observable": True},
        lifecycle="process",
        implementation_class_or_factory="rl_engine.ops.ffn.qwen3.Qwen3FFNOp",
        fallback_policy="error",
        version_or_build_fingerprint="v1",
    )
    instance = OperatorInstanceProvenance(
        semantic_op="ffn",
        backend_id=descriptor.backend_id,
        target="training",
        factory_reference="rl_engine.ops.ffn.qwen3.Qwen3FFNOp",
        concrete_implementation="rl_engine.ops.ffn.qwen3.Qwen3FFNOp",
        descriptor_fingerprint=descriptor.descriptor_fingerprint,
        implementation_fingerprint="a1" * 32,
        instance_fingerprint="b2" * 32,
    )
    trace = OperatorResolutionTrace(
        semantic_op="ffn",
        requested_backend="auto",
        target="training",
        strict=True,
        status="resolved",
        concrete_backend=descriptor.backend_id,
        implementation_reference=descriptor.implementation_reference,
        descriptor_fingerprint=descriptor.descriptor_fingerprint,
        capability_decisions=(),
        fallback_attempts=(),
    )
    resolution = OperatorResolution(
        descriptor=descriptor,
        requirements=OperatorRequirements(device="cpu", dtype="float32"),
        target="training",
        strict=True,
        trace=trace,
    )
    record = q4.operator_backend_from_semantic_instance(
        resolution,
        instance,
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id="kernel.gemm.v1",
        schedule_id="schedule.gemm.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend="auto",
        production_ready=True,
        reference_only=False,
    )
    assert record.entry.actual_backend == descriptor.backend_id
    assert record.entry.auxiliary_evidence["semantic.target"] == "training"
    assert record.entry.auxiliary_evidence["semantic.requested_backend"] == "auto"
    assert record.entry.production_ready is True and record.entry.reference_only is False

    bad_instance = replace(instance, backend_id="other.backend")
    _raises_value_error(
        q4.operator_backend_from_semantic_instance,
        resolution,
        bad_instance,
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id="kernel.gemm.v1",
        schedule_id="schedule.gemm.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend="auto",
        production_ready=True,
        reference_only=False,
    )
    # Explicit requested_backend must agree with trace.requested_backend.
    _raises_value_error(
        q4.operator_backend_from_semantic_instance,
        resolution,
        instance,
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id="kernel.gemm.v1",
        schedule_id="schedule.gemm.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend="production",
        production_ready=True,
        reference_only=False,
    )
    # Reference-token concrete implementation forces reference flags and
    # contradicts explicit production flags.
    ref_descriptor = replace(
        descriptor,
        semantic_op="ffn",
        backend_id="rlkernel.qwen4.ffn.ref.v1",
        implementation_class_or_factory="pytorch.ffn.Op",
    )
    ref_instance = replace(
        instance,
        backend_id=ref_descriptor.backend_id,
        factory_reference="pytorch.ffn.Op",
        concrete_implementation="pytorch.ffn.Op",
        descriptor_fingerprint=ref_descriptor.descriptor_fingerprint,
    )
    ref_trace = replace(
        trace,
        concrete_backend=ref_descriptor.backend_id,
        implementation_reference="pytorch.ffn.Op",
        descriptor_fingerprint=ref_descriptor.descriptor_fingerprint,
    )
    ref_resolution = replace(resolution, descriptor=ref_descriptor, trace=ref_trace)
    _raises_value_error(
        q4.operator_backend_from_semantic_instance,
        ref_resolution,
        ref_instance,
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id="kernel.gemm.v1",
        schedule_id="schedule.gemm.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend="rlkernel.qwen4.ffn.ref.v1",
        production_ready=True,
        reference_only=False,
    )
    ref_record = q4.operator_backend_from_semantic_instance(
        ref_resolution,
        ref_instance,
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id="kernel.gemm.v1",
        schedule_id="schedule.gemm.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend="auto",
    )
    assert ref_record.entry.production_ready is False
    assert ref_record.entry.reference_only is True


def test_operator_readback_rocm_strict_through_validator(monkeypatch):
    catalog = _fixture_catalog("rocm")
    monkeypatch.setattr(q4_common, "QWEN4_QUALIFIED_OPERATOR_IDS", catalog)
    prov = _complete_fixture(platform="rocm", catalog=catalog)
    role = "gemm"
    identity = catalog[role][0]
    readback = _make_readback(
        {
            "runtime_platform": "cuda",
            "execution": {"actual_backend": identity.actual_backend},
            "fallback": False,
        },
        backend_id=identity.actual_backend,
    )
    record = q4.operator_backend_from_operator_readback(
        readback,
        role=role,
        layer_scope="all_layers",
        phase_scope="all",
        platform="rocm",
        kernel_id=identity.kernel_id,
        schedule_id=identity.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=identity.actual_backend,
        production_ready=True,
        reference_only=False,
    )
    updated = _set_entry(prov, role, record.entry)
    verdict = _strict(updated)
    assert verdict.passed, verdict.issues
    assert verdict.complete and verdict.fallback_free


def test_dispatch_target_and_real_vime_shapes(fixture_catalog):
    role = "logp"
    aux = {"logp.fused_lm_head": "false"}
    provider_result = {
        "interface": "vime.selected_logprob_provider",
        "operator": "vime.backend",
        "actual_backend": "rlkernel.qwen4.logp.v1",
        "fallback": False,
        "runtime_platform": "cuda",
        "provider": {
            "target": "training",
            "contract": {"sharding": {"rank": 0}},
            "request": {"tp_world_size": 1},
        },
        "linear_logp": {"target": "training", "execution": {"role": "linear_logp"}},
    }
    record = _dispatch(
        provider_result,
        {
            "role": role,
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
            "auxiliary_evidence": aux,
        },
    )
    assert record.entry.auxiliary_evidence["dispatch.target"] == "training"
    assert record.entry.auxiliary_evidence["dispatch.provenance_source"] == "vime"
    assert record.entry.auxiliary_evidence["vime.provider.target"] == "training"
    assert record.entry.auxiliary_evidence["vime.provider.contract.sharding_sha256"]
    # Nested target disagreement is rejected; explicit target must match.
    conflict = {
        **provider_result,
        "linear_logp": {"target": "rollout", "execution": {"role": "linear_logp"}},
    }
    _raises_dispatch(
        conflict,
        {
            "role": role,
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
            "auxiliary_evidence": aux,
        },
    )
    _raises_dispatch(
        provider_result,
        {
            "role": role,
            "layer_scope": "output",
            "phase_scope": "all",
            "platform": "cuda",
            "kernel_id": "kernel.logp.v1",
            "schedule_id": "schedule.logp.v1",
            "accumulator_dtype": "float32",
            "split_policy": _disabled_split(),
            "requested_backend": "auto",
            "target": "rollout",
            "production_ready": True,
            "reference_only": False,
            "auxiliary_evidence": aux,
        },
    )


def test_code_review_round1_fixes(monkeypatch, fixture_catalog, fixture_prov):
    # Unobserved phase entry is rejected, not silently ignored.
    observed_key = "gemm@phase=prefill"
    base = fixture_prov.operators["gemm"]
    prefill_entry = _entry("gemm", phase_scope="phase:prefill", catalog=fixture_catalog)
    operators = dict(fixture_prov.operators)
    operators[observed_key] = prefill_entry
    verdict = _strict(_resign(fixture_prov, operators=operators))
    assert q4.OPERATOR_PHASE_MISMATCH in _codes(verdict)
    assert verdict.complete is False

    # OperatorReadback phase-scoped entries need no fabricated phase aux.
    readback = _make_readback(
        {
            "platform": "cuda",
            "execution": {"actual_backend": base.actual_backend},
            "fallback": False,
        },
        backend_id=base.actual_backend,
    )
    phase_record = q4.operator_backend_from_operator_readback(
        readback,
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
    assert not any(
        key.startswith("dispatch.attention_phase")
        or key.startswith("dispatch.chunked_prefill_attested")
        for key in phase_record.entry.auxiliary_evidence
    )
    # Recorded provenance requested_backend must agree with explicit value.
    conflicting = SimpleNamespace(
        **{
            **vars(readback),
            "provenance": {**readback.provenance, "requested_backend": "reference"},
        }
    )
    _raises_value_error(
        q4.operator_backend_from_operator_readback,
        conflicting,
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

    # Serialized empty/null provenance_sha256 is rejected.
    payload = fixture_prov.to_dict()
    payload["provenance_sha256"] = ""
    _raises_value_error(q4.Qwen4RuntimeProvenance.from_dict, payload)
    payload["provenance_sha256"] = None
    _raises_value_error(q4.Qwen4RuntimeProvenance.from_dict, payload)
    _raises_value_error(_strict, payload)
    _raises_value_error(replace, fixture_prov, provenance_sha256=None)
    tampered_ops = dict(fixture_prov.operators)
    tampered_ops["gemm"] = replace(tampered_ops["gemm"], prior_rejections=("tampered",))
    tampered = _resign(fixture_prov, operators=tampered_ops).to_dict()
    tampered["provenance_sha256"] = None
    _raises_value_error(_strict, tampered)
    # Type-exact serialized parsing.
    bad_entry = fixture_prov.operators["gemm"].to_dict()
    bad_entry["fallback_reasons"] = "abc"
    _raises_value_error(q4.Qwen4OperatorEntry.from_dict, bad_entry)
    bad_entry = fixture_prov.operators["gemm"].to_dict()
    bad_entry["prior_rejections"] = 5
    _raises_value_error(q4.Qwen4OperatorEntry.from_dict, bad_entry)
    bad_entry = fixture_prov.operators["gemm"].to_dict()
    bad_entry["auxiliary_evidence"] = [["a", "b"]]
    _raises_value_error(q4.Qwen4OperatorEntry.from_dict, bad_entry)
    qsa_payload = fixture_prov.qsa_cache.to_dict()
    qsa_payload["page_size"] = 4.0
    _raises_value_error(q4.QSACacheReadback.from_dict, qsa_payload)
    ple_payload = fixture_prov.ple_cache.to_dict()
    ple_payload["frozen"] = 1
    _raises_value_error(q4.PLECacheReadback.from_dict, ple_payload)

    # Phase default zero counts/empty captured arrays are phase-agnostic and pass.
    aux = dict(base.auxiliary_evidence)
    aux["prefill_request_count"] = "0"
    aux["decode_request_count"] = "0"
    aux["captured_attention_phases"] = "[]"
    verdict = _strict(_set_entry(fixture_prov, "gemm", _replace_aux(base, aux)))
    assert verdict.passed, verdict.issues
    aux["prefill_request_count"] = "1"
    verdict = _strict(_set_entry(fixture_prov, "gemm", _replace_aux(base, aux)))
    assert q4.OPERATOR_PHASE_MISMATCH in _codes(verdict)
    _raises_value_error(q4._extract_phase_attestation, {"mode": "generate"}, phase_scope="all")
    _raises_value_error(q4._extract_phase_attestation, {"attention_mode": "pcp"}, phase_scope="all")

    # Dispatch decode rejects chunked attestation true and invalid PCP metadata.
    key = "qsa.attention.decode@phase=decode"
    qsa_entry = fixture_prov.operators[key]
    bad_aux = dict(qsa_entry.auxiliary_evidence)
    bad_aux["dispatch.provenance_source"] = "vllm"
    bad_aux["dispatch.attention_phase"] = "decode"
    bad_aux["dispatch.chunked_prefill_attested"] = "true"
    verdict = _strict(_set_entry(fixture_prov, key, _replace_aux(qsa_entry, bad_aux)))
    assert q4.OPERATOR_PHASE_MISMATCH in _codes(verdict)
    pcp_aux = dict(qsa_entry.auxiliary_evidence)
    pcp_aux.update(
        {
            "dispatch.provenance_source": "vllm",
            "dispatch.attention_phase": "decode",
            "dispatch.pcp_cp_world_size": "junk",
            "dispatch.pcp_cp_rank": "junk",
            "dispatch.pcp_kv_storage": "junk",
            "dispatch.pcp_attention_queries": "junk",
            "dispatch.pcp_attention_merge": "junk",
        }
    )
    verdict = _strict(_set_entry(fixture_prov, key, _replace_aux(qsa_entry, pcp_aux)))
    assert q4.OPERATOR_PHASE_MISMATCH in _codes(verdict)

    # Non-split entry fallback true with split fallback false is allowed.
    split_entry = fixture_prov.operators["gemm"]
    fb_entry = replace(split_entry, fallback=True, fallback_reasons=("non-split fallback",))
    verdict = _strict(_set_entry(fixture_prov, "gemm", fb_entry))
    assert q4.OPERATOR_FALLBACK in _codes(verdict)
    assert q4.OPERATOR_SPLIT_MISMATCH not in _codes(verdict)

    # QSA-prefixed descriptor reusing semantic_op=attention is not flagged and
    # validates strict-positive through the dispatch adapter.
    qsa_actual = fixture_prov.operators["qsa.attention.decode@phase=decode"]
    qsa_descriptor_payload = _qsa_source(
        qsa_actual,
        semantic_instance={
            "backend_id": "qwen4.qsa.attention",
            "semantic_op": "attention",
            "implementation_reference": "qwen4.qsa.attention.op",
        },
    )
    qsa_record = _dispatch(qsa_descriptor_payload, _qsa_dispatch_kwargs(qsa_actual))
    qsa_verdict = _strict(_set_entry(fixture_prov, qsa_record.operator_key, qsa_record.entry))
    assert qsa_verdict.passed, qsa_verdict.issues

    # Immutable mappings prevent stale-fingerprint mutation.
    with pytest.raises(TypeError):
        fixture_prov.operators["injected"] = base  # type: ignore[index]
    with pytest.raises(TypeError):
        base.auxiliary_evidence["injected"] = "true"  # type: ignore[index]
    assert fixture_prov.operators["gemm"] is base


def test_review39_p1_2_backend_and_flag_conflicts(fixture_catalog, fixture_prov):
    base = fixture_prov.operators["gemm"]
    dispatch_kwargs = _dispatch_kwargs(base, provenance_source="registry")
    good_payload = _registry_payload(base)
    good_record = _dispatch(good_payload, dispatch_kwargs)
    assert good_record.entry.actual_backend == base.actual_backend

    # Top-level qualified backend cannot hide a conflicting nested operator backend.
    _raises_dispatch(
        {**good_payload, "execution": {"operator": {"actual_backend": "torch.reference"}}},
        dispatch_kwargs,
    )
    # Packed sequence consistency is checked even when a higher path exists.
    _raises_dispatch(
        {
            **good_payload,
            "execution": {
                "sequences": [
                    {"operator": {"actual_backend": "core.a.v1"}},
                    {"operator": {"actual_backend": "core.b.v1"}},
                ]
            },
        },
        dispatch_kwargs,
    )
    _raises_dispatch(
        {
            **good_payload,
            "execution": {
                "sequences": [
                    {"operator": {"actual_backend": base.actual_backend}},
                    {"operator": {}},
                ]
            },
        },
        dispatch_kwargs,
    )

    # Source production/reference flags cannot be overridden by explicit arguments.
    flagged_payload = {
        **good_payload,
        "execution": {
            "operator": {
                "actual_backend": base.actual_backend,
                "production_ready": False,
                "reference_only": True,
            }
        },
    }
    _raises_dispatch(
        flagged_payload, {**dispatch_kwargs, "production_ready": True, "reference_only": False}
    )
    flagged_no_cap = {k: v for k, v in flagged_payload.items() if k != "capability"}
    _raises_dispatch(
        flagged_no_cap, {**dispatch_kwargs, "production_ready": True, "reference_only": False}
    )
    # profile_only source is never real execution evidence.
    _raises_dispatch(
        {
            **good_payload,
            "execution": {"profile_only": True, "actual_backend": base.actual_backend},
        },
        dispatch_kwargs,
    )

    # Wrapper and component backends may legally differ when both are qualified
    # non-reference identities; the component is selected for the GEMM role.
    wrapper_payload = {
        "requested_backend": "auto",
        "interface": "vllm.qwen3.mlp.forward",
        "fallback": False,
        "execution": {
            "actual_backend": "rlkernel.cuda.det_gemm_swiglu",
            "gemm_backend": base.actual_backend,
            "runtime_platform": "cuda",
        },
    }
    wrapper_kwargs = dict(dispatch_kwargs)
    wrapper_kwargs["provenance_source"] = "vllm"
    wrapper_record = _dispatch(
        wrapper_payload, {**wrapper_kwargs, "production_ready": True, "reference_only": False}
    )
    assert wrapper_record.entry.actual_backend == base.actual_backend
    assert wrapper_record.entry.auxiliary_evidence["vllm.execution.actual_backend"] == (
        "rlkernel.cuda.det_gemm_swiglu"
    )
    wrapper_verdict = _strict(
        _set_entry(fixture_prov, wrapper_record.operator_key, wrapper_record.entry)
    )
    assert wrapper_verdict.passed, wrapper_verdict.issues

    # OperatorReadback adapter applies the same backend/flag/profile checks.
    make_readback = _bind_make_readback(base)

    readback_kwargs = _readback_kwargs(base)
    _raises_readback(
        make_readback,
        {
            "platform": "cuda",
            "actual_backend": base.actual_backend,
            "execution": {"operator": {"actual_backend": "torch.reference"}},
            "fallback": False,
        },
        {**readback_kwargs, "production_ready": True, "reference_only": False},
    )
    _raises_readback(
        make_readback,
        {
            "platform": "cuda",
            "actual_backend": base.actual_backend,
            "execution": {
                "sequences": [
                    {"operator": {"actual_backend": "a.v1"}},
                    {"operator": {"actual_backend": "b.v1"}},
                ]
            },
            "fallback": False,
        },
        {**readback_kwargs, "production_ready": True, "reference_only": False},
    )
    _raises_readback(
        make_readback,
        {
            "platform": "cuda",
            "execution": {
                "actual_backend": base.actual_backend,
                "production_ready": False,
                "reference_only": True,
            },
            "fallback": False,
        },
        {**readback_kwargs, "production_ready": True, "reference_only": False},
    )
    _raises_readback(
        make_readback,
        {
            "platform": "cuda",
            "execution": {"profile_only": True, "actual_backend": base.actual_backend},
            "fallback": False,
        },
        {**readback_kwargs, "production_ready": True, "reference_only": False},
    )

    # Serialized records preserve fail-closed source flag/profile evidence.
    for aux_key, aux_value, code in (
        (
            "operator_readback.provenance.execution.production_ready",
            "false",
            q4.OPERATOR_NOT_PRODUCTION_READY,
        ),
        (
            "operator_readback.provenance.execution.reference_only",
            "true",
            q4.OPERATOR_REFERENCE_ONLY,
        ),
        ("dispatch.execution.profile_only", "true", q4.OPERATOR_POLICY_MISMATCH),
        (
            "operator_readback.provenance.execution.operator.actual_backend",
            "torch.reference",
            q4.OPERATOR_REFERENCE_ONLY,
        ),
        (
            "operator_readback.provenance.execution.operator.actual_backend",
            "rlkernel.other.v1",
            q4.OPERATOR_POLICY_MISMATCH,
        ),
        (
            "operator_readback.provenance.execution.actual_backend",
            "torch.reference",
            q4.OPERATOR_REFERENCE_ONLY,
        ),
    ):

        verdict = _strict(_set_entry(fixture_prov, "gemm", _with_aux(base, {aux_key: aux_value})))
        assert code in _codes(verdict)
    wrapper_aux = {
        **base.auxiliary_evidence,
        "vllm.execution.actual_backend": "rlkernel.cuda.det_gemm_swiglu",
    }
    verdict = _strict(_set_entry(fixture_prov, "gemm", _replace_aux(base, wrapper_aux)))
    assert verdict.passed, verdict.issues


def test_review39_p1_3_operator_readback_phase_attribution(fixture_prov):
    from rl_engine.integrations.common.runtime import OperatorReadback

    base = fixture_prov.operators["gemm"]

    def make_readback(phase_fields):
        return OperatorReadback(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance={
                "platform": "cuda",
                "execution": {"actual_backend": base.actual_backend, **phase_fields},
                "fallback": False,
            },
        )

    adapter_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )
    # Source phase evidence cannot be attributed to a contradictory declared phase.
    _raises_readback(
        make_readback,
        {"attention_phase": "prefill"},
        {"phase_scope": "phase:decode", **adapter_kwargs},
    )
    _raises_readback(
        make_readback,
        {"attention_phase": "mixed"},
        {"phase_scope": "phase:decode", **adapter_kwargs},
    )
    _raises_readback(
        make_readback,
        {"attention_mode": "prefill"},
        {"phase_scope": "phase:decode", **adapter_kwargs},
    )
    _raises_readback(
        make_readback,
        {"captured_attention_phases": ["prefill", "decode"]},
        {"phase_scope": "phase:decode", **adapter_kwargs},
    )
    matching = _readback(
        make_readback,
        {"attention_phase": "prefill"},
        {"phase_scope": "phase:prefill", **adapter_kwargs},
    )
    assert matching.entry.phase_scope == "phase:prefill"
    assert (
        matching.entry.auxiliary_evidence["operator_readback.provenance.execution.attention_phase"]
        == "prefill"
    )
    # Generic operator readback without phase fields still uses explicit phase_scope.
    generic = _readback(make_readback, {}, {"phase_scope": "phase:decode", **adapter_kwargs})
    assert generic.entry.phase_scope == "phase:decode"

    # Serialized entries with flattened source phase evidence are checked too.
    operators = dict(fixture_prov.operators)
    operators.pop("gemm")
    good_aux = {
        **base.auxiliary_evidence,
        "operator_readback.provenance.execution.attention_phase": "decode",
    }
    good_entry = replace(base, phase_scope="phase:decode", auxiliary_evidence=good_aux)
    operators["gemm@phase=decode"] = good_entry
    good_prov = _resign(fixture_prov, operators=operators)
    verdict = _strict(good_prov)
    assert verdict.passed, verdict.issues
    for aux_key, aux_value in (
        ("operator_readback.provenance.execution.attention_phase", "prefill"),
        ("operator_readback.provenance.execution.attention_phase", "mixed"),
        ("operator_readback.provenance.execution.attention_mode", "prefill"),
        ("operator_readback.provenance.execution.mode", "mixed"),
        ("operator_readback.provenance.execution.captured_attention_phases", '["prefill"]'),
        ("operator_readback.provenance.execution.chunked_prefill_attested", "true"),
        ("operator_readback.provenance.execution.prefill_request_count", "1"),
    ):
        aux = dict(good_aux)
        aux[aux_key] = aux_value
        bad = _set_entry(good_prov, "gemm@phase=decode", _replace_aux(good_entry, aux))
        _assert_code(bad, q4.OPERATOR_PHASE_MISMATCH)


def test_review4_round1_source_field_alias_cross_checks(fixture_catalog, fixture_prov):
    base = fixture_prov.operators["gemm"]
    base_payload = _registry_payload(base)
    dispatch_kwargs = _dispatch_kwargs(base, production_ready=True, reference_only=False)
    readback_kwargs = _readback_kwargs(base, production_ready=True, reference_only=False)

    make_readback = _bind_make_readback(base)

    alias_conflicts = (
        {"Accumulator_Dtype": "float16"},
        {"execution.operator.accumulator_dtype": "float16"},
        {"Execution": {"Operator": {"Accumulator_Dtype": "float16"}}},
        {"contract": {"Reduction": {"Acc_Dtype": "float16"}}},
        {"split_kv_accum_dtype": "float16"},
        {"Kernel_ID": "kernel.other.v1"},
        {"execution.operator.kernel_id": "kernel.other.v1"},
        {"Execution": {"Operator": {"Schedule_ID": "schedule.other.v1"}}},
        {"Requested_Backend": "rl_kernel"},
        {"execution.operator.requested_backend": "rl_kernel"},
        {"execution": {"Platform": "rocm"}},
        {"Execution": {"Platform": "rocm"}},
        {
            "execution": {
                "operator": {"core_actual_backends": [base.actual_backend]},
                "Operator": {"Core_Actual_Backends": ["rlkernel.other.v1"]},
            }
        },
    )
    for extra in alias_conflicts:
        payload = {**base_payload, **extra}
        _raises_dispatch(payload, dispatch_kwargs)
        _raises_readback(
            make_readback,
            {k: v for k, v in payload.items() if k != "requested_backend"},
            readback_kwargs,
        )

    # Matching case/dotted/nested aliases remain accepted and cross-checked.
    consistent_payload = {
        **base_payload,
        "Accumulator_Dtype": "FLOAT32",
        "Kernel_ID": base.kernel_id,
        "Schedule_ID": base.schedule_id,
        "Requested_Backend": "auto",
        "Execution": {
            "Operator": {
                "Accumulator_Dtype": "fp32",
                "Kernel_ID": base.kernel_id,
                "Schedule_ID": base.schedule_id,
                "Requested_Backend": "auto",
            },
            "Platform": "cuda",
        },
        "Contract": {"Reduction": {"Acc_Dtype": "fp32"}},
    }
    dispatch_record = _dispatch(consistent_payload, dispatch_kwargs)
    verdict = _strict(_set_entry(fixture_prov, "gemm", dispatch_record.entry))
    assert verdict.passed, verdict.issues
    readback_record = _readback(
        make_readback,
        {k: v for k, v in consistent_payload.items() if k != "requested_backend"},
        {**readback_kwargs, "requested_backend": "auto"},
    )
    verdict = _strict(_set_entry(fixture_prov, "gemm", readback_record.entry))
    assert verdict.passed, verdict.issues

    # Case-alias route targets are recorded and then rejected by strict route rules.
    target_record = _dispatch({**base_payload, "Target": "rollout"}, dispatch_kwargs)
    assert target_record.entry.auxiliary_evidence["dispatch.target"] == "rollout"
    _assert_entry_code(fixture_prov, "gemm", target_record.entry, q4.OPERATOR_ROUTE_MISMATCH)


def test_review6_p1_1_sequence_fields_and_malformed_suffix_paths(fixture_catalog, fixture_prov):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )

    def strict_for(entry):
        return _strict(_set_entry(fixture_prov, "gemm", entry))

    def issue_codes(verdict):
        return sorted({issue.code for issue in verdict.issues})

    def both_records(payload, *, aux=None):
        dk = dispatch_kwargs if aux is None else {**dispatch_kwargs, "auxiliary_evidence": aux}
        rk = readback_kwargs if aux is None else {**readback_kwargs, "auxiliary_evidence": aux}
        return (
            _dispatch(payload, dk),
            _readback(
                make_readback, {k: v for k, v in payload.items() if k != "requested_backend"}, rk
            ),
        )

    # execution.sequences[0] direct fields are visible to both raw adapters and
    # fail closed with the same normalized path depth as flattened aux keys.
    for field, bad, good, expected_code in (
        ("accumulator_dtype", "float16", "fp32", q4.OPERATOR_ACCUMULATOR_DTYPE),
        ("kernel_id", "kernel.other.v1", base.kernel_id, q4.OPERATOR_POLICY_MISMATCH),
        ("schedule_id", "schedule.other.v1", base.schedule_id, q4.OPERATOR_POLICY_MISMATCH),
    ):
        bad_payload = {**base_payload, "execution": {"sequences": [{field: bad}]}}
        _raises_dispatch(bad_payload, dispatch_kwargs)
        _raises_readback(
            make_readback,
            {k: v for k, v in bad_payload.items() if k != "requested_backend"},
            readback_kwargs,
        )
        good_payload = {**base_payload, "execution": {"sequences": [{field: good}]}}
        for record in both_records(good_payload):
            verdict = strict_for(record.entry)
            assert verdict.passed, (field, verdict.issues)

        aux_key = f"vllm.execution.sequences.0.{field}"
        bad_entry = _with_aux(base, {aux_key: bad})
        verdict = strict_for(bad_entry)
        assert not verdict.passed
        assert expected_code in issue_codes(verdict), (aux_key, verdict.issues)
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, "gemm", bad_entry).to_json()
        )
        serialized_verdict = _strict(serialized)
        assert not serialized_verdict.passed
        assert expected_code in issue_codes(serialized_verdict)
        _raises_value_error(
            q4.aggregate_role_readbacks,
            "gemm",
            {"gemm": bad_entry},
            observed_phases=("decode",),
            match=expected_code,
        )
        for record in both_records(base_payload, aux={aux_key: bad}):
            candidate_verdict = strict_for(record.entry)
            assert expected_code in issue_codes(candidate_verdict), candidate_verdict.issues
            _raises_value_error(
                q4.aggregate_role_readbacks,
                "gemm",
                {"gemm": record.entry},
                observed_phases=("decode",),
                match=expected_code,
            )

        good_entry = _with_aux(base, {aux_key: good})
        assert strict_for(good_entry).passed
        good_serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, "gemm", good_entry).to_json()
        )
        assert _strict(good_serialized).passed
        for record in both_records(base_payload, aux={aux_key: good}):
            assert strict_for(record.entry).passed, (field, record.entry.auxiliary_evidence)

    # Dotted and nested malformed suffixes inside opaque/hashed scopes fail
    # closed on raw, caller aux, serialized, and aggregate paths.
    for field in ("kernel_id", "accumulator_dtype", "requested_backend"):
        dotted_payload = {**base_payload, f"semantic_instance.{field}.note": "bad"}
        nested_payload = {**base_payload, "semantic_instance": {field: {"note": "bad"}}}
        for payload in (dotted_payload, nested_payload):
            for fn in (
                lambda p=payload: _dispatch(p, dispatch_kwargs),
                lambda p=payload: _readback(
                    make_readback,
                    {k: v for k, v in p.items() if k != "requested_backend"},
                    readback_kwargs,
                ),
            ):
                _raises_value_error(fn)

        aux_key = f"vllm.semantic_instance.{field}.note"
        bad_entry = _with_aux(base, {aux_key: "bad"})
        verdict = strict_for(bad_entry)
        assert not verdict.passed
        assert q4.OPERATOR_POLICY_INVALID in issue_codes(verdict), (aux_key, verdict.issues)
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, "gemm", bad_entry).to_json()
        )
        serialized_verdict = _strict(serialized)
        assert q4.OPERATOR_POLICY_INVALID in issue_codes(serialized_verdict)
        _raises_value_error(
            q4.aggregate_role_readbacks,
            "gemm",
            {"gemm": bad_entry},
            observed_phases=("decode",),
            match="OPERATOR_POLICY_INVALID",
        )
        for record in both_records(base_payload, aux={aux_key: "bad"}):
            candidate_verdict = strict_for(record.entry)
            assert q4.OPERATOR_POLICY_INVALID in issue_codes(candidate_verdict)
            _raises_value_error(
                q4.aggregate_role_readbacks,
                "gemm",
                {"gemm": record.entry},
                observed_phases=("decode",),
                match="OPERATOR_POLICY_INVALID",
            )

    # Depth >= 3 hashed-scope malformed suffixes agree across raw and aux paths.
    for extra in (
        {"execution": {"operator": {"details": {"kernel_id": {"note": "bad"}}}}},
        {"execution.operator.details.kernel_id.note": "bad"},
    ):
        payload = {**base_payload, **extra}
        _raises_dispatch(payload, dispatch_kwargs)
        _raises_readback(
            make_readback,
            {k: v for k, v in payload.items() if k != "requested_backend"},
            readback_kwargs,
        )
    hashed_aux_key = "vllm.execution.operator.details.kernel_id.note"
    hashed_entry = _with_aux(base, {hashed_aux_key: "bad"})
    verdict = strict_for(hashed_entry)
    assert q4.OPERATOR_POLICY_INVALID in issue_codes(verdict), verdict.issues
    serialized = q4.Qwen4RuntimeProvenance.from_json(
        _set_entry(fixture_prov, "gemm", hashed_entry).to_json()
    )
    assert q4.OPERATOR_POLICY_INVALID in issue_codes(_strict(serialized))
    _raises_value_error(
        q4.aggregate_role_readbacks,
        "gemm",
        {"gemm": hashed_entry},
        observed_phases=("decode",),
        match="OPERATOR_POLICY_INVALID",
    )


def test_review6_p1_2_high_priority_backend_masks_scalar_alias_conflict(fixture_prov):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )

    # A valid higher-priority top-level actual_backend must not skip scalar
    # case/dotted alias consistency checks, regardless of key order or hashing.
    for meta_key, meta_value in (("meta", {"note": 1}), ("meta.note", 1), (None, None)):
        items = [("operator", base.actual_backend), ("Operator", "torch.reference")]
        if meta_key is not None:
            items.append((meta_key, meta_value))
        for order in itertools.permutations(items):
            payload = {
                **base_payload,
                "actual_backend": base.actual_backend,
                "execution": dict(order),
            }
            _raises_dispatch(payload, dispatch_kwargs, match="conflicting scalar actual backend")
            _raises_readback(
                make_readback,
                {k: v for k, v in payload.items() if k != "requested_backend"},
                readback_kwargs,
                match="conflicting scalar actual backend",
            )
            _raises_value_error(
                rb.extract_actual_backend,
                payload,
                role="gemm",
                match="conflicting scalar actual backend",
            )

    # Blank/whitespace scalar alias evidence is rejected consistently regardless
    # of higher-priority direct backend or dotted-key hashing.
    for blank in ("", "   "):
        for meta_key in ("meta", "meta.note"):
            meta_value = {"note": 1} if meta_key == "meta" else 1
            payload = {
                **base_payload,
                "actual_backend": base.actual_backend,
                "execution": {
                    "operator": blank,
                    "Operator": base.actual_backend,
                    meta_key: meta_value,
                },
            }
            _raises_dispatch(payload, dispatch_kwargs, match="invalid scalar backend")
            _raises_readback(
                make_readback,
                {k: v for k, v in payload.items() if k != "requested_backend"},
                readback_kwargs,
                match="invalid scalar backend",
            )
            _raises_value_error(
                rb.extract_actual_backend, payload, role="gemm", match="invalid scalar backend"
            )

    # Matching scalar aliases remain accepted before/after flattening hashes the
    # execution mapping, and JSON roundtrip keeps the same positive verdict.
    for meta_key, meta_value in (("meta", {"note": 1}), ("meta.note", 1), (None, None)):
        execution = {"operator": base.actual_backend, "Operator": base.actual_backend}
        if meta_key is not None:
            execution[meta_key] = meta_value
        payload = {**base_payload, "actual_backend": base.actual_backend, "execution": execution}
        for record in (
            _dispatch(payload, dispatch_kwargs),
            _readback(
                make_readback,
                {k: v for k, v in payload.items() if k != "requested_backend"},
                readback_kwargs,
            ),
        ):
            verdict = _strict(_set_entry(fixture_prov, "gemm", record.entry))
            assert verdict.passed, verdict.issues
            serialized = q4.Qwen4RuntimeProvenance.from_json(
                _set_entry(fixture_prov, "gemm", record.entry).to_json()
            )
            serialized_verdict = _strict(serialized)
            assert serialized_verdict.passed, serialized_verdict.issues
            aggregate = q4.aggregate_role_readbacks(
                "gemm", {"gemm": record.entry}, observed_phases=("decode",)
            )
            assert _strict(_set_entry(fixture_prov, "gemm", aggregate)).passed


def test_review10_raw_scalar_bypass_rejected_across_adapters(fixture_catalog, fixture_prov):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    for raw_extra in (
        {"operator": "torch.reference"},
        {"execution": {"operator": "torch.reference"}},
        {"operator": "unknown"},
        {"execution": {"operator": "unknown"}},
        {"operator": "a.v1", "operator.actual_backend": base.actual_backend},
    ):
        payload = {**base_payload, **raw_extra}
        _raises_dispatch(payload, dispatch_kwargs)
        readback_payload = {k: v for k, v in payload.items() if k != "requested_backend"}
        _raises_readback(make_readback, readback_payload, readback_kwargs)
        _raises_value_error(rb.extract_actual_backend, payload, role="gemm")


def test_review10_real_wrapper_and_provider_scalar_shapes_remain_strict_valid(
    fixture_catalog, fixture_prov
):
    base, base_payload, dispatch_kwargs, _, _ = _review5_gemm_bundle(fixture_prov)
    payload = {
        **base_payload,
        "interface": "vllm.qwen3.mlp.forward",
        "operator": "rlkernel.ffn.qwen3.deterministic.v1",
        "fallback": False,
        "execution": {
            "actual_backend": "rlkernel.cuda.det_gemm_swiglu",
            "gemm_backend": base.actual_backend,
            "runtime_platform": "cuda",
        },
    }
    record = _dispatch(payload, dispatch_kwargs)
    assert record.entry.actual_backend == base.actual_backend
    assert record.entry.auxiliary_evidence["megatron.execution.actual_backend"] == (
        "rlkernel.cuda.det_gemm_swiglu"
    )
    verdict = _strict(_set_entry(fixture_prov, "gemm", record.entry))
    assert verdict.passed, verdict.issues


def test_review10_blank_reason_rejections_all_entrypoints(
    fixture_catalog, fixture_prov, monkeypatch
):
    base = fixture_prov.operators["gemm"]
    for blank in ("", " ", "\t"):
        _raises_value_error(replace, base, fallback_reasons=(blank,))
        _raises_value_error(replace, base, prior_rejections=(blank,))
        _raises_value_error(
            q4.Qwen4OperatorEntry.from_dict, {**base.to_dict(), "fallback_reasons": [blank]}
        )
        _raises_value_error(
            q4.Qwen4OperatorEntry.from_dict, {**base.to_dict(), "prior_rejections": [blank]}
        )
        _raises_value_error(replace, _disabled_split(), fallback_reasons=(blank,))
        _raises_value_error(
            rb.SplitPolicyReadback.from_dict,
            {**_disabled_split().to_dict(), "fallback_reasons": [blank]},
        )
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    readback_payload = {k: v for k, v in base_payload.items() if k != "requested_backend"}
    for blank in ("", " ", "\t"):
        _raises_dispatch({**base_payload, "fallback_reasons": [blank]}, dispatch_kwargs)
        _raises_readback(
            make_readback, {**readback_payload, "prior_rejections": [blank]}, readback_kwargs
        )
    from rl_engine.ops.gemm import det_gemm as gemm_mod

    monkeypatch.setattr(gemm_mod, "det_gemm_backend_id", lambda: "rlkernel.det_gemm.sm90.v1")
    monkeypatch.setattr(gemm_mod, "det_gemm_fallback_reason", lambda: None)
    for blank in ("", " ", "\t"):
        _raises_value_error(
            q4.operator_backend_from_gemm_backend,
            role="gemm",
            layer_scope="all_layers",
            phase_scope="all",
            platform="cuda",
            kernel_id=base.kernel_id,
            schedule_id=base.schedule_id,
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            requested_backend="auto",
            fallback=False,
            fallback_reasons=(blank,),
            production_ready=True,
            reference_only=False,
            gemm_sm90_probe=lambda: True,
        )


def test_review10_typed_unresolved_backend_and_probe_exception_scope(
    fixture_catalog, fixture_prov, monkeypatch
):
    assert issubclass(rb.ActualBackendUnresolvedError, ValueError)
    with pytest.raises(rb.ActualBackendUnresolvedError):
        rb.extract_actual_backend({}, role="gemm")
    base, _, _, readback_kwargs, make_readback = _review5_gemm_bundle(fixture_prov)
    minimal = {"platform": "cuda", "fallback": False}
    record = _readback(make_readback, {**minimal, "target": "training"}, readback_kwargs)
    assert record.entry.actual_backend == base.actual_backend
    assert record.entry.auxiliary_evidence["operator_readback.actual_backend_source"] == (
        "readback.backend_id"
    )
    _raises_readback(
        make_readback,
        {
            **minimal,
            "target": "training",
            "operator": base.actual_backend,
            "Operator": "torch.reference",
        },
        readback_kwargs,
        match="conflicting scalar actual backend evidence",
    )

    import sys
    import types

    import rl_engine.backends as backends_package

    fake_module = types.ModuleType("rl_engine.backends.extension")

    def runtime_boom():
        raise RuntimeError("missing extension entrypoint")

    def value_boom():
        raise ValueError("unexpected probe failure")

    fake_module._C = types.SimpleNamespace(det_gemm_sm90_compiled=runtime_boom)
    fake_module._EXT_AVAILABLE = True
    monkeypatch.setitem(sys.modules, "rl_engine.backends.extension", fake_module)
    monkeypatch.setattr(backends_package, "extension", fake_module, raising=False)
    assert q4._default_sm90_probe() is False
    fake_module._C = types.SimpleNamespace(det_gemm_sm90_compiled=value_boom)
    _raises_value_error(q4._default_sm90_probe, match="unexpected probe failure")
