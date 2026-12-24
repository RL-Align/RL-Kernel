# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Declared capability dimensions on the semantic operator catalog (RFC #642 task 50).

A request constrains a dimension only when it sets it; a backend answers with
what it declared. "Not declared" is not "supported": a constrained dimension
that the descriptor never declared fails under its own name, so a phase or a
gradient requirement cannot be satisfied by evidence from another one.
"""

from __future__ import annotations

from dataclasses import fields

import pytest
import torch

from rl_engine.reference.logprob.logp import NativeLogpOp
from rl_engine.runtime.operators import selected_logprobs_with_operator
from rl_engine.runtime.performance.schema import ExecutionPhase
from rl_engine.runtime.registry import KernelRegistry
from rl_engine.runtime.semantic_registry import (
    OperatorBackendDescriptor,
    OperatorFallbackPolicy,
    OperatorLifecycle,
    OperatorRequirements,
    OperatorResolutionError,
    OperatorResolutionPolicy,
    SemanticOperatorCatalog,
)

CAPABILITIES = ("phase", "state_dtype", "gradient", "numerical_profile")


def _descriptor(**overrides) -> OperatorBackendDescriptor:
    values = dict(
        semantic_op="selected_logprob",
        backend_id="rlkernel.reference_logp",
        supported_targets=frozenset({"training", "rollout"}),
        supported_devices=frozenset({"cuda"}),
        supported_dtypes=frozenset({"bfloat16"}),
        supported_topologies={"*": "*"},
        determinism_or_alignment_properties={"strict_observable": True},
        lifecycle=OperatorLifecycle.PROCESS,
        implementation_class_or_factory="rl_engine.utils.logger.logger",
        fallback_policy=OperatorFallbackPolicy.ERROR,
        version_or_build_fingerprint="reference-logp-v1",
        supported_phases=frozenset({"train"}),
        supported_state_dtypes=frozenset({"float32"}),
        supports_gradients=True,
        numerical_profiles=frozenset({"strict-bf16-v1"}),
    )
    values.update(overrides)
    return OperatorBackendDescriptor(**values)


def _requirements(**overrides) -> OperatorRequirements:
    values = dict(device="cuda", dtype="bfloat16")
    values.update(overrides)
    return OperatorRequirements(**values)


def _resolve(
    descriptor: OperatorBackendDescriptor | None = None,
    requirements: OperatorRequirements | None = None,
    policy: OperatorResolutionPolicy | None = None,
):
    catalog = SemanticOperatorCatalog([descriptor or _descriptor()])
    return catalog.session(policy).resolve(
        semantic_op="selected_logprob",
        requested_backend="rlkernel.reference_logp",
        target="training",
        requirements=requirements or _requirements(),
    )


def _decisions(resolution) -> dict[str, object]:
    return {item.capability: item for item in resolution.trace.capability_decisions}


def test_requirements_normalize_capability_values():
    requirements = _requirements(
        phase=" train ",
        state_dtype="fp32",
        gradient=True,
        numerical_profile=" Strict-BF16-v1 ",
    )

    assert requirements.phase == "train"
    assert requirements.state_dtype == "float32"
    assert requirements.gradient is True
    assert requirements.numerical_profile == "strict-bf16-v1"


@pytest.mark.parametrize(
    ("phase", "canonical"),
    [
        (ExecutionPhase.TRAIN, "train"),
        (ExecutionPhase.PREFILL, "prefill"),
        (ExecutionPhase.DECODE, "decode"),
        (ExecutionPhase.VERIFY, "verify"),
    ],
)
def test_requirements_accept_the_performance_schema_phase_enum(phase, canonical):
    assert _requirements(phase=phase).phase == canonical


def test_performance_schema_phase_enum_resolves_against_the_declared_phase():
    resolution = _resolve(requirements=_requirements(phase=ExecutionPhase.TRAIN))

    assert _decisions(resolution)["phase"].passed is True


def test_requirements_reject_an_unknown_phase():
    with pytest.raises(ValueError, match="unsupported execution phase"):
        _requirements(phase="serving")


@pytest.mark.parametrize(
    ("dimension", "value", "message"),
    [
        ("phase", "*", "must be a concrete value"),
        ("phase", "any", "must be a concrete value"),
        ("phase", "   ", "unsupported execution phase"),
        ("state_dtype", "*", "must be a concrete value"),
        ("state_dtype", "any", "must be a concrete value"),
        ("state_dtype", "   ", "must be a concrete value"),
        ("numerical_profile", "*", "must be a concrete value"),
        ("numerical_profile", "any", "must be a concrete value"),
        ("numerical_profile", "   ", "must not be empty"),
    ],
)
def test_requirements_reject_a_non_concrete_value(dimension, value, message):
    # A wildcard or an empty value is a declaration, not a request: accepting
    # it here would let a requirement match nothing (or everything) by accident.
    with pytest.raises(ValueError, match=message):
        _requirements(**{dimension: value})


def test_requirements_reject_a_non_boolean_gradient():
    with pytest.raises(TypeError, match="gradient must be a bool or None"):
        _requirements(gradient=1)


def test_requirements_reject_an_empty_numerical_profile():
    with pytest.raises(ValueError, match="numerical profile must not be empty"):
        _requirements(numerical_profile="   ")


def test_capability_fields_stay_keyword_only_and_keep_the_positional_schema():
    # ``schema_version`` must remain the fifth positional argument so an
    # existing positional caller keeps binding it there.
    requirements = OperatorRequirements("cuda", "bfloat16", {}, {}, "custom-schema")

    assert requirements.schema_version == "custom-schema"
    assert requirements.phase is None
    for name in CAPABILITIES:
        assert next(item for item in fields(OperatorRequirements) if item.name == name).kw_only


def test_descriptor_keeps_its_positional_schema():
    descriptor = OperatorBackendDescriptor(
        "selected_logprob",
        "rlkernel.reference_logp",
        frozenset({"training"}),
        frozenset({"cuda"}),
        frozenset({"bfloat16"}),
        {"*": "*"},
        {"strict_observable": True},
        OperatorLifecycle.PROCESS,
        "rl_engine.utils.logger.logger",
        OperatorFallbackPolicy.ERROR,
        "reference-logp-v1",
        False,
        "custom-schema",
    )

    assert descriptor.schema_version == "custom-schema"
    assert descriptor.supported_phases == frozenset()


@pytest.mark.parametrize(
    "field_name",
    [
        "supported_targets",
        "supported_devices",
        "supported_dtypes",
        "supported_phases",
        "supported_state_dtypes",
        "numerical_profiles",
    ],
)
def test_descriptor_rejects_a_bare_string_for_a_declaration_set(field_name):
    # A single string would be split into characters and never match.
    with pytest.raises(TypeError, match=field_name):
        _descriptor(**{field_name: "float16"})


def test_descriptor_normalizes_the_declared_capabilities():
    descriptor = _descriptor(
        supported_phases=frozenset({"training", "prefill"}),
        supported_state_dtypes=frozenset({"fp32"}),
        numerical_profiles=frozenset({" Strict-BF16-v1 "}),
    )

    assert descriptor.supported_phases == frozenset({"train", "prefill"})
    assert descriptor.supported_state_dtypes == frozenset({"float32"})
    assert descriptor.numerical_profiles == frozenset({"strict-bf16-v1"})


def test_requirements_that_constrain_nothing_add_no_capability_decisions():
    resolution = _resolve()

    assert set(_decisions(resolution)).isdisjoint(CAPABILITIES)


def test_declared_capabilities_resolve_by_name():
    resolution = _resolve(
        requirements=_requirements(
            phase="train",
            state_dtype="float32",
            gradient=True,
            numerical_profile="strict-bf16-v1",
        )
    )

    decisions = _decisions(resolution)
    for capability in CAPABILITIES:
        assert capability in decisions, capability
        assert decisions[capability].passed is True, capability


def test_gradient_false_is_a_forward_only_request():
    resolution = _resolve(
        descriptor=_descriptor(supports_gradients=None),
        requirements=_requirements(gradient=False),
    )

    assert "gradient" not in _decisions(resolution)


@pytest.mark.parametrize(
    ("capability", "requirement"),
    [
        ("phase", {"phase": "decode"}),
        ("state_dtype", {"state_dtype": "bfloat16"}),
        ("numerical_profile", {"numerical_profile": "loose-fp16"}),
    ],
)
def test_undeclared_capability_value_fails_under_its_own_name(capability, requirement):
    with pytest.raises(OperatorResolutionError, match=capability):
        _resolve(requirements=_requirements(**requirement))


def test_requested_gradient_without_a_declaration_fails():
    with pytest.raises(OperatorResolutionError, match="not declared"):
        _resolve(
            descriptor=_descriptor(supports_gradients=None),
            requirements=_requirements(gradient=True),
        )


def test_declared_missing_gradient_support_is_reported_as_unsupported():
    with pytest.raises(OperatorResolutionError, match="declares no gradient support"):
        _resolve(
            descriptor=_descriptor(supports_gradients=False),
            requirements=_requirements(gradient=True),
        )


def test_undeclared_phase_names_the_missing_declaration():
    with pytest.raises(OperatorResolutionError, match="not declared"):
        _resolve(
            descriptor=_descriptor(supported_phases=frozenset()),
            requirements=_requirements(phase="decode"),
        )


def test_declared_phase_mismatch_names_the_requested_value():
    with pytest.raises(OperatorResolutionError, match="'decode'"):
        _resolve(requirements=_requirements(phase="decode"))


def test_declared_value_mismatch_lists_the_declaration_deterministically():
    descriptor = _descriptor(supported_phases=frozenset({"prefill", "train"}))

    with pytest.raises(OperatorResolutionError) as caught:
        _resolve(descriptor=descriptor, requirements=_requirements(phase="decode"))

    assert "['prefill', 'train']" in str(caught.value)


def test_capability_failures_are_not_waived_by_a_non_strict_policy():
    with pytest.raises(OperatorResolutionError, match="phase"):
        _resolve(
            requirements=_requirements(phase="verify"),
            policy=OperatorResolutionPolicy(strict=False),
        )


@pytest.mark.parametrize("phase", [phase.value for phase in ExecutionPhase])
def test_wildcard_phase_accepts_every_requested_phase(phase):
    resolution = _resolve(
        descriptor=_descriptor(supported_phases=frozenset({"*"})),
        requirements=_requirements(phase=phase),
    )

    assert _decisions(resolution)["phase"].passed is True


def test_wildcard_declarations_accept_concrete_requests():
    resolution = _resolve(
        descriptor=_descriptor(
            supported_phases=frozenset({"*"}),
            supported_state_dtypes=frozenset({"*"}),
            numerical_profiles=frozenset({"*"}),
        ),
        requirements=_requirements(
            phase="decode",
            state_dtype="bfloat16",
            numerical_profile="bf16-strict-v1",
        ),
    )

    decisions = _decisions(resolution)
    for capability in ("phase", "state_dtype", "numerical_profile"):
        assert decisions[capability].passed is True, capability


def test_capability_dimensions_are_reported_in_serialized_records():
    requirements = _requirements(phase="training", gradient=True)
    descriptor = _descriptor()

    assert requirements.to_dict()["phase"] == "train"
    assert requirements.to_dict()["gradient"] is True
    assert requirements.schema_version == "rlkernel.semantic_operator.requirements.v1"
    assert descriptor.to_dict()["supported_phases"] == ["train"]
    assert descriptor.to_dict()["supports_gradients"] is True
    assert descriptor.schema_version == "rlkernel.semantic_operator.backend_descriptor.v1"


def test_unset_capability_fields_keep_the_v1_serialized_payload():
    requirements = _requirements()
    descriptor = OperatorBackendDescriptor(
        semantic_op="selected_logprob",
        backend_id="rlkernel.reference_logp",
        supported_targets=frozenset({"training", "rollout"}),
        supported_devices=frozenset({"cpu"}),
        supported_dtypes=frozenset({"float32"}),
        supported_topologies={"*": "*"},
        determinism_or_alignment_properties={"strict_observable": True},
        lifecycle=OperatorLifecycle.PROCESS,
        implementation_class_or_factory="rl_engine.utils.logger.logger",
        fallback_policy=OperatorFallbackPolicy.ERROR,
        version_or_build_fingerprint="reference-logp-v1",
    )

    requirement_payload = requirements.to_dict()
    assert set(requirement_payload) == {
        "device",
        "dtype",
        "topology",
        "alignment_properties",
        "schema_version",
    }
    descriptor_payload = descriptor.to_dict(include_descriptor_fingerprint=False)
    assert set(descriptor_payload) == {
        "semantic_op",
        "backend_id",
        "supported_targets",
        "supported_devices",
        "supported_dtypes",
        "supported_topologies",
        "determinism_or_alignment_properties",
        "lifecycle",
        "implementation_class_or_factory",
        "fallback_policy",
        "version_or_build_fingerprint",
        "is_smoke_only",
        "schema_version",
    }
    assert (
        descriptor.descriptor_fingerprint
        == "3c4c06c56588374694dc6efa62c8cc176e72496040bd2b0bbb1c2a531126f798"
    )


_ROLLOUT_TOPOLOGY = {
    "world_size": 1,
    "tensor_parallel_size": 1,
    "context_parallel_size": 1,
}
_TRAINING_TOPOLOGY = {"world_size": 1, "sharding": "unsharded"}


@pytest.mark.parametrize(
    ("backend_id", "target", "phase", "topology", "profile"),
    [
        (
            "rlkernel.reference_logp",
            "rollout",
            "decode",
            _ROLLOUT_TOPOLOGY,
            "pytorch.log_softmax_gather",
        ),
        (
            "rlkernel.reference_logp",
            "rollout",
            "prefill",
            _ROLLOUT_TOPOLOGY,
            "pytorch.log_softmax_gather",
        ),
        (
            "rlkernel.reference_logp",
            "training",
            "train",
            _TRAINING_TOPOLOGY,
            "pytorch.log_softmax_gather",
        ),
        (
            "pytorch-vocab-parallel-logp-ws2",
            "rollout",
            "decode",
            _ROLLOUT_TOPOLOGY,
            "fixed_global_vocab_tiles",
        ),
        (
            "pytorch-vocab-parallel-logp-ws2",
            "training",
            "train",
            _TRAINING_TOPOLOGY,
            "fixed_global_vocab_tiles",
        ),
    ],
)
def test_shipped_logprob_descriptors_resolve_declared_capabilities(
    backend_id,
    target,
    phase,
    topology,
    profile,
):
    session = KernelRegistry().semantic.session()
    resolution = session.resolve(
        semantic_op="selected_logprob",
        requested_backend=backend_id,
        target=target,
        requirements=_requirements(
            device="cpu",
            dtype="float32",
            topology=topology,
            alignment_properties={"deterministic": True},
            phase=phase,
            state_dtype="float32",
            gradient=True,
            numerical_profile=profile,
        ),
    )

    assert resolution.trace.status == "resolved"
    decisions = _decisions(resolution)
    for capability in CAPABILITIES:
        assert capability in decisions, capability
        assert decisions[capability].passed is True, capability


@pytest.mark.parametrize(
    ("target", "phase", "topology"),
    [
        ("rollout", "decode", _ROLLOUT_TOPOLOGY),
        ("rollout", "prefill", _ROLLOUT_TOPOLOGY),
        ("training", "train", _TRAINING_TOPOLOGY),
    ],
)
def test_shipped_reference_logprob_dispatches_and_runs_end_to_end(target, phase, topology):
    session = KernelRegistry().semantic.session()
    resolution = session.resolve(
        semantic_op="selected_logprob",
        requested_backend="rlkernel.reference_logp",
        target=target,
        requirements=_requirements(
            device="cpu",
            dtype="float32",
            topology=topology,
            alignment_properties={"deterministic": True},
            phase=phase,
            state_dtype="float32",
            gradient=True,
            numerical_profile="pytorch.log_softmax_gather",
        ),
    )
    operator = session.instantiate(resolution)

    assert isinstance(operator, NativeLogpOp)
    logits = torch.tensor(
        [[[1.0, 2.0, 0.0], [0.0, 3.0, 1.0]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    token_ids = torch.tensor([[1, 0]])
    output = selected_logprobs_with_operator(operator, logits, token_ids)
    expected = torch.gather(
        torch.log_softmax(logits.detach(), dim=-1),
        dim=-1,
        index=token_ids.unsqueeze(-1),
    ).squeeze(-1)
    torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-6)
    output.sum().backward()
    expected_grad = torch.nn.functional.one_hot(token_ids, num_classes=logits.shape[-1]).to(
        logits.dtype
    ) - torch.softmax(logits.detach(), dim=-1)
    assert logits.grad is not None
    torch.testing.assert_close(logits.grad, expected_grad, atol=1e-6, rtol=1e-6)


def test_shipped_undeclared_descriptors_fail_closed_for_capability_requests():
    catalog = KernelRegistry().semantic
    cases = (
        ("selected_logprob", "native", "training", "cpu", "float32", False),
        ("attention", "rlkernel.attention.deterministic.v1", "training", "cpu", "bfloat16", True),
        ("ffn", "rlkernel.ffn.qwen3.deterministic.v1", "training", "cuda", "bfloat16", True),
    )
    for semantic_op, backend_id, target, device, dtype, strict in cases:
        with pytest.raises(OperatorResolutionError, match="phase"):
            catalog.session().resolve(
                semantic_op=semantic_op,
                requested_backend=backend_id,
                target=target,
                requirements=_requirements(
                    device=device,
                    dtype=dtype,
                    phase="decode",
                    numerical_profile="pytorch.log_softmax_gather",
                ),
                strict=strict,
            )


def test_smoke_logprob_descriptors_declare_capability_dimensions():
    from rl_engine.validation.fixtures.smoke_ops import smoke_operator_descriptors

    for descriptor in smoke_operator_descriptors():
        assert descriptor.supported_phases == frozenset({"decode", "train"})
        assert descriptor.supported_state_dtypes == frozenset({"float32", "bfloat16", "float16"})
        assert descriptor.supports_gradients is True
        assert descriptor.numerical_profiles
