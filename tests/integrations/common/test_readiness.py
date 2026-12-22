# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Coverage for the strict-readiness verdict over a readback payload.

The verdict is the only machine check behind a "strict" claim, so each rule gets
a payload that violates exactly it: a hook that was never installed, a route that
never ran, a backend that is not the RL-Kernel one, a triton or non-CUDA/ROCm
execution, and a recorded fallback.
"""

from __future__ import annotations

import pytest

from rl_engine.integrations.common.readiness import selected_modules, strict_readiness_issues


def _operator(
    module: str, *, calls: int = 1, backend: str = "rlkernel.attention.fa4", **provenance
):
    return {
        "framework": "megatron",
        "target": "training",
        "module": module,
        "case_id": "R/R",
        "implementation": "rl_kernel",
        "backend_id": backend,
        "call_count": calls,
        "execution_mode": "eager",
        "provenance": {"runtime_platform": "cuda", **provenance},
    }


def _payload(*, modules=("attention", "ffn", "logp"), hooks=None, operators=None, fallbacks=()):
    cases = {}
    for module in ("attention", "ffn", "logp"):
        selected = "R/R" if module in modules else "P/P"
        cases[module] = {
            "module": module,
            "case_id": selected,
            "training_implementation": "rl_kernel" if selected == "R/R" else "production",
            "rollout_implementation": "rl_kernel" if selected == "R/R" else "production",
            "purpose": "test",
            "diagnostic_axes": [],
        }
    installed = {module: f"fake.{module}.forward" for module in modules}
    if hooks is not None:
        installed = hooks
    ran = {module: _operator(module) for module in modules}
    if operators is not None:
        ran = operators
    return {
        "framework": "megatron",
        "target": "training",
        "plan": {"schema_version": "rlkernel.debug_matrix.v1", "cases": cases},
        "installed_hooks": installed,
        "fallbacks": list(fallbacks),
        "profile_calls": {},
        "operators": ran,
    }


def test_a_fully_executed_strict_plan_is_ready() -> None:
    assert strict_readiness_issues(_payload()) == []


def test_selected_modules_reads_the_target_side_of_the_plan() -> None:
    payload = _payload(modules=("ffn",))

    assert selected_modules(payload) == ["ffn"]


def test_a_native_plan_selects_nothing_and_is_not_a_strict_verdict() -> None:
    payload = _payload(modules=())

    assert selected_modules(payload) == []
    # No selected route means nothing to violate, so the issue list is empty --
    # callers that mean "strict" must check selected_modules as well.
    assert strict_readiness_issues(payload) == []


def test_a_route_without_an_installed_hook_is_not_ready() -> None:
    payload = _payload(hooks={"attention": "fake", "ffn": "fake"})

    assert strict_readiness_issues(payload) == ["missing hooks: logp"]


def test_a_route_that_never_executed_is_not_ready() -> None:
    payload = _payload(operators={"attention": _operator("attention"), "ffn": _operator("ffn")})

    assert strict_readiness_issues(payload) == ["zero calls: logp"]


def test_a_zero_call_count_is_not_ready() -> None:
    payload = _payload(operators={m: _operator(m, calls=0) for m in ("attention", "ffn", "logp")})

    assert strict_readiness_issues(payload) == ["zero calls: attention, ffn, logp"]


def test_a_production_backend_is_not_ready() -> None:
    payload = _payload(
        operators={
            "attention": _operator("attention", backend="megatron.production.attention"),
            "ffn": _operator("ffn"),
            "logp": _operator("logp"),
        }
    )

    assert strict_readiness_issues(payload) == [
        "unexpected backends: attention=megatron.production.attention"
    ]


def test_the_vocabulary_parallel_reference_logp_backend_is_accepted() -> None:
    payload = _payload(
        operators={
            "attention": _operator("attention"),
            "ffn": _operator("ffn"),
            "logp": _operator("logp", backend="pytorch-vocab-parallel-logp"),
        }
    )

    assert strict_readiness_issues(payload) == []


def test_a_triton_execution_is_not_ready() -> None:
    payload = _payload(
        operators={
            "attention": _operator("attention", triton_used=True),
            "ffn": _operator("ffn"),
            "logp": _operator("logp"),
        }
    )

    assert strict_readiness_issues(payload) == ["unexpected backends: attention=triton"]


@pytest.mark.parametrize("platform", ["cpu", "musa", None])
def test_a_non_cuda_or_rocm_execution_is_not_ready(platform) -> None:
    operator = _operator("attention")
    if platform is None:
        operator["provenance"] = {}
    else:
        operator["provenance"] = {"runtime_platform": platform}
    payload = _payload(
        operators={"attention": operator, "ffn": _operator("ffn"), "logp": _operator("logp")}
    )

    assert strict_readiness_issues(payload) == ["unexpected backends: attention=non-cuda/rocm"]


def test_any_recorded_fallback_fails_the_verdict() -> None:
    payload = _payload(fallbacks=[{"module": "ffn", "reason": "unsupported"}])

    assert strict_readiness_issues(payload) == [
        "fallbacks: [{'module': 'ffn', 'reason': 'unsupported'}]"
    ]


def test_multiple_problems_are_all_reported() -> None:
    payload = _payload(
        hooks={"attention": "fake"},
        operators={"attention": _operator("attention")},
        fallbacks=[{"module": "logp", "reason": "x"}],
    )

    issues = strict_readiness_issues(payload)

    assert "missing hooks: ffn, logp" in issues
    assert "zero calls: ffn, logp" in issues
    assert any(issue.startswith("fallbacks:") for issue in issues)


@pytest.mark.parametrize("count", [True, False, -1, 1.0, "1", None, {}, []])
def test_invalid_call_counts_are_never_execution_evidence(count) -> None:
    payload = _payload(modules=("attention",))
    payload["operators"]["attention"]["call_count"] = count
    assert any("invalid call count" in issue for issue in strict_readiness_issues(payload))


@pytest.mark.parametrize("field", ["plan", "installed_hooks", "operators", "fallbacks"])
def test_null_sections_fail_closed(field) -> None:
    payload = _payload()
    payload[field] = None
    assert strict_readiness_issues(payload)


def _rollout_payload(*, det_proj: object):
    payload = _payload()
    payload["framework"] = "vllm"
    payload["target"] = "rollout"
    payload["operators"]["attention"]["framework"] = "vllm"
    payload["operators"]["attention"]["target"] = "rollout"
    payload["operators"]["attention"]["provenance"] = {
        "runtime_platform": "cuda",
        "execution": {
            "runtime_platform": "cuda",
            "deterministic_projection": det_proj,
        },
    }
    return payload


def test_rollout_verified_strict_attention_projections_pass_readiness() -> None:
    payload = _rollout_payload(
        det_proj={
            "backend_id": "rlkernel.cuda.gemm.cublaslt_nosplitk.v1",
            "bound_projections": {"qkv": 28, "o_proj": 28},
            "executed_projections": {"qkv": 56, "o_proj": 56},
        }
    )
    assert strict_readiness_issues(payload) == []


@pytest.mark.parametrize(
    "det_proj",
    [
        {"backend_id": "rlkernel.cuda.gemm.cublaslt_nosplitk.v1"},
        {
            "bound_projections": {"qkv": 0, "o_proj": 1},
            "executed_projections": {"qkv": 1, "o_proj": 1},
        },
        {
            "bound_projections": {"qkv": 1, "o_proj": 0},
            "executed_projections": {"qkv": 1, "o_proj": 1},
        },
        {
            "bound_projections": {"qkv": 1, "o_proj": 1},
            "executed_projections": {"qkv": 0, "o_proj": 1},
        },
        {
            "bound_projections": {"qkv": 1, "o_proj": 1},
            "executed_projections": {"qkv": 1, "o_proj": 0},
        },
        {
            "bound_projections": {"qkv": True, "o_proj": 1},
            "executed_projections": {"qkv": 1, "o_proj": 1},
        },
    ],
)
def test_rollout_unverified_or_zero_attention_projections_fail_closed(det_proj) -> None:
    payload = _rollout_payload(det_proj=det_proj)
    assert strict_readiness_issues(payload) == [
        "unexpected backends: attention=unverified-projection"
    ]
