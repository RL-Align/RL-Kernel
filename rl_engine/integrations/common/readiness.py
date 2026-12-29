# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Decide whether a persisted readback shows a strict-ready integration.

The verdict has to be reachable in two situations: from the live integration
before its process exits, and from the JSON a finished worker left behind.  It is
therefore one function over the readback payload, not a method over live state --
a second copy of these rules would drift and the two verdicts would disagree
exactly when a run is being judged.

Only the payload is consulted: `plan` (what was selected), `installed_hooks`
(what was installed), `operators` (what actually ran, with which backend) and
`fallbacks`.  A selected route that never appears in `operators` is not strict,
no matter how clean the installation looked.
"""

from __future__ import annotations

from typing import Any, Mapping

#: Backends a strict route may report.  ``rlkernel.`` covers the RL-Kernel
#: operators; the vocabulary-parallel logprob reference implementation is the
#: other accepted identity for the logp route.
STRICT_BACKEND_PREFIXES = ("rlkernel.", "pytorch-vocab-parallel-logp")

_ACCEPTED_PLATFORMS = {"cuda", "rocm"}
_IMPLEMENTATION_KEY = "{target}_implementation"


def selected_modules(payload: Mapping[str, Any]) -> list[str]:
    """Modules the plan routes to RL-Kernel for this payload's target."""
    target = str(payload.get("target", ""))
    plan = payload.get("plan")
    cases = plan.get("cases") if isinstance(plan, Mapping) else None
    if not isinstance(cases, Mapping) or not all(isinstance(k, str) for k in cases):
        return []
    key = _IMPLEMENTATION_KEY.format(target=target)
    return sorted(
        module
        for module, case in cases.items()
        if isinstance(case, Mapping) and case.get(key) == "rl_kernel"
    )


def _contains_triton(value: Any) -> bool:
    if isinstance(value, str):
        return "triton" in value.lower()
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).strip().lower() in {"triton_used", "uses_triton"}:
                if item is True:
                    return True
                continue
            if _contains_triton(item):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_triton(item) for item in value)
    return False


def _runtime_platform(value: Any) -> str | None:
    if not isinstance(value, Mapping):
        return None
    for key, item in value.items():
        if str(key).strip().lower() == "runtime_platform" and isinstance(item, str):
            return item.strip().lower()
    for item in value.values():
        found = _runtime_platform(item)
        if found is not None:
            return found
    return None


def _find_deterministic_projection(value: Any) -> Mapping[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    direct = value.get("deterministic_projection")
    if isinstance(direct, Mapping):
        return direct
    for item in value.values():
        nested = _find_deterministic_projection(item)
        if nested is not None:
            return nested
    return None


def _valid_projection_counts(counts: Any) -> bool:
    if not isinstance(counts, Mapping):
        return False
    for role in ("qkv", "o_proj"):
        value = counts.get(role)
        if type(value) is not int or value <= 0:
            return False
    return True


def deterministic_projection_verified(provenance: Any) -> bool | None:
    """Return whether ``deterministic_projection`` counters exist and are positive."""

    det_proj = _find_deterministic_projection(provenance)
    if det_proj is None:
        return None
    return _valid_projection_counts(det_proj.get("bound_projections")) and _valid_projection_counts(
        det_proj.get("executed_projections")
    )


def strict_readiness_issues(payload: Mapping[str, Any]) -> list[str]:
    """Return every reason this readback is not strict-ready; empty means ready.

    An empty list for a payload whose plan selects nothing is *not* a strict
    verdict: callers that mean "strict" must also check
    :func:`selected_modules`.
    """
    selected = selected_modules(payload)
    issues: list[str] = []
    plan = payload.get("plan")
    cases = plan.get("cases") if isinstance(plan, Mapping) else None
    target = payload.get("target")
    implementation_key = _IMPLEMENTATION_KEY.format(target=target)
    if (
        not isinstance(cases, Mapping)
        or not cases
        or any(
            not isinstance(key, str)
            or not isinstance(case, Mapping)
            or case.get(implementation_key) not in ("rl_kernel", "production")
            for key, case in cases.items()
        )
    ):
        issues.append("invalid plan cases")
    hooks = payload.get("installed_hooks")
    if not isinstance(hooks, Mapping):
        issues.append("invalid installed hooks")
        hooks = {}
    operators = payload.get("operators")
    if not isinstance(operators, Mapping):
        issues.append("invalid operators")
        operators = {}
    for module, operator in operators.items():
        count = operator.get("call_count") if isinstance(operator, Mapping) else None
        if type(count) is not int or count < 0:
            issues.append(f"invalid call count: {module}")
    fallbacks = payload.get("fallbacks")
    if not isinstance(fallbacks, list):
        issues.append("invalid fallbacks")
        fallbacks = []
    missing_hooks: list[str] = []
    missing_calls: list[str] = []
    wrong_backends: list[str] = []
    for module in selected:
        if module not in hooks:
            missing_hooks.append(module)
        operator = operators.get(module)
        if (
            not isinstance(operator, Mapping)
            or type(operator.get("call_count")) is not int
            or operator["call_count"] <= 0
        ):
            missing_calls.append(module)
            continue
        backend_id = str(operator.get("backend_id", ""))
        if not backend_id.startswith(STRICT_BACKEND_PREFIXES):
            wrong_backends.append(f"{module}={backend_id}")
            continue
        if _contains_triton(operator):
            wrong_backends.append(f"{module}=triton")
            continue
        allow_npu = module in {"ffn", "logp"} or (
            module == "attention" and payload.get("framework") == "vllm"
        )
        platform = _runtime_platform(operator.get("provenance"))
        if platform not in _ACCEPTED_PLATFORMS and not (allow_npu and platform == "npu"):
            wrong_backends.append(f"{module}=non-cuda/rocm" + ("/npu" if allow_npu else ""))
            continue
        if target == "rollout" and module == "attention":
            if deterministic_projection_verified(operator.get("provenance")) is False:
                wrong_backends.append(f"{module}=unverified-projection")

    if missing_hooks:
        issues.append("missing hooks: " + ", ".join(missing_hooks))
    if missing_calls:
        issues.append("zero calls: " + ", ".join(missing_calls))
    if wrong_backends:
        issues.append("unexpected backends: " + ", ".join(wrong_backends))
    if fallbacks:
        issues.append(f"fallbacks: {list(fallbacks)}")
    return issues


__all__ = [
    "STRICT_BACKEND_PREFIXES",
    "deterministic_projection_verified",
    "selected_modules",
    "strict_readiness_issues",
]
