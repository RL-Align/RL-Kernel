# SPDX-License-Identifier: Apache-2.0
"""Pre-model capability checks for the initial AReaL consistency profile."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from rl_engine.models.qwen3.spec import OFFICIAL_FINGERPRINT
from rl_engine.runtime.plan import Implementation, IntegrationPlan, operator_ablation_case

logger = logging.getLogger(__name__)

# Use topology fields present in the checkpoint config, not its directory name.
_MODEL_DIMENSIONS = (
    "num_hidden_layers",
    "hidden_size",
    "intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
)


@dataclass(frozen=True)
class ArealCapabilities:
    """Effective values from the checkpoint and resolved engine settings.

    A missing engine value is represented by None, including flags whose
    AReaL or backend defaults have not been resolved.
    """

    training_model: Mapping[str, Any] | None
    rollout_model: Mapping[str, Any] | None
    training_dtype: str | None
    rollout_dtype: str | None
    training_tp: int | None
    training_cp: int | None
    training_pp: int | None
    training_ep: int | None
    rollout_tp: int | None
    rollout_pp: int | None
    rollout_ep: int | None
    rollout_prefill_cp: int | None
    rollout_decode_cp: int | None
    training_cuda_capability: tuple[int, int] | None
    rollout_cuda_capability: tuple[int, int] | None
    sequence_parallel: bool | None
    apply_rope_fusion: bool | None
    fp8_enabled: bool | None
    enable_chunked_logits: bool | None
    vllm_v1: bool | None


@dataclass(frozen=True)
class CapabilityIssue:
    field: str
    actual: Any
    expected: Any
    routes: tuple[str, ...]

    def describe(self) -> str:
        return f"{self.field}={self.actual!r} (expected {self.expected!r})"


@dataclass(frozen=True)
class CapabilityValidation:
    plan: IntegrationPlan
    issues: tuple[CapabilityIssue, ...] = ()
    deviated_from_preset: bool = False

    @property
    def fallback_routes(self) -> list[str]:
        return sorted({route for issue in self.issues for route in issue.routes})

    def to_dict(self) -> dict[str, Any]:
        return {
            "effective_plan": self.plan.to_dict(),
            "fallback_routes": self.fallback_routes,
            "deviated_from_preset": self.deviated_from_preset,
            "issues": [asdict(issue) for issue in self.issues],
        }


def _legacy_routes(mode: str, plan: IntegrationPlan) -> tuple[str, ...]:
    selected = []
    for module, case in sorted(plan.cases.items()):
        if case.training is not case.rollout:
            raise ValueError(f"AReaL {mode} requires matching training and rollout routes")
        if case.training is Implementation.RL_KERNEL:
            expected_case = "R/R"
            selected.append(module)
        elif case.training is Implementation.PRODUCTION:
            expected_case = "P/P"
        else:
            raise ValueError(f"AReaL {mode} has an unknown {module} route {case.training!r}")
        if case.case_id != expected_case:
            raise ValueError(f"AReaL {mode} has inconsistent {module} case {case.case_id!r}")

    if mode in ("off", "observe"):
        if selected:
            raise ValueError(f"AReaL {mode} capability validation requires an all-P/P plan")
    if mode == "strict" and len(selected) != len(plan.cases):
        raise ValueError("AReaL strict capability validation requires an all-R/R plan")
    if mode == "relaxed" and not 0 < len(selected) < len(plan.cases):
        raise ValueError("AReaL relaxed requires both native and RL-Kernel groups")
    return tuple(selected)


def _fallback_group_plan(
    model_family: str, selected: tuple[str, ...], issues: list[CapabilityIssue]
) -> IntegrationPlan:
    from rl_engine.runtime.groups import GROUP_DEPENDENCIES

    remaining = set(selected) - {route for issue in issues for route in issue.routes}
    while True:
        blocked = {
            group.value: sorted(
                required.value for required in prerequisites if required.value not in remaining
            )
            for group, prerequisites in GROUP_DEPENDENCIES.items()
            if group.value in remaining
        }
        blocked = {group: missing for group, missing in blocked.items() if missing}
        if not blocked:
            break
        for group, missing in sorted(blocked.items()):
            issues.append(
                CapabilityIssue(
                    f"groups.{group}",
                    True,
                    {"requires": missing},
                    (group,),
                )
            )
        remaining.difference_update(blocked)

    # Task 2 requires a nonempty requested Relaxed selection. Keep observing
    # native execution if preflight moves every selected group to native.
    return IntegrationPlan.from_groups(  # type: ignore[attr-defined]  # Added by Task 2.
        remaining, mode="relaxed" if remaining else "observe", model_family=model_family
    )


def validate_capabilities(
    mode: str, plan: IntegrationPlan, capabilities: ArealCapabilities
) -> CapabilityValidation:
    """Check a requested plan before constructing training or rollout models.

    This first profile follows the AReaL prototype's Qwen3-8B BF16 CUDA
    baseline in #872. Relaxed validation applies only to selected modules
    and replaces an unsupported route on both sides of the integration plan.
    Diagnostics use group IDs when present and module names for legacy plans.
    """
    if mode not in ("off", "observe", "strict", "relaxed"):
        raise ValueError(f"unknown AReaL consistency mode {mode!r}")

    group_plan = getattr(plan, "group_plan", None)
    if group_plan is None:
        selected = _legacy_routes(mode, plan)
    else:
        if group_plan.mode.value != mode:
            raise ValueError(f"AReaL mode {mode!r} does not match the group plan")
        selected = tuple(sorted(group.value for group in group_plan.enabled_groups))
    if mode in ("off", "observe"):
        return CapabilityValidation(plan)

    issues: list[CapabilityIssue] = []

    def check(
        field: str, actual: Any, expected: Any, routes: tuple[str, ...] | None = None
    ) -> None:
        affected = tuple(route for route in selected if routes is None or route in routes)
        if affected and (type(actual) is not type(expected) or actual != expected):
            issues.append(CapabilityIssue(field, actual, expected, affected))

    def check_model(role: str, model: Mapping[str, Any] | None) -> None:
        if model is None:
            check(f"{role}.model", None, "resolved Qwen3-8B configuration")
            return
        check(f"{role}.model.model_type", model.get("model_type"), "qwen3")
        architectures = model.get("architectures")
        if isinstance(architectures, list):
            architectures = tuple(architectures)
        check(f"{role}.model.architectures", architectures, ("Qwen3ForCausalLM",))
        for field in _MODEL_DIMENSIONS:
            check(f"{role}.model.{field}", model.get(field), OFFICIAL_FINGERPRINT[field])
        check(f"{role}.model.quantized", bool(model.get("quantization_config")), False)
        check(
            f"{role}.model.tie_word_embeddings",
            model.get("tie_word_embeddings"),
            False,
            ("logp", "G4"),
        )
        check(
            f"{role}.model.hidden_act",
            model.get("hidden_act"),
            OFFICIAL_FINGERPRINT["hidden_act"],
            ("ffn", "G2"),
        )
        check(
            f"{role}.model.attention_bias", model.get("attention_bias"), False, ("attention", "G2")
        )
        theta_values = []
        if model.get("rope_theta") is not None:
            theta_values.append((f"{role}.model.rope_theta", model["rope_theta"]))
        for field in ("rope_scaling", "rope_parameters"):
            rope = model.get(field)
            if rope is None or (isinstance(rope, Mapping) and not rope):
                continue
            default_rope = False
            if isinstance(rope, Mapping):
                types = [rope[key] for key in ("rope_type", "type") if key in rope]
                default_rope = (
                    bool(types)
                    and all(value == "default" for value in types)
                    and not (set(rope) - {"rope_type", "type", "rope_theta"})
                )
                if "rope_theta" in rope:
                    theta_values.append((f"{role}.model.{field}.rope_theta", rope["rope_theta"]))
            check(
                f"{role}.model.{field}",
                "default" if default_rope else rope,
                "default",
                ("attention", "G1"),
            )
        official_theta = OFFICIAL_FINGERPRINT["rope_theta"]
        for field, theta in theta_values or [(f"{role}.model.rope_theta", None)]:
            check(
                field,
                (
                    official_theta
                    if type(theta) in (int, float) and theta == official_theta
                    else theta
                ),
                official_theta,
                ("attention", "G1"),
            )

    if group_plan is not None:
        check("model_family", group_plan.model_family.value, "dense")

    for role, model in (
        ("training", capabilities.training_model),
        ("rollout", capabilities.rollout_model),
    ):
        check_model(role, model)
        dtype = getattr(capabilities, f"{role}_dtype")
        if dtype in ("bf16", "torch.bfloat16"):
            dtype = "bfloat16"
        check(f"{role}.dtype", dtype, "bfloat16")
        for axis, expected in (("tp", 4), ("pp", 1), ("ep", 1)):
            check(f"{role}.{axis}", getattr(capabilities, f"{role}_{axis}"), expected)
        check(f"{role}.cuda_capability", getattr(capabilities, f"{role}_cuda_capability"), (9, 0))

    check("training.cp", capabilities.training_cp, 1)
    check("rollout.prefill_cp", capabilities.rollout_prefill_cp, 1)
    check("rollout.decode_cp", capabilities.rollout_decode_cp, 1)
    check("training.sequence_parallel", capabilities.sequence_parallel, False)
    check("training.fp8_enabled", capabilities.fp8_enabled, False)
    check("training.apply_rope_fusion", capabilities.apply_rope_fusion, False, ("attention", "G1"))
    check(
        "training.enable_chunked_logits", capabilities.enable_chunked_logits, True, ("logp", "G4")
    )
    check("rollout.vllm_v1", capabilities.vllm_v1, True)

    if not issues:
        return CapabilityValidation(plan)

    if mode == "strict":
        message = ", ".join(issue.describe() for issue in issues)
        raise ValueError(f"AReaL strict configuration is unsupported: {message}")

    if group_plan is None:
        fallback_routes = {route for issue in issues for route in issue.routes}
        fallback_plan = IntegrationPlan(
            {
                module: operator_ablation_case(module, "P/P") if module in fallback_routes else case
                for module, case in plan.cases.items()
            }
        )
    else:
        fallback_plan = _fallback_group_plan(group_plan.model_family.value, selected, issues)
    result = CapabilityValidation(
        fallback_plan, tuple(issues), group_plan is not None and group_plan.preset is not None
    )
    logger.warning(
        "AReaL relaxed fallback for %s: %s",
        ", ".join(result.fallback_routes),
        ", ".join(issue.describe() for issue in issues),
    )
    return result
