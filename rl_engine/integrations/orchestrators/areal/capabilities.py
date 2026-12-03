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
    modules: tuple[str, ...]

    def describe(self) -> str:
        return f"{self.field}={self.actual!r} (expected {self.expected!r})"


@dataclass(frozen=True)
class CapabilityValidation:
    plan: IntegrationPlan
    issues: tuple[CapabilityIssue, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "effective_plan": self.plan.to_dict(),
            "fallback_modules": sorted(
                {module for issue in self.issues for module in issue.modules}
            ),
            "issues": [asdict(issue) for issue in self.issues],
        }


def validate_capabilities(
    mode: str, plan: IntegrationPlan, capabilities: ArealCapabilities
) -> CapabilityValidation:
    """Check a requested plan before constructing training or rollout models.

    This first profile follows the AReaL prototype's Qwen3-8B BF16 CUDA
    baseline in #872. Relaxed validation applies only to selected modules
    and replaces an unsupported route on both sides of the integration plan.
    """
    if mode not in ("off", "observe", "strict", "relaxed"):
        raise ValueError(f"unknown AReaL consistency mode {mode!r}")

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
        return CapabilityValidation(plan)
    if mode == "strict" and len(selected) != len(plan.cases):
        raise ValueError("AReaL strict capability validation requires an all-R/R plan")
    if mode == "relaxed" and not 0 < len(selected) < len(plan.cases):
        raise ValueError("AReaL relaxed requires both native and RL-Kernel groups")

    issues: list[CapabilityIssue] = []

    def check(
        field: str, actual: Any, expected: Any, modules: tuple[str, ...] | None = None
    ) -> None:
        affected = tuple(module for module in selected if modules is None or module in modules)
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
            f"{role}.model.tie_word_embeddings", model.get("tie_word_embeddings"), False, ("logp",)
        )
        check(
            f"{role}.model.hidden_act",
            model.get("hidden_act"),
            OFFICIAL_FINGERPRINT["hidden_act"],
            ("ffn",),
        )
        check(f"{role}.model.attention_bias", model.get("attention_bias"), False, ("attention",))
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
                ("attention",),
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
                ("attention",),
            )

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
    check("training.apply_rope_fusion", capabilities.apply_rope_fusion, False, ("attention",))
    check("training.enable_chunked_logits", capabilities.enable_chunked_logits, True, ("logp",))
    check("rollout.vllm_v1", capabilities.vllm_v1, True)

    if not issues:
        return CapabilityValidation(plan)

    message = ", ".join(issue.describe() for issue in issues)
    if mode == "strict":
        raise ValueError(f"AReaL strict configuration is unsupported: {message}")

    fallback_modules = {module for issue in issues for module in issue.modules}
    fallback_plan = IntegrationPlan(
        {
            module: operator_ablation_case(module, "P/P") if module in fallback_modules else case
            for module, case in plan.cases.items()
        }
    )
    logger.warning(
        "AReaL relaxed fallback for %s: %s", ", ".join(sorted(fallback_modules)), message
    )
    return CapabilityValidation(fallback_plan, tuple(issues))
