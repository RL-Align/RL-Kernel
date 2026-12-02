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

    model: Mapping[str, Any]
    training_dtype: str | None
    rollout_dtype: str | None
    training_tp: int | None
    training_cp: int | None
    rollout_tp: int | None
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
    """Check effective settings before constructing training or rollout models.

    This first profile follows the AReaL prototype's Qwen3-8B BF16 CUDA
    baseline in #872. Relaxed validation applies only to selected modules
    and replaces an unsupported route on both sides of the integration plan.
    """
    if mode in ("off", "observe"):
        return CapabilityValidation(plan)
    if mode not in ("strict", "relaxed"):
        raise ValueError(f"unknown AReaL consistency mode {mode!r}")

    selected = tuple(
        module
        for module, case in sorted(plan.cases.items())
        if Implementation.RL_KERNEL in (case.training, case.rollout)
    )
    if mode == "strict" and any(case.case_id != "R/R" for case in plan.cases.values()):
        raise ValueError("AReaL strict capability validation requires an all-R/R plan")
    if mode == "relaxed" and any(case.training is not case.rollout for case in plan.cases.values()):
        raise ValueError("AReaL relaxed requires matching training and rollout routes")

    issues: list[CapabilityIssue] = []

    def check(field: str, actual: Any, expected: Any, modules: tuple[str, ...] = selected) -> None:
        affected = tuple(module for module in modules if module in selected)
        if affected and (type(actual) is not type(expected) or actual != expected):
            issues.append(CapabilityIssue(field, actual, expected, affected))

    model = capabilities.model
    check("model.model_type", model.get("model_type"), "qwen3")
    architectures = model.get("architectures")
    if isinstance(architectures, list):
        architectures = tuple(architectures)
    check("model.architectures", architectures, ("Qwen3ForCausalLM",))
    for field in _MODEL_DIMENSIONS:
        check(f"model.{field}", model.get(field), OFFICIAL_FINGERPRINT[field])
    check("model.quantized", bool(model.get("quantization_config")), False)
    check("model.tie_word_embeddings", model.get("tie_word_embeddings"), False, ("logp",))
    check("model.hidden_act", model.get("hidden_act"), OFFICIAL_FINGERPRINT["hidden_act"], ("ffn",))
    check("model.attention_bias", model.get("attention_bias"), False, ("attention",))
    theta_values = []
    if model.get("rope_theta") is not None:
        theta_values.append(("model.rope_theta", model["rope_theta"]))
    for field in ("rope_scaling", "rope_parameters"):
        rope = model.get(field)
        if not rope:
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
                theta_values.append((f"model.{field}.rope_theta", rope["rope_theta"]))
        check(f"model.{field}", "default" if default_rope else rope, "default", ("attention",))
    for field, theta in theta_values or [("model.rope_theta", None)]:
        check(
            field,
            float(theta) if type(theta) in (int, float) else theta,
            OFFICIAL_FINGERPRINT["rope_theta"],
            ("attention",),
        )

    for role in ("training", "rollout"):
        dtype = getattr(capabilities, f"{role}_dtype")
        if dtype in ("bf16", "torch.bfloat16"):
            dtype = "bfloat16"
        check(f"{role}.dtype", dtype, "bfloat16")
        check(f"{role}.tp", getattr(capabilities, f"{role}_tp"), 4)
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
