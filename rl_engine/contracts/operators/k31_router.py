# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 MoE router contract (RFC #924 item 20); arithmetic in docs/contracts/k31_router.md."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

PROFILE = "k31-router-sigmoid-top16-v1"
TIE_RULE = (
    "key = sigmoid(logit) + bias, NaN key -> -1e30; slots take keys in descending order, "
    "equal keys go to the smaller expert id"
)
GATE_GEMM = (
    "k31_gate_gemm FP32 (k31-gate-gemm-fp32-v1): every logit is one fixed-order FMA chain "
    "over hidden, independent of the tile config, the token count and the row position"
)
RENORM = "w / (sum_ascending(w) + 1e-20) * routed_scaling_factor"


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class K31RouterContract:
    """Geometry and routing rule of the strict Kimi-K3.1 router; fails closed on anything else."""

    num_experts: int = 896
    top_k: int = 16
    hidden_size: int = 7168
    routed_scaling_factor: float = 1.0
    renormalize: bool = True
    score_func: str = "sigmoid"
    topk_method: str = "noaux_tc"
    num_expert_group: int = 1
    topk_group: int = 1
    profile: str = PROFILE

    def __post_init__(self) -> None:
        _positive_int("num_experts", self.num_experts)
        _positive_int("top_k", self.top_k)
        _positive_int("hidden_size", self.hidden_size)
        _positive_int("num_expert_group", self.num_expert_group)
        _positive_int("topk_group", self.topk_group)
        if self.num_experts != 896 or self.top_k != 16:
            raise ValueError("the strict router is built for 896 experts and top-16")
        if self.hidden_size % 8:
            raise ValueError("hidden_size must be a multiple of 8")
        scale = self.routed_scaling_factor
        if (
            isinstance(scale, bool)
            or not isinstance(scale, (int, float))
            or not math.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError("routed_scaling_factor must be a finite positive number")
        if self.renormalize is not True:
            raise ValueError("only the renormalized router (moe_renormalize=true) is supported")
        if self.score_func != "sigmoid":
            raise ValueError(f"score_func must be 'sigmoid', got {self.score_func!r}")
        if self.topk_method != "noaux_tc":
            raise ValueError(f"topk_method must be 'noaux_tc', got {self.topk_method!r}")
        if self.num_expert_group != 1 or self.topk_group != 1:
            raise ValueError(
                "grouped routing is not supported (num_expert_group == topk_group == 1)"
            )
        if self.profile != PROFILE:
            raise ValueError(f"profile must be {PROFILE!r}")

    def validate_gate(self, weight: torch.Tensor, bias: torch.Tensor) -> None:
        """The gate ``[E, H]`` (FP32 or BF16) and the selection bias ``[E]`` must match."""
        if weight.shape != (self.num_experts, self.hidden_size):
            raise ValueError(f"gate weight must be [{self.num_experts}, {self.hidden_size}]")
        if weight.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("gate weight must be FP32 or BF16")
        if bias.shape != (self.num_experts,) or not bias.is_floating_point():
            raise ValueError(f"bias must be a floating-point [{self.num_experts}]")
        if bias.device != weight.device:
            raise ValueError("bias and gate weight must be on the same device")
        if weight.requires_grad or bias.requires_grad:
            raise ValueError("the gate weight and bias are frozen (LoRA RL); detach them")

    def provenance(self, weight: torch.Tensor, bias: torch.Tensor) -> dict[str, Any]:
        """Profile, tie rule and the hashes of the router weight and bias, as persisted."""
        from rl_engine.moe.contract import tensor_sha256

        return {
            "profile": self.profile,
            "tie_rule": TIE_RULE,
            "gate_gemm": GATE_GEMM,
            "renormalization": RENORM,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "routed_scaling_factor": float(self.routed_scaling_factor),
            "weight": {
                "dtype": str(weight.dtype).removeprefix("torch."),
                "shape": list(weight.shape),
                "sha256": tensor_sha256(weight),
            },
            "bias": {
                "dtype": str(bias.dtype).removeprefix("torch."),
                "shape": list(bias.shape),
                "sha256": tensor_sha256(bias),
            },
            "id_dtype": "int32",
            "id_order": "slot order (selection rank), not sorted by expert id",
        }

    def trace(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
    ) -> Any:
        """An ``ExpertTrace`` whose notes are the provenance and whose records hash ids/weights."""
        from rl_engine.moe.trace import ExpertTrace

        prov = self.provenance(weight, bias)
        trace = ExpertTrace(numeric_profile=self.profile)
        trace.notes.update(
            {
                "tie_rule": TIE_RULE,
                "gate_gemm": GATE_GEMM,
                "weight_sha256": prov["weight"]["sha256"],
                "bias_sha256": prov["bias"]["sha256"],
            }
        )
        trace.record("router_expert_ids", ids)
        trace.record("router_weights", weights)
        return trace


def kimi_k31_router_contract(text_config: Mapping[str, Any]) -> K31RouterContract:
    """Build the contract from a pinned Kimi-K3.1 ``text_config`` mapping."""
    try:
        return K31RouterContract(
            num_experts=text_config["num_experts"],
            top_k=text_config["num_experts_per_token"],
            hidden_size=text_config["hidden_size"],
            routed_scaling_factor=text_config["routed_scaling_factor"],
            renormalize=text_config["moe_renormalize"],
            score_func=text_config["moe_router_activation_func"],
            topk_method=text_config["topk_method"],
            num_expert_group=text_config["num_expert_group"],
            topk_group=text_config["topk_group"],
        )
    except KeyError as exc:
        raise ValueError(f"text_config lacks router field {exc.args[0]!r}") from exc
