# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Operator-group contracts for MoE (G6/G7) and hybrid GDN attention, and R3 rules.

Group names follow the AReaL roadmap: G6 = router / top-K, G7 = expert GEMM /
quantization / EP dispatch and combine. Hybrid models place Gated DeltaNet (GDN)
token mixing and its recurrent state in G3 next to full attention, because a GDN
layer takes the place of an attention layer; GDN subpaths are reported separately.

The module is declarative and backend-free. It holds:

* :data:`GROUP_CONTRACTS`: what strict guarantees, what relaxed may change and what is
  compared separately, per group and model family;
* :func:`validate_moe_group_selection`: family-aware dependency rules on top of the
  Dense ``G5 => G2`` rule;
* :class:`RouterSpec`, :func:`reference_route` and :func:`reference_combine`: the FP32
  arithmetic the G6/G7 strict paths must reproduce bit for bit;
* :class:`R3Setting` and :func:`assert_r3_fixed`: Router Replay is part of the
  algorithm, so every arm of a comparison must use the same setting.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any

import torch


class ModelFamily(str, Enum):
    DENSE = "dense"
    MOE = "moe"
    HYBRID = "hybrid"  # GDN + full attention, dense FFN (e.g. Qwen3.5 small models)
    HYBRID_MOE = "hybrid_moe"  # GDN + full attention + MoE (e.g. Qwen3-Next)


GROUPS = ("G1", "G2", "G3", "G4", "G5", "G6", "G7")
FAMILY_GROUPS: Mapping[ModelFamily, frozenset[str]] = MappingProxyType(
    {
        ModelFamily.DENSE: frozenset(GROUPS[:5]),
        ModelFamily.MOE: frozenset(GROUPS),
        ModelFamily.HYBRID: frozenset(GROUPS[:5]),
        ModelFamily.HYBRID_MOE: frozenset(GROUPS),
    }
)

# Subpaths added by MoE and hybrid families, reported in readback next to the Dense ones.
FAMILY_SUBPATHS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "G1": ("gated_rmsnorm", "zero_centered_rmsnorm", "partial_rope"),
        "G2": ("shared_expert_ffn", "gdn_in_proj", "gdn_out_proj", "attn_output_gate"),
        "G3": ("gdn_conv1d", "gdn_chunk_forward", "gdn_recurrent_step", "gdn_state_io"),
        "G5": ("expert_tp_collective",),
        "G6": ("router_gemm", "router_score", "topk_select", "gate_normalize", "shared_gate"),
        "G7": ("ep_dispatch", "expert_gemm", "expert_activation", "ep_combine", "expert_quant"),
    }
)


@dataclass(frozen=True)
class GroupContract:
    group: str
    families: frozenset[ModelFamily]
    computation: str
    strict_guarantees: tuple[str, ...]
    relaxed_may_change: tuple[str, ...]
    compared_separately: tuple[str, ...]
    fail_closed: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "families": sorted(family.value for family in self.families),
            "computation": self.computation,
            "strict_guarantees": list(self.strict_guarantees),
            "relaxed_may_change": list(self.relaxed_may_change),
            "compared_separately": list(self.compared_separately),
            "fail_closed": list(self.fail_closed),
        }


_MOE = frozenset({ModelFamily.MOE, ModelFamily.HYBRID_MOE})
_HYBRID = frozenset({ModelFamily.HYBRID, ModelFamily.HYBRID_MOE})

G6_CONTRACT = GroupContract(
    group="G6",
    families=_MOE,
    computation="router logits GEMM, score function, top-K selection, gate normalization",
    strict_guarantees=(
        "router logits: BF16 hidden x BF16 weight, FP32 accumulation in a fixed order, "
        "FP32 output, row-invariant (independent of the number of tokens in the batch)",
        "scores: softmax or sigmoid in FP32 over all experts, fixed reduction order",
        "top-K: total order by (score descending, expert id ascending); ties resolve to the "
        "lowest expert id; slots are emitted in that order",
        "gate weights: gathered FP32 scores; when normalized, divided by their left-to-right "
        "slot sum; identical on training and rollout for the same token and weights",
        "under R3 replay, training gathers its own FP32 scores at the replayed ids in the "
        "replayed slot order and normalizes with the same rule",
    ),
    relaxed_may_change=(
        "with G6 native: router GEMM dtype/accumulation, fused top-K kernels and their "
        "tie-breaking, BF16 vs FP32 gate weights, renormalization order",
    ),
    compared_separately=(
        "route changes (expert-set mismatch per token and layer, changed slots, top-1)",
        "gate weights on route-matched tokens, slots aligned by expert id",
        "routing margin (k-th minus (k+1)-th score) of flipped tokens",
        "masked route flips under R3 (training's own top-K vs replayed ids)",
    ),
    fail_closed=(
        "router fusion paths that skip the contract (e.g. fused router kernels)",
        "grouped / node-limited routing, expert bias updates or capacity dropping that one "
        "side applies and the other does not",
        "any same-version token whose training top-K differs from rollout's in strict",
    ),
)

G7_CONTRACT = GroupContract(
    group="G7",
    families=_MOE,
    computation="EP dispatch, expert GEMM + activation, quantization, EP combine",
    strict_guarantees=(
        "dispatch and permute are pure data movement; received rows are ordered by "
        "(expert, global token, slot) so results do not depend on EP size or arrival order",
        "expert GEMMs (gate/up, down) are deterministic and row-invariant: a token's expert "
        "output does not depend on how many tokens the expert received or their order",
        "SwiGLU activation in a fixed precision and order shared by both sides",
        "combine: FP32 accumulation of weight * expert_output in ascending slot order, then "
        "one cast to the activation dtype; never atomics or rank-order-dependent sums",
        "EP all-to-all carries unreduced expert outputs; the token-owner rank combines",
        "expert TP > 1 reduces through the G5 deterministic collective",
    ),
    relaxed_may_change=(
        "with G7 native: fused MoE / grouped GEMM kernels, scatter-add combine, "
        "dispatcher choice (alltoall, allgather, DeepEP), permute fusion",
    ),
    compared_separately=(
        "expert outputs per (token, slot) on route-matched tokens, with a per-expert breakdown",
        "combine on route-matched tokens; combine-only mismatches (gates and expert outputs "
        "bitwise equal, combined output not)",
        "combine on route-changed tokens, reported apart and never mixed into the above",
    ),
    fail_closed=(
        "quantized experts (FP8/MXFP4) unless both sides run the same quantized contract",
        "token dropping / capacity factor on either side",
        "a dispatcher without a stable receive order",
    ),
)

G3_HYBRID_CONTRACT = GroupContract(
    group="G3",
    families=_HYBRID,
    computation="full attention plus GDN token mixing: causal conv1d, gated delta rule, "
    "recurrent and conv state",
    strict_guarantees=(
        "one canonical arithmetic for the gated delta rule: the token-sequential recurrence "
        "with FP32 state and fixed-order reductions (docs/contracts/gdn.md)",
        "training forward over full sequences, rollout prefill and rollout decode all "
        "reproduce that recurrence bit for bit, so results do not depend on prefill chunk "
        "boundaries or on where the prompt ends",
        "recurrent state stored in FP32 (or the declared state dtype on both sides) and "
        "rounded identically after every token",
        "conv state is an exact copy of the last W-1 inputs",
        "prefix-cache or continuation restores state bitwise",
    ),
    relaxed_may_change=(
        "with G3 native: chunked (WY / UT-transform) kernels, chunk sizes, BF16 state, "
        "native conv1d kernels; full attention native as for Dense",
    ),
    compared_separately=(
        "GDN core output per token per layer, with each sequence's first diverging position",
        "first divergences on chunk boundaries (chunked vs recurrent arithmetic)",
        "final recurrent state and conv state per sequence",
        "full-attention layers, as in Dense G3",
    ),
    fail_closed=(
        "chunked-only training kernels when strict requires the recurrent arithmetic",
        "state dtype mismatch between training and rollout",
        "CP > 1 over GDN layers until state hand-off is qualified",
    ),
)

GROUP_CONTRACTS: Mapping[str, GroupContract] = MappingProxyType(
    {"G6": G6_CONTRACT, "G7": G7_CONTRACT, "G3/hybrid": G3_HYBRID_CONTRACT}
)


def validate_moe_group_selection(
    groups: Iterable[str],
    mode: str,
    family: str | ModelFamily,
    *,
    expert_tp_size: int = 1,
) -> frozenset[str]:
    """Validate a group selection for any family with the MoE/hybrid dependency rules.

    Rules: ``G5 => G2`` (Dense rule); ``G7 => G5`` when expert TP > 1, because the expert
    output reduction is then a TP collective; strict enables every group of the family;
    relaxed is a non-empty proper subset; off/observe enable nothing. G6 and G7 are not
    coupled: with R3 on, G7 is measurable with a native router, and with R3 off the
    stage-separated comparison keeps route flips out of the expert/combine metrics.
    """
    family = ModelFamily(family)
    selected = frozenset(group.strip().upper() for group in groups)
    unknown = selected - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown groups: {', '.join(sorted(unknown))}")
    allowed = FAMILY_GROUPS[family]
    outside = selected - allowed
    if outside:
        raise ValueError(f"{family.value} does not support {', '.join(sorted(outside))}")
    if expert_tp_size < 1:
        raise ValueError("expert_tp_size must be >= 1")
    if "G5" in selected and "G2" not in selected:
        raise ValueError("G5 requires G2")
    if "G7" in selected and expert_tp_size > 1 and "G5" not in selected:
        raise ValueError("G7 with expert TP > 1 requires G5")
    if mode == "strict":
        if selected != allowed:
            raise ValueError("strict requires all model groups enabled")
    elif mode in ("off", "observe"):
        if selected:
            raise ValueError(f"{mode} requires all groups disabled")
    elif mode == "relaxed":
        if not selected or selected == allowed:
            raise ValueError("relaxed requires a non-empty proper subset of the model groups")
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return selected


class ScoreFunction(str, Enum):
    SOFTMAX = "softmax"
    SIGMOID = "sigmoid"


@dataclass(frozen=True)
class RouterSpec:
    """Router geometry and gate rule shared by training and rollout."""

    num_experts: int
    top_k: int
    score_function: ScoreFunction = ScoreFunction.SOFTMAX
    normalize_topk: bool = True
    shared_expert_gate: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "score_function", ScoreFunction(self.score_function))
        if self.num_experts < 1 or not 1 <= self.top_k <= self.num_experts:
            raise ValueError("require 1 <= top_k <= num_experts")


# Router geometry of the candidate models (from their HF configs).
QWEN3_30B_A3B_ROUTER = RouterSpec(num_experts=128, top_k=8)
QWEN3_NEXT_80B_A3B_ROUTER = RouterSpec(num_experts=512, top_k=10, shared_expert_gate=True)


def _left_to_right_sum(values: torch.Tensor) -> torch.Tensor:
    total = values[:, 0].clone()
    for slot in range(1, values.shape[1]):
        total = total + values[:, slot]
    return total


def reference_route(
    router_logits: torch.Tensor, spec: RouterSpec
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 G6 reference: ``(topk_ids int64 [T, K], gate_weights FP32 [T, K])``.

    Slots are ordered by score descending with ties to the lowest expert id.
    """
    scores = _reference_scores(router_logits, spec)
    # Stable descending sort keeps ascending expert id among equal scores.
    order = torch.sort(scores, dim=-1, descending=True, stable=True).indices
    ids = order[:, : spec.top_k]
    return ids, _gates_from_scores(scores, ids, spec)


def reference_gates(
    router_logits: torch.Tensor, topk_ids: torch.Tensor, spec: RouterSpec
) -> torch.Tensor:
    """FP32 G6 gate weights for given ids (R3 replay), same arithmetic as ``reference_route``."""
    if topk_ids.ndim != 2 or topk_ids.shape != (router_logits.shape[0], spec.top_k):
        raise ValueError(f"topk_ids must be [T, {spec.top_k}] aligned with router_logits")
    return _gates_from_scores(_reference_scores(router_logits, spec), topk_ids.long(), spec)


def _reference_scores(router_logits: torch.Tensor, spec: RouterSpec) -> torch.Tensor:
    if router_logits.ndim != 2 or router_logits.shape[1] != spec.num_experts:
        raise ValueError(f"router_logits must be [T, {spec.num_experts}]")
    logits = router_logits.float()
    if spec.score_function is ScoreFunction.SOFTMAX:
        return torch.softmax(logits, dim=-1)
    return torch.sigmoid(logits)


def _gates_from_scores(scores: torch.Tensor, ids: torch.Tensor, spec: RouterSpec) -> torch.Tensor:
    weights = scores.gather(1, ids)
    if spec.normalize_topk:
        weights = weights / _left_to_right_sum(weights).unsqueeze(1)
    return weights


def reference_combine(
    expert_outputs: torch.Tensor,
    gate_weights: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """FP32 G7 combine reference: ascending-slot sum of ``w * y``, one final cast."""
    if expert_outputs.ndim != 3 or expert_outputs.shape[:2] != gate_weights.shape:
        raise ValueError("expert_outputs must be [T, K, H] aligned with gate_weights [T, K]")
    weighted = gate_weights.float().unsqueeze(-1) * expert_outputs.float()
    total = weighted[:, 0].clone()
    for slot in range(1, weighted.shape[1]):
        total = total + weighted[:, slot]
    return total.to(out_dtype or expert_outputs.dtype)


class RouterReplayMode(str, Enum):
    OFF = "off"
    REPLAY_ROUTES = "replay_routes"  # rollout expert ids replayed; gates recomputed by training


@dataclass(frozen=True)
class R3Setting:
    """Router Replay configuration of one arm.

    ``scope`` says which tokens are replayed (AReaL replays prompt and response tokens);
    ``route_version`` says which policy version produced the replayed routes
    (``behavior``: the rollout version, possibly stale in async runs).
    """

    mode: RouterReplayMode = RouterReplayMode.OFF
    scope: str = "prompt_and_response"
    route_version: str = "behavior"

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", RouterReplayMode(self.mode))
        if self.scope not in ("prompt_and_response", "response_only"):
            raise ValueError(f"unknown R3 scope {self.scope!r}")
        if self.route_version not in ("behavior", "current"):
            raise ValueError(f"unknown R3 route_version {self.route_version!r}")

    def to_dict(self) -> dict[str, str]:
        return {"mode": self.mode.value, "scope": self.scope, "route_version": self.route_version}


def assert_r3_fixed(arms: Mapping[str, R3Setting]) -> R3Setting:
    """Require one R3 setting across all arms of a comparison and return it.

    R3 changes which experts the training forward uses for stale and same-version tokens
    alike, so it changes the algorithm, not only the numerics. Comparing arms with
    different R3 settings would attribute an algorithmic difference to numerical
    consistency.
    """
    if not arms:
        raise ValueError("at least one arm is required")
    settings = set(arms.values())
    if len(settings) != 1:
        detail = ", ".join(f"{name}={setting.to_dict()}" for name, setting in sorted(arms.items()))
        raise ValueError(f"R3 must be fixed within a comparison; got {detail}")
    return next(iter(settings))


def strict_r3_acceptance(
    mode: str, setting: R3Setting, masked_route_flips_same_version: int
) -> None:
    """Strict with R3 replay must show that replay hid nothing on same-version tokens."""
    if mode == "strict" and setting.mode is RouterReplayMode.REPLAY_ROUTES:
        if masked_route_flips_same_version:
            raise ValueError(
                f"strict + R3: {masked_route_flips_same_version} same-version route flips "
                "were masked by replay; G6 is not bitwise-aligned"
            )
