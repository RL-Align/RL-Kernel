# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Stage-separated MoE comparison: routes, gate weights, expert outputs and combine.

Two captures of the same MoE layer (for example training vs rollout, or strict vs
native) are compared stage by stage. Each stage after routing is evaluated only on
tokens whose route set agrees, so a route flip is never counted as a gate, expert
or combine error. Slots are aligned by expert id, so the comparison does not depend
on the order in which a backend returns its top-k.

Per token the first diverging stage is reported (``route`` > ``gate`` > ``expert``
> ``combine`` > ``equal``); across layers the first diverging layer is reported,
because a divergence in layer ``l`` changes the hidden state of every later layer.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

from rl_engine.validation.common.bitwise import TensorDiff, bit_equal, row_mismatch, summarize_diff

STAGES = ("route", "gate", "expert", "combine", "equal")


@dataclass(frozen=True)
class MoELayerCapture:
    """One side's tensors for one MoE layer over the same ``T`` tokens.

    ``topk_ids`` and ``topk_weights`` are ``[T, K]`` and slot-aligned. ``expert_outputs``
    is the unweighted output of each selected expert, ``[T, K, H]`` slot-aligned with
    ``topk_ids``. ``combined`` is the layer's combined routed output ``[T, H]`` before the
    residual add (shared experts excluded unless both sides include them). ``router_scores``
    is the post-activation score over all experts ``[T, E]`` used for margin diagnostics.
    Optional tensors may be omitted; the corresponding stage is then reported as skipped.
    """

    topk_ids: torch.Tensor
    topk_weights: torch.Tensor | None = None
    expert_outputs: torch.Tensor | None = None
    combined: torch.Tensor | None = None
    router_scores: torch.Tensor | None = None

    def __post_init__(self) -> None:
        ids = self.topk_ids
        if ids.ndim != 2 or ids.dtype.is_floating_point or ids.dtype == torch.bool:
            raise ValueError("topk_ids must be an integer tensor [T, K]")
        tokens, k = ids.shape
        if k == 0:
            raise ValueError("topk_ids must select at least one expert per token")
        if tokens and bool((ids < 0).any()):
            raise ValueError("topk_ids must be non-negative expert ids")
        if tokens and k > 1:
            ordered = ids.sort(dim=1).values
            if bool((ordered[:, 1:] == ordered[:, :-1]).any()):
                raise ValueError("topk_ids must not repeat an expert within a token")
        if self.topk_weights is not None and self.topk_weights.shape != ids.shape:
            raise ValueError("topk_weights must match topk_ids [T, K]")
        if self.expert_outputs is not None and (
            self.expert_outputs.ndim != 3 or self.expert_outputs.shape[:2] != ids.shape
        ):
            raise ValueError("expert_outputs must be [T, K, H] aligned with topk_ids")
        if self.combined is not None and (
            self.combined.ndim != 2 or self.combined.shape[0] != tokens
        ):
            raise ValueError("combined must be [T, H]")
        if self.router_scores is not None and (
            self.router_scores.ndim != 2 or self.router_scores.shape[0] != tokens
        ):
            raise ValueError("router_scores must be [T, E]")

    @property
    def num_tokens(self) -> int:
        return int(self.topk_ids.shape[0])

    @property
    def top_k(self) -> int:
        return int(self.topk_ids.shape[1])

    def canonical(self) -> MoELayerCapture:
        """Return a copy with slots sorted by ascending expert id."""
        order = self.topk_ids.argsort(dim=1, stable=True)
        weights = None if self.topk_weights is None else self.topk_weights.gather(1, order)
        outputs = None
        if self.expert_outputs is not None:
            index = order.unsqueeze(-1).expand(-1, -1, self.expert_outputs.shape[-1])
            outputs = self.expert_outputs.gather(1, index)
        return MoELayerCapture(
            topk_ids=self.topk_ids.gather(1, order),
            topk_weights=weights,
            expert_outputs=outputs,
            combined=self.combined,
            router_scores=self.router_scores,
        )


@dataclass(frozen=True)
class RouteDiff:
    tokens: int
    top_k: int
    route_set_mismatch_tokens: int
    changed_slots: int
    changed_slots_histogram: tuple[int, ...]
    top1_mismatch_tokens: int
    slot_order_mismatch_tokens: int
    mean_jaccard: float
    flipped_margin_p50: float | None = None
    flipped_margin_max: float | None = None
    all_margin_p50: float | None = None

    @property
    def route_set_mismatch_rate(self) -> float:
        return self.route_set_mismatch_tokens / self.tokens if self.tokens else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens,
            "top_k": self.top_k,
            "route_set_mismatch_tokens": self.route_set_mismatch_tokens,
            "route_set_mismatch_rate": self.route_set_mismatch_rate,
            "changed_slots": self.changed_slots,
            "changed_slots_histogram": list(self.changed_slots_histogram),
            "top1_mismatch_tokens": self.top1_mismatch_tokens,
            "slot_order_mismatch_tokens": self.slot_order_mismatch_tokens,
            "mean_jaccard": self.mean_jaccard,
            "flipped_margin_p50": self.flipped_margin_p50,
            "flipped_margin_max": self.flipped_margin_max,
            "all_margin_p50": self.all_margin_p50,
        }


def _validate_pair(reference: MoELayerCapture, candidate: MoELayerCapture) -> None:
    if reference.topk_ids.shape != candidate.topk_ids.shape:
        raise ValueError(
            "reference and candidate must cover the same tokens and top-k: "
            f"{tuple(reference.topk_ids.shape)} vs {tuple(candidate.topk_ids.shape)}"
        )


def _top1(capture: MoELayerCapture) -> torch.Tensor:
    """Highest-weighted expert per token; ties resolved to the lowest expert id."""
    canon = capture.canonical()
    if canon.topk_weights is None:
        return capture.topk_ids[:, 0]
    # argmax returns the first maximal index; slots are sorted by expert id.
    first = canon.topk_weights.float().argmax(dim=1, keepdim=True)
    return canon.topk_ids.gather(1, first).squeeze(1)


def topk_margin(scores: torch.Tensor, top_k: int) -> torch.Tensor:
    """Gap between the k-th and (k+1)-th largest score per token, in FP32."""
    if scores.shape[1] <= top_k:
        return torch.full((scores.shape[0],), float("inf"), device=scores.device)
    values = scores.float().topk(top_k + 1, dim=1).values
    return values[:, top_k - 1] - values[:, top_k]


def route_set_match(reference: MoELayerCapture, candidate: MoELayerCapture) -> torch.Tensor:
    """Bool ``[T]``: the two sides selected the same expert set for the token."""
    _validate_pair(reference, candidate)
    ref = reference.topk_ids.sort(dim=1).values
    cand = candidate.topk_ids.sort(dim=1).values.to(ref.dtype)
    return (ref == cand).all(dim=1)


def compare_routes(
    reference: MoELayerCapture,
    candidate: MoELayerCapture,
    token_mask: torch.Tensor | None = None,
) -> RouteDiff:
    """Route changes, independent of slot order; margins come from the reference scores."""
    _validate_pair(reference, candidate)
    mask = _mask(token_mask, reference.num_tokens, reference.topk_ids.device)
    ref_ids = reference.topk_ids[mask]
    cand_ids = candidate.topk_ids[mask].to(ref_ids.dtype)
    tokens, k = int(ref_ids.shape[0]), reference.top_k
    shared = (ref_ids.unsqueeze(2) == cand_ids.unsqueeze(1)).any(dim=2).sum(dim=1)
    changed = k - shared
    histogram = torch.bincount(changed, minlength=k + 1)
    jaccard = shared.double() / (2 * k - shared).double()
    set_mismatch = changed > 0
    top1 = _top1(reference)[mask] != _top1(candidate)[mask].to(ref_ids.dtype)
    order = (ref_ids != cand_ids).any(dim=1)

    flipped_p50 = flipped_max = all_p50 = None
    if reference.router_scores is not None and tokens:
        margins = topk_margin(reference.router_scores[mask], k)
        all_p50 = float(margins.median())
        if bool(set_mismatch.any()):
            flipped = margins[set_mismatch]
            flipped_p50 = float(flipped.median())
            flipped_max = float(flipped.max())
    return RouteDiff(
        tokens=tokens,
        top_k=k,
        route_set_mismatch_tokens=int(set_mismatch.sum()),
        changed_slots=int(changed.sum()),
        changed_slots_histogram=tuple(int(v) for v in histogram.tolist()),
        top1_mismatch_tokens=int(top1.sum()),
        slot_order_mismatch_tokens=int(order.sum()),
        mean_jaccard=float(jaccard.mean()) if tokens else 1.0,
        flipped_margin_p50=flipped_p50,
        flipped_margin_max=flipped_max,
        all_margin_p50=all_p50,
    )


@dataclass(frozen=True)
class ExpertBreakdown:
    """Expert-output rows compared and mismatched per expert id (route-matched tokens)."""

    compared_rows: tuple[int, ...]
    mismatched_rows: tuple[int, ...]

    def worst(self, n: int = 5) -> list[tuple[int, int, int]]:
        """``(expert_id, mismatched, compared)`` for the experts with most mismatches."""
        ranked = sorted(
            (
                (expert, bad, self.compared_rows[expert])
                for expert, bad in enumerate(self.mismatched_rows)
                if bad
            ),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[:n]


@dataclass(frozen=True)
class MoELayerDiff:
    routes: RouteDiff
    gates: TensorDiff | None
    expert_outputs: TensorDiff | None
    combine_route_matched: TensorDiff | None
    combine_route_changed: TensorDiff | None
    first_stage_counts: Mapping[str, int]
    combine_only_mismatch_tokens: int | None
    experts: ExpertBreakdown | None = None
    skipped: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        def opt(diff: TensorDiff | None) -> dict[str, Any] | None:
            return None if diff is None else diff.to_dict()

        return {
            "routes": self.routes.to_dict(),
            "gates": opt(self.gates),
            "expert_outputs": opt(self.expert_outputs),
            "combine_route_matched": opt(self.combine_route_matched),
            "combine_route_changed": opt(self.combine_route_changed),
            "first_stage_counts": dict(self.first_stage_counts),
            "combine_only_mismatch_tokens": self.combine_only_mismatch_tokens,
            "worst_experts": None if self.experts is None else self.experts.worst(),
            "skipped": list(self.skipped),
        }


def _mask(
    token_mask: torch.Tensor | None, tokens: int, device: torch.device | None = None
) -> torch.Tensor:
    if token_mask is None:
        return torch.ones(tokens, dtype=torch.bool, device=device)
    if token_mask.shape != (tokens,) or token_mask.dtype != torch.bool:
        raise ValueError(f"token_mask must be a bool tensor of shape ({tokens},)")
    return token_mask.to(device)


def first_diverging_stage(
    reference: MoELayerCapture,
    candidate: MoELayerCapture,
) -> torch.Tensor:
    """Per token index into :data:`STAGES` of the first stage whose tensors differ bitwise.

    Missing tensors on either side are treated as equal for that stage; check
    :attr:`MoELayerDiff.skipped` before reading a token as ``equal``.
    """
    _validate_pair(reference, candidate)
    ref, cand = reference.canonical(), candidate.canonical()
    tokens, device = ref.num_tokens, ref.topk_ids.device
    route_bad = ~route_set_match(ref, cand)
    gate_bad = torch.zeros(tokens, dtype=torch.bool, device=device)
    if ref.topk_weights is not None and cand.topk_weights is not None:
        gate_bad = row_mismatch(ref.topk_weights, cand.topk_weights)
    expert_bad = torch.zeros(tokens, dtype=torch.bool, device=device)
    if ref.expert_outputs is not None and cand.expert_outputs is not None:
        expert_bad = row_mismatch(ref.expert_outputs, cand.expert_outputs)
    combine_bad = torch.zeros(tokens, dtype=torch.bool, device=device)
    if ref.combined is not None and cand.combined is not None:
        combine_bad = row_mismatch(ref.combined, cand.combined)
    stage = torch.full((tokens,), STAGES.index("equal"), dtype=torch.long, device=device)
    for name, bad in (
        ("combine", combine_bad),
        ("expert", expert_bad),
        ("gate", gate_bad),
        ("route", route_bad),
    ):
        stage = torch.where(bad, STAGES.index(name), stage)
    return stage


def compare_moe_layer(
    reference: MoELayerCapture,
    candidate: MoELayerCapture,
    token_mask: torch.Tensor | None = None,
    num_experts: int | None = None,
) -> MoELayerDiff:
    """Compare one MoE layer with routes, gates, expert outputs and combine kept apart."""
    _validate_pair(reference, candidate)
    mask = _mask(token_mask, reference.num_tokens, reference.topk_ids.device)
    ref, cand = reference.canonical(), candidate.canonical()
    routes = compare_routes(reference, candidate, mask)
    same = route_set_match(ref, cand) & mask
    skipped: list[str] = []

    gates = None
    if ref.topk_weights is not None and cand.topk_weights is not None:
        gates = summarize_diff(ref.topk_weights[same], cand.topk_weights[same])
    else:
        skipped.append("gate")

    expert_diff = None
    experts = None
    if ref.expert_outputs is not None and cand.expert_outputs is not None:
        ref_out, cand_out = ref.expert_outputs[same], cand.expert_outputs[same]
        expert_diff = summarize_diff(ref_out.flatten(0, 1), cand_out.flatten(0, 1))
        ids = ref.topk_ids[same].flatten().long()
        bad = (~bit_equal(ref_out, cand_out)).flatten(0, 1).any(dim=1)
        width = num_experts if num_experts is not None else int(ids.max()) + 1 if ids.numel() else 0
        if ids.numel() and int(ids.max()) >= width:
            raise ValueError(f"expert id {int(ids.max())} outside num_experts={width}")
        experts = ExpertBreakdown(
            compared_rows=tuple(torch.bincount(ids, minlength=width).tolist()),
            mismatched_rows=tuple(torch.bincount(ids[bad], minlength=width).tolist()),
        )
    else:
        skipped.append("expert")

    combine_same = combine_changed = None
    combine_only = None
    if ref.combined is not None and cand.combined is not None:
        if ref.combined.shape != cand.combined.shape:
            raise ValueError("combined outputs must have the same shape")
        combine_same = summarize_diff(ref.combined[same], cand.combined[same])
        changed = ~route_set_match(ref, cand) & mask
        combine_changed = summarize_diff(ref.combined[changed], cand.combined[changed])
        if gates is not None and expert_diff is not None:
            stage = first_diverging_stage(ref, cand)
            combine_only = int(((stage == STAGES.index("combine")) & mask).sum())
    else:
        skipped.append("combine")

    stage = first_diverging_stage(ref, cand)[mask]
    counts = {name: int((stage == idx).sum()) for idx, name in enumerate(STAGES)}
    return MoELayerDiff(
        routes=routes,
        gates=gates,
        expert_outputs=expert_diff,
        combine_route_matched=combine_same,
        combine_route_changed=combine_changed,
        first_stage_counts=counts,
        combine_only_mismatch_tokens=combine_only,
        experts=experts,
        skipped=tuple(skipped),
    )


@dataclass(frozen=True)
class MoEModelDiff:
    layers: Mapping[int, MoELayerDiff]
    first_divergence: Mapping[str, int]
    first_divergence_layer_histogram: Mapping[int, int]
    tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens,
            "first_divergence": dict(self.first_divergence),
            "first_divergence_layer_histogram": {
                str(k): v for k, v in sorted(self.first_divergence_layer_histogram.items())
            },
            "layers": {str(k): v.to_dict() for k, v in sorted(self.layers.items())},
        }


def compare_moe_model(
    reference: Mapping[int, MoELayerCapture],
    candidate: Mapping[int, MoELayerCapture],
    token_mask: torch.Tensor | None = None,
    num_experts: int | None = None,
) -> MoEModelDiff:
    """Compare every MoE layer and locate each token's first diverging (layer, stage).

    ``first_divergence`` counts tokens by the stage at their first diverging layer;
    ``equal`` means no compared stage differed in any layer.
    """
    if set(reference) != set(candidate):
        raise ValueError("reference and candidate must capture the same MoE layers")
    if not reference:
        raise ValueError("at least one MoE layer is required")
    layers = sorted(reference)
    tokens = reference[layers[0]].num_tokens
    mask = _mask(token_mask, tokens, reference[layers[0]].topk_ids.device)
    equal = STAGES.index("equal")
    first_layer = torch.full((tokens,), -1, dtype=torch.long, device=mask.device)
    first_stage = torch.full((tokens,), equal, dtype=torch.long, device=mask.device)
    diffs: dict[int, MoELayerDiff] = {}
    for layer in layers:
        ref, cand = reference[layer], candidate[layer]
        if ref.num_tokens != tokens:
            raise ValueError(f"layer {layer} covers {ref.num_tokens} tokens, expected {tokens}")
        diffs[layer] = compare_moe_layer(ref, cand, mask, num_experts)
        stage = first_diverging_stage(ref, cand)
        new = (first_layer < 0) & (stage != equal)
        first_layer = torch.where(new, layer, first_layer)
        first_stage = torch.where(new, stage, first_stage)
    first_stage, first_layer = first_stage[mask], first_layer[mask]
    histogram: dict[int, int] = {}
    for layer in first_layer[first_layer >= 0].tolist():
        histogram[layer] = histogram.get(layer, 0) + 1
    return MoEModelDiff(
        layers=diffs,
        first_divergence={name: int((first_stage == i).sum()) for i, name in enumerate(STAGES)},
        first_divergence_layer_histogram=histogram,
        tokens=int(mask.sum()),
    )


@dataclass(frozen=True)
class ReplayAudit:
    """Training's own top-k (shadow) vs the routes R3 replayed, per MoE layer."""

    layers: Mapping[int, RouteDiff]

    @property
    def masked_route_flips(self) -> int:
        return sum(diff.route_set_mismatch_tokens for diff in self.layers.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "masked_route_flips": self.masked_route_flips,
            "layers": {str(k): v.to_dict() for k, v in sorted(self.layers.items())},
        }


def audit_router_replay(
    replayed_ids: Mapping[int, torch.Tensor],
    shadow_ids: Mapping[int, torch.Tensor],
    token_mask: torch.Tensor | None = None,
    shadow_scores: Mapping[int, torch.Tensor] | None = None,
) -> ReplayAudit:
    """Count route flips that R3 hid: training's own selection vs the replayed routes.

    Under strict G6 every same-version token must have zero masked flips; a nonzero
    count means the router is not bitwise-aligned and R3 is hiding it.
    """
    if set(replayed_ids) != set(shadow_ids):
        raise ValueError("replayed and shadow routes must cover the same layers")
    layers = {}
    for layer in sorted(replayed_ids):
        scores = None if shadow_scores is None else shadow_scores.get(layer)
        # The shadow side is the reference so margins come from training's own scores.
        layers[layer] = compare_routes(
            MoELayerCapture(topk_ids=shadow_ids[layer], router_scores=scores),
            MoELayerCapture(topk_ids=replayed_ids[layer]),
            token_mask,
        )
    return ReplayAudit(layers=layers)
