# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-67: compare raw, teacher-forced rollout observations before any RL correction."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from math import isfinite

import torch
from torch import Tensor

from rl_engine.contracts.operators.qsa_block_select import qwen4_qsa_block_select_contract
from rl_engine.contracts.profiles.precision.qwen4 import PrecisionPair, Profile
from rl_engine.models.qwen4.spec import LAYER_TYPES, OFFICIAL_FINGERPRINT
from rl_engine.moe.contract import tensor_sha256
from rl_engine.validation.common.logprob_drift import summarize_logprob_drift

_QSA = qwen4_qsa_block_select_contract(OFFICIAL_FINGERPRINT)


@dataclass(frozen=True)
class RolloutCapture:
    """One unpadded sequence. Score i predicts token i+1. Layers are zero-based.

    precision describes the original run, even when comparing saved CPU tensors.
    Supply QW4-23 block IDs for the same observed QSA layers on both sides.
    For FP8 checkpoints record the frozen PLE digest from each loaded model.
    """

    precision: PrecisionPair
    token_ids: Tensor  # int64 [T], including the prompt
    logprobs: Tensor  # raw FP32 [T-1]
    qsa_blocks: dict[int, Tensor] | None = None  # layer -> int32 [T, 512]
    source_weight_sha256: str | None = None  # BF16 parent of a converted snapshot
    ple_sha256: str | None = None  # QW4-04/35 manifest of the effective frozen PLE tables


def _check_profiles(base: PrecisionPair, trial: PrecisionPair, source: str | None) -> None:
    if base.backend != "cuda" or trial.backend != "cuda":
        raise ValueError("QW4-67 expects CUDA rollout profiles")
    if base.profile not in (Profile.BF16_KV_FP4, Profile.BF16_KV_FP4_OFF):
        raise ValueError("expected a matched BF16 reference")
    if not trial.policy.comparison_only or (
        trial.rollout_expert_dtype == "bfloat16"
        and trial.rollout.qsa_indexer_dtype != "fp8"
        and trial.rollout.checkpoint_format != "fp8"
    ):
        raise ValueError("expected low-bit rollout experts, FP8 indexer KV or an FP8 checkpoint")

    if source is not None and source != base.rollout.weight_sha256:
        raise ValueError("candidate has a different BF16 source")
    # Keep the native attention cache recipe independent of indexer precision.
    for side in ("train", "rollout"):
        before, after = getattr(base, side), getattr(trial, side)
        for field in ("kv_fp4", "kv_recipe_id", "gdn_state_dtype", "ple_storage_dtype"):
            if getattr(before, field) != getattr(after, field):
                raise ValueError(f"unmatched control: {field}")
        changed = before.weight_sha256 != after.weight_sha256
        converted = after.checkpoint_format == "fp8"
        repacked = side == "rollout" and trial.rollout_expert_dtype != "bfloat16"
        if converted and not changed:
            raise ValueError("expected a distinct FP8 checkpoint digest")
        if changed and (source is None or not (converted or repacked)):
            raise ValueError(
                f"unmatched {side} weights: supply the BF16 source of converted weights"
            )


def _check_ple(base: RolloutCapture, trial: RolloutCapture) -> None:
    # FP8 conversion can change the table even if the loader restores BF16 storage.
    before, after = base.ple_sha256, trial.ple_sha256
    if before is None and after is None and trial.precision.rollout.checkpoint_format != "fp8":
        return
    if not isinstance(before, str) or not re.fullmatch(r"[0-9a-f]{64}", before) or before != after:
        raise ValueError("expected matching ple_sha256 digests of the frozen BF16 tables")


def _sorted_blocks(ids: Tensor, length: int) -> Tensor:
    """Check QW4-23 request-local IDs and retain a second view for set comparison."""
    if ids.dtype != torch.int32 or ids.shape != (length, _QSA.block_topk):
        raise ValueError("expected int32 QSA block IDs [T, 512]")
    complete = torch.arange(1, length + 1, device=ids.device)[:, None] // _QSA.compress_ratio
    active = torch.arange(_QSA.block_topk, device=ids.device) < complete
    if not torch.where(active, (ids >= 0) & (ids < complete), ids == -1).all():
        raise ValueError("incomplete, non-causal or incorrectly padded QSA selection")
    ordered = ids.sort(dim=-1).values
    if ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any():
        raise ValueError("duplicate QSA block ID")
    return ordered


def validate_qsa_layer(layer: int) -> None:
    """Reject GDN and out-of-range layers before capture or comparison."""
    if (
        type(layer) is not int
        or not 0 <= layer < len(LAYER_TYPES)
        or LAYER_TYPES[layer] != "full_attention"
    ):
        raise ValueError(f"invalid QSA layer {layer!r}")


def _compare_blocks(base: RolloutCapture, trial: RolloutCapture) -> dict:
    left, right = base.qsa_blocks or {}, trial.qsa_blocks or {}
    for layer in (*left, *right):
        validate_qsa_layer(layer)
    if left.keys() != right.keys() or (
        trial.precision.rollout.qsa_indexer_dtype == "fp8" and not left
    ):
        raise ValueError("provide matching QSA layer observations for the FP8 indexer")
    result = {}
    for layer, a in left.items():
        b = right[layer].to(a.device)
        length = base.token_ids.numel()
        # An ordering change alone can change reduction order without changing membership.
        membership = (_sorted_blocks(a, length) != _sorted_blocks(b, length)).any(dim=-1)
        any_change = (a != b).any(dim=-1)
        result[str(layer)] = {
            "queries": length,
            "queries_over_budget": max(0, length + 1 - (_QSA.block_topk + 1) * _QSA.compress_ratio),
            "changed_set": int(membership.sum()),
            "order_only": int((any_change & ~membership).sum()),
        }
    return result


@torch.no_grad()
def compare_lowbit_rollout(
    reference: RolloutCapture, candidate: RolloutCapture, *, mask: Tensor | None = None
) -> dict:
    """Compare matched captures. A zero drift never promotes the candidate to a release gate.

    The optional mask selects next-token scores only. Compare every input token and
    every supplied QSA query, including prompt rows that influence later scores.
    """
    _check_profiles(reference.precision, candidate.precision, candidate.source_weight_sha256)
    _check_ple(reference, candidate)
    ids = reference.token_ids
    length = ids.numel()
    for capture in (reference, candidate):
        tokens, scores = capture.token_ids, capture.logprobs
        if tokens.dtype != torch.long or tokens.shape != (length,) or length < 2:
            raise ValueError("expected matching int64 token sequences [T], T >= 2")
        if scores.dtype != torch.float32 or scores.shape != (length - 1,):
            raise ValueError("expected FP32 next-token logprobs [T-1]")
    if not torch.equal(ids, candidate.token_ids.to(ids.device)):
        raise ValueError("teacher-forced token IDs differ")
    if ((ids < 0) | (ids >= OFFICIAL_FINGERPRINT["vocab_size"])).any():
        raise ValueError("token ID outside the Qwen4 vocabulary")

    a = reference.logprobs
    b = candidate.logprobs.to(a.device)
    if mask is None:
        mask = torch.ones_like(a, dtype=torch.bool)
    if mask.shape != a.shape or mask.dtype != torch.bool or not mask.any():
        raise ValueError("expected a nonempty bool mask [T-1]")
    mask = mask.to(a.device)
    a, b = a[mask], b[mask]
    if not torch.isfinite(a - b).all():
        raise ValueError("non-finite active logprob or difference")
    if ((a > 0) | (b > 0)).any():
        raise ValueError("active logprobs cannot be positive")
    stats = asdict(summarize_logprob_drift(b, a))
    if not isfinite(stats["mean_abs"]):
        # The FP32 sum can overflow even when every absolute difference is finite.
        stats["mean_abs"] = (b - a).abs().mean(dtype=torch.float64).item()
    diff = b.view(torch.int32) != a.view(torch.int32)
    return {
        "comparison_only": True,
        "release_gate": False,
        "reference": reference.precision.to_dict(),
        "candidate": candidate.precision.to_dict(),
        "source_weight_sha256": reference.precision.rollout.weight_sha256,
        "ple_sha256": reference.ple_sha256,
        "token_ids_sha256": tensor_sha256(ids),
        "mask_sha256": tensor_sha256(mask),
        "logprobs": {
            **stats,
            "changed_fp32_words": int(diff.sum()),
            "first_changed_token": (
                int(mask.nonzero().flatten()[diff][0]) + 1 if diff.any() else None
            ),
        },
        "qsa_by_layer": _compare_blocks(reference, candidate),
    }
