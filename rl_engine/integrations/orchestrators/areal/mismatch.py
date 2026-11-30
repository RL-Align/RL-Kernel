# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Split a training/rollout log-probability comparison into its two causes.

An importance ratio that deviates from one has two sources, and conflating them
is the easiest way to read a numerical result as a policy result: the two engines
may disagree on the same weights (numerical drift), or the behaviour policy that
produced the tokens may simply be older (policy lag).  This module computes both
sides from arrays, so the arithmetic can be checked without a GPU, a Megatron
checkout or a live run.

Only numpy is used here on purpose: the same function has to be usable from the
adapter, from a notebook over dumped tensors, and from a CI job.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

PERCENTILES = (50, 90, 99)


@dataclass(frozen=True)
class Distribution:
    count: int
    mean: float
    minimum: float
    maximum: float
    p50: float
    p90: float
    p99: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean": self.mean,
            "min": self.minimum,
            "max": self.maximum,
            "p50": self.p50,
            "p90": self.p90,
            "p99": self.p99,
        }


@dataclass(frozen=True)
class GroupSummary:
    """One bucket of tokens: same policy version, or an older one."""

    tokens: int
    mismatched: int
    share: float

    @property
    def mismatch_rate(self) -> float:
        return 0.0 if self.tokens == 0 else self.mismatched / self.tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens,
            "mismatched": self.mismatched,
            "share": self.share,
            "mismatch_rate": self.mismatch_rate,
        }


@dataclass(frozen=True)
class Comparison:
    """Exact same-token comparison plus the ratio decomposition."""

    tokens: int
    mismatched: int
    same_version: GroupSummary
    historical_version: GroupSummary
    logp_error: Distribution
    importance_ratio: Distribution
    clipped_tokens: int
    clip: float | None

    @property
    def mismatch_rate(self) -> float:
        return 0.0 if self.tokens == 0 else self.mismatched / self.tokens

    @property
    def clip_rate(self) -> float:
        return 0.0 if self.tokens == 0 else self.clipped_tokens / self.tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "tokens": self.tokens,
            "mismatched": self.mismatched,
            "mismatch_rate": self.mismatch_rate,
            "same_version": self.same_version.to_dict(),
            "historical_version": self.historical_version.to_dict(),
            "logp_error": self.logp_error.to_dict(),
            "importance_ratio": self.importance_ratio.to_dict(),
            "clipped_tokens": self.clipped_tokens,
            "clip_rate": self.clip_rate,
            "clip": self.clip,
        }


def _distribution(values: np.ndarray) -> Distribution:
    if values.size == 0:
        return Distribution(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    percentiles = np.percentile(values, PERCENTILES)
    return Distribution(
        count=int(values.size),
        mean=float(values.mean()),
        minimum=float(values.min()),
        maximum=float(values.max()),
        p50=float(percentiles[0]),
        p90=float(percentiles[1]),
        p99=float(percentiles[2]),
    )


def _group(tokens: int, mismatched: int, total: int) -> GroupSummary:
    return GroupSummary(
        tokens=tokens,
        mismatched=mismatched,
        share=0.0 if total == 0 else tokens / total,
    )


def compare(
    training_logprobs: np.ndarray,
    rollout_logprobs: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    policy_version: np.ndarray | None = None,
    behaviour_version: np.ndarray | None = None,
    clip: float | None = None,
) -> Comparison:
    """Compare the two engines on the tokens both computed.

    ``mask`` selects the tokens to compare (for example selected tokens only);
    ``policy_version``/``behaviour_version`` split the result into same-version and
    historical-version tokens; ``clip`` adds the fraction of importance ratios
    outside ``[1/clip, clip]``.  A token is counted as mismatched when the two
    values are not bitwise equal, which is the strict mode acceptance criterion.
    """
    train = np.asarray(training_logprobs, dtype=np.float32).reshape(-1)
    roll = np.asarray(rollout_logprobs, dtype=np.float32).reshape(-1)
    if train.shape != roll.shape:
        raise ValueError(
            f"training and rollout log-probs must have the same shape, got {train.shape} "
            f"and {roll.shape}"
        )
    if clip is not None and clip < 1.0:
        raise ValueError(f"clip must be >= 1, got {clip}")

    selected = np.ones(train.shape, dtype=bool) if mask is None else np.asarray(mask).reshape(-1)
    if selected.shape != train.shape:
        raise ValueError("mask must match the log-probability shape")
    train = train[selected]
    roll = roll[selected]

    mismatched_mask = train != roll
    total = int(train.size)
    same_mask: np.ndarray | None = None
    if policy_version is not None and behaviour_version is not None:
        policy = np.asarray(policy_version).reshape(-1)[selected]
        behaviour = np.asarray(behaviour_version).reshape(-1)[selected]
        if policy.shape != train.shape:
            raise ValueError("version arrays must match the log-probability shape")
        same_mask = policy == behaviour
        same_tokens = int(same_mask.sum())
        same_group = _group(same_tokens, int(mismatched_mask[same_mask].sum()), total)
        historical_group = _group(
            total - same_tokens, int(mismatched_mask[~same_mask].sum()), total
        )
    else:
        # Without version information nothing can be attributed to policy lag, so
        # every token is reported as same-version rather than guessed.
        same_group = _group(total, int(mismatched_mask.sum()), total)
        historical_group = _group(0, 0, total)

    ratio = np.exp(train - roll)
    if clip is None:
        clipped = 0
    else:
        clipped = int(((ratio < 1.0 / clip) | (ratio > clip)).sum())

    return Comparison(
        tokens=total,
        mismatched=int(mismatched_mask.sum()),
        same_version=same_group,
        historical_version=historical_group,
        logp_error=_distribution(np.abs(train - roll)),
        importance_ratio=_distribution(ratio),
        clipped_tokens=clipped,
        clip=clip,
    )


def write_comparison(directory: str | Path, name: str, comparison: Comparison) -> Path:
    """Record one comparison under ``directory`` so the run keeps its own evidence."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{name}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(comparison.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return path


def compare_and_record(
    directory: str | Path,
    name: str,
    training_logprobs: np.ndarray,
    rollout_logprobs: np.ndarray,
    **kwargs: Any,
) -> tuple[Comparison, Path]:
    comparison = compare(training_logprobs, rollout_logprobs, **kwargs)
    return comparison, write_comparison(directory, name, comparison)


def summarize(comparison: Comparison) -> Mapping[str, Any]:
    """A one-line view for logs and manifests."""
    return {
        "tokens": comparison.tokens,
        "mismatch_rate": comparison.mismatch_rate,
        "same_version_mismatch_rate": comparison.same_version.mismatch_rate,
        "historical_version_share": comparison.historical_version.share,
        "logp_error_p99": comparison.logp_error.p99,
        "clip_rate": comparison.clip_rate,
    }


__all__ = [
    "Comparison",
    "Distribution",
    "GroupSummary",
    "compare",
    "compare_and_record",
    "summarize",
    "write_comparison",
]
