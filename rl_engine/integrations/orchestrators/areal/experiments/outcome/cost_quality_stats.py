# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Small-sample statistics of the cost-to-quality report (RFC #872, task 21).

The full comparison has 3 paired seeds, so intervals are Student-t over seeds (on the log
scale for ratios), always shown next to the per-seed values, plus the exact sign-flip p-value
of the paired differences. Time-to-target is right-censored: a censored seed is summarized as
"more than" its run's end, and the per-arm median counts it as +inf. CPU only, no SciPy.
"""

from __future__ import annotations

import itertools
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

# Two-sided 95 % Student-t quantiles t_{0.975, df}, df = 1..30; beyond 30 the normal 1.96
# understates by < 2 %, so df > 30 uses the df = 30 value as a slightly conservative bound.
_T975 = (
    12.706,
    4.303,
    3.182,
    2.776,
    2.571,
    2.447,
    2.365,
    2.306,
    2.262,
    2.228,
    2.201,
    2.179,
    2.160,
    2.145,
    2.131,
    2.120,
    2.110,
    2.101,
    2.093,
    2.086,
    2.080,
    2.074,
    2.069,
    2.064,
    2.060,
    2.056,
    2.052,
    2.048,
    2.045,
    2.042,
)
SIGN_FLIP_EXACT_MAX_N = 16  # 2**16 assignments; above that the p-value is left out


def t_quantile_975(df: int) -> float:
    if df < 1:
        raise ValueError("df must be >= 1")
    return _T975[min(df, len(_T975)) - 1]


@dataclass(frozen=True)
class Interval:
    """Mean over seeds with a 95 % Student-t interval (``low``/``high`` None for n < 2)."""

    n: int
    mean: float | None
    low: float | None
    high: float | None
    sd: float | None
    minimum: float | None
    maximum: float | None


def t_interval(values: Sequence[float]) -> Interval:
    n = len(values)
    if n == 0:
        return Interval(0, None, None, None, None, None, None)
    mean = statistics.fmean(values)
    if n == 1:
        return Interval(1, mean, None, None, None, values[0], values[0])
    sd = statistics.stdev(values)
    half = t_quantile_975(n - 1) * sd / math.sqrt(n)
    return Interval(n, mean, mean - half, mean + half, sd, min(values), max(values))


def geometric_interval(ratios: Sequence[float]) -> Interval:
    """Geometric mean of positive ratios with the t interval of their logs, back-transformed.

    ``sd`` stays on the log scale (the geometric standard deviation is ``exp(sd)``).
    """

    if any(not (r > 0 and math.isfinite(r)) for r in ratios):
        raise ValueError("ratios must be positive and finite")
    logs = t_interval([math.log(r) for r in ratios])
    if logs.mean is None:
        return logs

    def back(value: float | None) -> float | None:
        return None if value is None else math.exp(value)

    return Interval(
        logs.n,
        back(logs.mean),
        back(logs.low),
        back(logs.high),
        logs.sd,
        min(ratios),
        max(ratios),
    )


def sign_flip_p(differences: Sequence[float]) -> float | None:
    """Exact two-sided paired sign-flip (randomization) p-value of the mean difference.

    Counts the 2**n sign assignments whose |mean| is at least the observed |mean|. At n = 3
    the smallest possible value is 0.25. None for n < 2 or n > SIGN_FLIP_EXACT_MAX_N.
    """

    n = len(differences)
    if n < 2 or n > SIGN_FLIP_EXACT_MAX_N:
        return None
    observed = abs(sum(differences))
    tolerance = 1e-12 * max(1.0, sum(abs(d) for d in differences))
    hits = 0
    for signs in itertools.product((1.0, -1.0), repeat=n):
        if abs(sum(s * d for s, d in zip(signs, differences))) >= observed - tolerance:
            hits += 1
    return hits / 2**n


@dataclass(frozen=True)
class Censored:
    """A time-to-target style value: ``value`` if reached, else ``> end`` (``reached`` False)."""

    reached: bool
    value: float | None  # reached: the value; censored: the run's end (lower bound)


def censored_median(items: Sequence[Censored]) -> float | None:
    """Median with censored items counted as +inf; None unless more than half reached.

    With an even count the median is the mean of the two middle values, defined only when
    both are reached. A censored item without an end value still counts as +inf.
    """

    n = len(items)
    if n == 0:
        return None
    ordered = sorted(
        (item.value if item.reached and item.value is not None else math.inf) for item in items
    )
    if n % 2:
        middle = ordered[n // 2]
        return None if math.isinf(middle) else middle
    low, high = ordered[n // 2 - 1], ordered[n // 2]
    if math.isinf(low) or math.isinf(high):
        return None
    return (low + high) / 2


def reach_curve(items: Sequence[Censored]) -> list[tuple[float, float]]:
    """Kaplan-Meier fraction of items that reached the target by x: [(x, fraction), ...].

    A censored item stays at risk up to its end value (a censored item without one stays at
    risk throughout). With every censoring after the last reach, as with equal budgets on
    the step axis, this is the plain fraction reached.
    """

    events = sorted({item.value for item in items if item.reached and item.value is not None})
    survival = 1.0
    curve = []
    for x in events:
        at_risk = sum(
            1
            for item in items
            if item.value is None
            and not item.reached
            or (item.value is not None and item.value >= x)
        )
        reached_here = sum(1 for item in items if item.reached and item.value == x)
        if at_risk:
            survival *= 1.0 - reached_here / at_risk
        curve.append((x, 1.0 - survival))
    return curve


# Seed classes of a paired time-to-target comparison (protocol success.faster)
BOTH_REACHED = "both_reached"
ARM_CENSORED = "arm_censored"  # counts as slower; ratio is a lower bound
REF_CENSORED = "ref_censored"  # counts as faster; ratio is an upper bound
BOTH_CENSORED = "both_censored"  # excluded from the ratio and reported


@dataclass(frozen=True)
class PairedRatio:
    seed: int | str
    klass: str
    ratio: float | None
    bound: str | None  # ">=", "<=" or None (exact)
    faster: bool | None  # None when excluded

    @property
    def excluded(self) -> bool:
        return self.klass == BOTH_CENSORED


def paired_ratio(seed: int | str, arm: Censored, ref: Censored) -> PairedRatio:
    """Arm / reference with the protocol's censoring classes."""

    ratio: float | None = None
    a, r = arm.value, ref.value
    if a is not None and r is not None and a > 0 and r > 0 and math.isfinite(a / r):
        ratio = a / r
    if arm.reached and ref.reached:
        return PairedRatio(seed, BOTH_REACHED, ratio, None, ratio is not None and ratio < 1)
    if ref.reached:
        return PairedRatio(seed, ARM_CENSORED, ratio, ">=", False)
    if arm.reached:
        return PairedRatio(seed, REF_CENSORED, ratio, "<=", True)
    return PairedRatio(seed, BOTH_CENSORED, None, None, None)


@dataclass(frozen=True)
class RatioSummary:
    interval: Interval  # geometric mean over the non-excluded seeds with a ratio
    n_faster: int
    n_slower: int
    n_excluded: int
    bounds: tuple[str, ...]  # bound kinds that entered the mean (">=", "<=")


def summarize_ratios(pairs: Sequence[PairedRatio]) -> RatioSummary:
    used = [p for p in pairs if not p.excluded and p.ratio is not None]
    return RatioSummary(
        interval=geometric_interval([p.ratio for p in used if p.ratio is not None]),
        n_faster=sum(1 for p in pairs if p.faster is True),
        n_slower=sum(1 for p in pairs if p.faster is False),
        n_excluded=sum(1 for p in pairs if p.excluded),
        bounds=tuple(sorted({p.bound for p in used if p.bound})),
    )


def eval_noise_se(stds: Sequence[float | None], samples_per_problem: int) -> float | None:
    """Eval-sampling standard error of a mean of ``len(stds)`` avg@k scores.

    ``std`` is the evaluator's spread of the per-sample-index scores (``std_over_samples``),
    so one avg@k score has standard error ``std / sqrt(k)``; the mean of w evaluations has
    ``sqrt(sum std_i**2 / k) / w`` (independent evaluations).
    """

    if not stds or any(s is None for s in stds) or samples_per_problem < 1:
        return None
    w = len(stds)
    return math.sqrt(sum(float(s) ** 2 for s in stds if s is not None) / samples_per_problem) / w


__all__ = [
    "ARM_CENSORED",
    "BOTH_CENSORED",
    "BOTH_REACHED",
    "REF_CENSORED",
    "Censored",
    "Interval",
    "PairedRatio",
    "RatioSummary",
    "censored_median",
    "eval_noise_se",
    "geometric_interval",
    "paired_ratio",
    "reach_curve",
    "sign_flip_p",
    "summarize_ratios",
    "t_interval",
    "t_quantile_975",
]
