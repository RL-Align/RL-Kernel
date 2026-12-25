# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU drift measurements for LongCat latents, speech features and gradients."""

import math
from dataclasses import dataclass

import torch

RELATIVE_L2_EPS_V1 = 1e-12


@dataclass(frozen=True)
class FixtureLimits:
    """Keep proposals separate from observations. Row 08 owns approval."""

    stream: str
    relative_l2: float
    max_abs_over_rms: float
    approved: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.relative_l2 < 1:
            raise ValueError("relative L2 limit must be in [0, 1)")
        if not 0 <= self.max_abs_over_rms < math.inf:
            raise ValueError("expected a finite nonnegative max/RMS limit")


@dataclass(frozen=True)
class FixtureMetrics:
    """One named tensor at one boundary. First mismatch is a flat logical offset."""

    stream: str
    boundary: str
    finite_count: int
    first_mismatch: int | None
    max_abs: float
    relative_l2: float
    max_abs_over_rms: float | None
    candidate_is_zero: bool

    def __post_init__(self) -> None:
        if type(self.finite_count) is not int or self.finite_count < 1:
            raise ValueError("expected a positive finite element count")
        if type(self.candidate_is_zero) is not bool:
            raise ValueError("expected a boolean candidate_is_zero metric")
        values = (self.max_abs, self.relative_l2)
        if self.max_abs_over_rms is not None:
            values += (self.max_abs_over_rms,)
        if not all(type(x) in (float, int) and 0 <= x < math.inf for x in values):
            raise ValueError(f"{self.stream}/{self.boundary}: invalid comparison metric")

    def within_limits(self, limits: FixtureLimits | None) -> bool:
        if limits is None or limits.approved is not True or limits.stream != self.stream:
            raise ValueError(f"{self.stream}/{self.boundary} requires approved limits")
        # The L2 denominator floor can hide a zero prediction against a tiny reference.
        if self.max_abs_over_rms is None:
            return self.candidate_is_zero and self.max_abs == 0
        return (
            not self.candidate_is_zero
            and self.relative_l2 <= limits.relative_l2
            and self.max_abs_over_rms <= limits.max_abs_over_rms
        )


def measure_fixture(
    candidate: torch.Tensor, reference: torch.Tensor, *, stream: str, boundary: str
) -> FixtureMetrics:
    """Measure common-input drift without assigning a verdict or fitting thresholds."""
    label = f"{stream}/{boundary}"
    if not stream.strip() or not boundary.strip():
        raise ValueError("expected a named stream and boundary")
    if candidate.shape != reference.shape or not reference.numel():
        raise ValueError(f"{label}: expected matching nonempty shapes")
    if not candidate.is_floating_point() or not reference.is_floating_point():
        raise ValueError(f"{label}: expected floating-point tensors")

    actual, expected = (x.detach().to("cpu", torch.float64) for x in (candidate, reference))
    for name, tensor in (("candidate", actual), ("reference", expected)):
        count = int(torch.isfinite(tensor).sum())
        if count != tensor.numel():
            raise ValueError(f"{label}: {name} has {count}/{tensor.numel()} finite values")

    error = (actual - expected).abs()
    maximum = float(error.max())
    norm = float(expected.norm())
    if not math.isfinite(norm):
        raise ValueError(f"{label}: nonfinite reference norm")
    relative = float(error.norm()) / max(norm, RELATIVE_L2_EPS_V1)
    rms = norm / math.sqrt(expected.numel())
    scaled = maximum / rms if rms else None
    first = int((error != 0).byte().argmax()) if maximum else None
    return FixtureMetrics(
        stream,
        boundary,
        expected.numel(),
        first,
        maximum,
        relative,
        scaled,
        candidate_is_zero=not bool(actual.any()),
    )
