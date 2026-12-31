# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared error measurements, calibration and grading for aligned model outputs.

Based on the pi0.5 calibration in #1564 (@abinzzz) and VACE grading in #1631 (@BarryYeh).
Callers select the samples, tensor boundaries and any token masks.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import inf, isfinite, isnan, sqrt
from pathlib import Path
from typing import TypedDict

import torch

from rl_engine.validation.common.artifacts import TensorSpecs, check_tensor, open_shard
from rl_engine.validation.common.batch_invariance import bits_equal

Tensors = Mapping[str, torch.Tensor]
Errors = dict[str, tuple[float, float]]
METRICS = ("relative_l2", "max_abs_over_rms")


class FrozenLimit(TypedDict):
    relative_l2: float
    relative_l2_source: str
    max_abs_over_rms: float
    max_abs_over_rms_source: str
    report_only: bool


def _scaled_squares(x: torch.Tensor, scale: float, total: float) -> tuple[float, float]:
    """Accumulate sum(x²) as scale² * total without squaring extreme FP64 values."""
    peak = x.abs().max().item()
    if not isfinite(peak) or not isfinite(total):
        return scale, total + peak
    if peak > scale:
        total *= (scale / peak) ** 2
        scale = peak
    if peak:
        total += (x / scale).square().sum().item()
    return scale, total


@torch.no_grad()
def measure_errors(
    actual: torch.Tensor, reference: torch.Tensor, *, allow_zero_reference: bool = True
) -> tuple[float, float]:
    """Relative L2 and peak absolute error divided by reference RMS, reduced in FP64."""
    if actual.shape != reference.shape:
        raise ValueError(f"shape {tuple(actual.shape)}, reference {tuple(reference.shape)}")
    if not reference.numel():
        raise ValueError("cannot compare empty tensors")

    # Bound the FP64 working set even for long sequences and large weight gradients.
    scaled = torch.float64 in (actual.dtype, reference.dtype)
    ref_sq = diff_sq = ref_scale = peak = 0.0
    chunk = 1 << 20
    for a, b in zip(actual.flatten().split(chunk), reference.flatten().split(chunk), strict=True):
        ref = b.double()
        delta = a.double() - ref
        if scaled:
            ref_scale, ref_sq = _scaled_squares(ref, ref_scale, ref_sq)
            peak, diff_sq = _scaled_squares(delta, peak, diff_sq)
        else:
            # Keep the original reductions for BF16/FP32 calibration records.
            ref_sq += ref.square().sum().item()
            diff_sq += delta.square().sum().item()
            peak = max(peak, delta.abs().max().item())
    if isnan(ref_sq + diff_sq):
        raise ValueError("the error is not a number")
    if not isfinite(ref_sq + diff_sq):
        raise ValueError("non-finite calibration value")
    if not ref_sq:
        if not diff_sq:
            return (0.0, 0.0)
        if not allow_zero_reference:
            raise ValueError("nonzero result for a zero reference")
        return (inf, inf)
    if scaled:
        ratio = peak / ref_scale
        return ratio * sqrt(diff_sq / ref_sq), ratio * sqrt(reference.numel() / ref_sq)
    return sqrt(diff_sq / ref_sq), peak / sqrt(ref_sq / reference.numel())


def pair_errors(native: Tensors, fp32: Tensors) -> Errors:
    """Measure all tensors for one input before releasing either model's outputs."""
    if native.keys() != fp32.keys():
        raise ValueError("the recorded runs have different tensors")
    return {name: measure_errors(native[name], reference) for name, reference in fp32.items()}


def compare_shards(
    actual_path: Path,
    actual_digest: str,
    actual_specs: TensorSpecs,
    reference_path: Path,
    reference_digest: str,
    reference_specs: TensorSpecs,
    *,
    allow_zero_reference: bool = True,
) -> Errors:
    """Stream paired shards one tensor at a time, verifying digests, keys, shapes and dtypes."""
    if actual_specs.keys() != reference_specs.keys():
        raise ValueError("actual and reference specs have different tensor keys")
    with (
        open_shard(actual_path, actual_digest) as actual,
        open_shard(reference_path, reference_digest) as reference,
    ):
        for label, shard in (("actual", actual), ("reference", reference)):
            if mismatch := set(shard.keys()) ^ actual_specs.keys():
                raise ValueError(f"{label}: unexpected or missing tensors {sorted(mismatch)}")
        errors: Errors = {}
        for name in sorted(actual_specs):
            a = actual.get_tensor(name)
            r = reference.get_tensor(name)
            check_tensor(name, a, *actual_specs[name])
            check_tensor(name, r, *reference_specs[name])
            errors[name] = measure_errors(a, r, allow_zero_reference=allow_zero_reference)
        return errors


def freeze_limits(measurements: Mapping[str, Errors]) -> dict[str, FrozenLimit]:
    """Double each metric's maximum, keeping the greatest sample ID on ties.

    Relative L2 limits of one or more are for reporting only.
    """
    names = next(iter(measurements.values()), {}).keys()
    if not names:
        raise ValueError("no recorded errors")
    if any(row.keys() != names for row in measurements.values()):
        raise ValueError("the recorded runs have different tensors")

    frozen: dict[str, FrozenLimit] = {}
    for name in names:
        relative = peak = (0.0, "")
        for sample, row in measurements.items():
            l2, maximum = row[name]
            if not (0 <= l2 < inf and 0 <= maximum < inf):
                raise ValueError(f"{name}: invalid calibration error")
            relative = max(relative, (l2, sample))
            peak = max(peak, (maximum, sample))
        frozen[name] = {
            "relative_l2": 2 * relative[0],
            "relative_l2_source": relative[1],
            "max_abs_over_rms": 2 * peak[0],
            "max_abs_over_rms_source": peak[1],
            "report_only": 2 * relative[0] >= 1,
        }
    return frozen


def verify_holdout(frozen: Mapping[str, FrozenLimit], observed: Errors) -> list[str]:
    """Report exceeded metrics without changing the frozen limits."""
    if not frozen or observed.keys() != frozen.keys():
        raise ValueError("incomplete holdout results")
    exceeded = []
    for name, limit in frozen.items():
        thresholds = limit["relative_l2"], limit["max_abs_over_rms"]
        for metric, value, threshold in zip(METRICS, observed[name], thresholds, strict=True):
            if not isfinite(value) or value < 0:
                raise ValueError(f"invalid holdout error for {name}")
            if not limit["report_only"] and value > threshold:
                exceeded.append(f"{name}.{metric}")
    return exceeded


@dataclass(frozen=True)
class Grade:
    """Each error pair contains relative L2 and maximum absolute error over RMS."""

    verdict: str
    closer: bool
    bit_equal: bool
    to_native: tuple[float, float]
    to_fp32: tuple[float, float]
    native_to_fp32: tuple[float, float]
    limit: tuple[float, float] | None


def grade(
    actual: torch.Tensor,
    native: torch.Tensor,
    fp32: torch.Tensor,
    limit: FrozenLimit | Sequence[float] | None,
) -> Grade:
    """Compare aligned outputs using a frozen entry or a published pair of limits.

    Both errors against native must be within their limits. A nonzero candidate
    outside either limit can still pass if neither FP32 error exceeds native's.
    A missing or report-only limit never grants a pass. Bitwise equality is reported separately.
    """
    if isinstance(limit, Mapping):
        limit = None if limit["report_only"] else (limit["relative_l2"], limit["max_abs_over_rms"])
    if limit is not None:
        relative, peak = limit
        if not (0 <= relative < 1 and 0 <= peak < inf):
            raise ValueError(f"{limit} is not a valid limit")
        limit = (relative, peak)
    if actual.shape != native.shape:
        raise ValueError(f"shape {tuple(actual.shape)}, reference {tuple(native.shape)}")
    if not (native.isfinite().all() and fp32.isfinite().all()):
        raise ValueError("a reference must be finite")
    native_to_fp32 = measure_errors(native, fp32)
    if not isfinite(native_to_fp32[0]):
        raise ValueError("the FP32 reference is all zero, and the native result is not")
    if not actual.isfinite().all():
        return Grade("fail", False, False, (inf, inf), (inf, inf), native_to_fp32, limit)

    to_native = measure_errors(actual, native)
    to_fp32 = measure_errors(actual, fp32)
    closer, verdict = False, "no limit"
    if not isfinite(to_native[0]):  # A nonzero candidate cannot replace an all-zero native result.
        verdict = "fail"
    elif limit is not None:
        within = to_native[0] <= limit[0] and to_native[1] <= limit[1]
        closer = (
            not within
            and all(a <= b for a, b in zip(to_fp32, native_to_fp32, strict=True))
            and bool(actual.any())
        )
        verdict = "pass" if within or closer else "fail"
    return Grade(
        verdict, closer, bits_equal(actual, native), to_native, to_fp32, native_to_fp32, limit
    )
