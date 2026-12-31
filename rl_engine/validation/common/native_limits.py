# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Error limits from the difference between a native precision and FP32.

``measure_errors`` and ``calibrate`` come from #1564 (@abinzzz, commit 820092c8a).
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite, isnan

import torch

Tensors = Mapping[str, torch.Tensor]
Errors = dict[str, tuple[float, float]]


def measure_errors(actual: torch.Tensor, reference: torch.Tensor) -> tuple[float, float]:
    """Relative L2 error, and largest error divided by the RMS of the reference."""
    if actual.shape != reference.shape:
        raise ValueError(f"shape {tuple(actual.shape)}, reference {tuple(reference.shape)}")
    reference = reference.double()
    difference = actual - reference
    norm = reference.norm()
    if not norm and not difference.any():
        return 0.0, 0.0
    rms = norm / reference.numel() ** 0.5
    return (difference.norm() / norm).item(), (difference.abs().max() / rms).item()


def pair_errors(native: Tensors, fp32: Tensors) -> Errors:
    """The errors of each tensor of one recorded input."""
    if native.keys() != fp32.keys():
        raise ValueError("the recorded runs have different tensors")
    return {name: measure_errors(native[name], reference) for name, reference in fp32.items()}


def limits_from_errors(runs: Iterable[Mapping[str, Iterable[float]]]) -> tuple[Errors, Errors]:
    """Limits, twice the largest errors of the native precision against FP32 over all inputs.

    A relative L2 limit of 1 is not valid. The second result has the errors of these tensors.
    An error that is negative or infinite, as against an all-zero FP32 tensor, is refused.
    """
    largest: Errors = {}
    for errors in runs:
        if largest and largest.keys() != errors.keys():
            raise ValueError("the recorded runs have different tensors")
        for name, (relative, maximum) in errors.items():
            if isnan(relative) or isnan(maximum):
                raise ValueError(f"{name}: the error is not a number")
            if not all(isfinite(x) and x >= 0 for x in (relative, maximum)):
                raise ValueError(f"{name}: {(relative, maximum)} is not a valid error")
            seen = largest.get(name, (0, 0))
            largest[name] = max(seen[0], relative), max(seen[1], maximum)
    if not largest:
        raise ValueError("no recorded errors")
    invalid = {name: errors for name, errors in largest.items() if errors[0] >= 0.5}
    limits = {name: (2 * a, 2 * b) for name, (a, b) in largest.items() if name not in invalid}
    return limits, invalid


def calibrate(runs: Iterable[tuple[Tensors, Tensors]]) -> tuple[Errors, Errors]:
    """:func:`limits_from_errors` for pairs of a native and an FP32 result."""
    return limits_from_errors(pair_errors(native, fp32) for native, fp32 in runs)


@dataclass(frozen=True)
class Grade:
    """The result of :func:`grade`. Each pair holds both numbers of :func:`measure_errors`."""

    verdict: str  # "pass", "fail" or "no limit"
    closer: bool  # over the limit, but at least as close to FP32 as the native result
    bit_equal: bool  # reported only, the verdict does not use it
    to_native: tuple[float, float]
    to_fp32: tuple[float, float]
    native_to_fp32: tuple[float, float]
    limit: tuple[float, float] | None


def grade(
    actual: torch.Tensor,
    native: torch.Tensor,
    fp32: torch.Tensor,
    limit: tuple[float, float] | None,
) -> Grade:
    """Compare a result with the native one and with FP32, all from the same input.

    It passes with both errors to the native result within ``limit``, or with both errors to FP32
    no larger than those of the native result. Without a limit the errors are only reported.
    A result that is not finite, or not zero where the native one is all zero, always fails.
    An all-zero FP32 result with a nonzero native one has no finite error and is refused.
    """
    if limit is not None and not (0 <= limit[0] < 1 and 0 <= limit[1]):
        raise ValueError(f"{limit} is not a valid limit")
    if not (native.isfinite().all() and fp32.isfinite().all()):
        raise ValueError("a reference must be finite")
    if native.any() and not fp32.any():
        raise ValueError("the FP32 reference is all zero, and the native result is not")
    to_native, to_fp32 = measure_errors(actual, native), measure_errors(actual, fp32)
    native_to_fp32 = measure_errors(native, fp32)
    closer, verdict = False, "no limit"
    if not actual.isfinite().all() or (not native.any() and actual.any()):
        verdict = "fail"
    elif limit is not None:
        within = to_native[0] <= limit[0] and to_native[1] <= limit[1]
        closer = not within and all(a <= b for a, b in zip(to_fp32, native_to_fp32, strict=True))
        verdict = "pass" if within or closer else "fail"
    bits = actual.dtype == native.dtype and torch.equal(actual, native)
    return Grade(verdict, closer, bits, to_native, to_fp32, native_to_fp32, limit)
