# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Limits from a native model in its own precision against the same code in FP32."""

from collections.abc import Iterable, Mapping
from math import isnan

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
    if not norm:
        # Only another zero tensor matches.
        error = float("inf") if difference.any() else 0.0
        return error, error
    rms = norm / reference.numel() ** 0.5
    return (difference.norm() / norm).item(), (difference.abs().max() / rms).item()


def calibrate(runs: Iterable[tuple[Tensors, Tensors]]) -> tuple[Errors, Errors]:
    """Limits, twice the largest errors of the native precision against FP32 over all inputs.

    A relative L2 limit of 1 is not valid. The second result has the errors of these tensors.
    """
    largest: Errors = {}
    for native, fp32 in runs:
        if native.keys() != fp32.keys() or largest and largest.keys() != native.keys():
            raise ValueError("the recorded runs have different tensors")
        for name, reference in fp32.items():
            relative, maximum = measure_errors(native[name], reference)
            if isnan(relative):
                raise ValueError(f"{name}: the error is not a number")
            seen = largest.get(name, (0, 0))
            largest[name] = max(seen[0], relative), max(seen[1], maximum)
    invalid = {name: errors for name, errors in largest.items() if errors[0] >= 0.5}
    limits = {name: (2 * a, 2 * b) for name, (a, b) in largest.items() if name not in invalid}
    return limits, invalid
