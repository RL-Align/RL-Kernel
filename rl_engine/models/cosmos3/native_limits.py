# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Limits against native Diffusers, and the attention kernels of a comparison, RFC #1476 row 04."""

from collections.abc import Callable, Iterable, Mapping
from math import isnan

import torch
from torch.profiler import ProfilerActivity, profile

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
    """Limits, twice the largest errors of BF16 against FP32 over the recorded inputs.

    A relative L2 limit of 1 is not valid. The second result has the errors of these tensors.
    """
    largest: Errors = {}
    for bf16, fp32 in runs:
        if bf16.keys() != fp32.keys() or largest and largest.keys() != bf16.keys():
            raise ValueError("the recorded runs have different tensors")
        for name, reference in fp32.items():
            relative, maximum = measure_errors(bf16[name], reference)
            if isnan(relative):
                raise ValueError(f"{name}: the error is not a number")
            seen = largest.get(name, (0, 0))
            largest[name] = max(seen[0], relative), max(seen[1], maximum)
    invalid = {name: errors for name, errors in largest.items() if errors[0] >= 0.5}
    limits = {name: (2 * a, 2 * b) for name, (a, b) in largest.items() if name not in invalid}
    return limits, invalid


def observe_kernels(run: Callable[[], object]) -> str:
    """The kernels that PyTorch SDPA starts in the forward passes of a run."""
    with profile(activities=[ProfilerActivity.CPU]) as events:
        run()
    prefix = "aten::_scaled_dot_product_"
    kernels = dict.fromkeys(
        event.name.removeprefix(prefix)
        for event in events.events()
        if event.name.startswith(prefix) and not event.name.endswith("_backward")
    )
    return " + ".join(sorted(kernels))


def check_kernels(recorded: Mapping[str, str], observed: Mapping[str, str]) -> None:
    """A comparison records the attention kernel of each side."""
    for side, kernels in observed.items():
        if not kernels or kernels != recorded.get(side):
            raise ValueError(f"{side}: {kernels or None} ran, recorded {recorded.get(side)}")
