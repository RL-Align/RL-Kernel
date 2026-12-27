# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Native-to-reference error measures and limits, following the pi0.5 API in #1564.

Compare aligned tensors. Token masks, sharding and bitwise equality belong to the caller.
"""

from collections.abc import Iterable, Mapping
from contextlib import ExitStack
from math import inf, isfinite, isnan, sqrt
from pathlib import Path

import torch

from rl_engine.validation.common.artifacts import TensorSpecs, check_tensor, open_shard

Tensors = Mapping[str, torch.Tensor]
Errors = dict[str, tuple[float, float]]
METRICS = ("relative_l2", "max_abs_over_rms")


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
    ref_sq = diff_sq = peak = 0.0
    chunk = 1 << 20
    for a, b in zip(actual.flatten().split(chunk), reference.flatten().split(chunk), strict=True):
        ref = b.double()
        delta = a.double() - ref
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
    return sqrt(diff_sq / ref_sq), peak / sqrt(ref_sq / reference.numel())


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
    with ExitStack() as stack:
        actual = stack.enter_context(open_shard(actual_path, actual_digest))
        reference = stack.enter_context(open_shard(reference_path, reference_digest))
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


def _maxima(rows: Iterable[tuple[str, Errors]]) -> dict[str, dict[str, tuple[float, str]]]:
    """Reduce each metric independently. Use the sample ID to break ties reproducibly."""
    maxima: dict[str, dict[str, tuple[float, str]]] = {}
    for index, (sample, row) in enumerate(rows):
        if index and row.keys() != maxima.keys():
            raise ValueError("the recorded runs have different tensors")
        for name, pair in row.items():
            best = maxima.setdefault(name, {})
            for metric, value in zip(METRICS, pair, strict=True):
                if isnan(value) or value < 0:
                    raise ValueError(f"{name}: invalid {metric}")
                best[metric] = max(best.get(metric, (0.0, "")), (value, sample))
    return maxima


def calibrate(runs: Iterable[tuple[Tensors, Tensors]]) -> tuple[Errors, Errors]:
    """Stream native/reference pairs. Return doubled limits and undoubled invalid maxima."""

    def measured() -> Iterable[tuple[str, Errors]]:
        for i, (actual, reference) in enumerate(runs):
            if actual.keys() != reference.keys():
                raise ValueError("the recorded runs have different tensors")
            row = {}
            for name, tensor in reference.items():
                try:
                    row[name] = measure_errors(actual[name], tensor)
                except ValueError as exc:
                    raise ValueError(f"{name}: {exc}") from exc
            yield str(i), row

    limits, invalid = {}, {}
    for name, best in _maxima(measured()).items():
        relative, peak = (best[k][0] for k in METRICS)
        if 2 * relative >= 1:
            invalid[name] = (relative, peak)
        else:
            limits[name] = (2 * relative, 2 * peak)
    return limits, invalid


def freeze_limits(measurements: Mapping[str, Errors]) -> dict[str, dict[str, float | str | bool]]:
    """Return the per-metric limits with their source IDs for an auditable report."""
    limits = {}
    for name, best in _maxima(measurements.items()).items():
        limit: dict[str, float | str | bool] = {}
        for metric, (value, source) in best.items():
            limit[metric] = 2 * value
            limit[metric + "_source"] = source
        limit["report_only"] = 2 * best["relative_l2"][0] >= 1
        limits[name] = limit
    return limits


def verify_holdout(frozen, observed: Errors) -> list[str]:
    """Report exceeded metrics without changing the frozen limits."""
    if observed.keys() != frozen.keys():
        raise ValueError("incomplete holdout results")
    exceeded = []
    for name, limit in frozen.items():
        for metric, value in zip(METRICS, observed[name], strict=True):
            if not isfinite(value) or value < 0:
                raise ValueError(f"invalid holdout error for {name}")
            if not limit["report_only"] and value > limit[metric]:
                exceeded.append(f"{name}.{metric}")
    return exceeded
