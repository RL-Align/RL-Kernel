# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare the tensors of two recorded LTX-2.5 runs (RFC #1208 row 07, section 3).

Each function compares the tensor at one path of both traces and returns a row 02
``VerdictRecord``. ``measure`` only reports, ``score_exact`` compares bits, and ``score_limits``
grades against an approved limit. A comparison that means nothing, for example without an approved
limit or of a run with itself, raises an ``EvidenceError`` with the reason. A tensor that is wrong
gets a ``"fail"``.

The metrics are computed in FP64 on the CPU, whatever device the runs used. ``violations`` counts
against the limit: how many of the two distances are over a measured one, or how many elements are
over the tolerance of the FP32 *reduction* tier. It is 0 where no limit applies.
"""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.ltx.evidence import (
    ComparisonMetrics,
    EvidenceError,
    EvidenceManifest,
    EvidenceTrace,
    Mode,
    TensorRecord,
    VerdictRecord,
    _at,
    _check_fp32_run,
    _check_provenance,
    _is_as_wide,
    _require,
    _require_same_fields,
    _state_difference,
)
from rl_engine.models.ltx.numeric_limits import LimitRegistry, NumericLimit
from rl_engine.models.ltx.strict_profile import check_strict_run

# Raise the version with any change to the metrics, to EPSILON, to LIMIT_FACTOR or to the contract's
# FP32 reduction tier. The limits measured with the old version then no longer apply.
COMPARATOR_VERSION = "ltx-2.5-comparator-v1"

# The smallest positive FP32 number. It keeps the division by an all-zero reference defined and is
# below the norm of every other FP32, BF16 or FP16 tensor. A larger value, such as the usual 1e-12,
# would let an all-zero result pass against a small gradient.
EPSILON = 2.0**-149

# What two runs share before a limit applies to them. Kernel routes and math flags may differ,
# because the official run keeps the vendor's.
PLATFORM_KEYS = ("device_kind", "device_name", "torch_version", "cuda_version")

_BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


@dataclass(frozen=True)
class RecordedRun:
    """A trace and its tensors, keyed by the paths of ``trace.tensors()``.

    ``operators`` names the profile's operators that the run must have used, or all if ``None``.
    """

    trace: EvidenceTrace
    tensors: Mapping[str, torch.Tensor]
    operators: Collection[str] | None = None

    def record(self, path: str, side: str) -> TensorRecord:
        if path not in self.trace.records:
            raise EvidenceError("", f"is missing from the {side} trace")
        return self.trace.records[path]

    def load(self, path: str, side: str) -> tuple[TensorRecord, torch.Tensor]:
        """Return the record and a CPU copy of the tensor, after checking that they match."""
        record = self.record(path, side)
        _require(path in self.tensors, "", f"is missing from the {side} tensors")
        tensor = self.tensors[path].detach().cpu()
        actual = TensorRecord.capture(
            tensor, name=record.name, layout=record.layout, stream=record.stream
        )
        _require(actual == record, "", f"the {side} tensor does not match its recorded digest")
        return record, tensor


def measure(path: str, candidate: RecordedRun, reference: RecordedRun) -> VerdictRecord:
    """Report the distances between any two runs, without a verdict or a profile check."""
    return _compare(path, "report_only", candidate, reference)


def score_exact(path: str, candidate: RecordedRun, reference: RecordedRun) -> VerdictRecord:
    """Compare bits. Both runs need one case, and one runtime that fits their strict profile."""
    ours, theirs = candidate.trace.manifest, reference.trace.manifest
    with _at(path):
        check_strict_run(ours, candidate.operators)
        _require_same_runtime(ours, theirs, sorted({*ours.runtime, *theirs.runtime}))
        _check_provenance("bitwise", ours, theirs)
    return _compare(path, "bitwise", candidate, reference)


def score_limits(
    path: str,
    candidate: RecordedRun,
    reference: RecordedRun,
    limits: LimitRegistry,
    *,
    fp32: RecordedRun | None = None,
    cross_runtime: bool = False,
) -> VerdictRecord:
    """Grade a tensor against the approved limit of the candidate's profile.

    The candidate must fit that profile. The reference and ``fp32`` are not checked against one,
    because the official run keeps the vendor's kernels and flags.
    ``fp32`` is the reference's code in FP32 on the same inputs. A tensor over its limit still
    passes if the candidate is at least as close to that run as the reference is, and the
    reference's relative L2 from it is below 1 (rule 2).
    ``cross_runtime`` allows runs on two platforms, such as ROCm against CUDA.
    """
    ours, theirs = candidate.trace.manifest, reference.trace.manifest
    with _at(path):
        check_strict_run(ours, candidate.operators)
        if not cross_runtime:
            _require_same_runtime(ours, theirs, PLATFORM_KEYS)
        _check_provenance("bounded", ours, theirs)
        _require_same_state(path, candidate, reference)
        record = candidate.record(path, "candidate")
        limit = limits.approved(
            profile_id=ours.profiles.execution,
            tensor_name=record.name,
            stream=record.stream,
            fixture_version=ours.fixture_version,
            comparator=COMPARATOR_VERSION,
        )
        _require(
            ours.split != "calibration" and ours.case_id != limit.calibration_case_id,
            "",
            f"the calibration case {ours.case_id!r} is not scored against a limit",
        )
        if fp32 is not None:
            with _at("fp32"):
                _check_fp32_run(fp32.trace.manifest, theirs)
                _require_same_state(path, fp32, reference)
    return _compare(path, "bounded", candidate, reference, limit, fp32)


def _require_same_runtime(
    ours: EvidenceManifest, theirs: EvidenceManifest, keys: Iterable[str]
) -> None:
    for key in keys:
        a, b = ours.runtime.get(key), theirs.runtime.get(key)
        same = type(a) is type(b) and a == b  # 0 == False in Python
        _require(same, "", f"the runs have different runtimes: {key} is {a!r} and {b!r}")


def _require_same_state(path: str, run: RecordedRun, reference: RecordedRun) -> None:
    """For a tensor of a step, require the same latents at the start of that step."""
    step = re.match(r"steps\[(\d+)\]", path)
    if step is not None and path in run.trace.records:
        state = _state_difference(int(step[1]), run.trace, reference.trace)
        _require(state is None, "", f"the runs have different states: {state} differs")


def _compare(
    path: str,
    mode: Mode,
    candidate: RecordedRun,
    reference: RecordedRun,
    limit: NumericLimit | None = None,
    fp32: RecordedRun | None = None,
) -> VerdictRecord:
    with _at(path):
        run_ids: set[str] = set()
        for run in (candidate, reference, fp32):
            if run is not None:
                run_id = run.trace.manifest.run_id
                _require(run_id not in run_ids, "", f"two of the runs have the run_id {run_id!r}")
                run_ids.add(run_id)
        ours, theirs = candidate.load(path, "candidate"), reference.load(path, "reference")
        if limit is not None and limit.tier == "fp32_reduction":
            dtype = theirs[0].dtype
            _require(
                dtype == "float32", "", f"the FP32 tier needs an FP32 reference, this is {dtype}"
            )
        oracle = None if fp32 is None else fp32.load(path, "fp32")
        if oracle is not None:
            _require_same_fields("fp32", oracle[0], theirs[0], ("layout", "shape"))

        comparable = (ours[0].layout, ours[0].shape) == (theirs[0].layout, theirs[0].shape)
        metrics = native = official = None
        if comparable:
            metrics = _metrics(ours, theirs, limit)
            if oracle is not None:
                native, official = _metrics(ours, oracle), _metrics(theirs, oracle)
        status: Literal["pass", "fail", "reported"] = "reported"
        if mode == "bitwise":
            finite = ours[0].nonfinite_count == theirs[0].nonfinite_count == 0
            status = "pass" if finite and ours[0].same_tensor(theirs[0]) else "fail"
        elif mode == "bounded":
            passed = _is_within(ours[0], theirs[0], metrics, native, official)
            status = "pass" if passed else "fail"
        return VerdictRecord(
            path=path,
            mode=mode,
            comparator=COMPARATOR_VERSION,
            limit_id=None if limit is None else limit.limit_id,
            candidate=ours[0],
            reference=theirs[0],
            metrics=metrics,
            fp32=oracle[0] if oracle is not None and comparable else None,
            candidate_vs_fp32=native,
            reference_vs_fp32=official,
            status=status,
        )


def _is_within(
    candidate: TensorRecord,
    reference: TensorRecord,
    metrics: ComparisonMetrics | None,
    native: ComparisonMetrics | None,
    official: ComparisonMetrics | None,
) -> bool:
    if metrics is None or not metrics.is_finite:
        return False
    if not _is_as_wide(reference.dtype, candidate.dtype):
        return False
    if reference.nonzero_count == 0 and candidate.nonzero_count > 0:  # rule 6
        return False
    if metrics.violations == 0:
        return True
    return native is not None and official is not None and native.as_close_as(official)


def _metrics(
    candidate: tuple[TensorRecord, torch.Tensor],
    reference: tuple[TensorRecord, torch.Tensor],
    limit: NumericLimit | None = None,
) -> ComparisonMetrics:
    (ours, a), (theirs, b) = candidate, reference
    x, y = a.double(), b.double()
    if a.dtype == b.dtype:
        bits = _BITS[a.element_size()]
        differs = a.view(bits) != b.view(bits)
    else:
        differs = x != y
    mismatched, first = int(differs.sum()), None
    if mismatched:
        index = int(differs.flatten().to(torch.uint8).argmax())
        first = tuple(int(i) for i in np.unravel_index(index, ours.shape))

    error = (x - y).abs()
    norm = max(float(torch.linalg.vector_norm(y)), EPSILON)
    rms = norm / math.sqrt(ours.numel)
    max_abs = float(error.max())
    max_abs_over_rms = max_abs / rms
    rel_l2 = float(torch.linalg.vector_norm(error)) / norm
    violations = 0  # the comparisons are written so that NaN counts as over the limit
    if limit is not None and limit.tier == "fp32_reduction":
        atol, rtol = _fp32_reduction()
        violations = int((~(error / rms <= atol + rtol * y.abs() / rms)).sum())
    elif limit is not None:
        violations = int(not rel_l2 <= limit.rel_l2_limit)
        violations += int(not max_abs_over_rms <= limit.max_abs_over_rms_limit)
    return ComparisonMetrics(
        numel=ours.numel,
        nonfinite_candidate=ours.nonfinite_count,
        nonfinite_reference=theirs.nonfinite_count,
        mismatched_elements=mismatched,
        first_mismatch=first,
        violations=violations,
        max_abs=_defined(max_abs),
        max_abs_over_rms=_defined(max_abs_over_rms),
        rel_l2=_defined(rel_l2),
        epsilon=EPSILON,
    )


def _defined(distance: float) -> float | None:
    """NaN and Inf, also from an FP64 overflow, leave a distance undefined."""
    return distance if math.isfinite(distance) else None


@functools.lru_cache(maxsize=None)
def _fp32_reduction() -> tuple[float, float]:
    """The WS1 FP32 *reduction* tier. Forward and gradient accuracy share its values."""
    tolerance = resolve_tolerance(
        load_contract(), judgment="forward_accuracy", op_class="reduction", dtype="float32"
    )
    return tolerance.atol, tolerance.rtol
