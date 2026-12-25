# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Approved limits against the official code (RFC #1210 row 08, section 3, rules 2, 3, 5 and 6).

``thresholds.json`` holds one entry per profile, fixture version, comparator version, stream and
block. A stream is one tensor name, such as one LoRA factor's gradient. A tensor outside the blocks
has its module name as the block, such as ``final_layer``. To add or change a limit:

1. The calibration row opens a PR with the entry from ``propose`` and shows its
   ``values_sha256`` in the PR text. The entry cannot grade anything yet.
2. The maintainer reviews that PR. ``approve`` takes the link to the review and the digest that
   the review saw, and ``save`` stores the result. Held-out scores come in a later commit.
3. A change needs ``propose(..., supersedes=entry)``, a new review, and a rerun of everything that
   the entry graded. An approved entry does not load after an edit. A proposal does, but with
   another digest than the PR shows.

The digest is no signature. Whether the link is an approval, and whether a hand-edited file got a
new digest, is for the review of the JSON file. IDs, digests and the names of stream and block are
taken as given: a tensor named after another block gets that block's limit. The calling row
reads them from its sealed manifests, traces and run records. Those must also show that the runs
had the same weights, adapter phase, code revision, card and versions.

A module checked alone is an operator check (rule 1), not an entry. Whisper on one waveform has
fewer than six inputs, so its row calls ``within_fp32_reduction_tier`` directly.

Ported from the LTX-2.5 registry and comparator of PRs #1382 and #1383 (Barry Yeh, ``test-ltx``,
merge commits fb403ae4 and a9bd1541).
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.validation.cross_config._execution import canonical_fingerprint
from rl_engine.validation.cross_config._json import strict_json_loads
from rl_engine.validation.cross_config.schema import SerializableModel, _freeze_mapping

from .evidence_schema import _check_digest
from .fixture_comparators import RELATIVE_L2_EPS_V1, FixtureLimits, FixtureMetrics, measure_fixture

SCHEMA = "longcat-video-avatar-1.6.thresholds.v1"
THRESHOLDS_PATH = Path(__file__).with_name("thresholds.json")
# Raise it with any change to measure_fixture, LIMIT_FACTOR or the FP32 reduction tier.
COMPARATOR_VERSION = "longcat-fixture-comparator-v1"
LIMIT_FACTOR = 2.0
MIN_INPUTS = 6
KEY = ("profile_id", "fixture_version", "comparator_version", "stream", "block")
DTYPES = ("torch.bfloat16", "torch.float16", "torch.float32")
REVIEW_URL = r"https://github\.com/RL-Align/RL-Kernel/pull/[0-9]+#pullrequestreview-[0-9]+"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _require_text(record: object, *names: str) -> None:
    for name in names:
        value = getattr(record, name)
        _require(isinstance(value, str) and bool(value.strip()), f"expected a {name}")


@dataclass(frozen=True)
class Fp32RunCheck:
    """What ``reference_runs.check_fp32_run`` found: no cast to BF16 that rule 2 forbids."""

    run_id: str
    record_sha256: str
    passed: bool

    def __post_init__(self) -> None:
        _check_digest(self.record_sha256)


@dataclass(frozen=True)
class RunTensor:
    """A tensor of one run.

    ``input_sha256`` is the digest of all recorded inputs of the DiT or component call, taken before
    the FP32 run widens them, plus the output gradient for a gradient. So a tensor that depends only
    on the timestep still has another digest for each seed.
    A tensor of the official code's FP32 run also needs the ``fp32_check`` of that run.
    """

    tensor: torch.Tensor
    run_id: str
    case_id: str
    input_sha256: str
    fp32_check: Fp32RunCheck | None = None

    def __post_init__(self) -> None:
        is_float = isinstance(self.tensor, torch.Tensor) and self.tensor.is_floating_point()
        _require(is_float, "expected a floating-point tensor")
        _require_text(self, "run_id", "case_id")
        _check_digest(self.input_sha256)


@dataclass(frozen=True)
class ThresholdEntry(SerializableModel):
    """The largest differences of one stream in one block, times ``LIMIT_FACTOR`` its limits.

    ``measured_*`` compares the official run with its FP32 run, ``repeat_*`` two official runs.
    The tier ``"fp32_reduction"`` is for code that already runs in FP32, where both are zero.
    ``inputs`` holds the input digests, ``fp32_records`` the record digest of each FP32 run.
    """

    profile_id: str
    fixture_version: str
    comparator_version: str
    stream: str
    block: str
    dtype: str
    revision: int
    tier: str
    measured_relative_l2: float
    measured_max_abs_over_rms: float
    repeat_relative_l2: float
    repeat_max_abs_over_rms: float
    inputs: Sequence[str]
    fp32_records: Mapping[str, str]
    calibration_case_id: str
    approval_url: str | None = None
    approved_sha256: str | None = None

    def __post_init__(self) -> None:
        _require_text(self, *KEY, "calibration_case_id")
        _require(self.dtype in DTYPES, f"unsupported dtype {self.dtype!r}")
        _require(type(self.revision) is int and self.revision > 0, "expected a positive revision")
        named = bool(self.fp32_records) and all(run.strip() for run in self.fp32_records)
        _require(named, "fp32_records: expected at least one run, each with its ID")
        object.__setattr__(self, "fp32_records", _freeze_mapping(dict(self.fp32_records)))
        object.__setattr__(self, "inputs", tuple(self.inputs))
        for digest in (*self.inputs, *self.fp32_records.values()):
            _check_digest(digest)
        enough = len(set(self.inputs)) == len(self.inputs) >= MIN_INPUTS
        _require(enough, f"{self.entry_id}: expected {MIN_INPUTS} or more distinct inputs")
        self._check_metric("relative_l2")
        self._check_metric("max_abs_over_rms")
        self.limits  # FixtureLimits refuses Inf
        if self.approval_url is not None or self.approved_sha256 is not None:
            linked = re.fullmatch(REVIEW_URL, str(self.approval_url)) is not None
            _require(linked, f"{self.entry_id}: the approval needs a link to a review")
            same = self.approved_sha256 == self.values_sha256
            _require(same, f"{self.entry_id} changed after its approval; propose a new revision")

    def _check_metric(self, metric: str) -> None:
        measured, repeat = getattr(self, f"measured_{metric}"), getattr(self, f"repeat_{metric}")
        for name, value in (("measured", measured), ("repeat", repeat)):
            valid = type(value) is float and value >= 0  # not NaN
            _require(valid, f"{name}_{metric}: expected a nonnegative float, got {value!r}")
        if self.tier == "fp32_reduction":
            equal = measured == repeat == 0 and self.dtype == "torch.float32"
            _require(equal, "the tier fp32_reduction needs equal runs in torch.float32")
            return
        _require(self.tier == "measured", f"unknown tier {self.tier!r}")
        _require(measured > 0, f"measured_{metric} is zero: does the official code run in FP32?")
        limit = LIMIT_FACTOR * measured
        _require(limit >= repeat, f"the limit of {metric} is below the repeat variance {repeat}")
        wide = metric == "relative_l2" and limit >= 1
        _require(not wide, f"{self.entry_id}: a relative L2 of {measured} is too large for a limit")

    @property
    def values_sha256(self) -> str:
        values = self.to_dict()
        del values["approval_url"], values["approved_sha256"]
        return canonical_fingerprint(values)

    @property
    def approved(self) -> bool:
        return self.approved_sha256 is not None

    @property
    def limits(self) -> FixtureLimits:
        relative_l2 = LIMIT_FACTOR * self.measured_relative_l2
        maximum = LIMIT_FACTOR * self.measured_max_abs_over_rms
        return FixtureLimits(self.stream, relative_l2, maximum, self.approved)

    @property
    def key(self) -> tuple[str, ...]:
        return tuple(getattr(self, name) for name in KEY)

    @property
    def entry_id(self) -> str:
        return "/".join((*self.key, f"r{self.revision}"))


@dataclass(frozen=True)
class Verdict:
    """True if the tensor passed. A nonfinite ``native`` has no metrics.

    ``limits`` is zero in the tier ``"fp32_reduction"``, where the WS1 tolerance decides.
    """

    passed: bool
    reason: str
    entry_id: str
    limits: FixtureLimits
    native_vs_official: FixtureMetrics | None = None
    native_vs_fp32: FixtureMetrics | None = None
    official_vs_fp32: FixtureMetrics | None = None

    def __bool__(self) -> bool:
        return self.passed


def _check_runs(label: str, first: RunTensor, second: RunTensor, fp32: RunTensor | None) -> None:
    """Require separate runs of one call. Only ``fp32`` may differ in dtype, and it is checked."""
    runs = [first, second]
    if fp32 is not None:
        runs.append(fp32)
        check = fp32.fp32_check
        checked = isinstance(check, Fp32RunCheck) and check.passed is True
        checked = checked and check is not None and check.run_id == fp32.run_id
        _require(checked, f"{label}: the FP32 run {fp32.run_id!r} did not pass check_fp32_run")
        _require(fp32.tensor.dtype == torch.float32, f"{label}: the FP32 run needs torch.float32")
    distinct = len({run.run_id for run in runs}) == len(runs)
    _require(distinct, f"{label}: two tensors have the same run_id")
    distinct = len({run.tensor.data_ptr() for run in runs}) == len(runs)  # finds views too
    _require(distinct, f"{label}: two runs hold the same tensor")
    for name in ("case_id", "input_sha256"):
        same = len({getattr(run, name) for run in runs}) == 1
        _require(same, f"{label}: the runs differ in {name}")
    _require(first.tensor.dtype == second.tensor.dtype, f"{label}: the runs differ in dtype")


def _measure(ours: RunTensor, theirs: RunTensor, stream: str, boundary: str) -> FixtureMetrics:
    metrics = measure_fixture(ours.tensor, theirs.tensor, stream=stream, boundary=boundary)
    norm = float(theirs.tensor.detach().to("cpu", torch.float64).norm())
    # Below the floor the relative L2 is not relative, and a wrong tensor can have a small one.
    above = norm == 0 or norm >= RELATIVE_L2_EPS_V1
    _require(above, f"{stream}/{boundary}: reference norm {norm} is below the denominator floor")
    return metrics


def propose(
    samples: Iterable[tuple[RunTensor, RunTensor, RunTensor]],
    *,
    profile_id: str,
    fixture_version: str,
    stream: str,
    block: str,
    tier: str = "measured",
    supersedes: ThresholdEntry | None = None,
) -> ThresholdEntry:
    """Measure one stream of one block. The entry grades nothing before its approval.

    Each sample is ``(official, repeat, fp32)`` for one input, and a generator can load them.
    """
    label, inputs, cases, dtypes, released = f"{stream}/{block}", [], set(), set(), set()
    distances: list[FixtureMetrics] = []
    repeats: list[FixtureMetrics] = []
    records: dict[str, str] = {}
    for official, repeat, fp32 in samples:
        _check_runs(label, official, repeat, fp32)
        for found, ours, theirs in ((distances, official, fp32), (repeats, repeat, official)):
            metrics = _measure(ours, theirs, stream, block)
            same = metrics.max_abs_over_rms is not None or metrics.max_abs == 0
            _require(same, f"{label}: {theirs.run_id} gives all zeros, {ours.run_id} does not")
            found.append(metrics)
        inputs.append(official.input_sha256)
        cases.add(official.case_id)
        dtypes.add(str(official.tensor.dtype))
        released |= {official.run_id, repeat.run_id}
        if fp32.fp32_check is not None:
            record = fp32.fp32_check.record_sha256
            same = records.setdefault(fp32.run_id, record) == record
            _require(same, f"{label}: the FP32 run {fp32.run_id!r} has two records")
    _require(not released & set(records), f"{label}: a run is both an official and an FP32 run")
    _require(len(cases) == len(dtypes) == 1, f"{label}: expected samples of one case and dtype")
    entry = ThresholdEntry(
        profile_id=profile_id,
        fixture_version=fixture_version,
        comparator_version=COMPARATOR_VERSION,
        stream=stream,
        block=block,
        dtype=dtypes.pop(),
        revision=1 if supersedes is None else supersedes.revision + 1,
        tier=tier,
        measured_relative_l2=max(m.relative_l2 for m in distances),
        measured_max_abs_over_rms=max(m.max_abs_over_rms or 0.0 for m in distances),
        repeat_relative_l2=max(m.relative_l2 for m in repeats),
        repeat_max_abs_over_rms=max(m.max_abs_over_rms or 0.0 for m in repeats),
        inputs=inputs,
        fp32_records=records,
        calibration_case_id=cases.pop(),
    )
    same = supersedes is None or supersedes.key == entry.key
    _require(same, f"{entry.entry_id} cannot supersede an entry with another key")
    return entry


def approve(entry: ThresholdEntry, *, reviewed_sha256: str, approval_url: str) -> ThresholdEntry:
    """Record the maintainer's review. ``reviewed_sha256`` is the digest that the review saw."""
    _require(not entry.approved, f"{entry.entry_id} is already approved")
    same = reviewed_sha256 == entry.values_sha256
    _require(same, f"{entry.entry_id} is not the entry that was reviewed")
    return replace(entry, approval_url=approval_url, approved_sha256=reviewed_sha256)


def _by_key(entries: Iterable[ThresholdEntry]) -> dict[tuple[str, ...], ThresholdEntry]:
    result: dict[tuple[str, ...], ThresholdEntry] = {}
    for entry in entries:
        _require(entry.key not in result, f"duplicate threshold {entry.entry_id}")
        result[entry.key] = entry
    return result


def _read(path: Path) -> tuple[ThresholdEntry, ...]:
    document = strict_json_loads(path.read_text(encoding="utf-8"))
    try:
        fits = set(document) == {"schema", "entries"} and document["schema"] == SCHEMA
        _require(fits, "unsupported threshold schema")
        entries = tuple(ThresholdEntry(**item) for item in document["entries"])
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"invalid threshold structure: {exc}") from exc
    return tuple(_by_key(entries).values())


def load_registry(
    known_profiles: Collection[str], path: Path = THRESHOLDS_PATH
) -> tuple[ThresholdEntry, ...]:
    """Read the entries. Each must belong to one of the ``known_profiles``."""
    entries = _read(path)
    for entry in entries:
        _require(entry.profile_id in known_profiles, f"{entry.entry_id} has an unknown profile")
    return entries


def save(entries: Iterable[ThresholdEntry], path: Path = THRESHOLDS_PATH) -> None:
    """Write the entries. An approved one in the file changes only with a new revision."""
    new = _by_key(entries)
    for old in _read(path) if path.exists() else ():
        _require(old.key in new, f"save does not drop {old.entry_id}; remove it by hand")
        entry = new[old.key]
        same = entry == old or entry.revision > old.revision
        same = same or (not old.approved and entry.revision == old.revision)
        _require(same, f"{old.entry_id} is in the file; a change needs a new revision")
    document = {"schema": SCHEMA, "entries": [entry.to_dict() for entry in new.values()]}
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def grade(
    entries: Iterable[ThresholdEntry],
    native: RunTensor,
    official: RunTensor,
    *,
    profile_id: str,
    fixture_version: str,
    stream: str,
    block: str,
    boundary: str,
    fp32: RunTensor | None = None,
) -> Verdict:
    """Grade a native tensor against the official one on the same held-out input (rule 2).

    ``boundary`` is a free label for the report, such as the step.
    A tensor over its limit still passes if it is at least as close to ``fp32``, the official
    code's FP32 run, as the official tensor is, in both metrics, and the official relative L2 is
    below 1. Wrong values give a failed verdict. A comparison that means nothing, for example
    without an approved entry, raises a ``ValueError``.
    """
    key = (profile_id, fixture_version, COMPARATOR_VERSION, stream, block)
    entry, boundary = _by_key(entries).get(key), f"{block}/{boundary}"
    label = f"{stream}/{boundary}"
    if entry is None:
        raise ValueError(f"there is no threshold for {key}")
    _require(entry.approved, f"{entry.entry_id} is only proposed")
    _check_runs(label, native, official, fp32)
    case, calibration = (x.strip().casefold() for x in (native.case_id, entry.calibration_case_id))
    seen = case == calibration or native.input_sha256 in entry.inputs
    _require(not seen, f"{label}: a calibration input is not graded against its own limit")
    dtype = str(official.tensor.dtype)
    _require(dtype == entry.dtype, f"{label}: dtype {dtype}, but the limit is for {entry.dtype}")

    reference = None if fp32 is None else _measure(official, fp32, stream, boundary)
    same = reference is None or reference.max_abs == 0 or entry.tier != "fp32_reduction"
    _require(same, f"{label}: the official run differs from its FP32 run")
    count, total = int(torch.isfinite(native.tensor).sum()), native.tensor.numel()
    if count != total:
        reason = f"{label}: native has {count}/{total} finite values"
        return Verdict(False, reason, entry.entry_id, entry.limits, None, None, reference)
    drift = _measure(native, official, stream, boundary)
    ours = None if fp32 is None else _measure(native, fp32, stream, boundary)
    if entry.tier == "fp32_reduction":
        passed = within_fp32_reduction_tier(native.tensor, official.tensor)
    else:
        passed = drift.within_limits(entry.limits)
    reason = f"{label}: {'within' if passed else 'over'} the {entry.tier} limit"
    if not passed and ours is not None and reference is not None and _as_close(ours, reference):
        passed, reason = True, reason + ", but at least as close to FP32 as the official run"
    return Verdict(passed, reason, entry.entry_id, entry.limits, drift, ours, reference)


def _as_close(native: FixtureMetrics, official: FixtureMetrics) -> bool:
    ours, theirs = native.max_abs_over_rms, official.max_abs_over_rms
    if ours is None or theirs is None:  # an all-zero FP32 tensor
        return False
    return native.relative_l2 <= official.relative_l2 < 1 and ours <= theirs


def within_fp32_reduction_tier(x: torch.Tensor, ref: torch.Tensor) -> bool:
    """Compare elementwise under the WS1 FP32 *reduction* tier, both sides over the RMS of ``ref``.

    For rule 5, ``ref`` is the whole one-GPU gradient, so a wrong overall factor stays visible.
    That hides errors in a tensor far below this RMS: rows 30 and 31 also check each tensor alone.
    """
    _require(x.shape == ref.shape and ref.numel() > 0, "expected matching nonempty shapes")
    _require(x.dtype == ref.dtype == torch.float32, "expected torch.float32 on both sides")
    actual, expected = (t.detach().to("cpu", torch.float64) for t in (x, ref))
    _require(bool(torch.isfinite(expected).all()), "expected a finite reference")
    rms = float(expected.square().mean().sqrt())
    if rms == 0:
        return not bool(actual.any())
    tier = resolve_tolerance(
        load_contract(), judgment="forward_accuracy", op_class="reduction", dtype="float32"
    )
    allowed = tier.atol + tier.rtol * expected.abs() / rms
    return bool(((actual - expected).abs() / rms <= allowed).all())  # NaN is not within it
