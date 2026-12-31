# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Threshold registry for SANA-Video 2.5 evidence (RFC #1177 row 07, §3 rules 1, 2 and 6).

A limit is stored per tensor class (one tensor name, e.g. the output of one attention or
the gradient of one LoRA factor) and referenced from a report by a row 02
:class:`ThresholdRef`. Two kinds exist:

``measured``
    Relative L2 and max-abs divided by the reference RMS, set from a calibration case
    (rule 2: twice the largest official-vs-FP32 difference, see :func:`derive_rule2_limits`).
``ws1_tier``
    An element-wise ``atol``/``rtol`` cell of the WS1 precision contract (rule 1, and the
    FP32 reduction tier that rules 2 and 5 fall back to). The registry names the cell and
    resolves it from the contract; it never copies the numbers.

The registry only grows: each revision adds entries or, when named in ``replaces``,
supersedes them, and a reference resolves to the entry that was current at its revision.
Every revision after the first carries a :class:`RevisionApproval` (rule 6: a reviewed
revision), and one that replaces a limit also names the full rerun it requires.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence, cast

from rl_engine.contracts.numerical import (
    JUDGMENTS,
    OP_CLASSES,
    ContractError,
    ToleranceSpec,
    load_contract,
    resolve_tolerance,
)
from rl_engine.models.sana_video25.evidence import (
    REL_L2_EPS_VERSION,
    THRESHOLD_KINDS,
    ComparisonMetrics,
    ThresholdRef,
)

REGISTRY_NAME = "sana25-thresholds"
KINDS = THRESHOLD_KINDS
# Rule 2 asks for at least six recorded inputs per block, so a limit is not small by chance.
MIN_CALIBRATION_INPUTS = 6
RULE2_FACTOR = 2.0
# The WS1 contract the tier entries were reviewed against. A new contract version changes
# their atol/rtol, so it enters only through a reviewed revision that names a full rerun.
WS1_CONTRACT_VERSION = "ws1-c1-v2"


class ThresholdError(ValueError):
    """Raised for an invalid limit, registry revision or reference."""


@dataclass(frozen=True)
class ThresholdEntry:
    """Limit of one tensor class, with where it came from."""

    threshold_id: str
    kind: str
    rule: str
    source: Mapping[str, Any]
    rel_l2: float | None = None
    max_abs_over_ref_rms: float | None = None
    op_class: str | None = None
    dtype: str | None = None
    judgment: str | None = None
    # Relative-L2 epsilon a measured limit was set under (§3: versioned with each bound).
    rel_l2_eps_version: str | None = None

    def __post_init__(self) -> None:
        name = self.threshold_id or "<unnamed>"
        if not self.threshold_id:
            raise ThresholdError("threshold_id must name a tensor class")
        if self.kind not in KINDS:
            raise ThresholdError(f"{name}: kind must be one of {KINDS}, got {self.kind!r}")
        if not self.rule:
            raise ThresholdError(f"{name}: rule must say which §3 rule set the limit")
        if not isinstance(self.source, Mapping) or not self.source:
            raise ThresholdError(f"{name}: source must record where the limit came from")
        if self.kind == "measured":
            self._check_measured(name)
        else:
            self._check_tier(name)
        object.__setattr__(self, "source", MappingProxyType(dict(self.source)))

    def _check_measured(self, name: str) -> None:
        if None in (self.rel_l2, self.max_abs_over_ref_rms):
            raise ThresholdError(f"{name}: a measured limit needs rel_l2 and max_abs_over_ref_rms")
        if any(v is not None for v in (self.op_class, self.dtype, self.judgment)):
            raise ThresholdError(f"{name}: a measured limit has no WS1 tier cell")
        for label in ("rel_l2", "max_abs_over_ref_rms"):
            value = getattr(self, label)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ThresholdError(f"{name}: {label} must be finite, got {value!r}")
            if value <= 0:
                raise ThresholdError(
                    f"{name}: {label}={value} must be positive; where official and FP32 runs agree "
                    "exactly, use the FP32 reduction tier instead"
                )
        if cast(float, self.rel_l2) >= 1:
            raise ThresholdError(
                f"{name}: rel_l2 limit {self.rel_l2} >= 1 would pass an all-zero tensor"
            )
        if self.rel_l2_eps_version is None:
            object.__setattr__(self, "rel_l2_eps_version", REL_L2_EPS_VERSION)

    def _check_tier(self, name: str) -> None:
        if self.rel_l2 is not None or self.max_abs_over_ref_rms is not None:
            raise ThresholdError(f"{name}: a WS1 tier limit takes its numbers from the contract")
        if self.rel_l2_eps_version is not None:
            raise ThresholdError(f"{name}: a WS1 tier limit has no relative-L2 epsilon")
        if self.op_class not in OP_CLASSES:
            raise ThresholdError(f"{name}: op_class must be one of {OP_CLASSES}")
        if self.judgment not in JUDGMENTS:
            raise ThresholdError(f"{name}: judgment must be one of {JUDGMENTS}")
        if not self.dtype:
            raise ThresholdError(f"{name}: a WS1 tier limit needs the output dtype")

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold_id": self.threshold_id,
            "kind": self.kind,
            "rule": self.rule,
            "source": dict(self.source),
            "rel_l2": self.rel_l2,
            "max_abs_over_ref_rms": self.max_abs_over_ref_rms,
            "op_class": self.op_class,
            "dtype": self.dtype,
            "judgment": self.judgment,
            "rel_l2_eps_version": self.rel_l2_eps_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ThresholdEntry":
        fields: dict[str, Any] = {key: data.get(key) for key in cls.__dataclass_fields__}
        return cls(**fields)


@dataclass(frozen=True)
class RevisionApproval:
    """Review of one registry revision; ``rerun`` names the full rerun a replacement needs."""

    approved_by: str
    review: str
    reason: str
    rerun: str | None = None

    def __post_init__(self) -> None:
        for name in ("approved_by", "review", "reason"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ThresholdError(f"approval {name} must be a non-empty string")
        if self.rerun is not None and (not isinstance(self.rerun, str) or not self.rerun):
            raise ThresholdError("approval rerun must be a non-empty string or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved_by": self.approved_by,
            "review": self.review,
            "reason": self.reason,
            "rerun": self.rerun,
        }


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class ThresholdRegistry:
    """Every revision of every limit, and the sealed calibration/validation split.

    ``history`` maps a threshold ID to ``(revision, entry)`` pairs in revision order,
    ``approvals`` maps every revision after the first to its review, and
    ``contract_version`` is the WS1 contract the ``ws1_tier`` entries resolve from.
    """

    revision: int
    calibration_cases: frozenset[str]
    validation_cases: frozenset[str]
    history: Mapping[str, tuple[tuple[int, ThresholdEntry], ...]] = field(default_factory=dict)
    approvals: Mapping[int, RevisionApproval] = field(default_factory=dict)
    contract_version: str = WS1_CONTRACT_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.revision, int) or self.revision < 1:
            raise ThresholdError(f"revision must be a positive integer, got {self.revision!r}")
        if not isinstance(self.contract_version, str) or not self.contract_version:
            raise ThresholdError("contract_version must name the WS1 contract")
        both = sorted(self.calibration_cases & self.validation_cases)
        if both:
            raise ThresholdError(f"cases {both} are in both the calibration and validation split")
        object.__setattr__(self, "calibration_cases", frozenset(self.calibration_cases))
        object.__setattr__(self, "validation_cases", frozenset(self.validation_cases))
        object.__setattr__(self, "history", MappingProxyType(dict(self.history)))
        unapproved = sorted(set(range(2, self.revision + 1)) - set(self.approvals))
        if unapproved:
            raise ThresholdError(f"revisions {unapproved} have no approval")
        stray = sorted(set(self.approvals) - set(range(2, self.revision + 1)))
        if stray:
            raise ThresholdError(f"approvals {stray} are outside revisions 2 to {self.revision}")
        # The checks of revised(), again here, so a registry loaded by from_dict gets them too.
        for tid, revs in self.history.items():
            for _, entry in revs:
                if entry.threshold_id != tid:
                    raise ThresholdError(f"history key {tid!r} holds {entry.threshold_id!r}")
            revisions = [rev for rev, _ in revs]
            if any(not 2 <= rev <= self.revision for rev in revisions):
                raise ThresholdError(
                    f"{tid}: r1 holds only the split; limits enter in r2 to r{self.revision}, "
                    f"got {revisions}"
                )
            if revisions != sorted(set(revisions)):
                raise ThresholdError(f"{tid}: revisions {revisions} are not increasing")
            for rev in revisions[1:]:
                if self.approvals[rev].rerun is None:
                    raise ThresholdError(
                        f"revision {rev} replaces {tid!r} but its approval names no full rerun"
                    )
        object.__setattr__(self, "approvals", MappingProxyType(dict(self.approvals)))

    @classmethod
    def initial(
        cls, *, calibration_cases: Iterable[str], validation_cases: Iterable[str]
    ) -> "ThresholdRegistry":
        """Revision 1: the split is sealed before any limit is measured or result scored."""
        return cls(1, frozenset(calibration_cases), frozenset(validation_cases), {})

    @property
    def version(self) -> str:
        return f"{REGISTRY_NAME}.r{self.revision}"

    def revised(
        self,
        entries: Iterable[ThresholdEntry],
        *,
        replaces: Iterable[str] = (),
        calibration_cases: Iterable[str] = (),
        validation_cases: Iterable[str] = (),
        approval: RevisionApproval | None = None,
        contract_version: str | None = None,
    ) -> "ThresholdRegistry":
        """Next revision. Existing IDs change only when named in ``replaces``; cases are added.

        Every revision needs ``approval``; one that replaces a limit or moves to another
        WS1 contract also needs its ``rerun``, because results scored under the old limit
        no longer stand.
        """
        if not isinstance(approval, RevisionApproval):
            raise ThresholdError(f"revision {self.revision + 1} needs an approval")
        if contract_version is None:
            contract_version = self.contract_version
        if contract_version != self.contract_version and approval.rerun is None:
            raise ThresholdError(
                "changing the WS1 contract needs a full rerun named in the approval"
            )
        entries = tuple(entries)
        replaces = set(replaces)
        if replaces and approval.rerun is None:
            raise ThresholdError(
                f"replacing {sorted(replaces)} needs a full rerun named in the approval"
            )
        ids = [entry.threshold_id for entry in entries]
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        if repeated:
            raise ThresholdError(f"entries {repeated} appear twice in one revision")
        silent = sorted(i for i in ids if i in self.history and i not in replaces)
        if silent:
            raise ThresholdError(
                f"entries {silent} exist; changing a limit must name it in replaces"
            )
        unknown = sorted(replaces - set(ids))
        if unknown:
            raise ThresholdError(f"replaces names {unknown} without a new entry")
        new = sorted(replaces - set(self.history))
        if new:
            raise ThresholdError(f"replaces {new}, which no earlier revision has")
        new_calibration = frozenset(calibration_cases)
        new_validation = frozenset(validation_cases)
        moved = sorted(
            (new_calibration & self.validation_cases) | (new_validation & self.calibration_cases)
        )
        if moved:
            raise ThresholdError(f"cases {moved} cannot move between the sealed splits")
        revision = self.revision + 1
        history = dict(self.history)
        for entry in entries:
            history[entry.threshold_id] = history.get(entry.threshold_id, ()) + ((revision, entry),)
        return ThresholdRegistry(
            revision,
            self.calibration_cases | new_calibration,
            self.validation_cases | new_validation,
            history,
            {**self.approvals, revision: approval},
            contract_version,
        )

    def resolve(self, ref: ThresholdRef) -> ThresholdEntry:
        """The entry ``ref`` names, as it stood at revision ``ref.registry_version``."""
        at = ref.registry_version
        if at > self.revision:
            raise ThresholdError(f"revision {at} is newer than {self.version}")
        current = [entry for rev, entry in self.history.get(ref.threshold_id, ()) if rev <= at]
        if not current:
            raise ThresholdError(f"{ref.threshold_id!r} is not in revision {at}")
        entry = current[-1]
        if entry.kind != ref.kind:
            raise ThresholdError(
                f"{ref.threshold_id!r} is a {entry.kind} limit, the reference says {ref.kind}"
            )
        return entry

    def ref(self, threshold_id: str) -> ThresholdRef:
        """Reference to the current entry, for a report scored now."""
        current = self.history.get(threshold_id, ())
        if not current:
            raise ThresholdError(f"{threshold_id!r} is not in revision {self.revision}")
        ref = ThresholdRef(threshold_id, self.revision, current[-1][1].kind)
        self.resolve(ref)
        return ref

    def score(
        self,
        ref: ThresholdRef,
        metrics: ComparisonMetrics,
        *,
        case_id: str,
        ref_rms: float,
        native_vs_fp32: ComparisonMetrics | None = None,
        official_vs_fp32: ComparisonMetrics | None = None,
        tolerance: ToleranceSpec | None = None,
    ) -> Verdict:
        """Verdict of one held-out comparison; the case must be in the validation split.

        A calibration case set the limits, so it cannot pass them as evidence, and a case
        outside both splits has to be sealed in a revision before it is scored.
        """
        if case_id in self.calibration_cases:
            raise ThresholdError(f"{case_id!r} is a calibration case and cannot be scored")
        if case_id not in self.validation_cases:
            raise ThresholdError(
                f"{case_id!r} is not a validation case of {self.version}; seal it first"
            )
        return judge(
            self.resolve(ref),
            metrics,
            ref_rms=ref_rms,
            native_vs_fp32=native_vs_fp32,
            official_vs_fp32=official_vs_fp32,
            tolerance=tolerance,
            contract_version=self.contract_version,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "registry": REGISTRY_NAME,
            "revision": self.revision,
            "contract_version": self.contract_version,
            "calibration_cases": sorted(self.calibration_cases),
            "validation_cases": sorted(self.validation_cases),
            "history": {
                tid: [{"revision": rev, "entry": entry.to_dict()} for rev, entry in revs]
                for tid, revs in sorted(self.history.items())
            },
            "approvals": {
                str(rev): approval.to_dict() for rev, approval in sorted(self.approvals.items())
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ThresholdRegistry":
        if data.get("registry") != REGISTRY_NAME:
            raise ThresholdError(f"not a {REGISTRY_NAME} document")
        required = (
            "revision",
            "calibration_cases",
            "validation_cases",
            "history",
            "contract_version",
        )
        missing = [key for key in required if key not in data]
        if missing:
            raise ThresholdError(f"the registry document lacks {missing}")
        # A malformed document raises ThresholdError, the error callers of a registry catch.
        try:
            history = {
                tid: tuple(
                    (item["revision"], ThresholdEntry.from_dict(item["entry"])) for item in revs
                )
                for tid, revs in data["history"].items()
            }
            approvals = {
                int(rev): RevisionApproval(**approval)
                for rev, approval in data.get("approvals", {}).items()
            }
            calibration = frozenset(data["calibration_cases"])
            validation = frozenset(data["validation_cases"])
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            if isinstance(exc, ThresholdError):
                raise
            raise ThresholdError(f"malformed registry document: {exc!r}") from exc
        return cls(
            data["revision"],
            calibration,
            validation,
            history,
            approvals,
            data["contract_version"],
        )

    @property
    def digest(self) -> str:
        text = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CalibrationSample:
    """One official-vs-FP32 difference of a tensor class on one recorded input."""

    case_id: str
    input_id: str
    rel_l2: float
    max_abs_over_ref_rms: float


def derive_rule2_limits(
    threshold_id: str,
    samples: Sequence[CalibrationSample],
    registry: ThresholdRegistry,
    *,
    source: Mapping[str, Any],
) -> ThresholdEntry:
    """Rule 2: twice the largest official-vs-FP32 difference over calibration inputs."""
    inputs = {(s.case_id, s.input_id) for s in samples}
    if len(inputs) < MIN_CALIBRATION_INPUTS:
        raise ThresholdError(
            f"{threshold_id}: {len(inputs)} recorded inputs, rule 2 needs at least "
            f"{MIN_CALIBRATION_INPUTS}"
        )
    if len(inputs) != len(samples):
        raise ThresholdError(f"{threshold_id}: duplicate calibration input")
    held_out = sorted({s.case_id for s in samples} - registry.calibration_cases)
    if held_out:
        raise ThresholdError(
            f"{threshold_id}: cases {held_out} are not calibration cases of {registry.version}"
        )
    for s in samples:
        if not (math.isfinite(s.rel_l2) and math.isfinite(s.max_abs_over_ref_rms)):
            raise ThresholdError(f"{threshold_id}: non-finite difference on {s.input_id}")
        if s.rel_l2 < 0 or s.max_abs_over_ref_rms < 0:
            raise ThresholdError(f"{threshold_id}: negative difference on {s.input_id}")
    widest = max(s.rel_l2 for s in samples)
    if RULE2_FACTOR * widest >= 1:
        raise ThresholdError(
            f"{threshold_id}: official and FP32 runs differ by rel_l2 {widest} on calibration, "
            f"so 2x that cannot be a limit; use the FP32 reduction tier for this tensor"
        )
    return ThresholdEntry(
        threshold_id=threshold_id,
        kind="measured",
        rule="rule2",
        source={**source, "inputs": len(inputs), "factor": RULE2_FACTOR},
        rel_l2=RULE2_FACTOR * max(s.rel_l2 for s in samples),
        max_abs_over_ref_rms=RULE2_FACTOR * max(s.max_abs_over_ref_rms for s in samples),
    )


def tier_tolerance(
    entry: ThresholdEntry, contract: Mapping[str, Any] | None = None
) -> ToleranceSpec:
    """The WS1 contract cell a ``ws1_tier`` entry names."""
    if entry.kind != "ws1_tier":
        raise ThresholdError(f"{entry.threshold_id} is not a WS1 tier limit")
    return resolve_tolerance(
        load_contract() if contract is None else contract,
        judgment=cast(str, entry.judgment),
        op_class=cast(str, entry.op_class),
        dtype=entry.dtype,
    )


def _all_finite(metrics: ComparisonMetrics) -> bool:
    # ComparisonMetrics already refuses NaN and Inf; checked again because every limit
    # comparison below would pass a NaN.
    return (
        metrics.numel > 0
        and metrics.finite_lhs == metrics.numel
        and metrics.finite_rhs == metrics.numel
        and all(v is None or math.isfinite(v) for v in (metrics.rel_l2, metrics.max_abs))
    )


def judge(
    entry: ThresholdEntry,
    metrics: ComparisonMetrics,
    *,
    ref_rms: float,
    native_vs_fp32: ComparisonMetrics | None = None,
    official_vs_fp32: ComparisonMetrics | None = None,
    tolerance: ToleranceSpec | None = None,
    contract_version: str = WS1_CONTRACT_VERSION,
) -> Verdict:
    """Verdict of one comparison against ``entry``.

    NaN or Inf always fails, and an all-zero reference needs an all-zero result. A measured
    limit compares rel L2 and max-abs / ``ref_rms``; a tensor over it still passes when the
    native run is at least as close to FP32 as the official run (rule 2). A WS1 tier limit
    passes when the comparator counted no element outside the contract's atol/rtol, and
    ``tolerance``, the cell it counted with, is the cell the entry names in the WS1
    contract ``contract_version``.
    """
    if not _all_finite(metrics):
        return Verdict(False, ("NaN or Inf present",))
    # NaN, Inf or a negative RMS would turn max_abs / ref_rms into a comparison that passes.
    if not (isinstance(ref_rms, (int, float)) and math.isfinite(ref_rms) and ref_rms >= 0):
        return Verdict(False, (f"reference RMS {ref_rms} is not finite and >= 0",))
    if ref_rms == 0 and metrics.max_abs != 0:
        return Verdict(False, ("reference is all zeros but the result is not",))
    if entry.kind == "ws1_tier":
        if metrics.violations is None:
            return Verdict(False, ("no element-wise violation count for a WS1 tier limit",))
        contract = load_contract()
        if contract.get("version") != contract_version:
            return Verdict(
                False,
                (
                    f"the registry pins WS1 contract {contract_version}, the loaded contract "
                    f"is {contract.get('version')}",
                ),
            )
        try:
            cell = tier_tolerance(entry, contract)
        except ContractError as exc:
            return Verdict(False, (f"no WS1 contract cell for {entry.threshold_id}: {exc}",))
        if tolerance is None:
            return Verdict(False, ("the tolerance the violations were counted with is missing",))
        if tolerance != cell:
            return Verdict(
                False,
                (
                    f"violations counted against {tolerance.to_dict()}, the entry names "
                    f"{cell.to_dict()}",
                ),
            )
        if metrics.violations:
            return Verdict(False, (f"{metrics.violations} elements outside the WS1 tier",))
        return Verdict(True)
    if metrics.rel_l2_eps_version != entry.rel_l2_eps_version:
        return Verdict(
            False,
            (
                f"limit set under {entry.rel_l2_eps_version}, metrics use "
                f"{metrics.rel_l2_eps_version}",
            ),
        )
    if metrics.rel_l2 is None or metrics.max_abs is None:
        return Verdict(False, ("rel_l2 and max_abs must both be measured",))
    if ref_rms == 0:
        return Verdict(
            metrics.rel_l2 == 0,
            () if metrics.rel_l2 == 0 else ("nonzero error for identical zeros",),
        )
    rel_l2_limit = cast(float, entry.rel_l2)
    max_abs_limit = cast(float, entry.max_abs_over_ref_rms)
    reasons = []
    if metrics.rel_l2 > rel_l2_limit:
        reasons.append(f"rel_l2 {metrics.rel_l2} > {entry.rel_l2}")
    scaled = metrics.max_abs / ref_rms
    if scaled > max_abs_limit:
        reasons.append(f"max_abs/ref_rms {scaled} > {entry.max_abs_over_ref_rms}")
    if not reasons:
        return Verdict(True)
    # Only finite FP32 comparisons can show the native run is the closer one.
    if (
        native_vs_fp32 is not None
        and official_vs_fp32 is not None
        and native_vs_fp32.numel == official_vs_fp32.numel == metrics.numel
        and native_vs_fp32.rel_l2_eps_version
        == official_vs_fp32.rel_l2_eps_version
        == entry.rel_l2_eps_version
        and _all_finite(native_vs_fp32)
        and _all_finite(official_vs_fp32)
    ):
        closer = all(
            n is not None and o is not None and n <= o
            for n, o in (
                (native_vs_fp32.rel_l2, official_vs_fp32.rel_l2),
                (native_vs_fp32.max_abs, official_vs_fp32.max_abs),
            )
        )
        if closer:
            return Verdict(
                True, tuple(reasons) + ("passed: native is as close to FP32 as official",)
            )
    return Verdict(False, tuple(reasons))


# §6: seed 17 calibrates, seeds 42 and 1337 are held out. Sealed before row 18 captures.
SANA25_THRESHOLDS = ThresholdRegistry.initial(
    calibration_cases=("sana25-base-5s-seed17",),
    validation_cases=("sana25-base-5s-seed42", "sana25-base-5s-seed1337"),
)
