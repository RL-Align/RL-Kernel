# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Approved numeric limits for LTX-2.5 comparisons (RFC #1208 row 07, section 3).

``numeric_limits.json`` holds one entry per profile, tensor name, stream, fixture version and
comparator version. To add or change a limit:

1. A calibration row adds a ``proposed`` entry with its measurements. It cannot score anything.
2. The maintainer reviews it. ``NumericLimit.approve`` records who approved it and where, and a
   digest of its values.
3. Any later edit breaks that digest, so the file no longer loads. Raise ``revision``, propose the
   entry again and rerun everything that it graded.

The digest catches an edit without a new approval. It is no signature: who approved an entry is
for the review of the JSON file to check.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Literal

from rl_engine.models.ltx.evidence import EvidenceError, Stream, _Record, _require
from rl_engine.validation.cross_config._execution import canonical_fingerprint

LIMITS_SCHEMA_VERSION: Literal["ltx-2.5-numeric-limits-v1"] = "ltx-2.5-numeric-limits-v1"
LIMITS_PATH = Path(__file__).with_name("numeric_limits.json")

LIMIT_FACTOR = 2.0
MIN_RECORDED_INPUTS = 6
LIMIT_KEY = ("profile_id", "tensor_name", "stream", "fixture_version", "comparator")
APPROVAL = ("approved_by", "approval_url", "values_sha256")


@dataclass(frozen=True)
class NumericLimit(_Record):
    """What a calibration run measured for one tensor name. The limit follows from it.

    ``measured_*`` is the largest difference between the official run as released and its FP32
    run over ``recorded_inputs`` inputs, and ``repeat_*`` the largest one between two repeats of
    the same run. Both are relative L2 and maximum error over the reference's RMS.

    Where the official code already runs in FP32 both runs are equal and the limit would be zero.
    Such an entry has the tier ``"fp32_reduction"`` and measurements of zero.
    """

    revision: int
    profile_id: str
    tensor_name: str
    stream: Stream | None
    fixture_version: str
    comparator: str
    tier: Literal["measured", "fp32_reduction"]
    measured_rel_l2: float
    measured_max_abs_over_rms: float
    repeat_rel_l2: float
    repeat_max_abs_over_rms: float
    recorded_inputs: int
    calibration_case_id: str
    status: Literal["proposed", "approved"]
    approved_by: str | None
    approval_url: str | None
    values_sha256: str | None

    def _validate(self) -> None:
        _require(self.revision > 0, "revision", f"must be positive, got {self.revision}")
        _require(
            self.recorded_inputs >= MIN_RECORDED_INPUTS,
            "recorded_inputs",
            f"must be at least {MIN_RECORDED_INPUTS}, got {self.recorded_inputs}",
        )
        for distance in ("rel_l2", "max_abs_over_rms"):
            measured, repeat = f"measured_{distance}", f"repeat_{distance}"
            value, noise = getattr(self, measured), getattr(self, repeat)
            _require(noise >= 0, repeat, f"must not be negative, got {noise}")
            if self.tier == "fp32_reduction":
                for name in (measured, repeat):
                    _require(getattr(self, name) == 0, name, "must be 0.0 in the FP32 tier")
                continue
            _require(value > 0, measured, f"must be positive, got {value}")
            limit = LIMIT_FACTOR * value
            _require(limit >= noise, measured, f"gives the limit {limit}, below {repeat}={noise}")
        limit = self.rel_l2_limit
        _require(limit < 1, "measured_rel_l2", f"gives the limit {limit}, which passes all zeros")

        approved = self.status == "approved"
        for name in APPROVAL:
            present = getattr(self, name) is not None
            _require(present == approved, name, f"does not fit the status {self.status!r}")
        _require(
            not approved or self.values_sha256 == self._values_digest(),
            "values_sha256",
            "the entry changed after its approval, so it needs a new revision and approval",
        )

    def _values_digest(self) -> str:
        names = [field.name for field in fields(self) if field.name not in ("status", *APPROVAL)]
        return canonical_fingerprint({name: getattr(self, name) for name in names})

    def approve(self, approved_by: str, approval_url: str) -> NumericLimit:
        """Return the approved entry. The maintainer decides; this only records it."""
        return replace(
            self,
            status="approved",
            approved_by=approved_by,
            approval_url=approval_url,
            values_sha256=self._values_digest(),
        )

    @property
    def rel_l2_limit(self) -> float:
        return LIMIT_FACTOR * self.measured_rel_l2

    @property
    def max_abs_over_rms_limit(self) -> float:
        return LIMIT_FACTOR * self.measured_max_abs_over_rms

    @property
    def key(self) -> tuple[str | None, ...]:
        return tuple(getattr(self, name) for name in LIMIT_KEY)

    @property
    def limit_id(self) -> str:
        return "/".join([*(str(part) for part in self.key), f"r{self.revision}"])


@dataclass(frozen=True)
class LimitRegistry(_Record):
    """The numeric limits, with one entry per key. Git keeps the earlier revisions."""

    schema_version: Literal["ltx-2.5-numeric-limits-v1"]
    entries: tuple[NumericLimit, ...]

    def _validate(self) -> None:
        keys = [entry.key for entry in self.entries]
        for i, key in enumerate(keys):
            _require(key not in keys[:i], f"entries[{i}]", f"is a duplicate of {key}")

    @classmethod
    def load(cls, known_profiles: Collection[str], path: Path = LIMITS_PATH) -> LimitRegistry:
        """Read the registry. Every entry must belong to one of the ``known_profiles``."""
        registry = cls.from_json(path.read_text(encoding="utf-8"))
        for i, entry in enumerate(registry.entries):
            known = entry.profile_id in set(known_profiles)
            _require(known, f"entries[{i}].profile_id", f"{entry.profile_id!r} is unknown")
        return registry

    def approved(
        self,
        *,
        profile_id: str,
        tensor_name: str,
        stream: str | None,
        fixture_version: str,
        comparator: str,
    ) -> NumericLimit:
        """Return the approved entry for this key, or raise the reason why there is none."""
        wanted = (profile_id, tensor_name, stream, fixture_version, comparator)
        closest: list[str] | None = None
        for entry in self.entries:
            if entry.key == wanted:
                approved = entry.status == "approved"
                _require(approved, "", f"the limit {entry.limit_id} is only {entry.status}")
                return entry
            differences = [
                f"{name} {theirs!r} instead of {ours!r}"
                for name, theirs, ours in zip(LIMIT_KEY, entry.key, wanted, strict=True)
                if theirs != ours
            ]
            if closest is None or len(differences) < len(closest):
                closest = differences
        hint = "" if closest is None else f"; the closest one has {', '.join(closest)}"
        raise EvidenceError("", f"there is no numeric limit for {wanted}{hint}")
