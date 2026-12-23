# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kandinsky threshold schema and maintainer approval procedure.

Row 07 owns the schema and approval process only; numerical limits originate
from row 41 calibration and require maintainer approval before use.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from rl_engine.models.kandinsky.comparators import METRIC_NAMES, ThresholdProposal

THRESHOLD_SCHEMA_VERSION = "kandinsky6-thresholds-v1"


class ThresholdApprovalError(ValueError):
    """Raised when a threshold proposal or approval record is malformed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ThresholdApprovalError(message)


def _require_label(value: Any, name: str) -> str:
    _require(isinstance(value, str) and bool(value), f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class ThresholdApproval:
    """Approved limits for one tensor class, with provenance and variance kept separate."""

    profile: str
    tensor_class: str
    proposal: ThresholdProposal
    approved_by: str
    approved_revision: str
    schema_version: str = THRESHOLD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require(
            self.schema_version == THRESHOLD_SCHEMA_VERSION,
            f"unsupported threshold schema_version {self.schema_version!r}",
        )
        _require_label(self.profile, "profile")
        _require_label(self.tensor_class, "tensor_class")
        _require_label(self.approved_by, "approved_by")
        _require_label(self.approved_revision, "approved_revision")
        _require(
            isinstance(self.proposal, ThresholdProposal),
            "proposal must be a ThresholdProposal",
        )
        proposed = self.proposal.proposed_thresholds
        variance = self.proposal.reference_variance
        _require(bool(proposed), "proposal proposed_thresholds must not be empty")
        unknown = sorted(set(proposed) - set(METRIC_NAMES))
        _require(not unknown, f"unknown threshold metric(s): {', '.join(unknown)}")
        missing_variance = sorted(set(proposed) - set(variance))
        _require(
            not missing_variance,
            f"proposal reference_variance missing metric(s): {', '.join(missing_variance)}",
        )
        extra_variance = sorted(set(variance) - set(METRIC_NAMES))
        _require(not extra_variance, f"unknown variance metric(s): {', '.join(extra_variance)}")
        for metric in (*proposed, *variance):
            value = proposed.get(metric, variance.get(metric))
            _require(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                and float(value) >= 0.0,
                f"{metric} must be a finite non-negative number",
            )

    def limit(self, metric: str) -> float:
        _require_label(metric, "metric")
        if metric not in self.proposal.proposed_thresholds:
            raise ThresholdApprovalError(
                f"no approved threshold for metric {metric!r} in tensor class {self.tensor_class!r}"
            )
        return float(self.proposal.proposed_thresholds[metric])

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "profile": self.profile,
            "tensor_class": self.tensor_class,
            "approved_by": self.approved_by,
            "approved_revision": self.approved_revision,
            "proposal": self.proposal.to_dict(),
        }


def approve_threshold_proposal(
    *,
    profile: str,
    tensor_class: str,
    proposal: ThresholdProposal,
    approved_by: str,
    approved_revision: str,
) -> ThresholdApproval:
    """Record maintainer approval for a row-41 threshold proposal."""
    return ThresholdApproval(
        profile=profile,
        tensor_class=tensor_class,
        proposal=proposal,
        approved_by=approved_by,
        approved_revision=approved_revision,
    )


@dataclass(frozen=True)
class ThresholdSchema:
    """Profile-scoped collection of approved per-tensor-class threshold entries."""

    profile: str
    entries: Mapping[str, ThresholdApproval]
    schema_version: str = THRESHOLD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require(
            self.schema_version == THRESHOLD_SCHEMA_VERSION,
            f"unsupported threshold schema_version {self.schema_version!r}",
        )
        _require_label(self.profile, "profile")
        _require(isinstance(self.entries, Mapping), "entries must be a mapping")
        _require(bool(self.entries), "entries must not be empty")
        frozen: dict[str, ThresholdApproval] = {}
        for tensor_class, approval in self.entries.items():
            _require_label(tensor_class, "entries key")
            _require(
                isinstance(approval, ThresholdApproval),
                f"entries[{tensor_class!r}] must be a ThresholdApproval",
            )
            _require(
                approval.profile == self.profile,
                f"entries[{tensor_class!r}] profile {approval.profile!r} != {self.profile!r}",
            )
            _require(
                approval.tensor_class == tensor_class,
                f"entries[{tensor_class!r}] tensor_class {approval.tensor_class!r} mismatch",
            )
            frozen[tensor_class] = approval
        object.__setattr__(self, "entries", MappingProxyType(dict(sorted(frozen.items()))))

    def approved_limit(self, tensor_class: str, metric: str) -> float:
        _require_label(tensor_class, "tensor_class")
        _require_label(metric, "metric")
        if tensor_class not in self.entries:
            raise ThresholdApprovalError(
                f"no approved threshold entry for tensor class {tensor_class!r}"
            )
        return self.entries[tensor_class].limit(metric)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "profile": self.profile,
            "entries": {
                tensor_class: self.entries[tensor_class].to_dict()
                for tensor_class in sorted(self.entries)
            },
        }
