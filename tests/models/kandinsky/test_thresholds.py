# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the Kandinsky threshold schema and approval procedure."""

from __future__ import annotations

import json

import pytest

from rl_engine.models.kandinsky.comparators import FixtureComparisonError, ThresholdProposal
from rl_engine.models.kandinsky.thresholds import (
    THRESHOLD_SCHEMA_VERSION,
    ThresholdApproval,
    ThresholdApprovalError,
    ThresholdSchema,
    approve_threshold_proposal,
)


def _proposal(
    *,
    case_id: str = "seed17",
    proposed: dict[str, float] | None = None,
    variance: dict[str, float] | None = None,
) -> ThresholdProposal:
    if proposed is None:
        proposed = {"max_abs_error": 0.05, "normalized_l2_error": 0.01}
    if variance is None:
        variance = {"max_abs_error": 0.0002, "normalized_l2_error": 0.0}
    return ThresholdProposal(
        case_id=case_id,
        proposed_thresholds=proposed,
        reference_variance=variance,
    )


def test_approval_and_schema_preserve_provenance_and_separate_variance():
    proposal = _proposal()
    approval = approve_threshold_proposal(
        profile="kandinsky-6.0-lite-5s",
        tensor_class="transformer.block_output",
        proposal=proposal,
        approved_by="maintainer",
        approved_revision="review-123",
    )
    schema = ThresholdSchema(
        profile="kandinsky-6.0-lite-5s",
        entries={"transformer.block_output": approval},
    )
    assert schema.schema_version == THRESHOLD_SCHEMA_VERSION
    assert schema.approved_limit("transformer.block_output", "max_abs_error") == 0.05
    assert schema.approved_limit("transformer.block_output", "normalized_l2_error") == 0.01
    payload = schema.to_dict()
    entry = payload["entries"]["transformer.block_output"]
    assert entry["approved_by"] == "maintainer"
    assert entry["approved_revision"] == "review-123"
    assert entry["proposal"]["proposed_thresholds"] == {
        "max_abs_error": 0.05,
        "normalized_l2_error": 0.01,
    }
    assert entry["proposal"]["reference_variance"] == {
        "max_abs_error": 0.0002,
        "normalized_l2_error": 0.0,
    }
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    with pytest.raises(TypeError):
        schema.entries["transformer.block_output"] = approval


def test_unapproved_metric_or_tensor_class_is_rejected():
    schema = ThresholdSchema(
        profile="kandinsky-6.0-lite-5s",
        entries={
            "transformer.block_output": approve_threshold_proposal(
                profile="kandinsky-6.0-lite-5s",
                tensor_class="transformer.block_output",
                proposal=_proposal(),
                approved_by="maintainer",
                approved_revision="review-123",
            )
        },
    )
    with pytest.raises(ThresholdApprovalError, match="no approved threshold entry"):
        schema.approved_limit("unknown.tensor", "max_abs_error")
    with pytest.raises(ThresholdApprovalError, match="no approved threshold for metric"):
        schema.approved_limit("transformer.block_output", "max_relative_error")


def test_invalid_approvals_and_schema_entries_are_rejected():
    proposal = _proposal()
    with pytest.raises(ThresholdApprovalError, match="approved_by"):
        approve_threshold_proposal(
            profile="p",
            tensor_class="tensor",
            proposal=proposal,
            approved_by="",
            approved_revision="rev",
        )
    with pytest.raises(ThresholdApprovalError, match="approved_revision"):
        approve_threshold_proposal(
            profile="p",
            tensor_class="tensor",
            proposal=proposal,
            approved_by="maintainer",
            approved_revision="",
        )
    with pytest.raises(ThresholdApprovalError, match="ThresholdProposal"):
        ThresholdApproval(
            profile="p",
            tensor_class="tensor",
            proposal={},
            approved_by="maintainer",
            approved_revision="rev",
        )
    with pytest.raises(FixtureComparisonError, match="unsupported metric"):
        _proposal(
            proposed={"unknown": 0.1},
            variance={"unknown": 0.0},
        )
    with pytest.raises(ThresholdApprovalError, match="missing metric"):
        approve_threshold_proposal(
            profile="p",
            tensor_class="tensor",
            proposal=_proposal(
                proposed={"max_abs_error": 0.1},
                variance={},
            ),
            approved_by="maintainer",
            approved_revision="rev",
        )
    approval = approve_threshold_proposal(
        profile="p",
        tensor_class="tensor",
        proposal=proposal,
        approved_by="maintainer",
        approved_revision="rev",
    )
    with pytest.raises(ThresholdApprovalError, match="must not be empty"):
        ThresholdSchema(profile="p", entries={})
    with pytest.raises(ThresholdApprovalError, match="profile"):
        ThresholdSchema(profile="other", entries={"tensor": approval})
    with pytest.raises(ThresholdApprovalError, match="tensor_class"):
        ThresholdSchema(profile="p", entries={"other": approval})
    with pytest.raises(ThresholdApprovalError, match="ThresholdApproval"):
        ThresholdSchema(profile="p", entries={"tensor": object()})
    with pytest.raises(ThresholdApprovalError, match="schema_version"):
        ThresholdSchema(profile="p", entries={"tensor": approval}, schema_version="other")
    with pytest.raises(ThresholdApprovalError, match="schema_version"):
        ThresholdApproval(
            profile="p",
            tensor_class="tensor",
            proposal=proposal,
            approved_by="maintainer",
            approved_revision="rev",
            schema_version="other",
        )
