# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Kimi-K3.1 framework support gate (RFC #924 item 02)."""

from __future__ import annotations

import pytest

from rl_engine.validation.k31_framework_support_gate import (
    CAPABILITY_AXES,
    K31_FRAMEWORK_RECORDS,
    FrameworkRevisionRecord,
    FrameworkSupportGateError,
    select_primary_cuda_framework,
    validate_framework_support_gate,
)


def test_framework_support_gate_validates_live_pinned_revisions():
    report = validate_framework_support_gate()
    assert report["primary_cuda_framework"] == "miles"
    assert report["primary_cuda_prs"] == [4666, 4667]
    assert len(report["primary_cuda_sha"]) == 40
    assert report["secondary_rocm_framework"] == "verl"
    assert len(report["secondary_rocm_sha"]) == 40
    assert len(report["records"]) == 3

    by_name = {r["framework"]: r for r in report["records"]}
    assert by_name["miles"]["merged_to_main"] is False
    assert by_name["miles"]["is_draft_pr"] is False
    assert by_name["verl"]["is_draft_pr"] is True
    assert by_name["verl"]["merged_to_main"] is False
    assert all(by_name["vime"]["capabilities"][a] == "unsupported" for a in CAPABILITY_AXES)


def test_primary_selector_and_fail_closed_rejections():
    primary = select_primary_cuda_framework(K31_FRAMEWORK_RECORDS)
    assert primary.framework == "miles"
    assert primary.readiness_score > 0.8

    # Reject draft PR masquerading as primary_cuda
    with pytest.raises(FrameworkSupportGateError):
        FrameworkRevisionRecord(
            framework="bad",
            repo="org/bad",
            role="primary_cuda",
            backend="CUDA",
            main_head_sha="a" * 40,
            main_head_date="2026-12-07T00:00:00Z",
            pinned_ref="draft",
            pinned_pr_numbers=(1,),
            pinned_head_sha="b" * 40,
            merged_to_main=False,
            is_draft_pr=True,
            capabilities={a: "pr" for a in CAPABILITY_AXES},
            key_evidence_files=(),
            notes="",
        )

    # Reject short/unpinned SHA on primary_cuda
    with pytest.raises(FrameworkSupportGateError):
        FrameworkRevisionRecord(
            framework="bad",
            repo="org/bad",
            role="primary_cuda",
            backend="CUDA",
            main_head_sha="a" * 40,
            main_head_date="2026-12-07T00:00:00Z",
            pinned_ref="short",
            pinned_pr_numbers=(1,),
            pinned_head_sha="deadbeef",
            merged_to_main=False,
            is_draft_pr=False,
            capabilities={a: "pr" for a in CAPABILITY_AXES},
            key_evidence_files=(),
            notes="",
        )

    # Reject unsupported capability on primary_cuda
    caps = {a: "pr" for a in CAPABILITY_AXES}
    caps["lora"] = "unsupported"
    with pytest.raises(FrameworkSupportGateError):
        FrameworkRevisionRecord(
            framework="bad",
            repo="org/bad",
            role="primary_cuda",
            backend="CUDA",
            main_head_sha="a" * 40,
            main_head_date="2026-12-07T00:00:00Z",
            pinned_ref="missing-lora",
            pinned_pr_numbers=(1,),
            pinned_head_sha="b" * 40,
            merged_to_main=False,
            is_draft_pr=False,
            capabilities=caps,
            key_evidence_files=(),
            notes="",
        )
