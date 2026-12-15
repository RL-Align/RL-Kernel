# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Kimi-K3.1 framework support gate (RFC #924 item 02)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from rl_engine.validation.k31_framework_support_gate import (
    CAPABILITY_AXES,
    K31_FRAMEWORK_RECORDS,
    FrameworkRevisionRecord,
    FrameworkSupportGateError,
    select_primary_cuda_framework,
    validate_framework_support_gate,
)


def test_framework_support_gate_validates_snapshot_revisions():
    report = validate_framework_support_gate()
    assert report["primary_cuda_framework"] == "miles"
    assert report["primary_cuda_prs"] == [4666, 4667]
    assert report["primary_cuda_sha"] == "e48b55133a96758c4c3de47a21c4aa14882faa47"
    assert report["secondary_rocm_framework"] == "verl"
    assert report["secondary_rocm_sha"] == "d070603b11e0727603707571ef021ffdb40c1277"
    assert report["snapshot_date"] == "2026-12-07"
    assert all(r["snapshot_date"] == report["snapshot_date"] for r in report["records"])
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
    with pytest.raises(FrameworkSupportGateError, match="unready draft"):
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
    with pytest.raises(FrameworkSupportGateError, match="40-char hex SHA"):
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
    with pytest.raises(FrameworkSupportGateError, match="cover all 6"):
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


def test_revision_and_capabilities_are_pinned():
    primary = select_primary_cuda_framework()
    with pytest.raises(FrameworkSupportGateError, match="hex SHA"):
        replace(primary, pinned_head_sha="g" * 40)
    caps = dict(primary.capabilities)
    snapshot = replace(primary, capabilities=caps)
    caps["training"] = "draft_pr"
    assert snapshot.capabilities == primary.capabilities
    with pytest.raises(FrameworkSupportGateError, match="unready draft"):
        replace(primary, capabilities=caps)


def test_gate_rejects_duplicate_and_mislabeled_records():
    miles, verl, vime = K31_FRAMEWORK_RECORDS
    with pytest.raises(FrameworkSupportGateError, match="duplicate"):
        validate_framework_support_gate((miles, verl, vime, verl))
    with pytest.raises(FrameworkSupportGateError, match="unmerged primary"):
        validate_framework_support_gate((replace(miles, merged_to_main=True), verl, vime))
    with pytest.raises(FrameworkSupportGateError, match="draft ROCm"):
        validate_framework_support_gate((miles, replace(verl, role="future_gate"), vime))


def test_pinning_follows_role():
    _, comparator, future = K31_FRAMEWORK_RECORDS
    with pytest.raises(FrameworkSupportGateError, match="hex SHA"):
        replace(comparator, framework="other", pinned_head_sha="z" * 40)
    assert replace(future, framework="verl").role == "future_gate"


def test_snapshot_date_is_consistent():
    miles, verl, vime = K31_FRAMEWORK_RECORDS
    with pytest.raises(FrameworkSupportGateError, match="share one snapshot date"):
        validate_framework_support_gate((miles, replace(verl, snapshot_date=None), vime))
    with pytest.raises(FrameworkSupportGateError, match="invalid snapshot date"):
        validate_framework_support_gate(
            tuple(replace(r, snapshot_date="2026-02-30") for r in K31_FRAMEWORK_RECORDS)
        )
