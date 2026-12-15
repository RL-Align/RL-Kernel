# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 train/rollout vision-merge alignment rows (item 59). Needs CUDA + SM90 build."""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.diagnostics.k31_vision_merge import K31_VISION_MERGE_ROWS
from rl_engine.validation.k31_vision.merge_alignment import run_alignment

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module")
def result():
    return run_alignment("cuda")


def test_all_rows_present_and_pass(result):
    assert [r["id"] for r in result["rows"]] == [r.row_id for r in K31_VISION_MERGE_ROWS]
    bad = [(r["id"], r["checks"]) for r in result["rows"] if not r["passed"]]
    assert not bad, bad
    assert result["all_passed"]


@pytest.mark.parametrize("row_id", [r.row_id for r in K31_VISION_MERGE_ROWS])
def test_each_row_checks_nonempty_and_true(result, row_id):
    row = next(r for r in result["rows"] if r["id"] == row_id)
    assert row["checks"] and all(row["checks"].values()), row


def test_baseline_covers_chunked_prefix_and_hf_batch(result):
    a0 = next(r for r in result["rows"] if r["id"] == "A0")
    for k in (
        "embeddings_bitwise_vs_rollout",
        "position_ids_identical",
        "attention_mask_identical",
        "chunked_prefill_bitwise",
        "prefix_cache_hit_bitwise",
        "hf_padded_batch_vs_packed",
    ):
        assert a0["checks"][k] is True
    assert a0["detail"]["chunks"] > 0


def test_negative_controls_are_detected(result):
    for rid in ("A1", "A2", "A3", "A4"):
        row = next(r for r in result["rows"] if r["id"] == rid)
        assert row["category"] == "root_cause" and row["passed"], rid


@pytest.mark.parametrize("reverse", [False, True])
def test_cross_request_attention_fails_alignment(monkeypatch, reverse):
    from rl_engine.validation.k31_vision import merge_alignment as alignment

    original = alignment.dense_attention_mask

    def leak(cu):
        mask = original(cu)
        boundary = int(cu[1])
        i, j = (0, boundary) if reverse else (boundary, 0)
        mask[i, j] = True
        return mask

    monkeypatch.setattr(alignment, "dense_attention_mask", leak)
    si = alignment.StandIn("cuda", alignment.CONTRACT.hidden_size, 0)
    result = alignment.row_a0(si, alignment.make_requests(0))
    assert not result["checks"]["attention_mask_identical"]
    assert not result["passed"]
