# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
from dataclasses import replace

import pytest
import torch

from rl_engine.contracts.profiles.precision.qwen4 import (
    ContractResolveError,
    Endpoint,
    PrecisionPair,
    Profile,
)
from rl_engine.validation.models.qwen4_lowbit_rollout import RolloutCapture, compare_lowbit_rollout

BASE = Endpoint(True, "e4m3-per16/v1", "float32", "bfloat16", "bfloat16", True, "bf16", "a" * 64)
BF16 = PrecisionPair(BASE, BASE, "bfloat16", "cuda", "disabled")
MX = replace(BF16, rollout_expert_dtype="mxfp8")
FP8 = replace(BASE, checkpoint_format="fp8", weight_sha256="b" * 64)
INDEXER = replace(BASE, qsa_indexer_dtype="fp8")
PLE = "e" * 64


def capture(pair=BF16, length=5):
    return RolloutCapture(
        pair, torch.arange(length), -torch.arange(length - 1, dtype=torch.float32), ple_sha256=PLE
    )


@pytest.mark.parametrize(
    ("pair", "profile"),
    [
        (MX, Profile.LOWBIT_ROLLOUT),
        (replace(MX, rollout_expert_dtype="mxfp4"), Profile.LOWBIT_ROLLOUT),
        (replace(BF16, train=FP8, rollout=FP8), Profile.FP8_CHECKPOINT),
        (replace(BF16, rollout=FP8), Profile.MIXED_APPROX),
        (replace(MX, train=FP8, rollout=FP8), Profile.MIXED_APPROX),
    ],
)
def test_identical_scores_keep_effective_policy(pair, profile):
    trial = replace(capture(pair), source_weight_sha256=BASE.weight_sha256)
    report = compare_lowbit_rollout(capture(), trial)
    restored = PrecisionPair.from_dict(json.loads(json.dumps(report, allow_nan=False))["candidate"])
    assert restored == pair
    assert restored.profile is profile
    assert report["comparison_only"] and not report["release_gate"]
    assert report["logprobs"]["changed_fp32_words"] == 0
    assert report["logprobs"]["first_changed_token"] is None
    with pytest.raises(ContractResolveError, match="comparison_only"):
        restored.check_gate(release=True)


@pytest.mark.parametrize(
    "pair", [replace(MX, rollout=replace(BASE, weight_sha256="f" * 64)), replace(BF16, rollout=FP8)]
)
def test_converted_weight_lineage(pair):
    trial = capture(pair)
    for source in (None, "c" * 64):
        with pytest.raises(ValueError, match="BF16 source"):
            compare_lowbit_rollout(capture(), replace(trial, source_weight_sha256=source))
    report = compare_lowbit_rollout(
        capture(), replace(trial, source_weight_sha256=BASE.weight_sha256)
    )
    assert report["source_weight_sha256"] == BASE.weight_sha256
    assert report["candidate"]["rollout"]["weight_sha256"] == pair.rollout.weight_sha256
    assert report["ple_sha256"] == PLE


@pytest.mark.parametrize(
    ("before", "after"),
    [(None, None), (None, PLE), (PLE, None), (PLE, "d" * 64), ("bad", "bad")],
)
def test_fp8_checkpoint_requires_matching_frozen_ple_readbacks(before, after):
    # The released FP8 conversion includes the PLE table. Even a BF16
    # readback can have different bytes after dequantization.
    reference = replace(capture(), ple_sha256=before)
    trial = replace(
        capture(replace(BF16, rollout=FP8)),
        source_weight_sha256=BASE.weight_sha256,
        ple_sha256=after,
    )
    with pytest.raises(ValueError, match="ple_sha256"):
        compare_lowbit_rollout(reference, trial)


def test_mx_only_accepts_no_ple_digest_but_rejects_contradictory_evidence():
    reference = replace(capture(), ple_sha256=None)
    trial = replace(capture(MX), ple_sha256=None)
    assert compare_lowbit_rollout(reference, trial)["ple_sha256"] is None
    with pytest.raises(ValueError, match="ple_sha256"):
        compare_lowbit_rollout(capture(), replace(trial, ple_sha256="d" * 64))


def test_raw_drift_uses_target_indices_and_excludes_masked_scores():
    trial = capture(MX)
    trial.logprobs[:] = torch.tensor([torch.nan, -1.0, -2.25, -3.5])
    mask = torch.tensor([False, True, True, True])
    stats = compare_lowbit_rollout(capture(), trial, mask=mask)["logprobs"]
    assert stats["active_count"] == 3
    assert stats["changed_fp32_words"] == 2
    assert stats["first_changed_token"] == 3
    assert stats["mean_abs"] == 0.25
    assert stats["max_abs"] == 0.5
    with pytest.raises(ValueError, match="non-finite"):
        compare_lowbit_rollout(capture(), trial)


def test_extreme_finite_scores_have_a_json_safe_mean():
    base, trial = capture(), capture(MX)
    base.logprobs.zero_()
    trial.logprobs.fill_(torch.finfo(torch.float32).min)
    report = compare_lowbit_rollout(base, trial)
    json.dumps(report, allow_nan=False)
    assert report["logprobs"]["mean_abs"] == torch.finfo(torch.float32).max


def test_positive_values_are_not_logprobs():
    trial = capture(MX)
    trial.logprobs[0] = 0.5
    with pytest.raises(ValueError, match="positive"):
        compare_lowbit_rollout(capture(), trial)
    mask = torch.tensor([False, True, True, True])
    assert compare_lowbit_rollout(capture(), trial, mask=mask)["logprobs"]["active_count"] == 3


def test_signed_zero_is_visible_even_with_zero_absolute_drift():
    base, trial = capture(), capture(MX)
    base.logprobs[0], trial.logprobs[0] = -0.0, 0.0
    stats = compare_lowbit_rollout(base, trial)["logprobs"]
    assert stats["max_abs"] == 0
    assert stats["first_changed_token"] == 1


@pytest.mark.parametrize(
    ("pair", "message"),
    [
        (BF16, "low-bit"),
        (replace(BF16, train=INDEXER), "low-bit"),
        (replace(MX, backend="rocm"), "CUDA"),
        (replace(MX, train=replace(BASE, gdn_state_dtype="bfloat16")), "gdn_state_dtype"),
        (replace(MX, rollout=replace(BASE, kv_recipe_id="e4m3-per16/other")), "kv_recipe_id"),
        (replace(MX, rollout=replace(BASE, ple_storage_dtype="fp8")), "ple_storage_dtype"),
        (replace(MX, rollout=replace(BASE, weight_sha256="c" * 64)), "BF16 source"),
        (replace(BF16, rollout=replace(BASE, checkpoint_format="fp8")), "distinct FP8"),
    ],
)
def test_reject_unmatched_controls(pair, message):
    with pytest.raises(ValueError, match=message):
        compare_lowbit_rollout(capture(), capture(pair))


def test_validate_sequence_scores_and_mask():
    trial = capture(MX)
    with pytest.raises(ValueError, match="matched BF16"):
        compare_lowbit_rollout(trial, trial)
    with pytest.raises(ValueError, match="FP32"):
        compare_lowbit_rollout(capture(), replace(trial, logprobs=trial.logprobs.bfloat16()))
    with pytest.raises(ValueError, match="FP32"):
        compare_lowbit_rollout(capture(), replace(trial, logprobs=trial.logprobs[:-1]))
    with pytest.raises(ValueError, match="int64"):
        compare_lowbit_rollout(capture(), capture(MX, 4))
    for mask in (torch.zeros(4, dtype=torch.bool), torch.ones(4), torch.ones(5, dtype=torch.bool)):
        with pytest.raises(ValueError, match="mask"):
            compare_lowbit_rollout(capture(), trial, mask=mask)
    # An unscored prompt token can still influence every later score.
    trial.token_ids[0] = 6
    with pytest.raises(ValueError, match="token IDs differ"):
        compare_lowbit_rollout(capture(), trial, mask=torch.tensor([False, False, True, True]))


def blocks(length):
    ids = torch.arange(512, dtype=torch.int32).expand(length, -1)
    return ids.masked_fill(ids >= torch.arange(1, length + 1)[:, None] // 4, -1)


@pytest.mark.parametrize("rollout_only", [False, True])
def test_indexer_detects_order_and_membership_even_when_scores_agree(rollout_only):
    # Query 2051 has 513 complete blocks. It can first replace a selected block.
    length = 2052
    pair = replace(BF16, train=BASE if rollout_only else INDEXER, rollout=INDEXER)
    original = blocks(length)
    changed = original.clone()
    changed[7, :2] = torch.tensor([1, 0])
    changed[-1, -1] = 512
    base = replace(capture(length=length), qsa_blocks={3: original})
    trial = replace(capture(pair, length), qsa_blocks={3: changed})
    report = compare_lowbit_rollout(base, trial)
    assert report["candidate"]["profile"] == ("MIXED_APPROX" if rollout_only else "FP8_INDEXER")
    assert report["logprobs"]["changed_fp32_words"] == 0
    assert report["qsa_by_layer"]["3"] == {
        "queries": length,
        "queries_over_budget": 1,
        "changed_set": 1,
        "order_only": 1,
    }


def test_indexer_requires_matching_qsa_observations():
    trial = capture(replace(BF16, train=INDEXER, rollout=INDEXER))
    with pytest.raises(ValueError, match="matching QSA"):
        compare_lowbit_rollout(capture(), trial)
    with pytest.raises(ValueError, match="matching QSA"):
        compare_lowbit_rollout(capture(), replace(trial, qsa_blocks={3: blocks(5)}))
    invalid = {1: blocks(5)}
    with pytest.raises(ValueError, match="invalid QSA"):
        compare_lowbit_rollout(
            replace(capture(), qsa_blocks=invalid), replace(trial, qsa_blocks=invalid)
        )


@pytest.mark.parametrize(("row", "col", "value"), [(2, 0, 0), (3, 0, -1), (4, 0, 1), (7, 1, 0)])
def test_reject_bad_block_ids_even_on_both_sides(row, col, value):
    ids = blocks(8)
    ids[row, col] = value
    base = replace(capture(length=8), qsa_blocks={3: ids})
    with pytest.raises(ValueError, match="QSA"):
        compare_lowbit_rollout(base, replace(base, precision=MX))
