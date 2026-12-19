# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
import sys
from itertools import combinations

import pytest

from rl_engine.contracts.numerical import ContractResolveError
from rl_engine.contracts.profiles.qwen4_async_trainer import profile_async_batch
from rl_engine.integrations.engines.rollout.qwen4_async import ResponseTrace


@pytest.fixture
def ws2():
    # QW4-38 lives in #1137 until it lands on the Qwen4 staging branch.
    return pytest.importorskip("rl_engine.contracts.qwen4_trainer_mode", reason="requires QW4-38")


def _batch(mode="colocate_async"):
    first = ResponseTrace("s0")
    first.record_chunk([7, 8], policy_version=4)
    first.record_chunk([9], policy_version=6)
    second = ResponseTrace("s1")
    second.record_chunk([3], policy_version=5)
    return {
        "mode": mode,
        "backend": "cuda",
        "actor_weight_version": 6,
        "rollout_weight_version": 6,
        "actor_weight_sha256": "a" * 64,
        "rollout_weight_sha256": "b" * 64,
        "refit_acked": False,
        "samples": [
            first.to_sample([7, 8, 90, 9], [1, 1, 0, 1]),
            second.to_sample([3, 0, 0, 0], [1, 0, 0, 0]),
        ],
    }


def _profile(payload, **overrides):
    inputs = {
        "actor_weight_version": 6,
        "sample_ids": ["s0", "s1"],
        "response_mask": [[1, 1, 0, 1], [1, 0, 0, 0]],
    }
    return profile_async_batch(payload, **{**inputs, **overrides})


@pytest.mark.parametrize("mode", ["colocate_async", "off_policy"])
def test_profile_preserves_ws2_and_counts_each_active_token(ws2, mode):
    batch = ws2.TrainerModeBatchContract.from_dict(_batch(mode))
    payload = json.loads(json.dumps(batch.to_dict()))
    report = _profile(payload, max_staleness=2)
    assert report["profile"] == "qwen4_async_trainer_profile"
    assert report["trainer"] == payload
    assert report["trainer"]["mode"] == mode
    assert report["trainer"]["max_token_staleness"] == 2
    assert report["max_staleness"] == 2
    assert report["tokens_by_staleness"] == {"0": 1, "1": 1, "2": 2}
    assert report["active_tokens"] == 4
    assert report["stale_tokens"] == 3
    assert report["mixed_version_samples"] == 1
    assert json.loads(json.dumps(report)) == report
    assert ws2.TrainerModeBatchContract.from_dict(report["trainer"]) == batch
    with pytest.raises(ContractResolveError, match="ineligible for strict"):
        ws2.validate_strict_trainer_mode(report["trainer"])


@pytest.mark.parametrize("mode", ["colocate_async", "off_policy"])
def test_all_resume_points_and_mask_placements(ws2, mode):
    # Min/max versions are always 7 and 9. Only the chunk boundary reveals the lag counts.
    tokens = [11, 12, 13, 14, 15, 16]
    for split in range(1, len(tokens)):
        trace = ResponseTrace("resumed")
        trace.record_chunk(tokens[:split], policy_version=7)
        trace.record_chunk(tokens[split:], policy_version=9)
        for positions in combinations(range(8), len(tokens)):
            ids, expected = [0] * 8, [None] * 8
            for i, pos in enumerate(positions):
                ids[pos] = tokens[i]
                expected[pos] = 7 if i < split else 9
            mask = [int(i in positions) for i in range(8)]
            payload = {
                "mode": mode,
                "backend": "cuda",
                "actor_weight_version": 9,
                "rollout_weight_version": 9,
                "refit_acked": True,
                "samples": [trace.to_sample(ids, mask)],
            }
            report = profile_async_batch(
                payload, actor_weight_version=9, sample_ids=["resumed"], response_mask=[mask]
            )
            assert report["trainer"]["samples"][0]["token_policy_versions"] == expected
            assert report["tokens_by_staleness"] == {"0": 6 - split, "2": split}


def test_rollout_lag_is_measured_against_consuming_actor(ws2):
    data = _batch()
    data["actor_weight_version"] = 8
    report = _profile(data, actor_weight_version=8)
    assert report["tokens_by_staleness"] == {"2": 1, "3": 1, "4": 2}
    assert report["stale_tokens"] == 4
    data["max_staleness"] = 100  # An untrusted batch cannot relax the trainer limit.
    with pytest.raises(ContractResolveError, match="exceeds"):
        _profile(data, actor_weight_version=8, max_staleness=3)


def test_zero_lag_is_still_comparison_only_and_sync_stays_separate(ws2):
    data = _batch()
    data.update(refit_acked=True, rollout_weight_sha256="a" * 64)
    for row in data["samples"]:
        row["token_policy_versions"] = [6 if active else -1 for active in row["active_mask"]]
    report = _profile(data, max_staleness=0)
    assert report["comparison_only"] is True
    assert report["strict_zero_mismatch"] is False
    assert report["release_gate"] is False
    assert report["trainer"]["strict_gate_eligible"] is False
    assert report["tokens_by_staleness"] == {"0": 4}
    assert report["stale_tokens"] == report["mixed_version_samples"] == 0

    data["mode"] = "sync_colocate"
    ws2.validate_strict_trainer_mode(data)
    with pytest.raises(ContractResolveError, match="colocate_async or off_policy"):
        _profile(data)


@pytest.mark.parametrize("request_gate", [{"strict": True}, {"release": True}, {"strict": 0}])
def test_refuses_strict_and_release_requests(request_gate):
    with pytest.raises(ContractResolveError, match="comparison_only"):
        _profile(_batch(), **request_gate)


def test_no_unvalidated_fallback_without_ws2(monkeypatch):
    monkeypatch.setitem(sys.modules, "rl_engine.contracts.qwen4_trainer_mode", None)
    with pytest.raises(ContractResolveError, match="QW4-38"):
        _profile(_batch())


@pytest.mark.parametrize(
    "overrides",
    [
        {"actor_weight_version": 7},
        {"actor_weight_version": 6.0},
        {"sample_ids": ["s1", "s0"]},
        {"sample_ids": ["s0"]},
        {"response_mask": [[1, 1, 0, 1]]},
        {"response_mask": [[1, 0, 1, 1], [1, 0, 0, 0]]},
        {"response_mask": [[1, 1, 0, 1], [1, 0, 0, 2]]},
        {"max_staleness": True},
    ],
)
def test_actor_must_consume_the_recorded_rows(ws2, overrides):
    with pytest.raises(ContractResolveError):
        _profile(_batch(), **overrides)


@pytest.mark.parametrize("versions", [[4, 7, None, 7], [5, 4, None, 6], [4, 4, 4, 6]])
def test_ws2_rejects_future_decreasing_or_masked_versions(ws2, versions):
    data = _batch()
    data["samples"][0]["token_policy_versions"] = versions
    with pytest.raises(ContractResolveError):
        _profile(data)
