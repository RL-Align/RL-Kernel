# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from rl_engine.validation.models.inkling2.miles_strict_parity import compare, load_trainer_rows


def test_rows_are_matched_to_rollout_samples_by_rollout_logprobs(tmp_path):
    (tmp_path / "policy_loss_debug").mkdir()
    (tmp_path / "rollout_data").mkdir()
    rollout = [
        dict(tokens=[1, 2, 3, 4, 5], response_length=3, rollout_log_probs=[-0.1, -0.2, -0.3]),
        dict(tokens=[7, 8, 9], response_length=2, rollout_log_probs=[-0.5, -0.6]),
    ]
    torch.save({"samples": rollout}, tmp_path / "rollout_data" / "0.pt")
    old = torch.tensor([-0.5, -1.0, -2.0, 0.0])  # padded to 4, response of 3
    # the dump's "index" counts within a micro-batch: both rows say 0
    a = dict(
        index=0,
        response_length=3,
        old_log_probs=old,
        rollout_log_probs=torch.tensor([-0.1, -0.2, -0.3, 0.0]),
    )
    b = dict(
        index=0,
        response_length=2,
        old_log_probs=torch.tensor([-0.7, -0.8]),
        rollout_log_probs=torch.tensor([-0.5, -0.6]),
    )
    torch.save({"samples": [a]}, tmp_path / "policy_loss_debug" / "rank_0_call_0.pt")
    torch.save({"samples": [b]}, tmp_path / "policy_loss_debug" / "rank_1_call_0.pt")
    rows, tokens = load_trainer_rows(str(tmp_path), 0)
    assert sorted(rows) == [0, 1]
    assert rows[0][1] == 3 and torch.equal(rows[0][0], old[:3])
    assert torch.equal(rows[1][0], torch.tensor([-0.7, -0.8]))
    assert tokens[1].tolist() == [7, 8, 9]


def test_unmatched_trainer_row_is_an_error(tmp_path):
    (tmp_path / "policy_loss_debug").mkdir()
    (tmp_path / "rollout_data").mkdir()
    torch.save(
        {"samples": [dict(tokens=[1, 2], response_length=1, rollout_log_probs=[-0.1])]},
        tmp_path / "rollout_data" / "0.pt",
    )
    row = dict(
        index=0,
        response_length=1,
        old_log_probs=torch.tensor([-1.0]),
        rollout_log_probs=torch.tensor([-0.9]),
    )
    torch.save({"samples": [row]}, tmp_path / "policy_loss_debug" / "rank_0_call_0.pt")
    with pytest.raises(ValueError, match="matches 0"):
        load_trainer_rows(str(tmp_path), 0)


def test_compare_counts_signed_zero_as_bit_mismatch():
    out = compare(torch.tensor([0.0, -1.0, -2.0]), torch.tensor([-0.0, -1.0, -2.5]))
    assert (out["bit_mismatches"], out["value_mismatches"]) == (2, 1)
    assert out["max_abs"] == 0.5 and out["nonfinite_strict"] == 0
