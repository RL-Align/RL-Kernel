# SPDX-License-Identifier: Apache-2.0
import torch

from rl_engine.validation.models.inkling2.miles_strict_parity import compare, load_trainer_rows


def test_reads_response_rows_and_tokens(tmp_path):
    (tmp_path / "policy_loss_debug").mkdir()
    (tmp_path / "rollout_data").mkdir()
    old = torch.tensor([-0.5, -1.0, -2.0, 0.0])  # padded to 4, response of 3
    sample = dict(index=7, response_length=3, old_log_probs=old)
    torch.save({"samples": [sample]}, tmp_path / "policy_loss_debug" / "rank_0_call_0.pt")
    torch.save(
        {"samples": [dict(index=7, tokens=[1, 2, 3, 4, 5])]}, tmp_path / "rollout_data" / "0.pt"
    )
    rows, tokens = load_trainer_rows(str(tmp_path), 0)
    assert rows[7][1] == 3 and torch.equal(rows[7][0], old[:3])
    assert tokens[7].tolist() == [1, 2, 3, 4, 5]


def test_compare_counts_signed_zero_as_bit_mismatch():
    out = compare(torch.tensor([0.0, -1.0, -2.0]), torch.tensor([-0.0, -1.0, -2.5]))
    assert (out["bit_mismatches"], out["value_mismatches"]) == (2, 1)
    assert out["max_abs"] == 0.5 and out["nonfinite_strict"] == 0
