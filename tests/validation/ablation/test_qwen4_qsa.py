# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from rl_engine.validation.ablation.qwen4_qsa import (
    index_scores,
    run,
    select,
    selected_tokens,
    selection_drift,
)

pytestmark = pytest.mark.unit


def test_permutation_precedes_first_set_change_and_replay_keeps_tail():
    scores = torch.tensor([[1.0, 1.0, 99.0], [1.0, 1.0, 1.0]])
    positions = torch.tensor([9, 12], dtype=torch.int32)
    recorded = select(scores, positions, 2)
    other = select(scores, positions, 2, smaller_id=True)
    assert recorded.tolist() == [[1, 0], [2, 1]]
    assert selection_drift(recorded, other) == {
        "first_order_row": 0,
        "first_set_row": 1,
        "removed": [2],
        "added": [0],
    }
    assert selected_tokens(recorded, positions).tolist() == [
        [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, -1],
        [8, 9, 10, 11, 4, 5, 6, 7, 12, -1, -1],
    ]


def test_key_rounding_changes_cutoff_and_budget_controls_membership():
    q = torch.tensor([[[1.0, 0.0], [0.0, -1.0]]]).bfloat16()
    k = torch.tensor([[1 + 2**-7, 5.0], [1.0, 0.0], [-1.0, -2.0]]).bfloat16()
    positions = torch.tensor([11])
    scores = index_scores(q, k)
    assert select(scores, positions, 2).tolist() == [[2, 0]]
    assert select(index_scores(q, k.to(torch.float8_e4m3fn)), positions, 2).tolist() == [[2, 1]]
    assert select(scores, positions, 1).tolist() == [[2]]


def test_ordered_replay_restores_attention_after_indexer_drift():
    result = run("cpu")
    drift = result["recomputed"]["e4m3_unit_scale_indexer_k"]
    assert drift["removed"] == [511] and drift["added"] == [512]
    assert drift["attention_max_abs"] > 0
    assert result["replay_mismatches"] == 0
