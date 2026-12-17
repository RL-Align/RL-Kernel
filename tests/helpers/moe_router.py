# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Independent oracles and tie fixtures shared by the MoE router tests."""

import math

import torch

NUM_EXPERTS, TOP_K = 256, 8


def oracle_ids(logits: torch.Tensor, top_k: int = TOP_K) -> torch.Tensor:
    """Independent selection: Python treats -0.0 == 0.0, so the lower ID wins."""
    rows = [sorted(range(len(r)), key=lambda e: (-r[e], e))[:top_k] for r in logits.tolist()]
    return torch.tensor(rows, dtype=torch.int64).reshape(-1, top_k)


def oracle_weights(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """FP64 softmax over the selected logits, equal to the contract in exact arithmetic."""
    out = []
    for row, sel in zip(logits.double().tolist(), ids.tolist()):
        top = max(row[e] for e in sel)
        exps = [math.exp(row[e] - top) for e in sel]
        total = math.fsum(exps)
        out.append([x / total for x in exps])
    return torch.tensor(out, dtype=torch.float64).reshape(ids.shape)


def planted_row(kind: str) -> torch.Tensor:
    """Distinct negative logits with one tie pattern planted above them."""
    row = -torch.arange(1.0, NUM_EXPERTS + 1)[torch.randperm(NUM_EXPERTS)]
    top7 = torch.tensor([10, 20, 30, 40, 50, 60, 70])
    if kind == "rank8_tie":  # experts 200 and 3 tie for the last slot
        row[top7] = torch.arange(10.0, 3.0, -1.0)
        row[200] = row[3] = 1.0
    elif kind == "five_way_tie":  # five experts tie across ranks 6-10
        row[torch.tensor([9, 8, 7, 6, 5])] = torch.arange(10.0, 5.0, -1.0)
        row[torch.tensor([250, 100, 11, 40, 12])] = 2.0
    elif kind == "tie_inside_top8":  # slots ordered by expert ID
        row[torch.tensor([90, 5, 61, 17, 200, 3, 44, 128])] = 7.0
    elif kind == "all_equal":
        row[:] = -3.25
    elif kind == "signed_zero":  # -0.0 (expert 5) and +0.0 (expert 200) tie for rank 8
        row[top7] = torch.arange(10.0, 3.0, -1.0)
        row[5], row[200] = -0.0, 0.0
    return row.unsqueeze(0)


EXPECTED_IDS = {
    "rank8_tie": [10, 20, 30, 40, 50, 60, 70, 3],
    "five_way_tie": [9, 8, 7, 6, 5, 11, 12, 40],
    "tie_inside_top8": [3, 5, 17, 44, 61, 90, 128, 200],
    "all_equal": list(range(8)),
    "signed_zero": [10, 20, 30, 40, 50, 60, 70, 5],
}
