# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""#1085: embedding backward must not materialize (num_unique, max_count, hidden).

Calls ``_deterministic_embedding_grad_weight`` directly (pure torch, no CUDA
kernel needed) and checks the optimized accumulation is bitwise identical to the
previous padded algorithm for a batch with one highly duplicated id.
"""

import pytest
import torch

from rl_engine.backends.cuda.embedding.embedding import _deterministic_embedding_grad_weight


def _padded_reference(ids, grad_rows, vocab, hidden):
    """Exact previous algorithm (3D padded tensor) to compare against."""
    order = torch.argsort(ids, stable=True)
    sorted_ids = ids.index_select(0, order)
    sorted_rows = grad_rows.index_select(0, order)
    unique_ids, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
    num_unique = int(unique_ids.numel())
    max_count = int(counts.max().item())
    starts = torch.cumsum(counts, dim=0) - counts
    slot = torch.arange(sorted_rows.size(0), device=sorted_rows.device)
    slot = slot - starts.repeat_interleave(counts)
    segment = torch.arange(num_unique, device=sorted_rows.device).repeat_interleave(counts)
    padded = torch.zeros(
        (num_unique, max_count, hidden), device=sorted_rows.device, dtype=sorted_rows.dtype
    )
    padded[segment, slot] = sorted_rows
    acc = padded[:, 0]
    for s in range(1, max_count):
        acc = acc + padded[:, s]
    out = torch.zeros((vocab, hidden), device=sorted_rows.device, dtype=sorted_rows.dtype)
    out[unique_ids] = acc
    return out


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_embedding_backward_matches_padded_reference(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    torch.manual_seed(0)
    vocab, hidden = 40, 6
    # Highly duplicated id 0 (the pathological pattern from the review) plus a
    # few single-occurrence ids so group counts vary.
    ids = torch.zeros(500, dtype=torch.long, device=device)
    ids[-10:] = torch.arange(1, 11, device=device)
    grad = torch.randn(ids.numel(), hidden, device=device, dtype=torch.bfloat16)

    got = _deterministic_embedding_grad_weight(
        ids, grad, weight_shape=(vocab, hidden), weight_dtype=torch.bfloat16
    )
    ref = _padded_reference(ids, grad, vocab, hidden)
    assert torch.equal(got, ref), "optimized backward diverged from the padded reference"
