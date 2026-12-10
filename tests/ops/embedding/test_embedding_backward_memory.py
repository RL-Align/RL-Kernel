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
    vocab, hidden = 8, 64
    # One highly duplicated id (the pathological pattern from the review) plus a
    # few single-occurrence ids so the group counts vary.
    ids = torch.zeros(1000, dtype=torch.long, device=device)
    ids[-7:] = torch.arange(1, 8, device=device)
    grad = torch.randn(ids.numel(), hidden, device=device, dtype=torch.bfloat16)

    def _run():
        return _deterministic_embedding_grad_weight(
            ids, grad, weight_shape=(vocab, hidden), weight_dtype=torch.bfloat16
        )

    if device == "cuda":
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        got = _run()  # observe allocations only around the optimized call
        torch.cuda.synchronize()
        peak_delta = torch.cuda.max_memory_allocated() - base
        # The old code materialized (num_unique, max_count, hidden); the optimized
        # call must stay well below that.
        max_count = int(torch.bincount(ids).max().item())
        num_unique = int(torch.unique(ids).numel())
        old_3d_bytes = num_unique * max_count * hidden * grad.element_size()
        assert peak_delta < old_3d_bytes, (
            f"optimized backward allocated {peak_delta} B; near the old "
            f"{old_3d_bytes} B (num_unique, max_count, hidden) tensor"
        )
    else:
        got = _run()

    ref = _padded_reference(ids, grad, vocab, hidden)
    assert torch.equal(got, ref), "optimized backward diverged from the padded reference"
