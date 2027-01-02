# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""#1085, #1257: embedding backward must avoid (num_unique, max_count, hidden).

Calls ``_deterministic_embedding_grad_weight`` directly and checks that the
sorted-segment Triton/portable reduction stays well below the old 3D padded
allocation, accumulates in widened precision (FP32 for FP16/BF16/FP32 inputs;
FP64 for FP64 inputs) in ascending occurrence order, and preserves IEEE-754
``-0.0`` raw bits independently of ``max_count``.
"""

import pytest
import torch

from rl_engine.ops.autograd.embedding import _deterministic_embedding_grad_weight


def _padded_reference(ids, grad_rows, vocab, hidden):
    """Ascending-order widened left-fold reference with no synthetic +0.0 padding."""
    acc_dtype = torch.float64 if grad_rows.dtype == torch.float64 else torch.float32
    order = torch.argsort(ids, stable=True)
    sorted_ids = ids.index_select(0, order)
    sorted_rows = grad_rows.index_select(0, order)
    unique_ids, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
    starts = torch.cumsum(counts, dim=0) - counts
    out = torch.zeros((vocab, hidden), device=sorted_rows.device, dtype=grad_rows.dtype)
    for uid, start, count in zip(
        unique_ids.tolist(), starts.tolist(), counts.tolist(), strict=True
    ):
        acc = sorted_rows[start].to(acc_dtype)
        for offset in range(1, count):
            acc = acc + sorted_rows[start + offset].to(acc_dtype)
        out[uid] = acc.to(grad_rows.dtype)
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


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_embedding_backward_preserves_signed_zero(device, dtype):
    """#1303 initializes each unique segment from its first occurrence without
    synthetic ``+0.0`` padding slots, so a singleton ``-0.0`` group (count 1 <
    ``max_count``) preserves ``-0.0`` raw bits independently of ``max_count``.
    ``torch.equal`` treats ``-0.0 == 0.0``, so compare raw bits. Per-ID counts
    are ``[3, 2, 1]`` so multiple active groups run together."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    vocab, hidden = 4, 3
    ids = torch.tensor([0, 0, 0, 1, 1, 2], dtype=torch.long, device=device)
    grad = torch.randn(ids.numel(), hidden, device=device, dtype=dtype)
    grad[5] = -0.0  # singleton group (count 1 < max_count) preserves -0.0

    got = _deterministic_embedding_grad_weight(
        ids, grad, weight_shape=(vocab, hidden), weight_dtype=dtype
    )
    ref = _padded_reference(ids, grad, vocab, hidden)

    int_dtype = torch.int32 if dtype == torch.float32 else torch.int16
    assert torch.equal(
        got.view(int_dtype), ref.view(int_dtype)
    ), "raw-bit mismatch vs widened left-fold reference (signed-zero behavior changed)"
    assert torch.equal(got, ref)
    neg_zero_bits = torch.full((hidden,), -0.0, dtype=dtype, device=device).view(int_dtype)
    assert torch.equal(got[2].view(int_dtype), neg_zero_bits)
