# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA tests for QW4-23 QSA top-512 block selection on the stable_topk kernel."""

from __future__ import annotations

import importlib

import pytest
import torch

from rl_engine.contracts.operators.qsa_block_select import QSABlockSelectContract
from rl_engine.ops.attention.qsa_block_select import (
    expand_qsa_selected_tokens,
    qsa_packed_causal_block_ranges,
    qsa_select_blocks,
    qsa_select_blocks_packed,
)


def _cuda_stable_topk_ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        ext = importlib.import_module("rl_engine._C")
    except ImportError:
        return False
    return hasattr(ext, "stable_topk_per_row_out")


pytestmark = [
    pytest.mark.ws1,
    pytest.mark.skipif(
        not _cuda_stable_topk_ready(),
        reason="CUDA rl_engine._C with stable_topk_per_row_out required",
    ),
]

QWEN4 = QSABlockSelectContract(block_topk=512, compress_ratio=4)


def _relu_scores(rows: int, width: int, seed: int) -> torch.Tensor:
    # Indexer scores are sums of relu(q . k), so exact-zero ties often straddle the cutoff.
    gen = torch.Generator().manual_seed(seed)
    return torch.relu(torch.randn(rows, width, generator=gen) - 1.5).cuda()


def test_packed_and_request_local_layouts_match_golden():
    # Lengths around the 512-block cutoff, with open blocks and an empty document.
    lengths = [2563, 7, 0, 4100, 2051, 1]
    cu_list = [0]
    for n in lengths:
        cu_list.append(cu_list[-1] + n)
    cu = torch.tensor(cu_list)
    ranges = qsa_packed_causal_block_ranges(cu, contract=QWEN4, device="cuda")
    scores = _relu_scores(cu_list[-1], ranges.total_blocks, seed=77)

    packed = qsa_select_blocks_packed(scores, ranges)
    assert torch.equal(packed, qsa_select_blocks_packed(scores, ranges, impl="golden"))

    column = 0
    for start, n in zip(cu_list[:-1], lengths, strict=True):
        local_scores = scores[start : start + n, column : column + n // 4]
        positions = torch.arange(n, dtype=torch.int32, device="cuda")
        local = qsa_select_blocks(local_scores, positions, contract=QWEN4)
        assert torch.equal(local, packed[start : start + n])
        column += n // 4

    lo, hi = 2200, 6000
    shard = qsa_packed_causal_block_ranges(
        cu, contract=QWEN4, query_start=lo, query_end=hi, device="cuda"
    )
    assert torch.equal(qsa_select_blocks_packed(scores[lo:hi], shard), packed[lo:hi])


def test_expansion_at_the_qwen4_budget_with_open_blocks():
    # Documents of 9 tokens (2 blocks + 1), 2563 (640 blocks + 3) and 3 (no complete block).
    cu = torch.tensor([0, 9, 2572, 2575])
    q0 = 2048
    ranges = qsa_packed_causal_block_ranges(cu, contract=QWEN4, query_start=q0, device="cuda")
    blocks = qsa_select_blocks_packed(_relu_scores(2575 - q0, ranges.total_blocks, 91), ranges)
    tokens = expand_qsa_selected_tokens(
        blocks, ranges.query_positions, contract=QWEN4, seq_starts=ranges.seq_starts
    )
    assert tokens.shape == (2575 - q0, 2051)

    # Last query of document 1 (local position 2562): 512 blocks, then tokens 2569-2571.
    last = tokens[2571 - q0]
    assert last[2048:].tolist() == [2569, 2570, 2571]
    selected = last[last >= 0]
    assert selected.numel() == 2051 and selected.unique().numel() == 2051
    assert int(selected.min()) >= 9 and int(selected.max()) == 2571
    # Document 2 has no complete block: its queries see only their own earlier tokens.
    assert tokens[2574 - q0, :4].tolist() == [2572, 2573, 2574, -1]


def test_selection_can_be_captured_in_a_cuda_graph():
    rows, width = 16, 2048
    scores = _relu_scores(rows, width, seed=123)
    positions = torch.tensor(
        [-1, 0, 2, 3, 2046, 2047, 2050, 2051, 4095, 4999, 6000, 7001, 8188, 8189, 8190, 8191],
        dtype=torch.int32,
        device="cuda",
    )
    out = torch.empty((rows, QWEN4.block_topk), dtype=torch.int32, device="cuda")

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        qsa_select_blocks(scores, positions, contract=QWEN4, out=out, max_position=8191)
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        qsa_select_blocks(scores, positions, contract=QWEN4, out=out, max_position=8191)

    # Capturing without max_position or check_width=False fails fast instead of syncing.
    bad_graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="graph capture"):
        with torch.cuda.graph(bad_graph):
            qsa_select_blocks(scores, positions, contract=QWEN4, out=out)

    # Replay must read both static inputs, not the values seen at capture.
    scores.copy_(_relu_scores(rows, width, seed=456))
    positions.copy_(positions.flip(0))
    graph.replay()
    torch.cuda.synchronize()
    expected = qsa_select_blocks(scores, positions, contract=QWEN4, impl="golden")
    assert torch.equal(out, expected)
    assert bool((out[-1] == -1).all())  # the padding row, now last


def test_request_local_undersized_width_fails_closed_on_cuda():
    scores = _relu_scores(2, 2, seed=7)
    positions = torch.tensor([7, 15], dtype=torch.int32, device="cuda")
    # Default path checks CUDA query_positions and fails closed instead of silently clamping.
    with pytest.raises(ValueError, match="does not cover"):
        qsa_select_blocks(scores, positions, contract=QWEN4)
    # Host max_position catches an undersized score table without a device sync.
    with pytest.raises(ValueError, match="does not cover"):
        qsa_select_blocks(
            scores,
            torch.tensor([3, 7], dtype=torch.int32, device="cuda"),
            contract=QWEN4,
            max_position=15,
        )
    # Explicit check_width=True still catches an out-of-range row even if max_position fits.
    with pytest.raises(ValueError, match="does not cover"):
        qsa_select_blocks(scores, positions, contract=QWEN4, max_position=7, check_width=True)


def test_signed_zero_straddling_top512_cutoff_on_cuda():
    total_blocks = 520
    pos = total_blocks * QWEN4.compress_ratio - 1  # 2079 -> sees all 520 complete blocks
    scores = torch.empty((2, total_blocks), dtype=torch.float32, device="cuda")
    # Row 0: 500 positive (0..499), 12 +0.0 (500..511), 8 -0.0 (512..519).
    scores[0, :500] = 1.0
    scores[0, 500:512] = 0.0
    scores[0, 512:] = -0.0
    # Row 1: 500 positive (0..499), 6 +0.0 (500..505), 14 -0.0 (506..519).
    scores[1, :500] = 1.0
    scores[1, 500:506] = 0.0
    scores[1, 506:] = -0.0

    expected_row0 = list(range(499, -1, -1)) + list(range(511, 499, -1))
    expected_row1 = list(range(499, -1, -1)) + list(range(505, 499, -1)) + list(range(519, 513, -1))
    positions = torch.tensor([pos, pos], dtype=torch.int32, device="cuda")

    local = qsa_select_blocks(scores, positions, contract=QWEN4)
    assert torch.equal(local, qsa_select_blocks(scores, positions, contract=QWEN4, impl="golden"))
    assert local[0].tolist() == expected_row0
    assert local[1].tolist() == expected_row1

    doc_len = total_blocks * QWEN4.compress_ratio
    cu = torch.tensor([0, doc_len, 2 * doc_len], dtype=torch.int32)
    shard0 = qsa_packed_causal_block_ranges(
        cu, contract=QWEN4, query_start=doc_len - 1, query_end=doc_len, device="cuda"
    )
    shard1 = qsa_packed_causal_block_ranges(
        cu, contract=QWEN4, query_start=2 * doc_len - 1, query_end=2 * doc_len, device="cuda"
    )
    pad_hi = torch.full((1, total_blocks), 9.0, dtype=torch.float32, device="cuda")
    packed0 = qsa_select_blocks_packed(torch.cat([scores[0:1], pad_hi], dim=1), shard0)
    packed1 = qsa_select_blocks_packed(torch.cat([pad_hi, scores[1:2]], dim=1), shard1)
    assert packed0[0].tolist() == expected_row0
    assert packed1[0].tolist() == expected_row1


def test_empty_batch_and_documents_without_complete_blocks():
    no_rows = torch.empty((0,), dtype=torch.int32, device="cuda")
    empty = qsa_select_blocks(torch.empty((0, 16), device="cuda"), no_rows, contract=QWEN4)
    assert empty.shape == (0, QWEN4.block_topk)

    short = qsa_packed_causal_block_ranges(torch.tensor([0, 3]), contract=QWEN4, device="cuda")
    blocks = qsa_select_blocks_packed(torch.empty((3, 0), device="cuda"), short)
    assert blocks.shape == (3, QWEN4.block_topk) and bool((blocks == -1).all())
