# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for QW4-23 QSA block selection and token expansion (PyTorch golden path)."""

from __future__ import annotations

import random

import pytest
import torch

from rl_engine.contracts.operators.qsa_block_select import (
    QSABlockSelectContract,
    qwen4_qsa_block_select_contract,
)
from rl_engine.ops.attention.qsa_block_select import (
    expand_qsa_selected_tokens,
    qsa_packed_causal_block_ranges,
    qsa_select_blocks,
    qsa_select_blocks_packed,
)

pytestmark = [pytest.mark.unit]

INT32_MAX = torch.iinfo(torch.int32).max

# QSA fields of the Qwen/Qwen4-35B-A3B config.json (checked 2026-12-04).
QWEN4_HF_CONFIG = {
    "model_type": "qwen4_moe",
    "text_config": {
        "model_type": "qwen4_moe_text",
        "num_hidden_layers": 40,
        "head_dim": 256,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
    },
}

SMALL = QSABlockSelectContract(block_topk=4, compress_ratio=4)


def _i32(*values: int) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32)


def _relu_scores(rows: int, width: int, seed: int) -> torch.Tensor:
    # Indexer scores are sums of relu(q . k): mostly exact zeros, so ties are common.
    gen = torch.Generator().manual_seed(seed)
    return torch.relu(torch.randn(rows, width, generator=gen) - 1.0)


def _oracle_blocks(row: list[float], first: int, count: int, top_k: int) -> list[int]:
    """Top ``top_k`` of columns ``[first, first + count)``: higher score, then larger ID."""
    ids = sorted(range(count), key=lambda b: (-row[first + b], -b))[:top_k]
    return ids + [-1] * (top_k - len(ids))


def _vllm_qsa_selected_tokens_oracle(
    block_ids: torch.Tensor,
    query_positions: torch.Tensor,
    *,
    block_topk: int,
    compress_ratio: int,
    seq_starts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Loop transcription of vLLM ``qsa_selected_tokens`` (vllm-project/vllm#71659, 90d317c0)."""
    width = block_topk * compress_ratio + compress_ratio - 1
    out = torch.full((block_ids.shape[0], width), -1, dtype=torch.int32)
    for r in range(block_ids.shape[0]):
        seq_len = max(int(query_positions[r]) + 1, 0)
        visible = seq_len // compress_ratio
        expanded_count = min(visible, block_topk) * compress_ratio
        tail_start = visible * compress_ratio
        tail_count = seq_len - tail_start
        base = 0 if seq_starts is None else int(seq_starts[r])
        for c in range(width):
            if c < expanded_count:
                block = int(block_ids[r, c // compress_ratio])
                if block >= 0:
                    out[r, c] = base + block * compress_ratio + c % compress_ratio
            elif c - expanded_count < tail_count:
                out[r, c] = base + tail_start + c - expanded_count
    return out


def _flat_tokens_oracle(
    block_ids: torch.Tensor, query_positions: torch.Tensor, seq_starts: torch.Tensor
) -> torch.Tensor:
    """For SMALL: each selected block's 4 tokens in order, then the open block's tokens."""
    rows = []
    for blocks, pos, start in zip(
        block_ids.tolist(), query_positions.tolist(), seq_starts.tolist(), strict=True
    ):
        tokens = [4 * b + i for b in blocks if b >= 0 for i in range(4)]
        tokens += range(pos + 1 - (pos + 1) % 4, pos + 1)
        tokens = [start + t for t in tokens]
        rows.append(tokens + [-1] * (SMALL.selection_width - len(tokens)))
    return torch.tensor(rows, dtype=torch.int32)


def test_qwen4_contract_from_pinned_config():
    contract = qwen4_qsa_block_select_contract(QWEN4_HF_CONFIG)
    assert contract == qwen4_qsa_block_select_contract(QWEN4_HF_CONFIG["text_config"])
    assert (contract.block_topk, contract.compress_ratio) == (512, 4)
    assert contract.selection_width == 2051  # vLLM qsa_selection_width(512, 4)


def test_invalid_inputs_fail_closed():
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="block_topk"):
            QSABlockSelectContract(block_topk=bad, compress_ratio=4)  # type: ignore[arg-type]
    for bad in (0, -4, False, 2.0):
        with pytest.raises(ValueError, match="compress_ratio"):
            QSABlockSelectContract(block_topk=4, compress_ratio=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="multiple"):
        qwen4_qsa_block_select_contract({"indexer_budget": 2050, "indexer_compress_ratio": 4})
    with pytest.raises(ValueError, match="missing"):
        qwen4_qsa_block_select_contract({"indexer_budget": 2048})
    for bad_config in (None, ["indexer_budget", "indexer_compress_ratio"]):
        with pytest.raises(ValueError, match="^Qwen4 config must be a mapping"):
            qwen4_qsa_block_select_contract(bad_config)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="^Qwen4 text_config must be a mapping"):
            qwen4_qsa_block_select_contract({"text_config": bad_config})
    too_wide = QSABlockSelectContract(block_topk=2049, compress_ratio=4)
    with pytest.raises(ValueError, match="top_k"):
        qsa_select_blocks(torch.zeros(1, 4), _i32(15), contract=too_wide, impl="golden")

    for bad_cu in (
        torch.tensor([0, 8, 4]),
        torch.tensor([1, 8]),
        torch.tensor([0, INT32_MAX + 1]),
        torch.tensor([], dtype=torch.int32),
        torch.tensor([0.0, 8.0]),
        [0, 8],
    ):
        with pytest.raises(ValueError, match="cu_seqlens"):
            qsa_packed_causal_block_ranges(bad_cu, contract=SMALL)  # type: ignore[arg-type]
    cu = torch.tensor([0, 9])
    with pytest.raises(ValueError, match="query range"):
        qsa_packed_causal_block_ranges(cu, contract=SMALL, query_start=5, query_end=10)

    ranges = qsa_packed_causal_block_ranges(cu, contract=SMALL)  # 9 queries, 2 blocks
    for bad_shape in ((9, 1), (8, 2)):
        with pytest.raises(ValueError, match="does not cover"):
            qsa_select_blocks_packed(torch.zeros(bad_shape), ranges, impl="golden")
    with pytest.raises(ValueError, match="impl"):
        qsa_select_blocks_packed(torch.zeros(9, 2), ranges, impl="triton")

    # Position 15 sees 4 blocks but the scores have 2 columns: pre-dispatch width checks fail
    # closed on CPU for both impls (before touching the CUDA extension for impl="cuda").
    for impl in ("golden", "cuda"):
        with pytest.raises(ValueError, match="does not cover"):
            qsa_select_blocks(torch.zeros(1, 2), _i32(15), contract=SMALL, impl=impl)
        with pytest.raises(ValueError, match="does not cover"):
            qsa_select_blocks(
                torch.zeros(1, 2), _i32(7), contract=SMALL, impl=impl, max_position=15
            )
    # Explicit check_width=True still inspects query_positions even with a fitting max_position.
    with pytest.raises(ValueError, match="does not cover"):
        qsa_select_blocks(
            torch.zeros(1, 2),
            _i32(15),
            contract=SMALL,
            impl="golden",
            max_position=7,
            check_width=True,
        )
    # Opting out of row inspection skips qsa_select_blocks' check; golden still checks row ranges.
    with pytest.raises(ValueError, match="row ranges"):
        qsa_select_blocks(
            torch.zeros(1, 2), _i32(15), contract=SMALL, impl="golden", check_width=False
        )
    # Even with check_width=False, an undersized host max_position still fails closed.
    with pytest.raises(ValueError, match="does not cover"):
        qsa_select_blocks(
            torch.zeros(1, 2),
            _i32(7),
            contract=SMALL,
            impl="cuda",
            max_position=15,
            check_width=False,
        )
    for bad_max_pos in (-2, True, 3.5):
        with pytest.raises(ValueError, match="max_position"):
            qsa_select_blocks(
                torch.zeros(1, 4),
                _i32(7),
                contract=SMALL,
                impl="golden",
                max_position=bad_max_pos,  # type: ignore[arg-type]
            )
    for bad_flag in (1, "defer"):
        with pytest.raises(ValueError, match="check_width"):
            qsa_select_blocks(
                torch.zeros(1, 4),
                _i32(7),
                contract=SMALL,
                impl="golden",
                check_width=bad_flag,  # type: ignore[arg-type]
            )
    # max_position=-1 (all padding) is valid even with W=0.
    pad_out = qsa_select_blocks(
        torch.empty(1, 0), _i32(-1), contract=SMALL, impl="golden", max_position=-1
    )
    assert pad_out.tolist() == [[-1, -1, -1, -1]]
    with pytest.raises(ValueError, match="out must be int32"):
        qsa_select_blocks(
            torch.zeros(1, 4),
            _i32(15),
            contract=SMALL,
            impl="golden",
            out=torch.empty(1, 4, dtype=torch.int64),
        )
    # A [1] position tensor must not broadcast over two rows.
    with pytest.raises(ValueError, match="query_positions"):
        qsa_select_blocks(torch.zeros(2, 2), _i32(3), contract=SMALL, impl="golden")
    with pytest.raises(ValueError, match="query_positions"):
        expand_qsa_selected_tokens(torch.zeros(2, 4, dtype=torch.int32), _i32(3), contract=SMALL)
    with pytest.raises(ValueError, match="block_ids"):
        expand_qsa_selected_tokens(torch.zeros(1, 3, dtype=torch.int32), _i32(3), contract=SMALL)


def test_packed_causal_block_ranges_and_tie_rule():
    # Documents of 9 (2 blocks + 1 tail token), 0 and 16 (4 blocks) tokens.
    cu = torch.tensor([0, 9, 9, 25], dtype=torch.int32)
    ranges = qsa_packed_causal_block_ranges(cu, contract=SMALL)
    assert ranges.total_blocks == 6
    assert ranges.row_starts.tolist() == [0] * 9 + [2] * 16
    doc2_ends = [2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6]
    assert ranges.row_ends.tolist() == [0, 0, 0, 1, 1, 1, 1, 2, 2] + doc2_ends
    assert ranges.query_positions.tolist() == list(range(9)) + list(range(16))
    assert ranges.seq_starts.tolist() == [0] * 9 + [9] * 16

    # All-zero scores tie everywhere: the larger block ID wins.
    blocks = qsa_select_blocks_packed(torch.zeros(25, 6), ranges, impl="golden")
    assert blocks[2].tolist() == [-1, -1, -1, -1]
    assert blocks[3].tolist() == [0, -1, -1, -1]
    assert blocks[8].tolist() == [1, 0, -1, -1]
    assert blocks[9].tolist() == [-1, -1, -1, -1]
    assert blocks[24].tolist() == [3, 2, 1, 0]


def test_random_packed_and_request_local_selection_match_oracle():
    rng = random.Random(923)
    for trial in range(20):
        lengths = [
            rng.choice([0, 1, 3, 4, 5, rng.randint(6, 40)]) for _ in range(rng.randint(1, 5))
        ]
        cu_list = [0]
        for n in lengths:
            cu_list.append(cu_list[-1] + n)
        cu = torch.tensor(cu_list)
        ranges = qsa_packed_causal_block_ranges(cu, contract=SMALL)
        # Extra columns past the last document must never be selected.
        scores = _relu_scores(cu_list[-1], ranges.total_blocks + rng.randint(0, 3), seed=trial)
        packed = qsa_select_blocks_packed(scores, ranges, impl="golden")

        # Oracle from the lengths alone: document d owns the next n_d // 4 columns.
        expected, column = [], 0
        for start, n in zip(cu_list[:-1], lengths, strict=True):
            for p in range(n):
                row = scores[start + p].tolist()
                expected.append(_oracle_blocks(row, column, (p + 1) // 4, SMALL.block_topk))
            column += n // 4
        assert packed.tolist() == expected

        lo = rng.randint(0, cu_list[-1])
        hi = rng.randint(lo, cu_list[-1])
        shard = qsa_packed_causal_block_ranges(cu, contract=SMALL, query_start=lo, query_end=hi)
        assert torch.equal(
            qsa_select_blocks_packed(scores[lo:hi], shard, impl="golden"), packed[lo:hi]
        )

        # Request-local layout: each document's columns on their own, written into one buffer.
        buffer = torch.full_like(packed, 99)
        column = 0
        for start, n in zip(cu_list[:-1], lengths, strict=True):
            qsa_select_blocks(
                scores[start : start + n, column : column + n // 4],
                torch.arange(n),
                contract=SMALL,
                impl="golden",
                out=buffer[start : start + n],
            )
            column += n // 4
        assert torch.equal(buffer, packed)


def test_expansion_matches_vllm_and_an_independent_oracle():
    # Documents of 9 (2 blocks + 1 tail token) and 22 (5 blocks + 2 tail tokens) tokens.
    cu = torch.tensor([0, 9, 31], dtype=torch.int32)
    ranges = qsa_packed_causal_block_ranges(cu, contract=SMALL)
    scores = _relu_scores(31, ranges.total_blocks, seed=38)
    blocks = qsa_select_blocks_packed(scores, ranges, impl="golden")
    positions, starts = ranges.query_positions, ranges.seq_starts
    local = expand_qsa_selected_tokens(blocks, positions, contract=SMALL)
    tokens = expand_qsa_selected_tokens(blocks, positions, contract=SMALL, seq_starts=starts)
    vllm = _vllm_qsa_selected_tokens_oracle
    assert torch.equal(local, vllm(blocks, positions, block_topk=4, compress_ratio=4))
    assert torch.equal(
        tokens, vllm(blocks, positions, block_topk=4, compress_ratio=4, seq_starts=starts)
    )
    assert torch.equal(tokens, _flat_tokens_oracle(blocks, positions, starts))
    # The last query sees 5 blocks: 4 of them (16 tokens), then its open block 29, 30.
    assert tokens[30, 16:].tolist() == [29, 30, -1]

    # Expansion preserves any caller-supplied block order (not only best-first).
    scrambled = torch.tensor([[0, 3, 1, 2]], dtype=torch.int32)
    expanded_scrambled = expand_qsa_selected_tokens(scrambled, _i32(18), contract=SMALL)
    assert expanded_scrambled[0].tolist() == [
        0,
        1,
        2,
        3,
        12,
        13,
        14,
        15,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        16,
        17,
        18,
    ]

    # A padding row selects nothing, even with a nonzero seq_start.
    padding = expand_qsa_selected_tokens(
        torch.full((1, 4), -1, dtype=torch.int32), _i32(-1), contract=SMALL, seq_starts=_i32(100)
    )
    assert bool((padding == -1).all())
    # compress_ratio 1 has no open block, so tokens equal block IDs.
    unit = QSABlockSelectContract(block_topk=4, compress_ratio=1)
    unit_blocks = torch.tensor([[0, -1, -1, -1], [5, 3, 2, 1]], dtype=torch.int32)
    assert torch.equal(
        expand_qsa_selected_tokens(unit_blocks, _i32(0, 5), contract=unit), unit_blocks
    )


def test_expansion_never_returns_future_or_wrapped_tokens():
    # The query at position 7 sees blocks 0 and 1.
    blocks = torch.tensor([[1, 0, -1, -1]], dtype=torch.int32)
    start = INT32_MAX - 8  # the document ends exactly at INT32_MAX
    kept = expand_qsa_selected_tokens(
        blocks, _i32(7), contract=SMALL, seq_starts=torch.tensor([start])
    )
    assert kept[0, :8].tolist() == [start + 4 + i for i in range(4)] + [start + i for i in range(4)]
    # A document that would run past INT32_MAX, or a negative start, selects nothing.
    for bad_start in (INT32_MAX - 5, -2):
        dropped = expand_qsa_selected_tokens(
            blocks, _i32(7), contract=SMALL, seq_starts=torch.tensor([bad_start])
        )
        assert bool((dropped == -1).all())
    # Block 5 is in the future of position 9 (2 visible blocks): no token of it leaks in.
    future = expand_qsa_selected_tokens(
        torch.tensor([[5, 1, -1, -1]], dtype=torch.int32), _i32(9), contract=SMALL
    )
    assert future[0, :11].tolist() == [-1, -1, -1, -1, 4, 5, 6, 7, 8, 9, -1]


def test_short_documents_and_empty_query_slice():
    cu = torch.tensor([0, 3, 5])  # no complete block in either document
    ranges = qsa_packed_causal_block_ranges(cu, contract=SMALL)
    assert ranges.total_blocks == 0
    blocks = qsa_select_blocks_packed(torch.empty(5, 0), ranges, impl="golden")
    assert blocks.shape == (5, 4) and bool((blocks == -1).all())

    empty = qsa_packed_causal_block_ranges(cu, contract=SMALL, query_start=2, query_end=2)
    assert empty.row_starts.shape == (0,)
    assert qsa_select_blocks_packed(torch.empty(0, 0), empty, impl="golden").shape == (0, 4)


def test_signed_zero_straddling_top512_cutoff():
    # Negative-weight sums of relu terms can produce -0.0. Under stable_topk's
    # ordered_bits total order, +0.0 (0x80000000) ranks strictly above -0.0
    # (0x7FFFFFFF) even when -0.0 sits at larger block IDs.
    qwen4 = QSABlockSelectContract(block_topk=512, compress_ratio=4)
    total_blocks = 520
    pos = total_blocks * qwen4.compress_ratio - 1  # 2079 -> sees all 520 complete blocks

    scores = torch.empty((2, total_blocks), dtype=torch.float32)
    # Row 0: 500 positive blocks (0..499), 12 +0.0 blocks (500..511), 8 -0.0 blocks (512..519).
    # Treating -0.0 == +0.0 would pick higher-ID -0.0 blocks 519..512 over 511..500.
    scores[0, :500] = 1.0
    scores[0, 500:512] = 0.0
    scores[0, 512:] = -0.0

    # Row 1: 500 positive blocks (0..499), 6 +0.0 blocks (500..505), 14 -0.0 blocks (506..519).
    # Cutoff splits inside -0.0: all 6 +0.0 win first, then the 6 largest-ID -0.0 (519..514).
    scores[1, :500] = 1.0
    scores[1, 500:506] = 0.0
    scores[1, 506:] = -0.0

    expected_row0 = list(range(499, -1, -1)) + list(range(511, 499, -1))
    expected_row1 = list(range(499, -1, -1)) + list(range(505, 499, -1)) + list(range(519, 513, -1))

    local = qsa_select_blocks(scores, _i32(pos, pos), contract=qwen4, impl="golden")
    assert local[0].tolist() == expected_row0
    assert local[1].tolist() == expected_row1

    # Packed path over two 2080-token documents yields the same document-local block IDs.
    doc_len = total_blocks * qwen4.compress_ratio
    cu = torch.tensor([0, doc_len, 2 * doc_len], dtype=torch.int32)
    shard0 = qsa_packed_causal_block_ranges(
        cu, contract=qwen4, query_start=doc_len - 1, query_end=doc_len
    )
    shard1 = qsa_packed_causal_block_ranges(
        cu, contract=qwen4, query_start=2 * doc_len - 1, query_end=2 * doc_len
    )
    packed_scores0 = torch.cat([scores[0:1], torch.full((1, total_blocks), 9.0)], dim=1)
    packed_scores1 = torch.cat([torch.full((1, total_blocks), 9.0), scores[1:2]], dim=1)
    assert qsa_select_blocks_packed(packed_scores0, shard0, impl="golden")[0].tolist() == (
        expected_row0
    )
    assert qsa_select_blocks_packed(packed_scores1, shard1, impl="golden")[0].tolist() == (
        expected_row1
    )
