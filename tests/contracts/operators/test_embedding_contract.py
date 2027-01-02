# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Vocabulary ownership for tensor-parallel embedding tables."""

from dataclasses import replace

import pytest

from rl_engine.contracts.operators.embedding import (
    EmbeddingContractError,
    EmbeddingShardingSpec,
    VocabShardBounds,
)


@pytest.fixture
def sharding() -> EmbeddingShardingSpec:
    """Rank 0 stores three rows. Rank 1 stores four real rows and one padding row."""
    return EmbeddingShardingSpec(
        vocab_shard_bounds=(VocabShardBounds(start=0, end=3), VocabShardBounds(start=3, end=8)),
        real_vocab_size=7,
        padded_vocab_size=8,
    )


def test_uneven_shards_share_one_partition(sharding):
    first = sharding.shard_for_rank(0)
    second = sharding.shard_for_rank(1)
    assert first == VocabShardBounds(start=0, end=3)
    assert first.size == 3
    assert second == VocabShardBounds(start=3, end=8)
    assert second.size == 5
    # The last row is allocated on rank 1 but cannot be addressed by an active id.
    assert sharding.real_vocab_size == 7
    assert sharding.padded_vocab_size == 8


def test_to_dict_preserves_shards_in_tp_rank_order(sharding):
    assert sharding.to_dict() == {
        "real_vocab_size": 7,
        "padded_vocab_size": 8,
        "vocab_shard_bounds": [
            {"start": 0, "end": 3},
            {"start": 3, "end": 8},
        ],
    }


def test_cross_rank_fingerprint_is_stable_for_uneven_shards(sharding):
    """Pin the digest so a serialization change across revisions is visible."""
    expected = "6227bff5775bca79b9cf132b5619cf287643008f815b73126ab759e7b6bfc9d9"
    assert sharding.cross_rank_fingerprint() == expected


def test_cross_rank_fingerprint_detects_partition_changes(sharding):
    """Each layout is valid locally, but the ranks must agree on the entire partition."""
    moved_boundary = replace(
        sharding,
        vocab_shard_bounds=(VocabShardBounds(start=0, end=4), VocabShardBounds(start=4, end=8)),
    )
    more_padding = replace(
        sharding,
        padded_vocab_size=9,
        vocab_shard_bounds=(VocabShardBounds(start=0, end=3), VocabShardBounds(start=3, end=9)),
    )
    fewer_tokens = replace(sharding, real_vocab_size=6)

    fingerprint = sharding.cross_rank_fingerprint()
    assert moved_boundary.cross_rank_fingerprint() != fingerprint
    assert more_padding.cross_rank_fingerprint() != fingerprint
    assert fewer_tokens.cross_rank_fingerprint() != fingerprint


@pytest.mark.parametrize("tp_rank", [-1, 2, False, 1.0])
def test_shard_for_rank_rejects_invalid_index(sharding, tp_rank):
    with pytest.raises(EmbeddingContractError) as error:
        sharding.shard_for_rank(tp_rank)
    assert f"tp_rank={tp_rank!r}" in str(error.value)


def test_shard_bounds_reject_mutable_list(sharding):
    with pytest.raises(EmbeddingContractError, match="tuple of VocabShardBounds, got list"):
        replace(sharding, vocab_shard_bounds=list(sharding.vocab_shard_bounds))


@pytest.mark.parametrize(
    ("start", "end"),
    [(-1, 4), (4, 4), (5, 4), (False, 4), (0, 4.0)],
)
def test_invalid_single_shard(start, end):
    with pytest.raises(EmbeddingContractError, match="start|end"):
        VocabShardBounds(start=start, end=end)


@pytest.mark.parametrize(
    ("overrides", "expected_details"),
    [
        ({"real_vocab_size": 0}, "real_vocab_size=0, padded_vocab_size=8"),
        ({"real_vocab_size": 9}, "real_vocab_size=9, padded_vocab_size=8"),
        ({"padded_vocab_size": 8.0}, "padded_vocab_size=8.0"),
        ({"padded_vocab_size": 10}, "[0, 8) with padded_vocab_size=10"),
    ],
)
def test_invalid_embedding_metadata_reports_values(sharding, overrides, expected_details):
    with pytest.raises(EmbeddingContractError) as error:
        replace(sharding, **overrides)
    assert expected_details in str(error.value)


@pytest.mark.parametrize(
    "bounds",
    [
        (),  # no shards
        (VocabShardBounds(start=1, end=4), VocabShardBounds(start=4, end=8)),  # missing row 0
        (VocabShardBounds(start=0, end=5), VocabShardBounds(start=4, end=8)),  # overlap
        (VocabShardBounds(start=0, end=3), VocabShardBounds(start=4, end=8)),  # gap
        (VocabShardBounds(start=0, end=4), VocabShardBounds(start=4, end=7)),  # missing padding
        (VocabShardBounds(start=0, end=4), VocabShardBounds(start=4, end=9)),  # past the table
        (VocabShardBounds(start=0, end=4), (4, 8)),  # anonymous bounds
        (VocabShardBounds(start=0, end=4), (4, 8, 9)),  # malformed bounds
        {VocabShardBounds(start=0, end=4), VocabShardBounds(start=4, end=8)},  # unordered ranks
        None,
    ],
)
def test_invalid_embedding_partitions(sharding, bounds):
    with pytest.raises(EmbeddingContractError, match="vocab_shard_bounds"):
        replace(sharding, vocab_shard_bounds=bounds)
