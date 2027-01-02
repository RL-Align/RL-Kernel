# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Vocabulary sharding for tensor-parallel embedding lookup."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


class EmbeddingContractError(ValueError):
    """Raised when an embedding table has an invalid shard layout."""


def _require_int(name: str, value: int) -> None:
    """Reject booleans explicitly because Python treats True and False as integers."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise EmbeddingContractError(f"{name} must be an integer, got {name}={value!r}")


@dataclass(frozen=True, slots=True, kw_only=True)
class VocabShardBounds:
    """Global rows stored by one TP rank, including any padding in its shard."""

    start: int
    """First global row, inclusive. For `[4, 8)`, local row 0 holds global row 4."""

    end: int
    """First global row past the shard. For `[4, 8)`, row 7 is the last stored row."""

    def __post_init__(self) -> None:
        """Require a nonempty range of nonnegative row indices."""
        _require_int("start", self.start)
        _require_int("end", self.end)
        if self.start < 0 or self.end <= self.start:
            raise EmbeddingContractError(
                f"expected 0 <= start < end, got start={self.start}, end={self.end}"
            )

    @property
    def size(self) -> int:
        """Rows in this shard, including padding. The range `[4, 8)` has 4 rows."""
        return self.end - self.start


@dataclass(frozen=True)
class EmbeddingShardingSpec:
    """Describe the partition of the embedding table shared by all TP ranks.

    The caller supplies the same spec on every rank. The operator obtains
    the rank within the TP group and selects its range with `shard_for_rank`.

    For example, rank 1 stores global rows 4 through 7. Its local row 2
    holds token 6, and its last row is padding.

    >>> sharding = EmbeddingShardingSpec(
    ...     vocab_shard_bounds=(
    ...         VocabShardBounds(start=0, end=4),
    ...         VocabShardBounds(start=4, end=8),
    ...     ),
    ...     real_vocab_size=7,
    ...     padded_vocab_size=8,
    ... )
    >>> shard = sharding.shard_for_rank(1)
    >>> shard.size
    4
    >>> 6 - shard.start
    2
    """

    vocab_shard_bounds: tuple[VocabShardBounds, ...]
    """An immutable tuple of global row ranges, one per TP rank in rank order.

    For the partition `[0, 4)`, `[4, 8)`, every rank receives both ranges.
    The operator checks that the number of ranges matches the TP group size.
    """

    real_vocab_size: int
    """Number of usable token IDs. A value of 7 allows active IDs 0 through 6."""

    padded_vocab_size: int
    """Total rows across all ranks. With 8 rows and 7 real IDs, row 7 is padding."""

    def __post_init__(self) -> None:
        """Validate the partition independently of the process group.

        The intervals must cover `[0, padded_vocab_size)` without gaps or
        overlaps. The bytewise TP sum relies on exactly one owner per active ID.
        A gap would return zeros and an overlap would add two rows' bytes.
        """
        _require_int("real_vocab_size", self.real_vocab_size)
        _require_int("padded_vocab_size", self.padded_vocab_size)
        if not 0 < self.real_vocab_size <= self.padded_vocab_size:
            raise EmbeddingContractError(
                "expected 0 < real_vocab_size <= padded_vocab_size, "
                f"got real_vocab_size={self.real_vocab_size}, "
                f"padded_vocab_size={self.padded_vocab_size}"
            )

        bounds = self.vocab_shard_bounds
        if not isinstance(bounds, tuple):
            raise EmbeddingContractError(
                "vocab_shard_bounds must be a tuple of VocabShardBounds, "
                f"got {type(bounds).__name__}"
            )
        if not bounds:
            raise EmbeddingContractError("vocab_shard_bounds must be nonempty, got ()")

        expected_start = 0
        for rank, shard in enumerate(bounds):
            if not isinstance(shard, VocabShardBounds):
                raise EmbeddingContractError(
                    f"vocab_shard_bounds[{rank}] must be a VocabShardBounds, got {shard!r}"
                )
            if shard.start != expected_start:
                raise EmbeddingContractError(
                    f"vocab_shard_bounds[{rank}] must start at {expected_start}, got {shard.start}"
                )
            expected_start = shard.end
        if expected_start != self.padded_vocab_size:
            raise EmbeddingContractError(
                "vocab_shard_bounds must cover [0, padded_vocab_size), "
                f"got [0, {expected_start}) with padded_vocab_size={self.padded_vocab_size}"
            )

    def shard_for_rank(self, tp_rank: int) -> VocabShardBounds:
        """Return the global row range for a zero-based rank within the TP group.

        Reject negative ranks before Python can index from the end of the tuple.
        """
        _require_int("tp_rank", tp_rank)
        num_shards = len(self.vocab_shard_bounds)
        if not 0 <= tp_rank < num_shards:
            raise EmbeddingContractError(
                f"expected 0 <= tp_rank < {num_shards}, got tp_rank={tp_rank}"
            )
        return self.vocab_shard_bounds[tp_rank]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary with shard bounds in TP rank order."""
        return {
            "real_vocab_size": self.real_vocab_size,
            "padded_vocab_size": self.padded_vocab_size,
            "vocab_shard_bounds": [
                {"start": shard.start, "end": shard.end} for shard in self.vocab_shard_bounds
            ],
        }

    def cross_rank_fingerprint(self) -> str:
        """Return a SHA-256 hex digest of the vocabulary partition shared by all TP ranks.

        Each rank includes both vocabulary sizes and every shard in TP rank order.
        Callers can compare the digests during setup, even when local shard sizes
        differ. This method runs locally and performs no collective communication.
        """
        payload = self.to_dict()
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
