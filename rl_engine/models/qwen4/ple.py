# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen4 PLE n-gram row indices."""

from dataclasses import dataclass
from itertools import accumulate
from math import isqrt

import torch
from torch import Tensor

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_HEADS_PER_ORDER = 8
_HEAD_COUNT = 2 * _HEADS_PER_ORDER


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return value ^ (value >> 31)


def _is_prime(value: int) -> bool:
    return value == 2 or (
        value > 2
        and value % 2 != 0
        and all(value % divisor for divisor in range(3, isqrt(value) + 1, 2))
    )


@dataclass(frozen=True)
class PleHashLayout:
    """Per-layer integer tensors for 8 bigram heads followed by 8 trigram heads."""

    multipliers: Tensor
    primes: Tensor
    offsets: Tensor
    eos_token_id: int

    @classmethod
    def from_config(
        cls,
        *,
        vocab_size: int,
        eos_token_id: int,
        ngram_vocab_size_base: int,
        ple_layer_index: int,
        seed: int = 1234,
        device: torch.device | str = "cpu",
    ) -> "PleHashLayout":
        """Build once per layer using its zero-based index among PLE layers."""
        half_bound = max(1, ((1 << 63) - 1) // vocab_size // 2)
        layer_seed = seed + 10007 * ple_layer_index
        multipliers = [
            2 * (_splitmix64(layer_seed + _SPLITMIX_GAMMA * position) % half_bound) + 1
            for position in range(1, 4)
        ]

        first_head = ple_layer_index * _HEAD_COUNT
        primes = []
        candidate = ngram_vocab_size_base
        while len(primes) < first_head + _HEAD_COUNT:
            if _is_prime(candidate):
                primes.append(candidate)
            candidate += 1
        primes = primes[first_head:]
        offsets = list(accumulate(primes[:-1], initial=0))
        return cls(
            torch.tensor(multipliers, dtype=torch.int64, device=device),
            torch.tensor(primes, dtype=torch.int64, device=device),
            torch.tensor(offsets, dtype=torch.int64, device=device),
            eos_token_id,
        )


def ple_ngram_hash(
    input_ids: Tensor, query_offsets: Tensor, previous2: Tensor, layout: PleHashLayout
) -> Tensor:
    """Map packed raw token IDs to contiguous int64 ``[T, 16]`` logical table rows.

    The caller validates that ``query_offsets[B+1]`` is nondecreasing, starts
    at 0, and ends at T. Repeated offsets represent empty requests. The caller
    restores raw image and video token IDs and validates that ``input_ids[T]``
    and ``previous2[B, 2]`` contain IDs in the model vocabulary.

    ``previous2`` supplies each request's last two raw IDs before its chunk,
    including any cached prefix, oldest first and left-padded with EOS. Looking
    back from the current token, slots older than the first historical EOS are
    filled with EOS. A current EOS can still use its history.

    This function checks tensor shapes, dtype, and device. All input and layout
    tensors must be int64 on the same device.

    Columns 0–7 are bigram heads and 8–15 are trigram heads. The row IDs apply
    to the unsharded layer table, before any shard padding. For the published
    128-shard layout, round this layer's total head rows up to a multiple of
    512 and divide by 128 to get the logical rows per shard. Use that value
    for the shard quotient and remainder (1,250,028 at PLE layer index 0).
    The physical shard stride (1,250,304 for that layer) is used only to
    address the padded storage after finding the shard and local row.
    """
    if input_ids.ndim != 1:
        raise ValueError("input_ids must have shape [T]")
    if query_offsets.ndim != 1 or query_offsets.numel() == 0:
        raise ValueError("query_offsets must have shape [B+1]")
    if previous2.shape != (query_offsets.numel() - 1, 2):
        raise ValueError("previous2 must have shape [B, 2]")

    layout_tensors = (
        ("layout.multipliers", layout.multipliers, (3,)),
        ("layout.primes", layout.primes, (_HEAD_COUNT,)),
        ("layout.offsets", layout.offsets, (_HEAD_COUNT,)),
    )
    for name, tensor, shape in layout_tensors:
        if tensor.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
    for name, tensor, _ in (
        ("input_ids", input_ids, None),
        ("query_offsets", query_offsets, None),
        ("previous2", previous2, None),
        *layout_tensors,
    ):
        if tensor.dtype != torch.int64 or tensor.device != input_ids.device:
            raise ValueError(f"{name} must be int64 on {input_ids.device}")

    positions = torch.arange(input_ids.numel(), device=input_ids.device)
    # The upper bound assigns tokens after repeated offsets to the next nonempty request.
    requests = torch.searchsorted(query_offsets[1:].contiguous(), positions, right=True)
    starts = query_offsets[requests, None]
    lookback_positions = positions[:, None] - torch.arange(1, 3, device=input_ids.device)
    # The two prefix slots immediately precede each request's chunk in logical position.
    history_indices = 2 * requests[:, None] + (lookback_positions - starts) + 2
    token_indices = torch.where(
        lookback_positions >= starts, previous2.numel() + lookback_positions, history_indices
    )
    tokens = torch.cat((previous2.reshape(-1), input_ids))
    previous_id, older_id = tokens[token_indices].unbind(dim=1)
    older_id = torch.where(previous_id == layout.eos_token_id, layout.eos_token_id, older_id)

    # int64 products keep the low 64 bits, interpreted as signed for remainder.
    current = input_ids * layout.multipliers[0]
    previous = previous_id * layout.multipliers[1]
    older = older_id * layout.multipliers[2]
    bigram = current ^ previous
    trigram = bigram ^ older
    hashes = torch.stack((bigram, trigram), dim=1).unsqueeze(-1)
    primes = layout.primes.reshape(2, _HEADS_PER_ORDER)
    return hashes.remainder(primes).flatten(1) + layout.offsets
