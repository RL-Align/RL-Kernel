# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Contiguous per-request ownership for the Nemotron-3 hybrid stack."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class HybridCPTopologySpec:
    """Arithmetic topology. Transport groups are supplied by the caller."""

    cp_size: int = 1
    tp_size: int = 1
    tp_rank: int = 0
    rope: object | None = None

    def __post_init__(self):
        if type(self.cp_size) is not int or self.cp_size not in (1, 2, 4):
            raise ValueError("expected CP1, CP2 or CP4")
        if type(self.tp_size) is not int or self.tp_size not in (1, 2, 4, 8):
            raise ValueError("expected TP1, TP2, TP4 or TP8")
        if type(self.tp_rank) is not int or not 0 <= self.tp_rank < self.tp_size:
            raise ValueError("tp_rank outside TP group")
        if self.rope is not None:
            raise ValueError("Nemotron NoPE disallows rotary transforms")

    @property
    def first_kv_head(self):
        return self.tp_rank * (32 // self.tp_size) // 16


@dataclass(frozen=True)
class Mamba2CPContract:
    """Exact cuts for a single logical request or a batch of equal lengths."""

    topology: HybridCPTopologySpec
    offsets: tuple[int, ...]
    chunk_size: int = 128
    halo: int = 3
    state_dtype: torch.dtype = torch.float32

    def __post_init__(self):
        if type(self.chunk_size) is not int or self.chunk_size != 128:
            raise ValueError("the chunk size must be 128")
        if type(self.halo) is not int or self.halo != 3 or self.state_dtype != torch.float32:
            raise ValueError("expected a three-token halo and FP32 SSM state")
        if not isinstance(self.topology, HybridCPTopologySpec):
            raise ValueError("expected a hybrid CP topology")
        cuts = self.offsets
        if (
            not isinstance(cuts, tuple)
            or len(cuts) != self.topology.cp_size + 1
            or any(type(n) is not int for n in cuts)
            or cuts[0] != 0
            or any(a >= b for a, b in zip(cuts[:-1], cuts[1:], strict=True))
        ):
            raise ValueError("CP offsets must partition the request into nonempty shards")
        if any(n % self.chunk_size for n in cuts[1:-1]):
            raise ValueError("each interior cut must be aligned to 128 tokens")

    @classmethod
    def from_length(cls, length: int, topology: HybridCPTopologySpec):
        """Balance whole chunks. Only the last rank may own a partial tail."""
        if not isinstance(topology, HybridCPTopologySpec):
            raise ValueError("expected a hybrid CP topology")
        if type(length) is not int or length <= (topology.cp_size - 1) * 128:
            raise ValueError("too few tokens for nonempty aligned CP shards")
        full, extra = divmod(length // 128, topology.cp_size)
        cuts = tuple(128 * (rank * full + min(rank, extra)) for rank in range(topology.cp_size))
        return cls(topology, (*cuts, length))

    def bounds(self, rank: int) -> tuple[int, int]:
        if type(rank) is not int or not 0 <= rank < self.topology.cp_size:
            raise ValueError("rank outside CP group")
        return self.offsets[rank], self.offsets[rank + 1]

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(b - a for a, b in zip(self.offsets[:-1], self.offsets[1:], strict=True))

    def validate_local(self, rank, length):
        start, end = self.bounds(rank)
        if end - start != length:
            raise ValueError("local sequence length does not match its CP shard")

    def provenance(self) -> dict[str, object]:
        return {
            "tensor_parallel_size": self.topology.tp_size,
            "tensor_parallel_rank": self.topology.tp_rank,
            "context_parallel_size": self.topology.cp_size,
            "expert_parallel_size": 1,
            "first_kv_head": self.topology.first_kv_head,
            "offsets": list(self.offsets),
            "chunk_anchor": "sequence_start",
            "chunk_size": self.chunk_size,
            "halo_width": self.halo,
            "ssm": "float32",
            "conv_forward": "bfloat16",
            "conv_backward": "float32",
            "rope_applied": False,
        }
