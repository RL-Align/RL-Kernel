# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Nemotron-3-Nano NoPE attention, with contiguous TP ownership and replicated KV."""

from dataclasses import dataclass, field
from typing import Optional

from rl_engine.contracts.operators.attention import AttentionContractError, SplitKVSpec


@dataclass(frozen=True)
class NoPEGQAAttentionContract:
    """One TP slice. Slots and query offsets are local to a request."""

    tp_size: int = 1
    tp_rank: int = 0
    head_dim: int = 128
    causal: bool = True
    rope: Optional[object] = None
    sliding_window: Optional[int] = None
    split_kv: SplitKVSpec = field(default_factory=SplitKVSpec.disabled)

    def __post_init__(self) -> None:
        if type(self.tp_size) is not int or self.tp_size not in (1, 2, 4, 8):
            raise AttentionContractError("Nemotron attention supports TP1/2/4/8")
        if type(self.tp_rank) is not int or not 0 <= self.tp_rank < self.tp_size:
            raise AttentionContractError("tp_rank outside TP group")
        if type(self.head_dim) is not int or self.head_dim != 128:
            raise AttentionContractError("Nemotron requires head_dim=128")
        if self.causal is not True or self.sliding_window is not None:
            raise AttentionContractError("expected full causal attention without a window")
        if self.rope is not None:
            raise AttentionContractError("NoPE forbids RoPE and fused rotary transforms")
        if not isinstance(self.split_kv, SplitKVSpec) or self.split_kv != SplitKVSpec.disabled():
            raise AttentionContractError("strict NoPE requires disabled Split-KV")

    @property
    def q_heads(self) -> int:
        return 32 // self.tp_size

    @property
    def kv_heads(self) -> int:
        return max(1, 2 // self.tp_size)

    @property
    def first_kv_head(self) -> int:
        # TP4/8 partition the query group over multiple holders of the same KV head.
        return self.tp_rank * self.q_heads // 16

    @property
    def scale(self) -> float:
        return self.head_dim**-0.5

    def validate_shapes(self, q, k, v) -> None:
        if len(q) != 4 or len(k) != 4 or k != v or q[0] != k[0]:
            raise AttentionContractError("expected Q, K, V in [B,H,S,D] with matching K and V")
        if (q[1], k[1], q[3], k[3]) != (self.q_heads, self.kv_heads, 128, 128):
            raise AttentionContractError("Q/K/V head geometry disagrees with TP slice")
        if q[0] < 1 or not 0 < q[2] <= k[2]:
            raise AttentionContractError("expected a nonempty trailing query with Sq <= Skv")
