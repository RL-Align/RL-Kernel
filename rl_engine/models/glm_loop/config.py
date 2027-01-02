# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""GLM-5.4 MLA configuration (RFC #1388 row 14).

Shapes come from the GLM-5.4 model contract: hidden 6,144, 64 heads, Q/KV
low-rank projections 2,048/512, QK head split 192 (nope) + 64 (RoPE), V 256.
Values are pinned by rows 01/03 against the released ``config.json``:
``rope_theta`` is 8,000,000 (``rope_parameters.rope_theta``,
``rope_type="default"``, ``rope_interleave=True``,
``partial_rotary_factor=1.0``), not the 10,000 LLaMA default. The
``mrope_section=[8, 12, 12]`` multimodal sectioning is vision-only and out of
scope for the text decoder. Keep these values in this config rather than
hard-coding them in the operator path.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class GlmMlaConfig:
    hidden_size: int = 6144
    num_heads: int = 64
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    rms_norm_eps: float = 1e-5
    rope_theta: float = 8_000_000.0
    # Documented long-context ceiling; default RoPE tables refuse positions
    # at or above this bound instead of allocating unbounded memory.
    max_position: int = 1_048_576

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def q_proj_out(self) -> int:
        return self.num_heads * self.qk_head_dim

    @property
    def kv_proj_out(self) -> int:
        return self.num_heads * (self.qk_nope_head_dim + self.v_head_dim)

    @property
    def kv_a_out(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim


@dataclass(frozen=True)
class IndexerRoPEConfig:
    """DSA indexer rotation, deliberately independent from attention RoPE.

    The released config sets ``indexer_rope_interleave=True`` and no separate
    indexer theta, so the indexer shares ``rope_theta`` with attention while
    keeping its own table and entry point.
    """

    num_heads: int = 32
    head_dim: int = 128
    rope_dim: int = 64
    theta: float = 8_000_000.0


@dataclass
class GlmMlaWeights:
    """Weights in the MLA layout used by the strict Q/KV path.

    q_a_proj:    [q_lora_rank, hidden_size]
    q_a_norm:    [q_lora_rank]
    q_b_proj:    [num_heads * (qk_nope + qk_rope), q_lora_rank]
    kv_a_proj:   [kv_lora_rank + qk_rope, hidden_size]
    kv_a_norm:   [kv_lora_rank]
    kv_b_proj:   [num_heads * (qk_nope + v), kv_lora_rank]
    """

    q_a_proj: Tensor
    q_a_norm: Tensor
    q_b_proj: Tensor
    kv_a_proj: Tensor
    kv_a_norm: Tensor
    kv_b_proj: Tensor
