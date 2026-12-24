# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Muse Glimmer KV geometry on SGLang (plan 6.2): one pool layer per decoder layer (hybrid SWA
memory off), ``max(1, kv_heads / tp)`` local KV heads ([SM] ``models/muse_glimmer.py:184``,
replicated when tp > kv_heads, the ``KVHeadLayout`` contiguous replication), head width 128."""

from __future__ import annotations

from rl_engine.contracts.operators.gated_attention import HEAD_DIM


def kv_heads_local(kv_heads: int, tp: int) -> int:
    return max(1, kv_heads // tp)


def layer_ids(num_layers: int) -> range:
    """SGLang KV-pool layer ids of the loaded decoder layers (identity, no PP)."""
    return range(num_layers)


def check_head_dim(head_dim: int) -> None:
    if head_dim != HEAD_DIM:
        raise RuntimeError(f"strict paged KV stores {HEAD_DIM}-wide heads, model has {head_dim}")
