# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan 2.1/2.2 model-specific CUDA operators."""

from rl_engine.backends.cuda.model_specific.wan.fa4_attention import (
    CONTRACT,
    DEFAULT_BACKEND_ID,
    HEAD_DIM,
    LEGAL_HEADS,
    SCALE,
    WanAttentionFA4,
    attention,
    forward_with_lse,
    readback,
)

__all__ = [
    "CONTRACT",
    "DEFAULT_BACKEND_ID",
    "HEAD_DIM",
    "LEGAL_HEADS",
    "SCALE",
    "WanAttentionFA4",
    "attention",
    "forward_with_lse",
    "readback",
]
