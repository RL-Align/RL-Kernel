# SPDX-License-Identifier: Apache-2.0
"""Compatibility imports for the eager PyTorch backend and legacy reference helpers."""

from rl_engine.ops.attention.eager_gated_attention import (
    NativeGlobalGatedAttentionOp,
    NativeLocalGatedAttentionOp,
    gated_attention_eager_bf16,
)

__all__ = [
    "NativeGlobalGatedAttentionOp",
    "NativeLocalGatedAttentionOp",
    "gated_attention_eager_bf16",
]


def __getattr__(name):
    # Old callers also imported reference helpers from this path.
    if name.startswith("_"):
        raise AttributeError(name)
    from rl_engine.reference.attention import gated_attention

    return getattr(gated_attention, name)
