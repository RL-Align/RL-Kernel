# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tied embedding / LM head contract for Gemma 4 (``tie_word_embeddings=true``).

The scaled token embedding and the LM head read one tensor, ``embed_tokens.weight``; there
is no ``lm_head.weight``. Each site keeps its own deterministic backward, and the tied
gradient is the two site gradients added once in the weight dtype over the whole table:
``grad(W) = G_head + G_embed``. With two operands the sum does not depend on which site
finishes first.

That holds within one backward pass, where autograd sums a leaf's incoming gradients before
accumulating them, so a ``.grad`` left from an earlier microbatch is one more operand:
``prior + (G_head + G_embed)``. Running the two sites in separate backward passes onto the
same ``.grad`` would make the grouping depend on their order.
"""

from __future__ import annotations

import torch


def require_tied(embedding_weight: torch.Tensor, lm_head_weight: torch.Tensor) -> torch.Tensor:
    """Return the tied weight, or raise unless both sites hold the same tensor object.

    An equal copy is a separate parameter, and a second leaf over the same storage shares
    the forward but splits the gradient, so both are rejected.
    """
    if lm_head_weight is not embedding_weight:
        raise ValueError(
            "tie_word_embeddings=true requires the LM head to read the embed_tokens.weight "
            "tensor itself, not a copy or another tensor over the same storage"
        )
    return embedding_weight


__all__ = ["require_tied"]
