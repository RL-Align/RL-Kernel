# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Attention of the LingBot-VLA 2.0 action expert over a stored prefix (RFC #1539 row 17).

Reference: RLinf/lingbot-vla-v2 at c1a56c5968d3, ``predict_velocity`` and
``our_eager_attention_forward``.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from rl_engine.backends.cuda.attention.deterministic_attn import DeterministicAttentionOp

QUERY_HEADS = 32
KV_HEADS = 8
HEAD_WIDTH = 128
STATE_TOKENS = 1


@lru_cache(maxsize=1)
def _operator() -> DeterministicAttentionOp:
    return DeterministicAttentionOp()


def _query_mask(prefix_valid: torch.Tensor, own_tokens: int) -> torch.Tensor:
    batch, prefix_tokens = prefix_valid.shape
    mask = prefix_valid.new_ones(batch, own_tokens, prefix_tokens + own_tokens)
    mask[:, :, :prefix_tokens] = prefix_valid[:, None]
    mask[:, :STATE_TOKENS, prefix_tokens + STATE_TOKENS :] = False
    return mask


def _require(
    x: torch.Tensor,
    name: str,
    shape: tuple[int, ...],
    like: torch.Tensor,
    owner: str = "action_attention",
) -> None:
    if x.shape != shape or x.dtype != torch.float32 or x.device != like.device or x.numel() == 0:
        raise ValueError(
            f"{owner}: {name} must be a nonempty FP32 {list(shape)} tensor on "
            f"{like.device}, got {x.dtype} {list(x.shape)} on {x.device}"
        )


def action_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    prefix_k: torch.Tensor,
    prefix_v: torch.Tensor,
    prefix_valid: torch.Tensor,
    *,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Attend from the state and action tokens to the stored prefix and to themselves.

    Layout is ``[B, H, S, 128]`` after RoPE, not the reference's ``[B, S, H, 128]``. The state
    token comes first and does not see the actions; ``prefix_valid`` is ``True`` where all queries
    see the prefix token. The stored prefix gets no gradient. The FP32 result is rounded once, to
    ``output_dtype``: BF16, or FP32 for the value before the rounding. CUDA only.

    Not checked: FP32 inputs that were already rounded to BF16, a recomputed prefix with other
    bits than the stored one, NaN or Inf in a visible token, and a sample without a valid prefix.
    """
    batch, own_tokens = (q.shape[0], q.shape[2]) if q.ndim == 4 else (1, 1)
    _require(q, "q", (batch, QUERY_HEADS, own_tokens, HEAD_WIDTH), q)
    if own_tokens <= STATE_TOKENS:
        raise ValueError(
            f"action_attention: q must hold state and action tokens, got {own_tokens} token"
        )
    for x, name in ((k, "k"), (v, "v")):
        _require(x, name, (batch, KV_HEADS, own_tokens, HEAD_WIDTH), q)
    prefix_tokens = prefix_valid.shape[-1] if prefix_valid.ndim else 0
    if (
        prefix_valid.shape != (batch, prefix_tokens)
        or prefix_valid.dtype != torch.bool
        or prefix_valid.device != q.device
    ):
        raise ValueError(
            f"action_attention: prefix_valid must be a bool [{batch}, prefix] tensor on "
            f"{q.device}, got {prefix_valid.dtype} {list(prefix_valid.shape)} on "
            f"{prefix_valid.device}"
        )
    for x, name in ((prefix_k, "prefix_k"), (prefix_v, "prefix_v")):
        _require(x, name, (batch, KV_HEADS, prefix_tokens, HEAD_WIDTH), q)
    if output_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"action_attention: output_dtype must be FP32 or BF16, got {output_dtype}")
    if not q.is_cuda:
        raise ValueError(f"action_attention: tensors must be on a CUDA device, got {q.device}")

    out = _operator().forward(
        q,
        torch.cat([prefix_k.detach(), k], dim=2),
        torch.cat([prefix_v.detach(), v], dim=2),
        causal=False,
        attention_mask=_query_mask(prefix_valid, own_tokens),
    )
    return out.to(output_dtype)
