# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Self-attention of the LingBot-VLA 2.0 prefix (RFC #1539 row 16).

Reference: RLinf/lingbot-vla-v2 at c1a56c5968d3, ``embed_prefix`` with ``vlm_causal`` and
``make_att_2d_masks``.
"""

from __future__ import annotations

import torch

from rl_engine.models.lingbot_vla2.action_attention import (
    HEAD_WIDTH,
    KV_HEADS,
    QUERY_HEADS,
    _operator,
    _require,
)


def _prefix_mask(valid: torch.Tensor) -> torch.Tensor:
    tokens = valid.shape[1]
    causal = valid.new_ones(tokens, tokens).tril()
    return causal & valid[:, None] & valid[:, :, None]


def prefix_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: torch.Tensor,
    *,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Attend causally from each valid prefix token to itself and the valid tokens before it.

    Layout is ``[B, H, S, 128]`` after RoPE, not the reference's ``[B, S, H, 128]``. For finite
    valid tokens, rows of padded tokens are zero. ``k`` and ``v`` are not modified. Forward only.
    The FP32 result is rounded once, to ``output_dtype``: BF16, or FP32 for the value before the
    rounding. CUDA only.

    Not checked: BF16-rounded or unrotated inputs, swapped ``k`` and ``v``, an inverted ``valid``,
    NaN or Inf in a valid token, and a sample without a valid token.
    """
    batch, tokens = (q.shape[0], q.shape[2]) if q.ndim == 4 else (1, 1)
    for x, name, heads in ((q, "q", QUERY_HEADS), (k, "k", KV_HEADS), (v, "v", KV_HEADS)):
        _require(x, name, (batch, heads, tokens, HEAD_WIDTH), q, owner="prefix_attention")
    if valid.shape != (batch, tokens) or valid.dtype != torch.bool or valid.device != q.device:
        raise ValueError(
            f"prefix_attention: valid must be a bool [{batch}, {tokens}] tensor on {q.device}, "
            f"got {valid.dtype} {list(valid.shape)} on {valid.device}"
        )
    if output_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"prefix_attention: output_dtype must be FP32 or BF16, got {output_dtype}")
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        raise ValueError("prefix_attention: forward only; call it under no_grad or detach q, k, v")
    if not q.is_cuda:
        raise ValueError(f"prefix_attention: tensors must be on a CUDA device, got {q.device}")

    out = _operator().forward(q, k, v, causal=False, attention_mask=_prefix_mask(valid))
    return out.to(output_dtype)
