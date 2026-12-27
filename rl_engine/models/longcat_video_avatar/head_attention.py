# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Head split, head norm and attention calls of the LongCat-Video-Avatar 1.6 attentions.

Ported from ``RMSNorm_FP32`` in ``modules/blocks.py`` and from the FlashAttention 2 calls of
``modules/attention.py`` and ``modules/avatar/attention.py`` of LongCat-Video at 58eb336edc5c.
Self-attention, text and audio cross-attention share them.

Heads come before tokens here, ``[B, H, S, D]``, as in the pinned self-attention. The bits of the
norm's weight gradient can depend on that order.

Not checked: NaN and Inf, and wrong inputs of the right shape, for example the weights of another
norm, K and V exchanged, or heads and tokens exchanged in all three of Q, K and V.
"""

import torch
from torch import nn

from .flash_attention import flash_attention, flash_attention_varlen


class HeadRMSNorm(nn.Module):
    """RMS norm of each head with a learned weight and the pinned ``eps`` of 1e-6.

    A BF16 state is widened, normalized in FP32 and rounded. The product with the BF16 weight is
    rounded again. One rounding after the product, as in the repository's RMSNorm, has other bits.
    """

    def __init__(self, head_dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize ``[..., head_dim]`` in BF16 or FP32. The weight must have the same dtype."""
        # With an FP32 weight, the pinned norm turns a BF16 state into FP32.
        if x.dtype not in (torch.bfloat16, torch.float32) or x.dtype != self.weight.dtype:
            raise ValueError(
                "the state and the weight must have one dtype, BF16 or FP32, "
                f"got {x.dtype} and {self.weight.dtype}"
            )
        if x.shape[-1:] != self.weight.shape:
            raise ValueError(f"expected {len(self.weight)} values per head, got {tuple(x.shape)}")
        wide = x.float()
        normed = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + 1e-6)
        return normed.to(x.dtype) * self.weight


def split_heads(x: torch.Tensor, heads: int, parts: int = 1) -> tuple[torch.Tensor, ...]:
    """Split ``[B, S, parts * heads * D]`` into ``parts`` views ``[B, heads, S, D]``."""
    if x.ndim != 3 or min(heads, parts) < 1 or x.shape[-1] % (parts * heads):
        raise ValueError(f"cannot split {tuple(x.shape)} into {parts} parts of {heads} heads")
    return tuple(part.transpose(1, 2) for part in x.unflatten(-1, (parts, heads, -1)).unbind(2))


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Attend over BF16 ``[B, H, S, D]`` in one FlashAttention call. Return ``[B, S, H * D]``."""
    return flash_attention(*_tokens_first(q, k, v)).flatten(2)


def attend_packed(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Like ``attend``, with the samples packed into one variable-length call.

    Each sample attends to all of its own keys, so the lengths follow from the shapes.
    """
    q, k, v = _tokens_first(q, k, v)
    packed = (x.flatten(0, 1) for x in (q, k, v))
    lengths = [q.shape[1]] * len(q), [k.shape[1]] * len(k)
    return flash_attention_varlen(*packed, *lengths).unflatten(0, q.shape[:2]).flatten(2)


def _tokens_first(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, ...]:
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"expected 4 dimensions, got {tuple(q.shape)} and {tuple(k.shape)}")
    if k.shape != v.shape:  # packed samples of other lengths could have the same sum
        raise ValueError(f"k and v must have one shape, got {tuple(k.shape)} and {tuple(v.shape)}")
    return tuple(x.transpose(1, 2) for x in (q, k, v))
