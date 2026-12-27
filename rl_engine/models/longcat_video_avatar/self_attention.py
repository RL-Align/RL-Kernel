# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Video self-attention of one LongCat-Video-Avatar 1.6 block, for one conditioning latent.

Ported from ``Attention`` in ``modules/avatar/attention.py`` of LongCat-Video at 58eb336edc5c, for
``num_cond_latents=1`` and FlashAttention 2. Other counts of conditioning latents, the KV cache,
``ref_target_masks`` and context parallelism are not offered.
"""

import torch
from torch import nn

from .head_attention import HeadRMSNorm, attend, split_heads
from .patch_and_rotary import Rotary3D


class SelfAttention(nn.Module):
    """Fused QKV, head norms, 3D RoPE and attention that isolates the conditioning latent.

    The tokens of the first latent attend to themselves only, and all later ones to every token.

    Outputs and gradients have equal bits only between calls with the same batch size and tokens, as
    in the pinned code. In the strict environment, finite gradients have the bits of the pinned
    module once its FlashAttention call gets ``deterministic=True``, which the released code does
    not pass.

    The linears follow an outer autocast, as in the pinned code. Where that gives another dtype than
    the norm weights have, the call is refused.

    Not checked: a table for another grid with as many tokens, such as height and width exchanged,
    tokens in another order, NaN and Inf, and weights of another block. The transformer block has to
    be compared with the pinned one.
    """

    def __init__(self, width: int = 4096, heads: int = 32) -> None:
        super().__init__()
        if heads < 1 or width % heads:
            raise ValueError(f"the width {width} is not divisible by {heads} heads")
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.q_norm = HeadRMSNorm(width // heads)
        self.k_norm = HeadRMSNorm(width // heads)
        self.proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, rotary: Rotary3D) -> torch.Tensor:
        """Map BF16 ``[B, N, C]`` tokens in frame order. ``rotary`` has the table of their grid."""
        frames, tokens = rotary.layout.latent_shape[1], len(rotary.cos)
        if x.ndim != 3 or x.shape[1] != tokens:
            raise ValueError(f"expected [B, {tokens}, C] tokens, got {tuple(x.shape)}")
        if frames < 2:
            raise ValueError("expected generated latents after the conditioning latent")
        # Each linear gets all tokens in one call: a call per group has other bits.
        q, k, v = split_heads(self.qkv(x), self.heads, 3)
        q, k = rotary(self.q_norm(q), self.k_norm(k))
        size = tokens // frames
        fixed = attend(q[:, :, :size], k[:, :, :size], v[:, :, :size])
        generated = attend(q[:, :, size:], k, v)
        return self.proj(torch.cat((fixed, generated), dim=1))
