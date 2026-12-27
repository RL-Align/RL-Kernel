# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Text cross-attention of one LongCat-Video-Avatar 1.6 block, with its norm and its residual.

Ported from LongCat-Video at 58eb336edc5c: ``MultiHeadCrossAttention`` in ``modules/attention.py``,
and the text part of ``LongCatAvatarSingleStreamBlock``. This is the path with zeroed text padding
and FlashAttention 2, without a KV cache.

Every generated token attends to all 512 text tokens of its sample. There is no mask: the linear
of the keys and values has a bias, so a zeroed token still has a key and a value.

The bits can depend on the batch size, as in the pinned code. With a fixed latent they do: the
generated tokens of a batch are not contiguous, and PyTorch then rounds the product before it adds
the bias.

Not checked: NaN and Inf, and wrong inputs of the right shape, for example padding that is not
zeroed, the prompt of another sample, tokens that are not in frame order, ``frames`` of another
grid, the norm of another sublayer, and a state without the norm. The transformer block that calls
``add_text_attention`` has to be compared with the pinned one.
"""

from collections.abc import Callable

import torch
from torch import nn

from .head_attention import HeadRMSNorm, attend_packed, split_heads
from .modulation import _check

TEXT_TOKENS = 512


class TextCrossAttention(nn.Module):
    """Attention of the generated video tokens to the text of their sample.

    The linears and the attention run in the dtype of the state. An outer autocast changes the
    dtype of the linears, as in the pinned code.
    """

    def __init__(self, width: int = 4096, heads: int = 32) -> None:
        super().__init__()
        if heads < 1 or width % heads:
            raise ValueError(f"cannot split a width of {width} into {heads} heads")
        self.heads = heads
        self.q_linear = nn.Linear(width, width)
        self.kv_linear = nn.Linear(width, 2 * width)
        self.q_norm = HeadRMSNorm(width // heads)
        self.k_norm = HeadRMSNorm(width // heads)
        self.proj = nn.Linear(width, width)

    def forward(
        self, x: torch.Tensor, text: torch.Tensor, *, frames: int, fixed_frames: int
    ) -> torch.Tensor:
        """Map normed ``[B, N, C]`` tokens and ``[B, 512, C]`` text to ``[B, N, C]``.

        The tokens of the first ``fixed_frames`` of ``frames`` latent frames get zeros. Both inputs
        are BF16. Both can be FP32 only if FlashAttention is replaced, because it refuses FP32.
        """
        _check(x, frames)
        batch, tokens, width = x.shape
        if type(fixed_frames) is not int or not 0 <= fixed_frames < frames:
            raise ValueError(f"fixed_frames must be from 0 to {frames - 1}, got {fixed_frames!r}")
        shape = (batch, TEXT_TOKENS, width)
        if (text.shape, text.dtype, text.device) != (shape, x.dtype, x.device):
            raise ValueError(
                f"text must be {x.dtype} {shape} on {x.device}, "
                f"got {text.dtype} {tuple(text.shape)} on {text.device}"
            )
        fixed = fixed_frames * (tokens // frames)
        # All texts as one sample, as in the pinned code: other shapes can give other bits.
        kv = self.kv_linear(text.reshape(1, -1, width)).reshape(batch, TEXT_TOKENS, -1)
        (q,) = split_heads(self.q_linear(x[:, fixed:]), self.heads)
        k, v = split_heads(kv, self.heads, 2)
        update = self.proj(attend_packed(self.q_norm(q), self.k_norm(k), v))
        return torch.cat((update.new_zeros(batch, fixed, width), update), dim=1)


def add_text_attention(
    x: torch.Tensor,
    text: torch.Tensor,
    *,
    norm: Callable[[torch.Tensor], torch.Tensor],
    attention: Callable[..., torch.Tensor],
    frames: int,
    fixed_frames: int,
) -> torch.Tensor:
    """Add the text attention to the ``[B, N, C]`` state, without a gate.

    ``norm`` and ``attention`` are ``pre_crs_attn_norm`` and ``cross_attn`` of the block.
    """
    update = attention(norm(x), text, frames=frames, fixed_frames=fixed_frames)
    if (update.shape, update.dtype, update.device) != (x.shape, x.dtype, x.device):
        raise ValueError(
            f"the update must be {x.dtype} {tuple(x.shape)} on {x.device} like the state, "
            f"got {update.dtype} {tuple(update.shape)} on {update.device}"
        )
    return x + update
