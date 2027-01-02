# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Audio cross-attention of one LongCat-Video-Avatar 1.6 block, with its norm, AdaLN and gate.

Ported from LongCat-Video at 58eb336edc5c: ``SingleStreamAttention`` in
``modules/avatar/attention.py`` and the audio part of ``LongCatAvatarSingleStreamBlock``.

This is the path of one speaker, one conditioning latent and no KV cache. The conditioning latent
is the first frame. It gets no audio and passes unchanged.

The tests grade each BF16 operation of the attention, the BF16 output of the sublayer, and its FP32
output and gradients at the WS1 tiers, with two random samples of four frames at width 512, a state
RMS near 1 and head norm weights from 0.8 to 1.2. The BF16 gradients of the whole sublayer are
compared with the pinned block by their bits only. As there, the bits can depend on the batch size
and on the memory layout of the audio tokens and the embedding, such as a transposed view.

Not checked: NaN and Inf, the number of audio tokens per frame (32 in the released model), and
wrong inputs of the right shape, for example audio or timesteps of another sample or step, the
weights of another norm, a wrong frame count that audio and timesteps share, tokens that are not in
frame order, and a token count of another grid that the frame count divides, such as a state
without its first frame. The transformer block that calls ``audio_sublayer`` has to be compared with
the pinned one.
"""

from collections.abc import Callable

import torch
from torch import nn

from .head_attention import HeadRMSNorm, attend, split_heads
from .modulation import gated_residual, modulate


class AudioCrossAttention(nn.Module):
    """Attention of the tokens of each frame to the audio tokens of the same frame.

    The linears and the attention run in the dtype of the state. An outer autocast changes the
    dtype of the linears, as in the pinned code.
    """

    def __init__(self, width: int, audio_width: int, heads: int, *, audio_prenorm: bool) -> None:
        """Take ``audio_prenorm`` from the model config. Only ``False``, as released, is ported."""
        super().__init__()
        if audio_prenorm is not False:
            raise ValueError(f"audio_prenorm must be False, got {audio_prenorm!r}")
        if heads < 1 or width % heads:
            raise ValueError(f"cannot split a width of {width} into {heads} heads")
        self.heads = heads
        self.q_linear = nn.Linear(width, width)
        self.kv_linear = nn.Linear(audio_width, 2 * width)
        self.q_norm = HeadRMSNorm(width // heads)
        self.k_norm = HeadRMSNorm(width // heads)
        self.proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        """Map ``[B, F * S, C]`` tokens and ``[B, F, 32, A]`` audio tokens to ``[B, F * S, C]``.

        ``F`` counts the generated frames only, and the caller leaves out the conditioning latent of
        the state too: only a token count that ``F`` does not divide is refused. Both inputs are
        BF16. Both can be FP32 only if FlashAttention is replaced, because it refuses FP32.
        """
        _check(x, audio, frames=audio.shape[1])
        frames = audio.shape[:2]
        (q,) = split_heads(self.q_linear(x.unflatten(1, (frames[1], -1)).flatten(0, 1)), self.heads)
        k, v = split_heads(self.kv_linear(audio.flatten(0, 1)), self.heads, 2)
        update = self.proj(attend(self.q_norm(q), self.k_norm(k), v))
        return update.unflatten(0, frames).flatten(1, 2)


def audio_sublayer(
    x: torch.Tensor,
    audio: torch.Tensor,
    t: torch.Tensor,
    *,
    frames: int,
    norm: Callable[[torch.Tensor], torch.Tensor],
    attention: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    adaln: Callable[[torch.Tensor], tuple[torch.Tensor, ...]],
) -> torch.Tensor:
    """Add the audio update to ``[B, N, C]`` tokens of ``frames`` latent frames.

    ``audio`` is ``[B, frames, 32, A]`` in the dtype of ``x``, and ``t`` the FP32
    ``[B, frames, 512]`` timestep embedding, both with the conditioning latent. ``norm``,
    ``attention`` and ``adaln`` are ``pre_video_crs_attn_norm``, ``audio_cross_attn`` and
    ``audio_adaLN_modulation`` of the block.

    The AdaLN acts on the output of the attention, not on its input.
    """
    if type(frames) is not int or frames < 2:
        raise ValueError(f"expected at least 2 frames, one of them fixed, got {frames!r}")
    _check(x, audio, frames)
    if t.shape[:2] != (len(x), frames):
        raise ValueError(f"t must have {len(x)} samples of {frames} frames, got {tuple(t.shape)}")
    size, generated = x.shape[1] // frames, frames - 1
    shift, scale, gate = adaln(t[:, 1:])
    update = attention(norm(x)[:, size:], audio[:, 1:])
    update = modulate(update, shift, scale, frames=generated)
    later = gated_residual(x[:, size:], update, gate, frames=generated)
    # The pinned code adds zeros to the fixed latent, which turns -0.0 into +0.0.
    return torch.cat((x[:, :size] + 0, later), dim=1)


def _check(x: torch.Tensor, audio: torch.Tensor, frames: int) -> None:
    if x.dtype != audio.dtype or x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"the state and the audio must have one dtype, BF16 or FP32, got {x.dtype} and "
            f"{audio.dtype}"
        )
    if x.ndim != 3 or audio.ndim != 4 or audio.shape[:2] != (len(x), frames):
        raise ValueError(
            f"audio must be [B, {frames}, 32, A] for a [B, N, C] state, got {tuple(audio.shape)} "
            f"for {tuple(x.shape)}"
        )
    if frames < 1 or not x.shape[1] or x.shape[1] % frames:
        raise ValueError(f"{x.shape[1]} tokens are not whole frames for {frames} frames")
