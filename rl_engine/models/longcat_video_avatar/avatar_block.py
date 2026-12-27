# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""One LongCat-Video-Avatar 1.6 transformer block: self-attention, text, audio and MLP, in order.

Ported from ``LongCatAvatarSingleStreamBlock`` in ``modules/avatar/longcat_video_dit_avatar.py`` of
LongCat-Video at 58eb336edc5c. This is the path of one conditioning latent, one speaker and
FlashAttention 2. Other counts of conditioning latents, ``ref_target_masks``, the KV cache,
``skip_crs_attn``, ``audio_prenorm=True`` and context parallelism are not offered.

There is no mask argument, as the pinned block has none for the audio. The text attention uses all
512 text tokens of a sample, and the audio attention the 32 audio tokens of the frame, so neither
depends on the length of the other.
"""

import torch
from torch import nn

from .audio_cross_attention import AudioCrossAttention, audio_sublayer
from .feed_forward import SwiGLU
from .modulation import AdaLNModulation, FP32LayerNorm, gated_residual, modulate
from .patch_and_rotary import Rotary3D
from .self_attention import SelfAttention
from .text_cross_attention import TextCrossAttention, add_text_attention

AUDIO_TOKENS = 32  # of each latent frame


class AvatarBlock(nn.Module):
    """The block under the parameter names of the checkpoint, below ``blocks.N``.

    In the strict environment, finite outputs and gradients have the bits of the pinned block once
    its FlashAttention calls get ``deterministic=True``, which the released code does not pass. The
    bits can depend on the batch size, the number of tokens and the memory layout of the inputs, as
    in the pinned code. Run the backward outside of an autocast.

    Shapes and dtypes are checked. Not checked: NaN and Inf, and wrong content of the right shape,
    for example weights of another block or another part, text padding that is not zeroed, text,
    audio or timesteps of another sample or step, tokens that are not in frame order, and a rotary
    table for a grid with height and width exchanged. The caller has to compare the inputs and the
    outputs with the pinned model.
    """

    def __init__(
        self,
        width: int = 4096,
        heads: int = 32,
        audio_width: int = 768,
        embed_dim: int = 512,
        *,
        audio_prenorm: bool,
    ) -> None:
        """Take ``audio_prenorm`` from the model config. Only ``False``, as released, is ported."""
        super().__init__()
        self.adaLN_modulation = AdaLNModulation(embed_dim, width, 6)
        self.audio_adaLN_modulation = AdaLNModulation(embed_dim, width, 3)
        self.pre_crs_attn_norm = FP32LayerNorm(width)
        self.pre_video_crs_attn_norm = FP32LayerNorm(width)
        self.attn = SelfAttention(width, heads)
        self.cross_attn = TextCrossAttention(width, heads)
        self.audio_cross_attn = AudioCrossAttention(
            width, audio_width, heads, audio_prenorm=audio_prenorm
        )
        self.ffn = SwiGLU(width)

    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        audio: torch.Tensor,
        t: torch.Tensor,
        rotary: Rotary3D,
    ) -> torch.Tensor:
        """Map the BF16 ``[B, N, C]`` state of ``T`` latent frames to the state of the next block.

        ``text`` is BF16 ``[B, 512, C]`` with zeroed padding, ``audio`` BF16 ``[B, T, 32, A]`` and
        ``t`` the FP32 ``[B, T, embed_dim]`` timestep embedding, both with the conditioning latent.
        ``rotary`` has the table of the grid and gives ``T``.
        """
        if audio.shape[2:3] != (AUDIO_TOKENS,):
            raise ValueError(f"expected {AUDIO_TOKENS} audio tokens, got {tuple(audio.shape)}")
        frames = rotary.layout.latent_shape[1]
        shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = self.adaLN_modulation(t)
        update = self.attn(modulate(x, shift, scale, frames=frames), rotary)
        x = gated_residual(x, update, gate, frames=frames)
        x = add_text_attention(
            x,
            text,
            norm=self.pre_crs_attn_norm,
            attention=self.cross_attn,
            frames=frames,
            fixed_frames=1,
        )
        x = audio_sublayer(
            x,
            audio,
            t,
            frames=frames,
            norm=self.pre_video_crs_attn_norm,
            attention=self.audio_cross_attn,
            adaln=self.audio_adaLN_modulation,
        )
        update = self.ffn(modulate(x, mlp_shift, mlp_scale, frames=frames))
        return gated_residual(x, update, mlp_gate, frames=frames)
