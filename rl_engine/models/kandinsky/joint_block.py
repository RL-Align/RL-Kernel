# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""One paired video and audio block of Kandinsky 6.0 Lite (RFC #1209 row 19).

Reference: Diffusers at ``ef7ba9b21e62e9d6febe970c1c2f59be0c8f3098``,
``Kandinsky6FusedTransformerDecoderBlock`` with ``ca_rope``, ``cross_gates`` and ``fix_modulation``
on, as in the Lite config, and with both streams. Its branches for one stream alone are not built.

The block only connects the sublayers of rows 12 and 14 to 18, which own the arithmetic and the
input checks. ``attention.py``, ``av_exchange.py`` and ``stream_mlp.py`` name the WS1 tiers, and the
gradients that can miss them. In BF16 the roundings of all sublayers add up, so gradients of the
whole block can miss the *attention* tier with the bits of the reference. In FP32 the tests hold the
block to it.
"""

from __future__ import annotations

from torch import Tensor

from rl_engine.models.kandinsky.attention import (
    KandinskyAttention,
    _require,
    self_attention_residual,
    text_attention_residual,
)
from rl_engine.models.kandinsky.av_exchange import AVStream, exchange_audio_video
from rl_engine.models.kandinsky.av_rope import KANDINSKY_LITE_AXES_DIMS
from rl_engine.models.kandinsky.stream_mlp import FeedForward, feed_forward_residual
from rl_engine.models.kandinsky.time_modulation import (
    CrossModulationParams,
    KandinskyDecoderBlockModulation,
    KandinskyFusedBlockModulation,
    _describe,
)

HEAD_DIM = sum(KANDINSKY_LITE_AXES_DIMS)  # 64, also the width of the rotary tables of row 13


class KandinskyStreamBlock(KandinskyDecoderBlockModulation):
    """The modules of one stream. ``KandinskyFusedBlock`` calls them; there is no ``forward``."""

    def __init__(self, model_dim: int, time_dim: int, ff_dim: int) -> None:
        super().__init__(model_dim, time_dim)
        self.self_attention = KandinskyAttention(model_dim, HEAD_DIM)
        self.cross_attention = KandinskyAttention(model_dim, HEAD_DIM)
        self.feed_forward = FeedForward(model_dim, ff_dim)


class KandinskyFusedBlock(KandinskyFusedBlockModulation):
    """A paired block with the checkpoint's parameter names, on top of the modulation of row 12.

    The Lite config has ``model_dim`` 1792, ``ff_dim`` 7168, ``model_dim_a`` 896, ``ff_dim_a`` 3584,
    and 512 for both time embeddings. The released file has FP32 norm and modulation weights: call
    ``cast_to_pinned_precision()`` after loading, and before ``add_lora``, whose factors must stay
    FP32.
    """

    video_dec_block: KandinskyStreamBlock
    audio_dec_block: KandinskyStreamBlock

    def __init__(
        self,
        *,
        model_dim: int,
        time_dim: int,
        ff_dim: int,
        model_dim_a: int,
        time_dim_a: int,
        ff_dim_a: int,
    ) -> None:
        super().__init__(
            model_dim, time_dim, model_dim_a, time_dim_a, cross_gates=True, fix_modulation=True
        )
        self.video_dec_block = KandinskyStreamBlock(model_dim, time_dim, ff_dim)
        self.audio_dec_block = KandinskyStreamBlock(model_dim_a, time_dim_a, ff_dim_a)
        self.va_cross_attention = KandinskyAttention(model_dim, HEAD_DIM, context_width=model_dim_a)
        self.av_cross_attention = KandinskyAttention(model_dim_a, HEAD_DIM, context_width=model_dim)

    def forward(  # type: ignore[override]
        self,
        video: Tensor,
        audio: Tensor,
        video_text: Tensor,
        audio_text: Tensor,
        time_embed: tuple[Tensor, Tensor],
        video_rope: Tensor,
        audio_rope: Tensor,
        text_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Return the new video and audio states. The order of the arguments is the pinned one.

        The states are ``[B, T, C]``, the text states ``[B, Tk, C]`` in the width of their stream,
        and ``time_embed`` is the pair (video, audio) of row 12. The tables of row 13 are FP32, one
        row for each token, image tail included. ``text_mask`` is bool ``[B, Tk]``, True for the
        tokens of the prompt. It has no default: pass None only if no prompt of the batch is padded.

        Each sublayer checks its inputs before its own attention runs, so an error can come after
        earlier sublayers have run. No input is changed. An FP32 time embedding is rounded to the
        dtype of the weights, as in the reference.

        Not checked: None for a padded prompt, an inverted or shifted mask that leaves a key,
        exchanged time embeddings (both have the same width), or those of another prompt or step,
        tables for other positions, text states of another prompt or step, or of different lengths
        without a mask, weights of another block, autocast, NaN and Inf. Also not noticed:
        exchanged tables if both streams have the same number of tokens, exchanged text states if
        they have the same width, and exchanged streams if both hold.
        """
        for name, stream in (("video", video), ("audio", audio)):
            _require(
                isinstance(stream, Tensor),
                f"{name} must be a tensor, because the block needs both streams, "
                f"got {_describe(stream)}",
            )
        values = super().forward(time_embed)
        streams = []
        for part, params, x, text, rope in (
            (self.video_dec_block, values.video, video, video_text, video_rope),
            (self.audio_dec_block, values.audio, audio, audio_text, audio_rope),
        ):
            x = self_attention_residual(x, params.self_attention, part.self_attention, rope)
            out = text_attention_residual(
                x, params.cross_attention, part.cross_attention, text, mask=text_mask
            )
            # The other stream reads the query input of the text attention, not the new state.
            streams.append(AVStream(state=out.state, context=out.query_input, rope=rope))
        video, audio = exchange_audio_video(
            self.va_cross_attention,
            self.av_cross_attention,
            video=streams[0],
            audio=streams[1],
            modulation=CrossModulationParams(values.va, values.av),
        )
        return (
            feed_forward_residual(
                video, values.video.feed_forward, self.video_dec_block.feed_forward
            ),
            feed_forward_residual(
                audio, values.audio.feed_forward, self.audio_dec_block.feed_forward
            ),
        )


__all__ = ["KandinskyFusedBlock", "KandinskyStreamBlock"]
