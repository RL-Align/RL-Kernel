# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Audio-video exchange of a Kandinsky 6.0 Lite block (RFC #1209 row 17).

Reference: Diffusers at ``ef7ba9b21e62e9d6febe970c1c2f59be0c8f3098``, the part of
``Kandinsky6FusedTransformerDecoderBlock.forward`` between the text attention and the feed-forward,
with ``ca_rope``, ``cross_gates`` and ``fix_modulation`` on, as in the Lite config.

The attention of row 14 and the FP32 steps of row 18 do the arithmetic; ``attention.py`` names the
WS1 tiers and the gradients that can miss them. The gate gradient can miss its tier in FP32, if the
updates of all tokens are nearly equal and their gradients add up to about zero. A block with only
one stream has no exchange.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from rl_engine.models.kandinsky.attention import (
    KandinskyAttention,
    _require,
    _require_states,
    _require_tensor,
)
from rl_engine.models.kandinsky.time_modulation import (
    CrossModulationParams,
    ModulationParams,
    _describe,
    _require_per_sample,
    apply_gate_sum,
    modulated_norm,
)


@dataclass(frozen=True, kw_only=True)
class AVStream:
    """What the exchange reads from one stream. ``state`` and ``context`` are ``[B, T, C]``.

    ``state`` is the state after the residual of the text attention. ``context`` is the query input
    of that text attention: the state before it, normalized, with the shift and scale of the text
    attention, not those of the exchange. The other stream takes its K and V from it. ``rope`` is
    the FP32 table of row 13 for the tokens of this stream, image tail included.
    """

    state: Tensor
    context: Tensor
    rope: Tensor


def exchange_audio_video(
    va_attention: KandinskyAttention,
    av_attention: KandinskyAttention,
    *,
    video: AVStream,
    audio: AVStream,
    modulation: CrossModulationParams,
) -> tuple[Tensor, Tensor]:
    """Return the new video and audio states, each with the gated update from the other stream.

    ``va_attention`` (``va_cross_attention`` of the block) updates the video from the audio, and
    ``av_attention`` the audio from the video. ``modulation`` is the result of row 12's
    ``cross_modulation``, with ``cross_gates`` and ``fix_modulation`` on. Each gate comes from the
    module of the other direction: ``av.gate`` has the width of the video and ``va.gate`` that of
    the audio. Both directions read only the supplied tensors, which stay unchanged.

    All inputs, and the dtype and device of every weight, are checked before the first attention
    runs. Not checked, because shape and dtype can be right: ``state`` and ``context`` exchanged, or
    one of them detached, a state from another point of the block, a context from after the text
    attention or without its norm, shift and scale, a table for other positions, with another
    frequency scale or other contents, shift and scale exchanged, values of the text attention,
    another block or time embedding, an attention of another block, and samples in another order. If
    both streams have the same width, exchanged modules or gates also pass, and exchanged tables if
    both have the same number of tokens. NaN, Inf and autocast are not checked.
    """
    for name, stream, attention in (("video", video, va_attention), ("audio", audio, av_attention)):
        _require(isinstance(stream, AVStream), f"{name} must be an AVStream, got {type(stream)}")
        state, context = stream.state, stream.context
        _require_states(state, f"{name}.state", attention.width)
        _require(context is not state, f"{name}.context is {name}.state, not the text query input")
        _require_tensor(context, f"{name}.context", tuple(state.shape), state.dtype, state.device)
        # Without both tables the attention would rotate nothing.
        _require(
            isinstance(stream.rope, Tensor),
            f"{name}.rope must be a tensor, got {_describe(stream.rope)}",
        )
    x, y = video.state, audio.state
    _require(
        (len(x), x.dtype, x.device) == (len(y), y.dtype, y.device),
        "video and audio must have the same batch size, dtype and device, got "
        f"{_describe(x)} and {_describe(y)}",
    )
    _require(
        isinstance(modulation, CrossModulationParams)
        and all(isinstance(params, ModulationParams) for params in modulation),
        "modulation must be CrossModulationParams of two ModulationParams",
    )
    va, av = modulation
    _require_per_sample(av.gate, "av.gate, for the video,", video.state)
    _require_per_sample(va.gate, "va.gate, for the audio,", audio.state)
    # Each attention checks its own inputs again, but the second one only after the first has run.
    va_attention.check_inputs(
        video.state, audio.context, query_rope=video.rope, key_rope=audio.rope
    )
    av_attention.check_inputs(
        audio.state, video.context, query_rope=audio.rope, key_rope=video.rope
    )
    video_query = modulated_norm(video.state, va)
    audio_query = modulated_norm(audio.state, av)

    from_audio = va_attention(
        video_query, audio.context, query_rope=video.rope, key_rope=audio.rope
    )
    from_video = av_attention(
        audio_query, video.context, query_rope=audio.rope, key_rope=video.rope
    )
    return (
        apply_gate_sum(video.state, from_audio, av.gate),
        apply_gate_sum(audio.state, from_video, va.gate),
    )


__all__ = ["AVStream", "exchange_audio_video"]
