# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kandinsky 6.0 Lite text states of the video and the audio stream (RFC #1209 row 44).

Reference: Diffusers at ``ef7ba9b21e62e9d6febe970c1c2f59be0c8f3098``, the text part of
``Kandinsky6Transformer3DModel.forward`` and ``Kandinsky6TransformerEncoderBlock``. Each stream
projects the Qwen token states, applies a LayerNorm, and runs its own text blocks: self-attention
with the padding mask and a 1D RoPE, then the feed-forward, both modulated by its time embedding.

WS1 tiers: *reduction* for the projection, the LayerNorm and the modulation, *elementwise* for the
rotary table. A whole stream is no single operation: RFC section 3, rules 2 and 3, compare its
states and gradients with the official pipeline, whose bits it has. The tests also compare it with
the *attention* tier, as an extra check. With released weights and real Qwen states, correct code
can miss that tier in both dtypes, for the states and the gradients.

Not checked: autocast; NaN and Inf, which can reach valid tokens from a padded one; and what
``KandinskyTextStreams.forward`` names.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

from rl_engine.models.kandinsky.attention import (
    KandinskyAttention,
    _require,
    _require_states,
    _require_tensor,
    self_attention_residual,
)
from rl_engine.models.kandinsky.av_rope import KandinskyRoPE1D
from rl_engine.models.kandinsky.stream_mlp import FeedForward, feed_forward_residual
from rl_engine.models.kandinsky.time_modulation import (
    Kandinsky6Modulation,
    Kandinsky6TextEmbeddings,
    KandinskyTimeModulationOutput,
    ModulationParams,
    _describe,
    _require_positive_int,
)


class TextStates(NamedTuple):
    """The ``[B, L, width]`` text states of both streams. Padded rows hold ordinary values, so every
    attention to these states needs the mask too."""

    video: Tensor
    audio: Tensor


class KandinskyTextBlock(nn.Module):
    """Self-attention and feed-forward of one text block, with the checkpoint's parameter names."""

    def __init__(self, width: int, time_dim: int, inner: int, head_dim: int) -> None:
        super().__init__()
        self.text_modulation = Kandinsky6Modulation(time_dim, width, 6)
        self.attn = KandinskyAttention(width, head_dim)
        self.feed_forward = FeedForward(width, inner)

    def forward(
        self, x: Tensor, time_embedding: Tensor, table: Tensor, *, mask: Tensor | None
    ) -> Tensor:
        """Return the next ``[B, L, width]`` state. ``mask`` is ``[B, L]``, True if valid."""
        attention, feed_forward = (
            ModulationParams(*group.chunk(3, dim=-1))
            for group in self.text_modulation(time_embedding).chunk(2, dim=-1)
        )
        x = self_attention_residual(x, attention, self.attn, table, mask=mask)
        return feed_forward_residual(x, feed_forward, self.feed_forward)


class KandinskyTextStreams(nn.Module):
    """The text path of both streams, with the names that the checkpoint has at its root.

    The arguments are those of the checkpoint's config; ``head_dim`` is the sum of ``axes_dims``.
    """

    def __init__(
        self,
        *,
        in_text_dim: int,
        model_dim: int,
        time_dim: int,
        ff_dim: int,
        model_dim_a: int,
        time_dim_a: int,
        ff_dim_a: int,
        head_dim: int = 64,
        num_text_blocks: int = 2,
    ) -> None:
        super().__init__()
        _require_positive_int(num_text_blocks, "num_text_blocks")

        def blocks(width: int, time_dim: int, inner: int) -> nn.ModuleList:
            return nn.ModuleList(
                KandinskyTextBlock(width, time_dim, inner, head_dim) for _ in range(num_text_blocks)
            )

        self.in_text_dim, self.time_dim, self.time_dim_a = in_text_dim, time_dim, time_dim_a
        self.video_text_embeddings = Kandinsky6TextEmbeddings(in_text_dim, model_dim)
        self.video_text_transformer_blocks = blocks(model_dim, time_dim, ff_dim)
        self.audio_text_embeddings = Kandinsky6TextEmbeddings(in_text_dim, model_dim_a)
        self.audio_text_transformer_blocks = blocks(model_dim_a, time_dim_a, ff_dim_a)
        # One table for both, since the heads are equally wide, without the frequency scale of the
        # audio tokens. Built on the CPU, so that a module created on ``meta`` has its values.
        self.text_rope = KandinskyRoPE1D(head_dim, device="cpu")

    def _check_inputs(
        self, text: Tensor, time_embeddings: KandinskyTimeModulationOutput, mask: Tensor | None
    ) -> None:
        _require_states(text, "text", self.in_text_dim)
        dtype, device = text.dtype, text.device
        _require(
            isinstance(time_embeddings, KandinskyTimeModulationOutput),
            "time_embeddings must be a KandinskyTimeModulationOutput, "
            f"got {_describe(time_embeddings)}",
        )
        for stream, width in (("video", self.time_dim), ("audio", self.time_dim_a)):
            name, shape = f"time_embeddings.{stream}", (len(text), width)
            _require_tensor(getattr(time_embeddings, stream), name, shape, dtype, device)
        if mask is not None:
            _require_tensor(mask, "mask", tuple(text.shape[:2]), torch.bool, device)
            # As in each attention, but before any block runs. It is one more wait for the GPU.
            _require(bool(mask.any(1).all()), "mask must keep at least one key for each sample")
        # Each weight: PyTorch computes garbage, without an error, from one left on ``meta``.
        for name, weight in self.named_parameters():
            _require_tensor(weight, name, tuple(weight.shape), dtype, device)

    def forward(
        self,
        text: Tensor,
        time_embeddings: KandinskyTimeModulationOutput,
        *,
        mask: Tensor | None,
    ) -> TextStates:
        """Return the text states for this timestep. Nothing is kept for the next call.

        ``text`` is ``[B, L, in_text_dim]``, ``time_embeddings`` the output of row 12 for the same
        samples, and ``mask`` is bool ``[B, L]``, True for valid tokens, or None if no prompt is
        padded. A mask that is all True is passed on, as in the reference; it can select another
        attention kernel, and so other bits, than None.

        All inputs, and the dtype and device of the weights, are checked before anything runs. Not
        checked: text, a mask or a time embedding of another prompt, step, sample or stream, None
        for a padded prompt, and an inverted mask that leaves a key.
        """
        self._check_inputs(text, time_embeddings, mask)
        table = self.text_rope(torch.arange(text.shape[1], device=text.device))
        states = []
        for stream, time_embedding in zip(TextStates._fields, time_embeddings, strict=True):
            x = getattr(self, f"{stream}_text_embeddings")(text)
            for block in getattr(self, f"{stream}_text_transformer_blocks"):
                x = block(x, time_embedding, table, mask=mask)
            states.append(x)
        return TextStates(*states)


__all__ = ["KandinskyTextBlock", "KandinskyTextStreams", "TextStates"]
