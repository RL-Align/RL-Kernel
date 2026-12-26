# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kandinsky 6.0 Lite feed-forward sublayer of the video and the audio stream (RFC #1209 row 18).

Reference: Diffusers at ``ef7ba9b21e62e9d6febe970c1c2f59be0c8f3098``, the end of
``Kandinsky6FusedTransformerDecoderBlock.forward`` and ``FeedForward(activation_fn="gelu",
bias=False)``. The operators keep its order and dtypes, because both change bits.

WS1 tiers: *reduction* for the norm with its modulation and for each linear, *elementwise* for the
GELU and the residual. In BF16 correct code can miss the tier of a weight gradient, as the reference
does, when the tokens of a sample share a large vector, as video tokens of the released model can,
and their gradients add up to about zero: the rounding errors of the large terms remain. The whole
feed-forward can do so with few tokens. For one linear we saw it only on the GPU, with about 900
tokens or more in the call. The BF16 tiers do not see a tanh GELU on the inputs of the tests; FP32
and the bits of the reference do.

Not checked: autocast; whether the state is the one after the audio-video exchange, and whether the
values belong to this stream and sublayer, which row 19 must ensure. The bits of a token can depend
on the number of tokens and samples in the call.
"""

from __future__ import annotations

from typing import cast

import torch.nn.functional as F
from torch import Tensor, nn

from rl_engine.models.kandinsky.time_modulation import (
    ModulationParams,
    _require_like,
    _require_per_sample,
    _require_positive_int,
    _require_tokens,
    apply_gate_sum,
    modulated_norm,
)


class _GeluProjection(nn.Module):
    """The first linear and the exact GELU."""

    def __init__(self, width: int, inner: int) -> None:
        super().__init__()
        self.proj = nn.Linear(width, inner, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(self.proj(x))


class FeedForward(nn.Module):
    """Linear, exact GELU and linear, without bias, with the checkpoint's parameter names.

    The Lite config has ``width`` 1792 and ``inner`` 7168 for video, 896 and 3584 for audio.
    """

    def __init__(self, width: int, inner: int) -> None:
        super().__init__()
        self.width = _require_positive_int(width, "width")
        _require_positive_int(inner, "inner")
        self.net = nn.Sequential(
            _GeluProjection(width, inner),
            nn.Identity(),  # the reference's dropout of 0.0; keeps the name ``net.2``
            nn.Linear(inner, width, bias=False),
        )

    def forward(self, hidden: Tensor) -> Tensor:
        """Return the ``[B, T, width]`` update of a normalized state, before its gate.

        Not checked: whether ``hidden`` is normalized and modulated, and NaN and Inf.
        """
        _require_tokens(hidden, "hidden")
        # Both weights: PyTorch computes garbage, without an error, from one left on ``meta``.
        for name in ("0.proj", "2"):
            linear = cast(nn.Linear, self.net.get_submodule(name))
            _require_like(hidden, "hidden", linear.weight, (*hidden.shape[:2], self.width))
        return self.net(hidden)


def feed_forward_residual(x: Tensor, params: ModulationParams, feed_forward: FeedForward) -> Tensor:
    """Normalize and modulate ``x``, and add the gated feed-forward to it, as a new tensor.

    ``params`` is ``modulation.video.feed_forward`` or ``modulation.audio.feed_forward`` of row 12.
    All inputs are checked before the feed-forward runs.
    """
    hidden = modulated_norm(x, params)
    _require_per_sample(params.gate, "gate", x)
    return apply_gate_sum(x, feed_forward(hidden), params.gate)


__all__ = ["FeedForward", "feed_forward_residual"]
