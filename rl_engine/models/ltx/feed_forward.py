# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LTX-2.5 feed-forward sublayer of the video and the audio stream (RFC #1208 row 17).

Reference: Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642 (Apache-2.0 code):
``feed_forward.py``, ``gelu_approx.py`` and the end of ``BasicAVTransformerBlock.forward`` in
``ltx_core/model/transformer``. The tensor operations keep the reference's order and dtypes, because
both change bits. That is its pipeline path, without autocast and without ``torch.compile``.

Each operation has a WS1 tier (``docs/contracts/ws1-numerical-precision-standard.md``) on the inputs
that it receives, for its value and its gradients: a linear is a *reduction*, and the GELU is
*elementwise*. ``adaln.py`` and ``self_attention.py`` name those of the norm, the modulation and the
residual.

In BF16 the whole feed-forward can miss the *reduction* tier with correct code, as in the reference:
a weight gradient sums over the tokens, and if its terms cancel, their rounding errors remain. In
our runs, with tokens that share a vector and cotangents that add up to about zero, it reached 2.3
times the limit at the full length and 4.1 times with 3 tokens. Each operation stayed below 0.21
times. With independent random tokens the whole reached 0.28 times.

No tier is defined for the whole sublayer in BF16, where the roundings of all steps add up. With a
state of RMS 2^-10 its value reached 1.1 times the *reduction* limit in our runs. (RTX PRO 6000
Blackwell, driver 580.105.08, torch 2.13.0.)

On the inputs of the tests, the BF16 tiers do not see an exact GELU in place of the approximation.
They can see it at the GELU if most of its inputs are near -3. The strict profile does not record
the GELU. So the FP32 test and the bits of the reference are the checks that show it.

Not checked: autocast, which changes the dtypes; whether the state is the one after the audio-video
exchange, and whether the values belong to this stream and sublayer, which row 18 must ensure.
Row 20 compares ``eps`` and the video bias with the header, which does not name the audio bias. The
bits of a token can depend on the number of tokens in the call.
"""

from __future__ import annotations

from typing import cast

import torch
import torch.nn.functional as F

from rl_engine.models.ltx.adaln import (
    ShiftScaleGate,
    _check,
    _require,
    apply_shift_scale,
    state_rms_norm,
)
from rl_engine.models.ltx.checkpoint_identity import COMPONENTS
from rl_engine.models.ltx.self_attention import gated_residual

_PIN = COMPONENTS["transformer"]
# Whether the linears of a stream have a bias in the pinned checkpoint. Its header does not name the
# setting of the audio stream, which row 01 read from the tensors.
FEED_FORWARD_BIAS = {
    "video": _PIN["metadata"]["config"]["transformer"]["ff_bias"],
    "audio": _PIN["implied_config"]["audio_ff_bias"],
}


class _GeluProjection(torch.nn.Module):
    """The first linear and the tanh approximation of the GELU."""

    def __init__(self, width: int, inner: int, bias: bool) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(width, inner, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(x), approximate="tanh")


class FeedForward(torch.nn.Module):
    """Linear, GELU and linear, four times as wide inside, with the checkpoint's parameter names.

    ``bias`` is the stream's entry of ``FEED_FORWARD_BIAS``. It has no default, because the
    reference turns a missing header value into ``True``. Strict loading finds a wrong one.
    """

    def __init__(self, width: int, *, bias: bool) -> None:
        super().__init__()
        _require(isinstance(bias, bool), f"bias must be a bool, got {bias!r}")
        self.width = width
        self.net = torch.nn.Sequential(
            _GeluProjection(width, 4 * width, bias),
            torch.nn.Identity(),
            torch.nn.Linear(4 * width, width, bias=bias),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Return the ``[B, T, width]`` update of a normalized state, before its gate.

        Not checked: whether ``hidden`` is normalized and modulated, and NaN and Inf.
        """
        weight = self.net[2].weight
        _check("hidden", hidden, (None, None, self.width), weight.dtype, weight.device)
        return self.net(hidden)


def feed_forward_residual(
    state: torch.Tensor, values: ShiftScaleGate, feed_forward: FeedForward, *, eps: float
) -> torch.Tensor:
    """Normalize and modulate ``state``, and add the gated feed-forward to it, as a new tensor.

    ``values`` is ``block_values(table, stream, "feed_forward")`` with a value for each token, and
    ``eps`` the header's ``norm_eps``. All inputs are checked before the feed-forward runs.
    """
    hidden = apply_shift_scale(state_rms_norm(state, eps=eps), values.shift, values.scale)
    _check("gate", values.gate, tuple(state.shape), state.dtype, state.device)
    gate = cast(torch.Tensor, values.gate)  # the check above rejects None
    return gated_residual(state, feed_forward(hidden), gate)
