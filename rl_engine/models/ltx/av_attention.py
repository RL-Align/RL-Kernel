# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LTX-2.5 audio-video attention, one direction per call (RFC #1208 row 16).

Reference: Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642 (Apache-2.0 code):
``audio_to_video_attn``, ``video_to_audio_attn`` and their code in ``BasicAVTransformerBlock``
(``ltx_core/model/transformer/transformer.py``), and the ``cross_positional_embeddings`` of
``transformer_args.py``. The tensor operations keep the reference's order and dtypes, because both
change bits. That is its pipeline path, without autocast.

In both directions Q comes from the stream that receives, and K and V from the other one, the
source. Each stream is normalized and modulated with its own values, and rotated with its own table
of the time axis. Attention has no mask.

Each operation has a WS1 tier on the inputs that it receives
(``docs/contracts/ws1-numerical-precision-standard.md``), which ``adaln.py``, ``attention.py``,
``rope.py`` and ``self_attention.py`` name. A whole direction has none in BF16, where the roundings
of all steps add up. With correct code, the gradients of both states, of the modulation values and
of the weights can miss the *attention* tier, and so can those of Q, K and V at the attention.
The gradient of a rotation can miss its *elementwise* tier, because the gradient that reaches it has
a few very large values. No class of inputs is known to be safe.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from rl_engine.models.ltx.adaln import ShiftScaleGate, apply_shift_scale, state_rms_norm
from rl_engine.models.ltx.attention import (
    AUDIO_HEADS,
    AttentionInputError,
    _require,
    _require_tensor,
    _same_kind,
)
from rl_engine.models.ltx.rope import (
    TIME_ROTARY,
    RotaryTable,
    _require_fp32,
    middle_positions,
    rotary_angles,
    rotary_table,
)
from rl_engine.models.ltx.self_attention import HeadAttention, _any_and_all_kept, gated_residual


def time_table(positions: torch.Tensor, dtype: torch.dtype) -> RotaryTable:
    """Return the table of one stream for both directions, from its start and end positions.

    ``positions`` is FP32 ``[B, 3, T, 2]`` for video and ``[B, 1, T, 2]`` for audio. Only axis 0 is
    used, the time in seconds. ``dtype`` is the one of the states. Call this once per model call, on
    the device of the states.

    Not checked: the order of the axes and the units, which only the values show, and whether the
    positions were cast to BF16 and back. Row 29 must keep them in FP32.
    """
    fits = isinstance(positions, torch.Tensor) and positions.ndim == 4
    fits = fits and positions.shape[1] in (1, 3) and positions.shape[-1] == 2
    _require_fp32(positions, "positions", "[B, 1 or 3, T, 2]", fits)
    angles = rotary_angles(middle_positions(positions[:, :1]), AUDIO_HEADS, TIME_ROTARY)
    return rotary_table(angles, AUDIO_HEADS, dtype)


def _require_state(x: torch.Tensor, name: str, width: int) -> None:
    _require_tensor(x, name)
    _require(
        x.ndim == 3 and x.shape[-1] == width and x.numel() > 0 and x.is_floating_point(),
        f"{name} must be a nonempty floating-point [B, T, {width}] tensor, "
        f"got {x.dtype} {tuple(x.shape)}",
    )


class CrossAttention(HeadAttention):
    """``audio_to_video_attn`` or ``video_to_audio_attn`` of a block.

    Both have ``AUDIO_HEADS``. ``query_width`` is the width of the stream that receives, and
    ``context_width`` that of the source: 4096 for video and 2048 for audio.
    """

    def forward(
        self,
        hidden: torch.Tensor,
        context: torch.Tensor,
        query_table: RotaryTable,
        context_table: RotaryTable,
    ) -> torch.Tensor:
        """Return the ``[B, T, query_width]`` update of ``hidden``, before its gate.

        Not checked: whether ``hidden`` and ``context`` are normalized and modulated.
        """
        _require_state(hidden, "hidden", self.query_width)
        _require_state(context, "context", self.context_width)
        v = self.to_v(context)
        return self.to_out(self._attend(hidden, context, v, query_table, context_table))


class AVInput(NamedTuple):
    """What one stream brings to a direction.

    ``state`` is the ``[B, T, D]`` state before the exchange. ``values`` are the ``av_values`` of
    this stream for this direction, and ``table`` is its ``time_table``.
    """

    state: torch.Tensor
    values: ShiftScaleGate
    table: RotaryTable


def _modulated(x: AVInput, eps: float) -> torch.Tensor:
    normed = state_rms_norm(x.state, eps=eps)
    return apply_shift_scale(normed, x.values.shift, x.values.scale)


def av_residual(
    attention: CrossAttention,
    receiver: AVInput,
    source: AVInput,
    *,
    keep: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the receiver's state after one direction. No state is changed in place.

    ``keep`` is the CPU ``[B]`` row of ``GuidancePlan.keep_mask`` for this block and direction. A
    sample with 0 keeps its values, but NaN and Inf of its update still spread. If all are 0,
    nothing is computed and ``receiver.state`` itself is returned. The values, the tables and
    ``source.state`` are then not looked at, and the weights get no gradient.

    The gate is the one of ``receiver.values``. That of ``source.values`` is not looked at.

    The states should be contiguous, which row 18 must ensure. A transposed one is accepted and can
    give other bits, in the reference too.

    Not checked, and row 18 must bind it: whether ``source.state`` is the state before the exchange.
    One that the other direction has already updated looks the same. Nor whether the module, the
    values and ``keep`` belong to this block and direction, and whether the tables are swapped if
    both streams have the same number of tokens.
    """
    _require(
        isinstance(attention, CrossAttention),
        f"attention must be a CrossAttention, got {type(attention).__name__}",
    )
    for name, x in (("receiver", receiver), ("source", source)):
        _require(isinstance(x, AVInput), f"{name} must be an AVInput, got {type(x).__name__}")
    state = receiver.state
    _require_state(state, "receiver.state", attention.query_width)
    any_kept, all_kept = _any_and_all_kept(keep, state.shape[0])
    if not any_kept:
        return state

    _require_state(source.state, "source.state", attention.context_width)
    _require(
        source.state.shape[0] == state.shape[0] and _same_kind(source.state, state),
        f"source.state must have the batch, dtype and device of receiver.state, {state.shape[0]}, "
        f"{state.dtype} on {state.device}, got {source.state.shape[0]}, {source.state.dtype} on "
        f"{source.state.device}",
    )
    for name, x in (("receiver", receiver), ("source", source)):
        # A plain tuple in the reference's order would swap shift and scale.
        _require(
            isinstance(x.values, ShiftScaleGate),
            f"{name}.values must be a ShiftScaleGate, got {type(x.values).__name__}",
        )
    gate = receiver.values.gate
    if not isinstance(gate, torch.Tensor):
        raise AttentionInputError(
            f"receiver.values.gate must be a tensor, got {type(gate).__name__}"
        )
    shape = (state.shape[0], 1, state.shape[2])
    _require(
        gate.shape == shape and _same_kind(gate, state),
        f"receiver.values.gate must be {state.dtype} {shape} on {state.device}, "
        f"got {gate.dtype} {tuple(gate.shape)} on {gate.device}",
    )

    # The reference has one norm_eps for the states and for Q and K.
    hidden = _modulated(receiver, attention.eps)
    context = _modulated(source, attention.eps)
    update = attention(hidden, context, receiver.table, source.table)
    if keep is None or all_kept:
        return gated_residual(state, update, gate, samplewise=True)
    mask = keep.to(state.device, state.dtype).view(-1, 1, 1)
    return gated_residual(state, update * gate, mask, samplewise=True)
