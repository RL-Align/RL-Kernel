# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kandinsky 6.0 Lite attention, with the self-attention and text attention sublayers.

Rows 14 (attention, video self-attention) and 16 (text attention) of RFC #1209. Reference: Diffusers
at ``ef7ba9b21e62e9d6febe970c1c2f59be0c8f3098``, ``Kandinsky6Attention`` and the start of
``Kandinsky6FusedTransformerDecoderBlock.forward``. The operators keep its order,
dtypes and memory layout, because all three can change bits.

WS1 tiers: *reduction* for each linear and norm, *elementwise* for the rotation, *attention* for
the attention. Correct code can miss some of them, with the bits of the reference. In BF16:

- With the approved kernels, the Q and K gradients of the attention. With the released weights they
  missed for independent random tokens too, and the V gradient once in 126 runs. The V gradient can
  also miss if the tokens share a vector, such as an AdaLN shift, or if 218 queries attend to 32,400
  keys. The math kernel of PyTorch 2.13.0 met the tier on the same inputs. With norm weights of 1
  and a padding mask, all three met it for random tokens and prompts of 300 and 30 tokens, each
  graded on its own keys. For prompts of 2 to 5 tokens the Q gradient missed there too, at 51,840
  queries with up to 1.71 times the allowed error, and in single runs with up to 100 keys. Graded
  over all keys of a batch, K and V missed, mostly because padded rows of zeros lower the RMS.
- The weight gradient of a linear, on the GPU, when the tokens of a sample share a large vector, as
  video tokens of the released model can do, and their gradients add up to about zero: the rounding
  errors of the large terms remain.

In FP32:

- In that last case, the Q and K gradients of the attention, also with the math kernel, the weight
  and bias gradients of a linear, and the gate gradient of the residual.
- The gradient of the rotation against exact angles, seen at 218 audio and at 30,780 video tokens,
  because the table is FP32. Against the table's own angles it met the tier.

Not checked: autocast; NaN and Inf, also in padded text rows, where they can make the output NaN;
whether the values belong to this stream and sublayer.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rl_engine.models.kandinsky.av_rope import apply_cross_attention_rope
from rl_engine.models.kandinsky.time_modulation import (
    ModulationParams,
    _describe,
    _require_per_sample,
    apply_gate_sum,
    modulated_norm,
)

# Written out, because PyTorch's default depends on its version: for BF16 inputs, 2.4.1 and 2.6.0
# use the BF16 epsilon, and 2.8.0, 2.10.0, 2.12.0 and 2.13.0 this one (measured on the CPU).
QK_NORM_EPS = torch.finfo(torch.float32).eps

_KERNEL_OPERATOR_PREFIX = "aten::_scaled_dot_product_"
# Operator names after the prefix -> names of ``strict_cuda_profile.ATTENTION_KERNELS``.
_KERNEL_BY_OPERATOR = {
    "flash_attention": "flash",
    "efficient_attention": "mem_efficient",
    "attention_math": "math",
    "cudnn_attention": "cudnn",
}
_FIRST_MARK, _LAST_MARK = (f"record_attention_kernels: {x}" for x in ("start", "end"))


class AttentionInputError(ValueError):
    """Raised when the configuration or an input of the attention is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AttentionInputError(message)


def _require_states(value: Any, name: str, width: int) -> None:
    _require(
        isinstance(value, Tensor)
        and value.is_floating_point()
        and value.dim() == 3
        and value.numel() > 0
        and value.shape[2] == width,
        f"{name} must be a non-empty floating point [B, T, {width}] tensor, got {_describe(value)}",
    )


def _require_tensor(
    value: Any, name: str, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> None:
    _require(
        isinstance(value, Tensor)
        and tuple(value.shape) == shape
        and value.dtype == dtype
        and value.device == device,
        f"{name} must be {dtype} with shape {shape} on {device}, got {_describe(value)}",
    )


class KandinskyAttention(nn.Module):
    """Attention with one Q and one K RMSNorm for all heads, with the checkpoint's parameter names.

    The Lite config has ``width`` 1792 for video and 896 for audio, and ``head_dim`` 64.
    ``context_width`` is the width of the K/V input, ``width`` if not given.
    """

    def __init__(self, width: int, head_dim: int, *, context_width: int | None = None) -> None:
        super().__init__()
        context_width = width if context_width is None else context_width
        sizes = {"width": width, "head_dim": head_dim, "context_width": context_width}
        for name, value in sizes.items():
            _require(
                isinstance(value, int) and not isinstance(value, bool) and value > 0,
                f"{name} must be a positive integer, got {value!r}",
            )
        _require(head_dim % 2 == 0, f"head_dim must be even for the rotation, got {head_dim}")
        _require(width % head_dim == 0, f"width {width} must be a multiple of head_dim {head_dim}")
        self.width = width
        self.head_dim = head_dim
        self.context_width = context_width
        self.to_query = nn.Linear(width, width)
        self.to_key = nn.Linear(context_width, width)
        self.to_value = nn.Linear(context_width, width)
        self.query_norm = nn.RMSNorm(head_dim, eps=QK_NORM_EPS)
        self.key_norm = nn.RMSNorm(head_dim, eps=QK_NORM_EPS)
        self.out_layer = nn.Linear(width, width)

    def check_inputs(
        self,
        hidden: Tensor,
        context: Tensor,
        *,
        query_rope: Tensor | None = None,
        key_rope: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> None:
        """Raise ``AttentionInputError`` for inputs or weights that ``forward`` would reject."""
        _require_states(hidden, "hidden", self.width)
        _require_states(context, "context (hidden if not given)", self.context_width)
        dtype, device = hidden.dtype, hidden.device
        batch, keys = hidden.shape[0], context.shape[1]
        _require_tensor(context, "context", (batch, keys, self.context_width), dtype, device)
        # Each weight: PyTorch computes garbage, without an error, from one left on ``meta``.
        for name, weight in self.named_parameters():
            # The factors of a LoRA adapter stay FP32. The others are like ``hidden``.
            wanted = torch.float32 if ".lora_" in name else dtype
            _require(
                weight.device == device and weight.dtype == wanted,
                f"{name} must be {wanted} on {device}, got {_describe(weight)}",
            )
        _require(
            (query_rope is None) == (key_rope is None),
            "query_rope and key_rope must be given together or not at all",
        )
        if query_rope is not None:
            for name, rope, rows in (
                ("query_rope", query_rope, hidden.shape[1]),
                ("key_rope", key_rope, keys),
            ):
                # Exact, because ``apply_rotary`` broadcasts a table with one row.
                shape = (rows, 1, self.head_dim // 2, 2, 2)
                _require_tensor(rope, name, shape, torch.float32, device)
        if mask is not None:
            _require_tensor(mask, "mask", (batch, keys), torch.bool, device)
            # This waits for the GPU. ``meta`` tensors have no values.
            _require(
                mask.is_meta or bool(mask.any(1).all()),
                "mask must keep at least one key for each sample",
            )

    def forward(
        self,
        hidden: Tensor,
        context: Tensor | None = None,
        *,
        query_rope: Tensor | None = None,
        key_rope: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Return the ``[B, T, width]`` update of ``hidden``, before its gate.

        K and V come from ``context``, ``[B, Tk, context_width]``, or from ``hidden`` without one.
        The tables of row 13 are FP32 ``[tokens, 1, head_dim / 2, 2, 2]``, one row for each token,
        image tail included. ``mask`` is bool ``[B, Tk]``, True for the keys to attend to.

        The inputs, and the dtype and device of the weights, are checked before anything runs. Not
        checked: a forgotten context if both widths are equal, two forgotten tables, a table of
        the right length for other positions, and an inverted mask that leaves a key.
        """
        context = hidden if context is None else context
        self.check_inputs(hidden, context, query_rope=query_rope, key_rope=key_rope, mask=mask)
        heads = (-1, self.head_dim)
        query = self.query_norm(self.to_query(hidden).unflatten(-1, heads))
        key = self.key_norm(self.to_key(context).unflatten(-1, heads))
        value = self.to_value(context).unflatten(-1, heads)
        if query_rope is not None and key_rope is not None:
            query, key = apply_cross_attention_rope(
                query, key, query_rope=query_rope, key_rope=key_rope
            )
        out = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=None if mask is None else mask[:, None, None],
        )
        return self.out_layer(out.transpose(1, 2).flatten(-2))


def self_attention_residual(
    x: Tensor, params: ModulationParams, attention: KandinskyAttention, table: Tensor
) -> Tensor:
    """Normalize and modulate ``x``, and add the gated self-attention to it, as a new tensor.

    ``params`` is ``modulation.video.self_attention`` or ``modulation.audio.self_attention`` of
    row 12, and ``table`` the rotary table of the same stream. All inputs are checked before the
    attention runs.
    """
    _require(isinstance(table, Tensor), f"table must be a tensor, got {_describe(table)}")
    hidden = modulated_norm(x, params)
    _require_per_sample(params.gate, "gate", x)
    return apply_gate_sum(x, attention(hidden, query_rope=table, key_rope=table), params.gate)


class TextAttentionOutput(NamedTuple):
    """The new state of a stream, and the modulated state that its text attention received."""

    state: Tensor
    query_input: Tensor


def text_attention_residual(
    x: Tensor,
    params: ModulationParams,
    attention: KandinskyAttention,
    text: Tensor,
    *,
    mask: Tensor | None,
) -> TextAttentionOutput:
    """Normalize and modulate ``x``, and add the gated attention to ``text`` to it, without RoPE.

    ``params`` is ``modulation.video.cross_attention`` or ``modulation.audio.cross_attention`` of
    row 12, and ``attention`` the ``cross_attention`` of the same block and stream. ``text`` is
    ``[B, Tk, C]``, the text states of the same stream. ``mask`` is bool ``[B, Tk]``, True for the
    tokens of the prompt, and the same for both streams. It has no default: pass None only if no
    prompt of the batch is padded, as the pinned pipeline does.

    The exchange of row 17 takes the keys and values of the other stream from ``query_input``, not
    from the new state. Gradients flow through both outputs.

    The bits of a full prompt can depend on its batch, so compare them only for the same batch. On
    CUDA in BF16, a shorter prompt beside it brings a mask, and so the memory-efficient kernel
    instead of flash. The number of samples alone can change bits too, also of the linears.

    All inputs are checked before the attention runs. Not checked: None for a padded prompt, an
    inverted or shifted mask that leaves a key, another attention of the same width, and whether
    ``text`` belongs to this prompt and step.
    """
    _require(isinstance(text, Tensor), f"text must be a tensor, got {_describe(text)}")
    hidden = modulated_norm(x, params)
    _require_per_sample(params.gate, "gate", x)
    out = attention(hidden, text, mask=mask)
    return TextAttentionOutput(apply_gate_sum(x, out, params.gate), hidden)


@contextmanager
def record_attention_kernels() -> Iterator[list[str]]:
    """Record which kernels PyTorch's ``scaled_dot_product_attention`` runs in the block.

    The list has one name per kernel call, in time order, and is filled when the block ends. Use one
    block for each forward pass: until its end, the CPU events of all operators stay in memory.
    Names are those of ``ATTENTION_KERNELS``, with the suffix ``_backward`` for a backward; ``math``
    has no backward of its own. Any other kernel, such as those of the CPU, keeps its operator name.

    The list is not judged here. It is empty if no such call ran in this Python thread, so a caller
    must also check that it is not: calls from other Python threads are not recorded. PyTorch runs
    one profiler at a time, so another one can take the events of this block. ``RuntimeError`` is
    raised if another one runs at the start, or if names were lost because another one started,
    ended or paused the recording. A pause that was over before the end of the block is not seen.
    """
    if torch.autograd._profiler_enabled():
        raise RuntimeError("record_attention_kernels cannot start while another profiler runs")
    names: list[str] = []
    # A dispatch mode does not see the kernel under ``inference_mode``.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as run:
        with torch.profiler.record_function(_FIRST_MARK):
            pass
        yield names
        with torch.profiler.record_function(_LAST_MARK):
            pass
    events = run.events()
    if not {_FIRST_MARK, _LAST_MARK} <= {event.name for event in events}:
        raise RuntimeError("another profiler interrupted record_attention_kernels: names are lost")
    events = [e for e in events if e.name.startswith(_KERNEL_OPERATOR_PREFIX)]
    for event in sorted(events, key=lambda e: e.time_range.start):
        operator = event.name.removesuffix("_backward")
        suffix = event.name[len(operator) :]
        kernel = _KERNEL_BY_OPERATOR.get(operator[len(_KERNEL_OPERATOR_PREFIX) :], operator)
        names.append(kernel + suffix)


__all__ = [
    "QK_NORM_EPS",
    "AttentionInputError",
    "KandinskyAttention",
    "TextAttentionOutput",
    "record_attention_kernels",
    "self_attention_residual",
    "text_attention_residual",
]
