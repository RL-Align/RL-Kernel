# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Joint attention of a sequence-sharded image and a replicated text by head redistribution.

Gradient rule for the replicated text: the gradient of a text tensor is *complete*.
Every rank holds the same bytes, the gradient of the sum of all ranks' losses. So the
head selection gathers in backward and the head gather selects in backward; neither
adds. The sum over ranks happens once, in ``gather_sequence`` at the image loss.
Summing here as well would multiply the text gradient by SP in every block.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from rl_engine.distributed.algorithms.sequence_parallel import SequenceParallelLayout, _check_group

_QKV = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
_Attention = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, "torch.Tensor | None"], torch.Tensor
]


def _all_to_all(rows, send, receive, group):
    output = rows.new_empty((sum(receive), *rows.shape[1:]))
    # Exact per-peer row counts: ragged shards need no padding on the wire.
    dist.all_to_all_single(output, rows.contiguous(), receive, send, group=group)
    return output


class _AllToAllRows(torch.autograd.Function):
    """Exchange dimension-0 blocks; backward is the reverse exchange."""

    @staticmethod
    def forward(ctx, rows, send, receive, group):
        ctx.send, ctx.receive, ctx.group = send, receive, group
        return _all_to_all(rows, send, receive, group)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        return _all_to_all(gradient, ctx.receive, ctx.send, ctx.group), None, None, None


def _own_heads(value, layout):
    heads = value.size(-2) // layout.world_size
    return value.narrow(-2, layout.rank * heads, heads).contiguous()


def _gather_heads(value, layout, group):
    heads = value.movedim(-2, 0).contiguous()
    output = heads.new_empty((heads.size(0) * layout.world_size, *heads.shape[1:]))
    dist.all_gather_into_tensor(output, heads, group=group)
    return output.movedim(0, -2).contiguous()


class _SelectTextHeads(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, layout, group):
        ctx.layout, ctx.group = layout, group
        return _own_heads(value, layout)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        return _gather_heads(gradient, ctx.layout, ctx.group), None, None


class _GatherTextHeads(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, layout, group):
        ctx.layout = layout
        return _gather_heads(value, layout, group)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        return _own_heads(gradient, ctx.layout), None, None


def _validate(image_qkv, text_qkv, key_mask, layout):
    image, text = image_qkv[0], text_qkv[0]
    if image.ndim != 4 or text.ndim != 4:
        raise ValueError("Q/K/V must have shape [B,S,H,D]")
    for name, stream in (("image", image_qkv), ("text", text_qkv)):
        if any(value.shape != stream[0].shape for value in stream):
            raise ValueError(f"{name} Q, K and V must have the same shape")
    if any(
        value.dtype != image.dtype or value.device != image.device
        for value in (*image_qkv, *text_qkv)
    ):
        raise ValueError("image and text Q/K/V must share dtype and device")
    if image.size(0) != text.size(0) or image.shape[2:] != text.shape[2:]:
        raise ValueError("image and text must share batch, heads and head size")
    if image.size(1) != layout.local_length:
        raise ValueError("local image length does not match the layout")
    if text.size(1) < 1:
        raise ValueError("text must be nonempty")
    if image.size(2) % layout.world_size:
        raise ValueError(f"{image.size(2)} heads do not divide over SP={layout.world_size}")
    joint_length = text.size(1) + layout.sequence_length
    if key_mask is not None and tuple(key_mask.shape) != (image.size(0), joint_length):
        raise ValueError(f"key_mask must have shape [B,K]={(image.size(0), joint_length)}")


def ulysses_joint_attention(
    image_qkv: _QKV,
    text_qkv: _QKV,
    key_mask: torch.Tensor | None,
    attention: _Attention,
    layout: SequenceParallelLayout,
    *,
    group: dist.ProcessGroup | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(image, text)`` attention outputs, byte-equal to one GPU's.

    ``image_qkv`` holds this rank's rows ``[B, S_local, H, D]``, ``text_qkv`` the full
    replicated rows ``[B, T, H, D]``. ``attention(q, k, v, key_mask)`` gets the whole
    sequence ``[text, image]`` for ``H / SP`` heads as ``[B, T + S, H / SP, D]`` and
    returns the same shape. It must treat every head independently of the others.

    The image output keeps this rank's rows; the text output is complete on every rank.
    All ranks must take part in forward and backward. The text output's gradient must
    follow the rule in the module docstring.
    """
    _check_group(layout, group)
    _validate(image_qkv, text_qkv, key_mask, layout)
    text_length = text_qkv[0].size(1)
    world_size, local_length = layout.world_size, layout.local_length
    if world_size == 1:
        q, k, v = (torch.cat(pair, dim=1) for pair in zip(text_qkv, image_qkv, strict=True))
        text_out, image_out = attention(q, k, v, key_mask).split(
            (text_length, layout.sequence_length), dim=1
        )
        return image_out, text_out

    lengths = [
        SequenceParallelLayout(layout.sequence_length, world_size, rank).local_length
        for rank in range(world_size)
    ]
    own = [local_length] * world_size
    heads = image_qkv[0].size(2) // world_size

    # Q, K and V travel in one message. Peer p receives head group p of these rows.
    image = torch.stack(image_qkv)  # [3, B, S_local, H, D]
    blocks = image.unflatten(3, (world_size, heads)).permute(3, 2, 0, 1, 4, 5)
    image = _AllToAllRows.apply(blocks.flatten(0, 1), own, lengths, group)
    text = _SelectTextHeads.apply(torch.stack(text_qkv), layout, group)
    # Rank order is sequence order, so the received rows are already in place.
    q, k, v = torch.cat((text, image.movedim(0, 2)), dim=2).unbind(0)

    text_out, image_out = attention(q, k, v, key_mask).split(
        (text_length, layout.sequence_length), dim=1
    )
    blocks = _AllToAllRows.apply(image_out.movedim(1, 0), lengths, own, group)
    image_out = blocks.unflatten(0, (world_size, local_length)).permute(2, 1, 0, 3, 4).flatten(2, 3)
    return image_out.contiguous(), _GatherTextHeads.apply(text_out, layout, group)
