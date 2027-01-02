# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Causal GDN state handoff across context-parallel sequence partitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import torch
import torch.distributed as dist

from rl_engine.distributed.transports.gdn_state import GDNState, GDNStateChannel

GDNLayout = Literal["contiguous", "zigzag"]
"""Contiguous stripes or Megatron's mirrored pair of blocks per CP rank."""


@dataclass(frozen=True)
class GDNChunk:
    """One nonempty, contiguous run of a packed sequence on its owning rank."""

    sequence: int
    """Index in sequence_lengths and in the initial state banks."""

    rank: int
    """Owner within the CP group, independent of global process placement."""

    start: int
    """First row in this rank's padded input, including earlier sequences."""

    end: int
    """Exclusive local row bound. Padding is never included."""

    @property
    def rows(self) -> slice:
        """Slice local QKV and the corresponding token-wise gates identically."""
        return slice(self.start, self.end)


@dataclass(frozen=True)
class GDNChunkResult:
    """A local kernel's output and updated one-sequence state."""

    output: torch.Tensor
    """GDN values [valid_rows, value_heads, value_dim] in QKV dtype."""

    state: GDNState
    """Both banks after consuming precisely the valid rows in this chunk."""


class GDNChunkOp(Protocol):
    """Device-specific causal convolution and recurrence supplied by the caller."""

    def __call__(
        self, chunk: GDNChunk, mixed_qkv: torch.Tensor, state: GDNState, /
    ) -> GDNChunkResult:
        """Consume a valid slice and return fresh state without mutating inputs."""
        ...


@dataclass(frozen=True)
class GDNCPResult:
    """The rank-local part of the packed output and the states finished here."""

    output: torch.Tensor
    """[local_rows, value_heads, value_dim] with zeros in padding rows."""

    final_states: dict[int, GDNState]
    """Sequence index to one-slot state on its last owner. Empty sequences stay on rank 0."""


@dataclass(frozen=True)
class _SequencePlan:
    """One packed sequence, including the padding reserved on every rank."""

    chunks: tuple[GDNChunk, ...]
    """Nonempty runs in causal order. Adjacent runs have different owners."""

    local_end: int
    """First local row of the next sequence, after this sequence's padding."""


def _plan_sequence(
    sequence: int, length: int, offset: int, world: int, layout: GDNLayout
) -> _SequencePlan:
    """Walk logical time. In zigzag order rank r holds blocks r and 2*world-1-r."""
    parts = 2 if layout == "zigzag" and world > 1 else 1
    blocks = world * parts
    width = (length + blocks - 1) // blocks
    chunks: list[GDNChunk] = []
    for block in range(blocks):
        valid = min(width, length - block * width)
        if valid <= 0:
            break
        second_half = block >= world
        rank = blocks - 1 - block if second_half else block
        start = offset + (width if second_half else 0)
        end = start + valid
        # The two middle blocks share an owner and are adjacent in its local buffer.
        if chunks and chunks[-1].rank == rank:
            start = chunks.pop().start
        chunks.append(GDNChunk(sequence, rank, start, end))
    return _SequencePlan(tuple(chunks), offset + parts * width)


def _validate_inputs(
    mixed_qkv: torch.Tensor,
    state: GDNState,
    lengths: tuple[int, ...],
    world: int,
    layout: GDNLayout,
) -> list[_SequencePlan]:
    """Plan every sequence and validate storage before starting communication."""
    if layout not in ("contiguous", "zigzag"):
        raise ValueError(f"layout must be contiguous or zigzag, got {layout!r}")
    if any(type(length) is not int or length < 0 for length in lengths):
        raise ValueError(f"sequence_lengths must be nonnegative integers, got {lengths}")
    if mixed_qkv.ndim != 2 or mixed_qkv.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(
            f"expected FP32/BF16/FP16 mixed_qkv [rows, channels], got "
            f"{mixed_qkv.shape}, {mixed_qkv.dtype}"
        )
    plans = []
    rows = 0
    for sequence, length in enumerate(lengths):
        plan = _plan_sequence(sequence, length, rows, world, layout)
        plans.append(plan)
        rows = plan.local_end
    if mixed_qkv.size(0) != rows:
        raise ValueError(
            f"expected {rows} local rows for {lengths}, {layout=}, {world=}, "
            f"got mixed_qkv.shape={mixed_qkv.shape}"
        )
    conv, recurrent = state.conv, state.recurrent
    if (
        conv.ndim != 3
        or conv.shape[:2] != (len(lengths), mixed_qkv.size(1))
        or min(conv.shape[1:]) < 1
        or conv.dtype not in (torch.float32, torch.bfloat16, torch.float16)
    ):
        raise ValueError(
            f"expected FP32/BF16/FP16 conv [{len(lengths)}, {mixed_qkv.size(1)}, width-1], "
            f"got {conv.shape}, {conv.dtype}"
        )
    if (
        recurrent.ndim != 4
        or recurrent.size(0) != len(lengths)
        or min(recurrent.shape[1:]) < 1
        or recurrent.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError(
            f"expected FP32/BF16 recurrent [{len(lengths)}, HV, V, K], "
            f"got {recurrent.shape}, {recurrent.dtype}"
        )
    if conv.device != mixed_qkv.device or recurrent.device != mixed_qkv.device:
        raise ValueError(
            f"mixed_qkv and state must share a device, got {mixed_qkv.device}, "
            f"{conv.device}, {recurrent.device}"
        )
    return plans


def _validate_result(
    chunk: GDNChunk, result: GDNChunkResult, qkv: torch.Tensor, template: GDNState
) -> None:
    """Catch a wrong payload before it can be sent with a mismatched wire format."""
    output_shape = (qkv.size(0), *template.recurrent.shape[1:3])
    for name, value, shape, dtype in (
        ("output", result.output, output_shape, qkv.dtype),
        ("conv", result.state.conv, template.conv.shape, template.conv.dtype),
        ("recurrent", result.state.recurrent, template.recurrent.shape, template.recurrent.dtype),
    ):
        if value.shape != shape or value.dtype != dtype or value.device != qkv.device:
            raise ValueError(
                f"{chunk} expected {name} {shape}, {dtype}, {qkv.device}, "
                f"got {value.shape}, {value.dtype}, {value.device}"
            )


def run_gdn_cp(
    mixed_qkv: torch.Tensor,
    initial_state: GDNState,
    *,
    sequence_lengths: tuple[int, ...],
    run_chunk: GDNChunkOp,
    cp_group: dist.ProcessGroup | None = None,
    layout: GDNLayout = "zigzag",
) -> GDNCPResult:
    """Run local GDN chunks in sequence order, handing off both states at each cut.

    All CP ranks supply matching global lengths, layout, bank formats and grad mode.
    Rank 0 supplies the initial values. Other ranks use the banks as templates.
    Pass an explicit group for CP > 1. None runs a single rank without distributed
    initialization. In training, backpropagate once through the local result on
    every participating rank, including ranks with zero local loss.
    """
    rank = 0 if cp_group is None else dist.get_rank(cp_group)
    world = 1 if cp_group is None else dist.get_world_size(cp_group)
    if not 0 <= rank < world:
        raise ValueError(f"caller must belong to cp_group, got {rank=}, {world=}")
    plans = _validate_inputs(mixed_qkv, initial_state, sequence_lengths, world, layout)
    channel = (
        GDNStateChannel(cp_group, initial_state) if cp_group is not None and world > 1 else None
    )

    pieces: list[torch.Tensor] = []
    final_states: dict[int, GDNState] = {}
    heads, value_dim = initial_state.recurrent.shape[1:3]
    cursor = 0
    has_local_tokens = False
    for sequence, plan in enumerate(plans):
        template = initial_state.select(sequence)
        chunks = plan.chunks
        if not chunks and rank == 0:
            final_states[sequence] = GDNState(template.conv.clone(), template.recurrent.clone())
        for index, chunk in enumerate(chunks):
            if chunk.rank != rank:
                continue
            has_local_tokens = True
            if index == 0:
                state = template
            else:
                assert channel is not None
                state = channel.receive(chunks[index - 1].rank)
            qkv = mixed_qkv[chunk.rows]
            result = run_chunk(chunk, qkv, state)
            _validate_result(chunk, result, qkv, template)
            pieces.append(result.output)
            cursor = chunk.end
            if index + 1 == len(chunks):
                final_states[sequence] = result.state
            else:
                assert channel is not None
                channel.send(result.state, chunks[index + 1].rank)
        # Each rank's valid rows form a prefix of its allocation for this sequence.
        if cursor < plan.local_end:
            pieces.append(mixed_qkv.new_zeros(plan.local_end - cursor, heads, value_dim))
        cursor = plan.local_end

    if not has_local_tokens:
        # Keep a zero gradient to an empty or wholly padded input without ever
        # reading a padding value (it may be NaN).
        pieces.append(mixed_qkv[:0].reshape(0, heads, value_dim))
    output = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
    if channel is not None:
        output = channel.ordered_output(output)
        final_states = {
            seq: GDNState(
                channel.ordered_output(state.conv), channel.ordered_output(state.recurrent)
            )
            for seq, state in final_states.items()
        }
    return GDNCPResult(output, final_states)
