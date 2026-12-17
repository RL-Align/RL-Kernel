# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Triton lookup and ordered weight gradients for a local vocabulary shard."""

import torch
import triton
import triton.language as tl
from typing_extensions import override

from rl_engine.ops.embedding.vocab_parallel_embedding import (
    LocalWeightSpec,
    VocabParallelEmbeddingKernels,
    VocabParallelEmbeddingOp,
)

_SUPPORTED_DEVICE_TYPES = ("cuda", "hip", "xpu", "musa")
"""Device types accepted by this backend. PyTorch also reports ROCm tensors as `"cuda"`."""

_MAX_FWD_BLOCK_H = 1024
"""Maximum hidden columns copied per program. A width of 2048 needs two tiles."""

_MAX_BWD_BLOCK_H = 128
"""Maximum hidden columns accumulated in FP32 per program during backward."""

_BWD_PREFETCH_ROWS = 8
"""Number of gradient rows loaded together within a long run of one local ID."""


@triton.jit
def _vocab_parallel_embedding_fwd(
    local_ids,
    weight,
    rows,
    vocab,
    hidden,
    stride_vocab,
    stride_hidden,
    block_h: tl.constexpr,
):
    """Copy one hidden tile from a local weight row to its original token position.

    The input uses its actual strides. Repeated IDs read the same weight row
    and write to distinct positions in the contiguous output. A skipped ID
    writes zero bytes without reading the weight table.
    """
    # Use 64-bit offsets for large, potentially transposed vocabulary shards.
    position = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * block_h + tl.arange(0, block_h)
    token = tl.load(local_ids + position)
    owned = (token >= 0) & (token < vocab)
    offsets = token * stride_vocab + columns.to(tl.int64) * stride_hidden
    values = tl.load(weight + offsets, mask=owned & (columns < hidden), other=0.0)
    tl.store(rows + position * hidden + columns, values, mask=columns < hidden)


@triton.jit
def _accumulate_rows(
    positions,
    grad_columns,
    stride_position,
    valid_columns,
    total,
    count: tl.constexpr,
):
    """Prefetch one window of matching rows, then add them to the running FP32 sum."""
    # These tuples are unrolled at compile time. Issue independent position loads
    # first so that fetching one gradient need not wait for the preceding addition.
    source_positions = ()  # type: tuple[tl.tensor, ...]
    for i in tl.static_range(count):
        source_positions += (tl.load(positions + i),)

    rows = ()  # type: tuple[tl.tensor, ...]
    for i in tl.static_range(count):
        row = grad_columns + source_positions[i] * stride_position
        rows += (tl.load(row, mask=valid_columns, other=0.0),)

    # A separate subtotal per window would change FP32 rounding at the boundaries.
    for i in tl.static_range(count):
        total += rows[i].to(tl.float32)
    return total


@triton.jit
def _vocab_parallel_embedding_bwd(
    sorted_ids,
    positions,
    grad_rows,
    grad_weight,
    n_tokens,
    vocab,
    hidden,
    stride_position,
    stride_hidden,
    block_h: tl.constexpr,
    prefetch_rows: tl.constexpr,
):
    """Sum a run of equal local IDs into one hidden tile of the weight gradient.

    Only the first position in each run writes the tile. The stable sort
    preserves the original token order for FP32 accumulation.
    """
    first = tl.program_id(0).to(tl.int64)
    token = tl.load(sorted_ids + first)
    previous = tl.load(sorted_ids + first - 1, mask=first > 0, other=-1)
    if (token < 0) | (token >= vocab) | (token == previous):
        return

    columns = tl.program_id(1) * block_h + tl.arange(0, block_h)
    grad_columns = grad_rows + columns.to(tl.int64) * stride_hidden
    valid_columns = columns < hidden
    total = tl.zeros((block_h,), tl.float32)

    # Read the next ID alongside the first row. Singletons need no further probes.
    cursor = first + 1
    current = tl.load(sorted_ids + cursor, mask=cursor < n_tokens, other=-1)
    total = _accumulate_rows(
        positions + first, grad_columns, stride_position, valid_columns, total, 1
    )
    if current == token:
        # Equal IDs at both ends imply that every row between them matches.
        last = cursor + prefetch_rows - 1
        last_id = tl.load(sorted_ids + last, mask=last < n_tokens, other=-1)
        while last_id == token:
            # Probe the next window while fetching this one's gradient rows.
            last += prefetch_rows
            last_id = tl.load(sorted_ids + last, mask=last < n_tokens, other=-1)
            total = _accumulate_rows(
                positions + cursor,
                grad_columns,
                stride_position,
                valid_columns,
                total,
                prefetch_rows,
            )
            cursor += prefetch_rows

        # Short runs can reuse the ID already read alongside the first row.
        if cursor != first + 1:
            current = tl.load(sorted_ids + cursor, mask=cursor < n_tokens, other=-1)

    # Once a window crosses the run boundary, at most prefetch_rows - 1 rows remain.
    while current == token:
        following = cursor + 1
        current = tl.load(sorted_ids + following, mask=following < n_tokens, other=-1)
        total = _accumulate_rows(
            positions + cursor, grad_columns, stride_position, valid_columns, total, 1
        )
        cursor = following

    # Cast once after both loops so every addition stays in FP32.
    tl.store(
        grad_weight + token * hidden + columns,
        total.to(grad_weight.dtype.element_ty),
        mask=valid_columns,
    )


class TritonKernels(VocabParallelEmbeddingKernels):
    """Launch shard-local Triton kernels on the input device."""

    @staticmethod
    @override
    def lookup_local(local_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Write [n_tokens, hidden] rows on the device that holds this weight shard.

        Grid axis 0 selects a token position and axis 1 selects hidden columns.
        Four positions with hidden=2048 use grid=(4, 2) and 1024 columns per tile.
        """
        if weight.device.type not in _SUPPORTED_DEVICE_TYPES:
            raise ValueError(
                f"Triton embedding requires device type in {_SUPPORTED_DEVICE_TYPES}, "
                f"got {weight.device}"
            )
        vocab, hidden = weight.shape
        n_tokens = local_ids.numel()
        rows = weight.new_empty((n_tokens, hidden))
        if not n_tokens:
            return rows

        block_h = min(_MAX_FWD_BLOCK_H, triton.next_power_of_2(hidden))
        grid = (n_tokens, triton.cdiv(hidden, block_h))
        with torch.get_device_module(weight.device).device(weight.device):
            _vocab_parallel_embedding_fwd[grid](
                local_ids.contiguous(),
                weight,
                rows,
                vocab,
                hidden,
                weight.stride(0),
                weight.stride(1),
                block_h=block_h,
            )
        return rows

    @staticmethod
    @override
    def reduce_local_grad_weight(
        local_ids: torch.Tensor,
        grad_rows: torch.Tensor,
        *,
        weight_spec: LocalWeightSpec,
    ) -> torch.Tensor:
        """Accumulate each local row's gradients in the original token order.

        For local_ids [2, -1, 2, -1], stable sorting yields sorted_ids
        [-1, -1, 2, 2] and positions [1, 3, 0, 2]. The run for row 2
        reads grad_rows[0] followed by grad_rows[2].
        """
        hidden = weight_spec.hidden_size
        n_tokens = local_ids.numel()
        # Only rows with at least one contributing token receive a kernel store.
        grad_weight = grad_rows.new_zeros(weight_spec.shape, dtype=weight_spec.dtype)
        if not n_tokens:
            return grad_weight

        block_h = min(_MAX_BWD_BLOCK_H, triton.next_power_of_2(hidden))
        grid = (n_tokens, triton.cdiv(hidden, block_h))
        with torch.get_device_module(grad_rows.device).device(grad_rows.device):
            # Sort only the ids and their positions. Gathering grad_rows here
            # would copy the full matrix, including rows owned by other ranks.
            sorted_ids, positions = local_ids.sort(stable=True)
            _vocab_parallel_embedding_bwd[grid](
                sorted_ids,
                positions,
                grad_rows,
                grad_weight,
                n_tokens,
                weight_spec.local_vocab_size,
                hidden,
                grad_rows.stride(0),
                grad_rows.stride(1),
                block_h=block_h,
                prefetch_rows=_BWD_PREFETCH_ROWS,
            )
        return grad_weight


class TritonVocabParallelEmbeddingOp(VocabParallelEmbeddingOp):
    """Use Triton for the local lookup and ordered weight gradient."""

    def __init__(self) -> None:
        """Bind both shard-local operations to `TritonKernels`."""
        super().__init__(family="triton", kernels=TritonKernels)
