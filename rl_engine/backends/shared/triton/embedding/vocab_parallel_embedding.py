# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Triton lookup and ordered weight gradients for a local vocabulary shard."""

import torch
import triton
import triton.language as tl
from typing_extensions import override

from rl_engine.ops.embedding.vocab_parallel_embedding import (
    VocabParallelEmbeddingKernels,
    VocabParallelEmbeddingOp,
)

# Match the accelerator types accepted by TritonEmbeddingOp. PyTorch also
# reports ROCm tensors as "cuda". The registry chooses the default backend.
_SUPPORTED_DEVICE_TYPES = ("cuda", "hip", "xpu", "musa")
_MAX_FWD_BLOCK_H = 1024
_MAX_BWD_BLOCK_H = 128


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
    # Each program copies one hidden tile for one flattened token position.
    # Use 64-bit offsets for large, potentially transposed vocabulary shards.
    position = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * block_h + tl.arange(0, block_h)
    token = tl.load(local_ids + position)
    owned = (token >= 0) & (token < vocab)
    # Mask the load itself so an unowned row contributes all-zero bytes
    # even if the weight shard contains signed zeros or NaNs.
    offsets = token * stride_vocab + columns.to(tl.int64) * stride_hidden
    values = tl.load(weight + offsets, mask=owned & (columns < hidden), other=0.0)
    tl.store(rows + position * hidden + columns, values, mask=columns < hidden)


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
):
    cursor = tl.program_id(0)
    token = tl.load(sorted_ids + cursor)
    previous = tl.load(sorted_ids + cursor - 1, mask=cursor > 0, other=-1)
    # Equal ids are contiguous. Only the first position in a run owns this
    # gradient tile, so no other program can race with its final store.
    if (token < 0) | (token >= vocab) | (token == previous):
        return

    columns = tl.program_id(1) * block_h + tl.arange(0, block_h)
    column_offsets = columns.to(tl.int64) * stride_hidden
    total = tl.zeros((block_h,), tl.float32)
    current = token
    # positions maps sorted slots back to the original, possibly strided
    # gradient rows. The stable sort fixes the FP32 addition order per id.
    while current == token:
        position = tl.load(positions + cursor)
        offsets = position * stride_position + column_offsets
        row = tl.load(grad_rows + offsets, mask=columns < hidden, other=0.0)
        total += row.to(tl.float32)
        cursor += 1
        # The end sentinel cannot equal an owned id, including local row zero.
        current = tl.load(sorted_ids + cursor, mask=cursor < n_tokens, other=-1)

    tl.store(grad_weight + token * hidden + columns, total, mask=columns < hidden)


class TritonKernels(VocabParallelEmbeddingKernels):
    """Launch shard-local Triton kernels on the input device."""

    @staticmethod
    @override
    def lookup_local(local_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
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
        weight_shape: tuple[int, int],
        weight_dtype: torch.dtype,
    ) -> torch.Tensor:
        vocab, hidden = weight_shape
        n_tokens = local_ids.numel()
        grad_weight = grad_rows.new_zeros(weight_shape, dtype=weight_dtype)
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
                vocab,
                hidden,
                grad_rows.stride(0),
                grad_rows.stride(1),
                block_h=block_h,
            )
        return grad_weight


class TritonVocabParallelEmbeddingOp(VocabParallelEmbeddingOp):
    def __init__(self) -> None:
        super().__init__(family="triton", kernels=TritonKernels)
