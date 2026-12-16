# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Embedding lookup over a contiguous vocabulary shard with replicated TP activations."""

from __future__ import annotations

from typing import Protocol

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from rl_engine.contracts.operators.logprob import ShardingSpec

# Both backends accept the same input dtypes. The benchmark also uses the
# weight dtypes to expose the supported precisions on its command line.
SUPPORTED_WEIGHT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_TOKEN_ID_DTYPES = (torch.int32, torch.int64)
_TOKEN_MASK_DTYPE = torch.bool


class VocabParallelEmbeddingKernels(Protocol):
    """Local operations on one vocabulary shard.

    Both methods receive the same flattened ids. An id of -1 marks either a
    masked position or a token owned by another rank. The caller handles TP
    communication, so a backend only needs the local row indices.
    """

    def lookup_local(self, local_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Gather flattened local ids into a fresh contiguous [tokens, hidden] tensor.

        Copy rows from the possibly strided weight shard bit for bit in its dtype.
        Write all-zero bytes for every -1 so the TP sum preserves the owner's bits.
        """
        ...

    def reduce_local_grad_weight(
        self,
        local_ids: torch.Tensor,
        grad_rows: torch.Tensor,
        *,
        weight_shape: tuple[int, int],
        weight_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return a local gradient with the weight shard's shape and dtype.

        Ignore -1 and leave untouched rows zero. For each owned id, accumulate
        its contributions from the possibly strided grad_rows in flattened token
        order, starting at FP32 positive zero. Cast once to weight_dtype.
        """
        ...


class _VocabParallelEmbedding(torch.autograd.Function):
    """Combine local lookups in forward and route gradients to the owning shard."""

    @staticmethod
    def forward(
        ctx,
        local_ids: torch.Tensor,
        weight: torch.Tensor,
        tp_group: dist.ProcessGroup | None,
        kernels: VocabParallelEmbeddingKernels,
    ) -> torch.Tensor:
        rows = kernels.lookup_local(local_ids, weight)
        if tp_group is not None and dist.get_world_size(tp_group) > 1 and rows.numel():
            # Every rank participates, even when all its local ids are -1.
            # Only the owner supplies bytes for a live row, so each byte sum fits
            # in uint8 and copies the original bits, including -0 and NaN payloads.
            dist.all_reduce(rows.view(torch.uint8), op=dist.ReduceOp.SUM, group=tp_group)

        # Row assignments and shard metadata suffice to compute the gradient.
        # Capture this lookup's reducer even if the caller changes backends.
        ctx.save_for_backward(local_ids)
        ctx.weight_shape = tuple(weight.shape)
        ctx.weight_dtype = weight.dtype
        ctx.reduce_local_grad_weight = kernels.reduce_local_grad_weight
        return rows

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor) -> tuple[None, torch.Tensor, None, None]:
        (local_ids,) = ctx.saved_tensors
        # Each rank already has every token's upstream gradient. A second TP
        # sum would count the same gradients once per rank. Only repeated ids
        # within the local shard need to be reduced.
        grad_weight = ctx.reduce_local_grad_weight(
            local_ids,
            grad_output.reshape(-1, ctx.weight_shape[1]),
            weight_shape=ctx.weight_shape,
            weight_dtype=ctx.weight_dtype,
        )
        return None, grad_weight, None, None


class VocabParallelEmbeddingOp(torch.nn.Module):
    """Gather replicated activations from local embedding weights.

    All group members supply the same token_ids, token_mask, vocabulary bounds
    and upstream gradients. An omitted group denotes TP=1. False mask entries
    produce zeros and may contain arbitrary ids, including padded vocabulary ids.

    The registry constructs a backend-specific subclass. Its family labels
    benchmark results and its kernels implement both local operations.
    """

    def __init__(self, *, family: str, kernels: VocabParallelEmbeddingKernels) -> None:
        super().__init__()
        self.family = family
        self.kernels = kernels

    def forward(
        self,
        token_ids: torch.Tensor,
        weight: torch.Tensor,
        *,
        sharding: ShardingSpec,
        tp_group: dist.ProcessGroup | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Replace each token id with a hidden vector, preserving all input axes."""
        ids, active = _validate_and_flatten(token_ids, weight, sharding, tp_group, token_mask)
        local_ids = _to_local_ids(ids, active, sharding)
        rows = _VocabParallelEmbedding.apply(local_ids, weight, tp_group, self.kernels)
        return rows.reshape(*token_ids.shape, weight.size(1))


def _validate_and_flatten(
    token_ids: torch.Tensor,
    weight: torch.Tensor,
    sharding: ShardingSpec,
    tp_group: dist.ProcessGroup | None,
    token_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Validate the TP shard and return flattened global ids and their optional mask."""
    rank = 0 if tp_group is None else dist.get_rank(tp_group)
    world = 1 if tp_group is None else dist.get_world_size(tp_group)
    if (rank, world) != (sharding.tp_rank, sharding.tp_world_size):
        raise ValueError("sharding rank and world size must match the tensor-parallel group")
    if weight.ndim != 2 or weight.size(0) != sharding.local_vocab_size or weight.size(1) < 1:
        raise ValueError("weight must have shape [local_vocab_size, hidden] with hidden > 0")
    if weight.dtype not in SUPPORTED_WEIGHT_DTYPES:
        raise TypeError(
            f"embedding weight must have dtype in {SUPPORTED_WEIGHT_DTYPES}, got {weight.dtype}"
        )
    if token_ids.dtype not in _TOKEN_ID_DTYPES:
        raise TypeError("embedding token_ids must use int32 or int64")
    if token_ids.device != weight.device:
        raise ValueError("token_ids and weight must share a device")
    if token_mask is not None:
        if token_mask.dtype != _TOKEN_MASK_DTYPE:
            raise TypeError("token_mask must be boolean")
        if token_mask.shape != token_ids.shape or token_mask.device != token_ids.device:
            raise ValueError("token_mask must match token_ids shape and device")

    ids = token_ids.reshape(-1).long()
    active = None if token_mask is None else token_mask.reshape(-1)
    # Shards can include padding rows. Only the real vocabulary is addressable
    # by active tokens, while masked positions may carry arbitrary sentinel ids.
    valid = (ids >= 0) & (ids < sharding.real_vocab_size)
    if active is not None:
        valid = valid | ~active
    torch._assert_async(valid.all(), "active token_ids must be in the real vocabulary")
    return ids, active


def _to_local_ids(
    ids: torch.Tensor, active: torch.Tensor | None, sharding: ShardingSpec
) -> torch.Tensor:
    """Map active tokens owned by this rank to local rows and all other positions to -1."""
    # Keep one slot per global token so every rank reduces the same positions.
    owned = (ids >= sharding.local_vocab_start) & (ids < sharding.local_vocab_end)
    if active is not None:
        owned = owned & active
    return torch.where(owned, ids - sharding.local_vocab_start, -1)
