# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Embedding lookup over a contiguous vocabulary shard with replicated TP activations."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from rl_engine.contracts.operators.logprob import ShardingSpec


class _VocabParallelEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, local_ids, weight, tp_group, op):
        rows = op.lookup_local(local_ids, weight)
        if tp_group is not None and dist.get_world_size(tp_group) > 1 and rows.numel():
            # Exactly one rank owns each live token. Summing its bytes with zeros
            # copies the row, preserving signed zeros and NaN payloads as well.
            dist.all_reduce(rows.view(torch.uint8), op=dist.ReduceOp.SUM, group=tp_group)
        ctx.save_for_backward(local_ids)
        ctx.weight_shape = tuple(weight.shape)
        ctx.weight_dtype = weight.dtype
        ctx.reduce_local_grad_weight = op.reduce_local_grad_weight
        return rows

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (local_ids,) = ctx.saved_tensors
        # The upstream gradient is replicated across TP. Each owner consumes it
        # once, in flattened token order, and writes only its own weight shard.
        grad_weight = ctx.reduce_local_grad_weight(
            local_ids,
            grad_output.reshape(-1, ctx.weight_shape[1]).contiguous(),
            weight_shape=ctx.weight_shape,
            weight_dtype=ctx.weight_dtype,
        )
        return None, grad_weight, None, None


class VocabParallelEmbeddingOp(torch.nn.Module):
    """Gather replicated activations from local embedding weights.

    All group members supply the same token_ids, token_mask, vocabulary bounds
    and upstream gradients. An omitted group denotes TP=1. False mask entries
    produce zeros and may contain arbitrary ids, including padded vocabulary ids.
    """

    family = "pytorch"

    @staticmethod
    def lookup_local(local_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        rows = F.embedding(local_ids.clamp_min(0), weight)
        return rows.masked_fill_((local_ids < 0).unsqueeze(-1), 0)

    @staticmethod
    def reduce_local_grad_weight(
        local_ids: torch.Tensor,
        grad_rows: torch.Tensor,
        *,
        weight_shape: tuple[int, int],
        weight_dtype: torch.dtype,
    ) -> torch.Tensor:
        grad_weight = grad_rows.new_zeros(weight_shape, dtype=weight_dtype)
        owned = (local_ids >= 0).nonzero(as_tuple=True)[0]
        if owned.numel() == 0:
            return grad_weight

        sorted_ids, order = local_ids.index_select(0, owned).sort(stable=True)
        rows = grad_rows.index_select(0, owned.index_select(0, order)).float()
        tokens, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
        starts = counts.cumsum(0) - counts

        # Seed from +0, then fold each token's rows in their original order.
        sums = 0.0 + rows.index_select(0, starts)
        if tokens.numel() < sorted_ids.numel():
            repeated = (counts > 1).nonzero(as_tuple=True)[0]
            lengths, order = counts.index_select(0, repeated).sort()
            active = repeated.index_select(0, order)
            lengths, finished = torch.unique_consecutive(lengths, return_counts=True)
            # Retire equal-length groups together. Only surviving groups take
            # part in later additions, even if one token dominates the batch.
            offset = 1
            for length, n_finished in torch.stack((lengths, finished), dim=1).tolist():
                first = starts.index_select(0, active)
                partial = sums.index_select(0, active)
                for position in range(offset, length):
                    partial.add_(rows.index_select(0, first + position))
                sums.index_copy_(0, active, partial)
                active = active[n_finished:]
                offset = length
        return grad_weight.index_copy_(0, tokens, sums.to(weight_dtype))

    def forward(
        self,
        token_ids: torch.Tensor,
        weight: torch.Tensor,
        *,
        sharding: ShardingSpec,
        tp_group: dist.ProcessGroup | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rank = 0 if tp_group is None else dist.get_rank(tp_group)
        world = 1 if tp_group is None else dist.get_world_size(tp_group)
        if (rank, world) != (sharding.tp_rank, sharding.tp_world_size):
            raise ValueError("sharding rank and world size must match the tensor-parallel group")
        if weight.ndim != 2 or weight.size(0) != sharding.local_vocab_size or weight.size(1) < 1:
            raise ValueError("weight must have shape [local_vocab_size, hidden] with hidden > 0")
        if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError("embedding weight must use fp16, bf16, or fp32")
        if token_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("embedding token_ids must use int32 or int64")
        if token_ids.device != weight.device:
            raise ValueError("token_ids and weight must share a device")
        if token_mask is not None:
            if token_mask.dtype != torch.bool:
                raise TypeError("token_mask must be boolean")
            if token_mask.shape != token_ids.shape or token_mask.device != token_ids.device:
                raise ValueError("token_mask must match token_ids shape and device")

        ids = token_ids.reshape(-1).long()
        valid = (ids >= 0) & (ids < sharding.real_vocab_size)
        owned = (ids >= sharding.local_vocab_start) & (ids < sharding.local_vocab_end)
        if token_mask is not None:
            active = token_mask.reshape(-1)
            valid = valid | ~active
            owned = owned & active
        torch._assert_async(valid.all(), "active token_ids must be in the real vocabulary")
        local_ids = torch.where(owned, ids - sharding.local_vocab_start, -1)
        rows = _VocabParallelEmbedding.apply(local_ids, weight, tp_group, self)
        return rows.reshape(*token_ids.shape, weight.size(1))
