# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""PyTorch reference for the two local vocabulary-parallel embedding operations."""

from __future__ import annotations

import torch
from typing_extensions import override

from rl_engine.ops.embedding.vocab_parallel_embedding import (
    VocabParallelEmbeddingKernels,
    VocabParallelEmbeddingOp,
)


class PyTorchKernels(VocabParallelEmbeddingKernels):
    """Reference lookup and ordered gradient accumulation for a single shard."""

    @staticmethod
    @override
    def lookup_local(local_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # Row zero is a safe index for -1. Overwrite those slots explicitly
        # because multiplication by zero could retain a sign or propagate NaNs.
        rows = weight.index_select(0, local_ids.clamp_min(0))
        return rows.masked_fill_((local_ids < 0).unsqueeze(-1), 0)

    @staticmethod
    @override
    def reduce_local_grad_weight(
        local_ids: torch.Tensor,
        grad_rows: torch.Tensor,
        *,
        weight_shape: tuple[int, int],
        weight_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Group equal ids stably and accumulate one occurrence per group at a time."""
        grad_weight = grad_rows.new_zeros(weight_shape, dtype=weight_dtype)
        owned = (local_ids >= 0).nonzero(as_tuple=True)[0]
        if owned.numel() == 0:
            return grad_weight

        # Stable sorting preserves flattened input order within each group.
        # starts[i] indexes the first contribution to local weight row tokens[i].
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
            # Sorting by count only changes the order between groups. Advance
            # all remaining groups to the next completion point, then retire
            # the finished prefix so a single frequent id cannot keep it active.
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


class PyTorchVocabParallelEmbeddingOp(VocabParallelEmbeddingOp):
    def __init__(self) -> None:
        super().__init__(family="pytorch", kernels=PyTorchKernels)
