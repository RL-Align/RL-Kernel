# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""PyTorch reference for the two local vocabulary-parallel embedding operations."""

from __future__ import annotations

import torch
from typing_extensions import override

from rl_engine.ops.embedding.vocab_parallel_embedding import (
    LocalWeightSpec,
    VocabParallelEmbeddingKernels,
    VocabParallelEmbeddingOp,
)


class PyTorchKernels(VocabParallelEmbeddingKernels):
    """Reference lookup and ordered gradient accumulation for a single shard."""

    @staticmethod
    @override
    def lookup_local(local_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Gather one row per position and zero the rows marked with `-1`.

        Row 0 is a safe temporary index for skipped positions. Explicitly
        filling those positions with positive zero gives the TP sum zero
        bytes even when row 0 contains negative values or NaNs.
        """
        safe_ids = local_ids.clamp_min(0)
        rows = weight.index_select(0, safe_ids)
        skipped = (local_ids < 0).unsqueeze(-1)
        return rows.masked_fill_(skipped, 0)

    @staticmethod
    @override
    def reduce_local_grad_weight(
        local_ids: torch.Tensor,
        grad_rows: torch.Tensor,
        *,
        weight_spec: LocalWeightSpec,
    ) -> torch.Tensor:
        """Group equal ids stably and accumulate one occurrence per group at a time.

        For `local_ids=[2, -1, 2, -1]`, `owned` contains input positions `[0, 2]`.
        Both gradients contribute to weight row 2. Excluding the skipped
        positions before gathering also keeps their gradients out of the sum.

        Each run of equal IDs has a starting offset in the sorted rows.
        For `sorted_ids=[1, 1, 1, 3, 3]`, the runs have `tokens=[1, 3]`,
        `counts=[3, 2]` and `starts=[0, 3]`.

        On CUDA, `nonzero()` synchronizes with the host. When a local ID
        repeats, `.tolist()` also copies the schedule to the host once
        before the stage loop. Gradients stay on the device and accumulate
        in FP32 in the original token order.
        """
        grad_weight = grad_rows.new_zeros(weight_spec.shape, dtype=weight_spec.dtype)
        owned = (local_ids >= 0).nonzero(as_tuple=True)[0]
        if owned.numel() == 0:
            return grad_weight

        # Stable sorting preserves the original order of equal local IDs.
        owned_ids = local_ids.index_select(0, owned)
        sorted_ids, id_order = owned_ids.sort(stable=True)

        # Map indices in owned_ids back to the original positions in grad_rows.
        source_positions = owned.index_select(0, id_order)
        rows = grad_rows.index_select(0, source_positions).float()

        # starts[i] indexes the first contribution to local weight row tokens[i].
        tokens, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
        starts = counts.cumsum(0) - counts

        # Seed from +0, then fold each token's rows in their original order.
        sums = 0.0 + rows.index_select(0, starts)
        if tokens.numel() < sorted_ids.numel():
            repeated = (counts > 1).nonzero(as_tuple=True)[0]
            # Equal-length groups write different rows. Their relative order
            # is immaterial, unlike the order of contributions within a group.
            repeated_counts = counts.index_select(0, repeated)
            sorted_counts, length_order = repeated_counts.sort()
            active = repeated.index_select(0, length_order)
            lengths, finished = torch.unique_consecutive(sorted_counts, return_counts=True)
            # Counts [2, 2, 5] give stages [(2, 2), (5, 1)]. After the second
            # contribution, only the last group still needs rows 3 through 5.
            stages = torch.stack((lengths, finished), dim=1).tolist()
            offset = 1
            for length, n_finished in stages:
                first = starts.index_select(0, active)
                partial = sums.index_select(0, active)
                for position in range(offset, length):
                    row_indices = first + position
                    partial.add_(rows.index_select(0, row_indices))
                sums.index_copy_(0, active, partial)
                active = active[n_finished:]
                offset = length
        final_rows = sums.to(weight_spec.dtype)
        return grad_weight.index_copy_(0, tokens, final_rows)


class PyTorchVocabParallelEmbeddingOp(VocabParallelEmbeddingOp):
    """Use PyTorch for the local lookup and ordered weight gradient."""

    def __init__(self) -> None:
        """Bind both shard-local operations to `PyTorchKernels`."""
        super().__init__(family="pytorch", kernels=PyTorchKernels)
