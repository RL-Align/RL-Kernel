# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Triton lookup and weight gradients for a local vocabulary shard."""

import torch
import triton

from rl_engine.backends.shared.triton.embedding.embedding import (
    _embedding_fwd,
    _embedding_grad_weight,
)
from rl_engine.ops.embedding.vocab_parallel_embedding import VocabParallelEmbeddingOp


class TritonVocabParallelEmbeddingOp(VocabParallelEmbeddingOp):
    family = "triton"

    @staticmethod
    def lookup_local(local_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        vocab, hidden = weight.shape
        n_tokens = local_ids.numel()
        rows = weight.new_empty((n_tokens, hidden))
        if n_tokens:
            with torch.get_device_module(weight.device).device(weight.device):
                # The existing gather writes zeros for the -1 non-owner sentinel.
                _embedding_fwd[(n_tokens,)](
                    local_ids.contiguous(),
                    weight.contiguous(),
                    rows,
                    n_tokens,
                    vocab,
                    hidden=hidden,
                    block_h=triton.next_power_of_2(hidden),
                )
        return rows

    @staticmethod
    def reduce_local_grad_weight(
        local_ids: torch.Tensor,
        grad_rows: torch.Tensor,
        *,
        weight_shape: tuple[int, int],
        weight_dtype: torch.dtype,
    ) -> torch.Tensor:
        with torch.get_device_module(grad_rows.device).device(grad_rows.device):
            return _embedding_grad_weight(
                local_ids, grad_rows, weight_shape=weight_shape, weight_dtype=weight_dtype
            )
