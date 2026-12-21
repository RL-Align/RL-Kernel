# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU checks for the TP building blocks: shard alignment and the masked embedding lookup."""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.shared.triton.gemm.det_gemm import _build_tree_plan
from rl_engine.distributed.algorithms.tp_linear import (
    check_tp_aligned,
    column_parallel_linear,
    row_parallel_linear,
    vocab_parallel_embedding,
)


@pytest.mark.parametrize("tp", (1, 2, 4, 8))
@pytest.mark.parametrize("size", (1856, 2688, 3712, 4096, 10304, 131072))
def test_aligned_shards_reproduce_the_gemm_tree_leaves(size: int, tp: int) -> None:
    width = check_tp_aligned(size, tp)
    full, shard = _build_tree_plan(size), _build_tree_plan(width)
    starts = tuple(r * width + start for r in range(tp) for start in shard.leaf_starts)
    assert starts == full.leaf_starts
    assert shard.leaf_lengths * tp == full.leaf_lengths


@pytest.mark.parametrize("size, tp", ((100, 8), (2690, 4), (64, 4), (4096, 3), (0, 1), (-32, 1)))
def test_misaligned_shards_are_rejected(size: int, tp: int) -> None:
    with pytest.raises(ValueError):
        check_tp_aligned(size, tp)


@pytest.mark.parametrize("bad", (float("nan"), float("inf"), -1.0))
def test_unowned_tokens_contribute_the_additive_identity(bad: float) -> None:
    shard = torch.ones(4, 3)
    shard[0] = bad
    # The shard owns ids 4..7; ids 1 and 9 belong to other ranks.
    out = vocab_parallel_embedding(torch.tensor([1, 5, 9]), shard, 4, None)
    assert torch.equal(out[1], shard[1])
    unowned = out[[0, 2]]
    assert torch.equal(unowned, torch.zeros(2, 3))
    # -0.0 keeps every owned value under addition; +0.0 would turn an owned -0.0 into +0.0.
    assert torch.signbit(unowned).all()


class _FakeCollective:
    world_size = 4

    @staticmethod
    def all_reduce(x: torch.Tensor) -> torch.Tensor:
        return x


def test_linear_wrappers_reject_shards_off_the_tree() -> None:
    # K=64 at tp=4 gives 16-wide shards, but the TP1 tree splits 64 into two 32-wide leaves.
    with pytest.raises(ValueError, match="K=64"):
        row_parallel_linear(torch.ones(2, 16), torch.ones(16, 3), torch.matmul, _FakeCollective())
    with pytest.raises(ValueError, match="N=64"):
        column_parallel_linear(torch.ones(2, 3), torch.ones(3, 16), torch.matmul, _FakeCollective())
    out = row_parallel_linear(torch.ones(2, 32), torch.ones(32, 3), torch.matmul, _FakeCollective())
    assert out.shape == (2, 3)
