# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""TP-invariant dense linear building blocks (Nemotron-3-Nano, RFC #434 ``tp_invariance``).

The strict GEMM K-tree is a recursive midpoint bisection with leaves of at most
32 values (``rl_engine.backends.shared.triton.gemm.det_gemm._build_tree_plan``).
Midpoint bisection nests: when ``K`` is split into ``tp`` equal contiguous shards
and ``tp`` is a power of two that keeps every shard on a bisection boundary, the
GEMM over a shard is exactly one subtree of the TP1 tree.  The fixed-tree
``DeterministicCollective`` then merges the rank partials with the remaining top
levels, so ``tp`` ranks reproduce the TP1 result bitwise.

* Row parallel (K sharded): local strict GEMM, then fixed-tree all-reduce.
* Column parallel (N sharded): local strict GEMM, no forward reduction. The input
  gradient is a reduction over N and uses the same fixed-tree all-reduce.

``check_tp_aligned`` fails closed when a dimension is not subtree-aligned.
"""

from __future__ import annotations

import functools
from typing import Any, Callable

import torch

from rl_engine.backends.shared.triton.gemm.det_gemm import _BLOCK_K as _MAX_LEAF

GemmFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

SUPPORTED_TP_SIZES = (1, 2, 4, 8)


@functools.lru_cache(maxsize=None)
def check_tp_aligned(size: int, tp_size: int, *, what: str = "dimension") -> int:
    """Return the shard width; raise unless every shard edge is a bisection node.

    Shard edges must be nodes of the midpoint tree *at depth log2(tp)*, so the
    shard is one whole subtree of the TP1 tree.
    """

    if tp_size not in SUPPORTED_TP_SIZES:
        raise ValueError(f"tp_size must be one of {SUPPORTED_TP_SIZES}, got {tp_size}")
    if size <= 0:
        raise ValueError(f"{what} must be positive, got {size}")
    if size % tp_size != 0:
        raise ValueError(f"{what}={size} is not divisible by tp_size={tp_size}")
    edges = [(0, size)]
    depth = tp_size.bit_length() - 1
    for _ in range(depth):
        nxt = []
        for begin, end in edges:
            if end - begin <= _MAX_LEAF:
                raise ValueError(f"{what}={size} cannot be split {tp_size}-way on tree nodes")
            mid = begin + (end - begin) // 2
            nxt.extend([(begin, mid), (mid, end)])
        edges = nxt
    width = size // tp_size
    if any(end - begin != width for begin, end in edges):
        raise ValueError(f"{what}={size} shards at tp_size={tp_size} are not bisection subtrees")
    return width


class _ReduceForward(torch.autograd.Function):
    """All-reduce in forward (row-parallel output), identity in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, collective: Any) -> torch.Tensor:
        return x if collective is None else collective.all_reduce(x.contiguous())

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return grad, None


class _ReduceBackward(torch.autograd.Function):
    """Identity in forward, all-reduce in backward (column-parallel input)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, collective: Any) -> torch.Tensor:
        ctx.collective = collective
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        if ctx.collective is None:
            return grad, None
        return ctx.collective.all_reduce(grad.contiguous()), None


def reduce_from_tp_region(x: torch.Tensor, collective: Any) -> torch.Tensor:
    return _ReduceForward.apply(x, collective)


def copy_to_tp_region(x: torch.Tensor, collective: Any) -> torch.Tensor:
    return _ReduceBackward.apply(x, collective)


def _check_shard(local: int, collective: Any, what: str) -> None:
    """Fail closed when ``local`` columns per rank do not form a subtree of the TP1 tree."""

    if collective is not None:
        check_tp_aligned(local * collective.world_size, collective.world_size, what=what)


def column_parallel_linear(
    x: torch.Tensor, weight_shard: torch.Tensor, gemm: GemmFn, collective: Any
) -> torch.Tensor:
    """``x[T,K] @ W[K,N/tp]`` -> local output columns; dX is all-reduced in backward."""

    # dX = dY @ W^T reduces over N, so N must split on tree nodes like K does.
    _check_shard(weight_shard.shape[1], collective, "N")
    return gemm(copy_to_tp_region(x, collective), weight_shard)


def row_parallel_linear(
    x_shard: torch.Tensor, weight_shard: torch.Tensor, gemm: GemmFn, collective: Any
) -> torch.Tensor:
    """``x[T,K/tp] @ W[K/tp,N]`` -> full output after the fixed-tree all-reduce."""

    _check_shard(x_shard.shape[-1], collective, "K")
    return reduce_from_tp_region(gemm(x_shard, weight_shard), collective)


class _VocabParallelEmbedding(torch.autograd.Function):
    """Row-sharded embedding: masked local lookup, then fixed-tree all-reduce.

    Exactly one rank owns each token row; the others contribute ``-0.0``, the additive
    identity, so the forward sum is order independent and keeps the owned bits, including
    an owned ``-0.0`` (``+0.0`` would flip it). NaN payloads are not preserved. The weight
    gradient folds the tokens of each owned row in stable token order, which depends only
    on that row's own tokens and therefore matches the unsharded fold row for row.
    """

    @staticmethod
    def forward(ctx, ids, weight_shard, vocab_start, collective):
        rows = weight_shard.shape[0]
        local = ids.reshape(-1).to(torch.long) - int(vocab_start)
        owned = (local >= 0) & (local < rows)
        local = torch.where(owned, local, torch.full_like(local, -1))
        out = weight_shard.index_select(0, local.clamp(min=0))
        # Overwrite, do not multiply: a non-finite row 0 would leak through ``NaN * 0``.
        out = out.masked_fill(~owned.unsqueeze(1), -0.0)
        ctx.save_for_backward(local)
        ctx.weight_shape = tuple(weight_shard.shape)
        ctx.weight_dtype = weight_shard.dtype
        out = out if collective is None else collective.all_reduce(out.contiguous())
        return out.reshape(*ids.shape, weight_shard.shape[1])

    @staticmethod
    def backward(ctx, grad_output):
        from rl_engine.backends.cuda.embedding.embedding import _deterministic_embedding_grad_weight

        (local,) = ctx.saved_tensors
        rows = grad_output.reshape(-1, ctx.weight_shape[1]).float().contiguous()
        grad_weight = _deterministic_embedding_grad_weight(
            local, rows, weight_shape=ctx.weight_shape, weight_dtype=ctx.weight_dtype
        )
        return None, grad_weight, None, None


def vocab_parallel_embedding(
    ids: torch.Tensor, weight_shard: torch.Tensor, vocab_start: int, collective: Any
) -> torch.Tensor:
    """Embedding lookup over a vocab-row shard ``[vocab_start, vocab_start + rows)``."""

    return _VocabParallelEmbedding.apply(ids, weight_shard, vocab_start, collective)
