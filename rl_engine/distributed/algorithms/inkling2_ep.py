# SPDX-License-Identifier: Apache-2.0
"""INK-35: ordered EP dispatch and fixed-topology gradient reduction.

Everything here is pure data movement plus folds whose order is written down,
so the result of a training step depends only on its inputs:

* :func:`expand_token_rows` is the token -> (token, slot) gather that every EP
  dispatcher runs before the all-to-all. Its forward is the same gather as
  ``x[token_index]``; its backward folds the ``top_k`` slot gradients of each
  token in FP32, slot 0 first, instead of PyTorch's index-put accumulation.
* :func:`fixed_tree_fold` is the balanced binary tree of
  :class:`~rl_engine.distributed.algorithms.collectives.DeterministicCollective`
  (rank 2i + rank 2i+1 first, lower subtree before the higher one).
* :func:`all_to_all_reduce_scatter` is a reduce-scatter built from one
  ``all_to_all`` (bitwise-exact data movement, any NCCL topology, so it also
  works across nodes) and a local :func:`fixed_tree_fold`. It never gathers the
  full buffer: transient memory is one receive buffer the size of the input
  (or of ``chunk_bytes`` per rank when chunked). On one host its result equals
  ``DeterministicCollective.reduce_scatter`` bit for bit.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

_TREE_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def expert_dispatch_order(ids: torch.Tensor, ep_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Stable expert-major permutation and owning EP rank for each routed slot."""
    if ep_size not in (1, 2, 4, 8) or ids.ndim != 2 or ids.shape[1] != 8:
        raise ValueError("expected top-8 routes and EP1/2/4/8")
    if ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("expert IDs must be integers")
    if bool(((ids < 0) | (ids >= 128)).any()):
        raise ValueError("expert ID outside 128-expert range")
    sorted_ids = ids.sort(-1).values
    if bool((sorted_ids[:, 1:] == sorted_ids[:, :-1]).any()):
        raise ValueError("duplicate route expert")
    order = ids.flatten().argsort(stable=True)
    owners = ids.flatten()[order].long() // (128 // ep_size)
    return order, owners


def fold_rank_gradients(parts: torch.Tensor) -> torch.Tensor:
    """Left-fold FP32 rank contributions in ascending group-rank order."""
    if parts.ndim < 2 or not parts.shape[0] or parts.dtype != torch.float32:
        raise ValueError("expected nonempty FP32 rank contributions")
    total = torch.zeros_like(parts[0])
    for part in parts.unbind(0):
        total = total + part
    return total


def fixed_tree_fold(parts: torch.Tensor) -> torch.Tensor:
    """Sum ``parts`` over dim 0 in the DeterministicCollective balanced tree.

    ``parts.shape[0]`` must be a power of two. Level by level, element ``2i``
    is added to ``2i + 1`` (lower operand first), so for 8 parts the result is
    ``((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))`` in ``parts.dtype``.
    """
    count = parts.shape[0] if parts.ndim else 0
    if count < 1 or count & (count - 1):
        raise ValueError("fixed_tree_fold needs a power-of-two number of parts")
    if parts.dtype not in _TREE_DTYPES:
        raise TypeError(f"unsupported fold dtype {parts.dtype}")
    level = parts
    while level.shape[0] > 1:
        pairs = level.unflatten(0, (-1, 2))
        level = pairs[:, 0] + pairs[:, 1]
    return level[0]


def _check_group(group) -> tuple[int, int]:
    if not dist.is_initialized() or group is None:
        raise RuntimeError("requires an initialized explicit process group")
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    if world < 1 or world & (world - 1) or not 0 <= rank < world:
        raise ValueError("expected a participating rank in a power-of-two group")
    return world, rank


@torch.no_grad()
def all_to_all_reduce_scatter(
    output: torch.Tensor,
    input: torch.Tensor,
    group,
    *,
    chunk_bytes: int | None = None,
) -> torch.Tensor:
    """Fixed-tree reduce-scatter of a flat buffer through ``all_to_all``.

    ``input`` holds ``world`` equal contiguous slices; rank ``r`` receives the
    tree sum of every rank's slice ``r`` in ``output``. ``chunk_bytes`` bounds
    the per-rank slice moved per all-to-all (the fold is elementwise, so the
    chunking does not change any bit). All ranks must call with the same
    sizes, dtype and ``chunk_bytes`` in the same collective order.
    """
    world, _ = _check_group(group)
    if input.dtype not in _TREE_DTYPES or output.dtype != input.dtype:
        raise TypeError("reduce-scatter needs matching float32/float16/bfloat16 buffers")
    if not input.is_contiguous() or not output.is_contiguous():
        raise ValueError("reduce-scatter buffers must be contiguous")
    if input.numel() != output.numel() * world:
        raise ValueError("input must hold world_size output-sized slices")
    shard = output.numel()
    if world == 1:
        return output.copy_(input.view(-1))
    if shard == 0:
        return output
    slices = input.view(world, shard)
    flat_out = output.view(-1)
    step = shard
    if chunk_bytes is not None:
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        step = max(1, min(shard, chunk_bytes // input.element_size()))
    for start in range(0, shard, step):
        stop = min(shard, start + step)
        send = slices if (start, stop) == (0, shard) else slices[:, start:stop].contiguous()
        received = torch.empty_like(send)
        dist.all_to_all_single(received, send, group=group)
        flat_out[start:stop].copy_(fixed_tree_fold(received))
    return output


@torch.no_grad()
def ordered_reduce_scatter(
    gradient: torch.Tensor, group, *, platform: str, average: bool = False
) -> torch.Tensor:
    """Fixed-tree reduce-scatter of a flat FP32 gradient buffer (any NCCL topology).

    Returns this rank's shard. Uses :func:`all_to_all_reduce_scatter`, so the
    transient memory is one input-sized receive buffer, not a full all-gather.
    All group members must call with the same metadata and collective order.
    """
    if platform not in ("cuda", "rocm") or not gradient.is_cuda:
        raise RuntimeError("requires CUDA or ROCm GPU gradient")
    if (torch.version.hip is not None) != (platform == "rocm"):
        raise RuntimeError("requested platform does not match PyTorch build")
    if not dist.is_initialized() or group is None or dist.get_backend(group) != "nccl":
        raise RuntimeError("requires explicit NCCL/RCCL process group")
    world, _ = _check_group(group)
    if gradient.dtype != torch.float32 or not gradient.numel() or gradient.numel() % world:
        raise ValueError("FP32 gradient must divide evenly across ranks")
    local = gradient.contiguous().view(-1)
    shard = torch.empty(local.numel() // world, dtype=local.dtype, device=local.device)
    all_to_all_reduce_scatter(shard, local, group)
    if average:
        shard.div_(world)
    return shard


class _ExpandTokenRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_TD: torch.Tensor, slot_order_N: torch.Tensor, top_k: int):
        ctx.save_for_backward(slot_order_N)
        ctx.top_k = int(top_k)
        ctx.tokens = x_TD.shape[0]
        return x_TD.index_select(0, torch.div(slot_order_N, top_k, rounding_mode="floor"))

    @staticmethod
    def backward(ctx, grad_ND: torch.Tensor):
        (slot_order_N,) = ctx.saved_tensors
        grad_x = fold_slot_gradients(grad_ND, slot_order_N, tokens=ctx.tokens, top_k=ctx.top_k)
        return grad_x, None, None


def fold_slot_gradients(
    grad_ND: torch.Tensor, slot_order_N: torch.Tensor, *, tokens: int, top_k: int
) -> torch.Tensor:
    """Gradient of the token expansion: per token, an FP32 left fold over slots 0..K-1.

    ``slot_order_N`` is the permutation of flattened ``(token, slot)`` indices
    that produced the dispatch order. The permutation is undone with a gather
    (no accumulation), then each token's ``top_k`` rows are added in slot order.
    """
    if grad_ND.shape[0] != tokens * top_k or slot_order_N.numel() != tokens * top_k:
        raise ValueError("slot gradients must cover every (token, slot) pair once")
    inverse = torch.empty_like(slot_order_N)
    inverse[slot_order_N] = torch.arange(
        slot_order_N.numel(), device=slot_order_N.device, dtype=slot_order_N.dtype
    )
    slots = grad_ND.index_select(0, inverse).view(tokens, top_k, -1)
    total = slots[:, 0].float()
    for slot in range(1, top_k):
        total = total + slots[:, slot].float()
    return total.to(grad_ND.dtype)


def expand_token_rows(x_TD: torch.Tensor, slot_order_N: torch.Tensor, top_k: int) -> torch.Tensor:
    """``x_TD[slot_order_N // top_k]`` whose backward is :func:`fold_slot_gradients`."""
    if slot_order_N.ndim != 1 or slot_order_N.numel() != x_TD.shape[0] * top_k:
        raise ValueError("slot order must be a permutation of T * top_k routed slots")
    return _ExpandTokenRows.apply(x_TD, slot_order_N, top_k)


class DeterministicReorderMixin:
    """Mixin for TorchTitan token dispatchers (``LocalTokenDispatcher`` family).

    Replaces ``_local_reorder`` with the same forward bits (stable expert sort,
    gather of each token's routed rows) and the slot-ordered FP32 backward of
    :func:`expand_token_rows`. The all-to-alls, the rank-major to expert-major
    permutation and the combine are TorchTitan's (data movement, or already
    deterministic). Swap it in with :func:`make_deterministic_dispatcher`.
    """

    top_k: int

    def _local_reorder(self, x_TD, topk_scores_TK, topk_expert_ids_TK):
        slot_order_N = torch.argsort(topk_expert_ids_TK.reshape(-1), stable=True)
        scores_N = topk_scores_TK.reshape(-1)[slot_order_N]
        routed_ND = expand_token_rows(x_TD, slot_order_N, self.top_k)
        token_index_N = torch.div(slot_order_N, self.top_k, rounding_mode="floor")
        return routed_ND, token_index_N, scores_N


_DISPATCHER_CLASSES: dict[type, type] = {}
# TorchTitan dispatchers whose dispatch path runs ``_local_reorder``; DeepEP /
# HybridEP inherit the method but never call it, so they are left alone.
REORDER_DISPATCHERS = ("LocalTokenDispatcher", "AllToAllTokenDispatcher", "TorchAOTokenDispatcher")


def make_deterministic_dispatcher(dispatcher) -> bool:
    """Swap ``dispatcher``'s class for its :class:`DeterministicReorderMixin` subclass.

    Only instances whose class is exactly one of :data:`REORDER_DISPATCHERS`
    are changed. Returns whether the class was swapped.
    Parameters, buffers and module names are unchanged.
    """
    cls = type(dispatcher)
    if isinstance(dispatcher, DeterministicReorderMixin):
        return True
    if cls.__name__ not in REORDER_DISPATCHERS or not hasattr(dispatcher, "top_k"):
        return False
    swapped = _DISPATCHER_CLASSES.get(cls)
    if swapped is None:
        swapped = type(f"Deterministic{cls.__name__}", (DeterministicReorderMixin, cls), {})
        _DISPATCHER_CLASSES[cls] = swapped
    dispatcher.__class__ = swapped
    return True
