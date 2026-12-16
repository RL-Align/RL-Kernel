# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Embedding lookup over a contiguous vocabulary shard with replicated TP activations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Protocol

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from rl_engine.contracts.operators.embedding import EmbeddingShardingSpec, VocabShardBounds

_SUPPORTED_WEIGHT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
"""Weight dtypes shared by both backends and the benchmark's `--dtype` option."""

_TOKEN_ID_DTYPES = (torch.int32, torch.int64)
"""Accepted integer types for global token IDs. Local lookup uses int64 indices."""

_TOKEN_MASK_DTYPE = torch.bool
"""A True entry enables lookup. A False entry produces a zero vector on every rank."""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _FlattenedTokens:
    """Validated inputs in token order, before assigning each position to a TP rank."""

    global_ids: torch.Tensor
    """Flat int64 IDs shared by all ranks. `[[6, 2], [6, 7]]` becomes `[6, 2, 6, 7]`."""

    active_mask: torch.Tensor | None
    """Boolean flags in the same order. `None` enables every position on input."""


@dataclass(frozen=True, slots=True, kw_only=True)
class LocalWeightSpec:
    """Metadata needed to allocate the local weight gradient without saving the weight."""

    local_vocab_size: int
    """Rows stored on this rank, including padding. The shard `[4, 8)` has 4 rows."""

    hidden_size: int
    """Columns per embedding vector. A weight of shape `[4, 3]` has 3 columns."""

    dtype: torch.dtype
    """Weight and final gradient dtype, e.g. `torch.bfloat16` after FP32 accumulation."""

    @property
    def shape(self) -> torch.Size:
        """Size of the local weight and its gradient, e.g. `torch.Size([4, 3])`."""
        return torch.Size([self.local_vocab_size, self.hidden_size])


class VocabParallelEmbeddingKernels(Protocol):
    """Local operations on one vocabulary shard.

    Both methods receive one local id per input position. An id of -1 marks
    a masked position or a token owned by another rank. The caller handles
    TP communication, so a backend only needs the local row indices.

    For local ids [2, -1, 2, -1], lookup copies weight[2] to positions 0
    and 2. Backward adds the gradients at those positions to local row 2.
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
        weight_spec: LocalWeightSpec,
    ) -> torch.Tensor:
        """Return a local gradient with the weight shard's shape and dtype.

        grad_rows[i] is the upstream gradient at input position i. Its
        destination in the weight gradient is row local_ids[i].
        Ignore -1 and leave untouched rows zero. For each owned id, accumulate
        its contributions from the possibly strided grad_rows in flattened token
        order, starting at FP32 positive zero. Cast once to `weight_spec.dtype`.
        """
        ...


class _EmbeddingGradients(NamedTuple):
    """One gradient per input to `_VocabParallelEmbedding.apply`, in PyTorch's required order."""

    local_ids: None
    """Integer row indices have no gradient."""

    weight: torch.Tensor
    """Gradient of this rank's embedding table, with the same shape and dtype as its weight."""

    tp_group: None
    """The process group only coordinates communication."""

    kernels: None
    """The backend supplies operations and has no trainable parameters here."""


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
        """Assemble the same flattened [tokens, hidden] activations on every TP rank.

        Each active position has one owner. Summing the byte view in place
        preserves the original bits, including signed zeros and NaN payloads.

        Save the local IDs, a `LocalWeightSpec` and the matching reducer for
        backward. This lets us allocate the gradient without retaining the weight values.
        """
        rows = kernels.lookup_local(local_ids, weight)
        if tp_group is not None and rows.numel():
            # Every rank participates, even when all its local ids are -1.
            # All other ranks supply zero bytes, so each sum fits in uint8.
            dist.all_reduce(rows.view(torch.uint8), op=dist.ReduceOp.SUM, group=tp_group)

        ctx.save_for_backward(local_ids)
        ctx.weight_spec = LocalWeightSpec(
            local_vocab_size=weight.size(0),
            hidden_size=weight.size(1),
            dtype=weight.dtype,
        )
        # Keep the matching reducer even if the caller later rebinds the backend.
        ctx.reduce_local_grad_weight = kernels.reduce_local_grad_weight
        return rows

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor) -> _EmbeddingGradients:
        """Reduce [tokens, hidden] gradients into [local_vocab_size, hidden] rows.

        Each rank already has every token's upstream gradient. A second TP
        sum would count the same gradients once per rank. Only repeated IDs
        within the local shard need to be reduced.
        """
        (local_ids,) = ctx.saved_tensors
        weight_spec: LocalWeightSpec = ctx.weight_spec
        grad_weight = ctx.reduce_local_grad_weight(
            local_ids,
            grad_output.reshape(-1, weight_spec.hidden_size),
            weight_spec=weight_spec,
        )
        return _EmbeddingGradients(
            local_ids=None,
            weight=grad_weight,
            tp_group=None,
            kernels=None,
        )


class VocabParallelEmbeddingOp(torch.nn.Module):
    """Gather replicated activations from local embedding weights.

    All group members supply the same token_ids, token_mask, vocabulary bounds
    and upstream gradients. An omitted group denotes TP=1. False mask entries
    produce zeros and may contain arbitrary ids, including padded vocabulary ids.

    The registry constructs a backend-specific subclass that supplies the
    local lookup and gradient implementations.
    """

    def __init__(self, *, family: str, kernels: VocabParallelEmbeddingKernels) -> None:
        """Bind a backend name and its pair of shard-local operations."""
        super().__init__()
        self.family = family
        """Backend label used in benchmark reports, e.g. `"pytorch"` or `"triton"`."""

        self.kernels = kernels
        """Local lookup and gradient implementations, e.g. `PyTorchKernels` or `TritonKernels`."""

    def forward(
        self,
        token_ids: torch.Tensor,
        weight: torch.Tensor,
        *,
        sharding: EmbeddingShardingSpec,
        tp_group: dist.ProcessGroup | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Look up global token ids in a vocabulary split across TP ranks.

        `token_ids` and the optional boolean `token_mask` have the same shape.
        All ranks use the same `sharding`. The rank within `tp_group` selects
        the global rows stored in the local `weight` of shape [local_vocab_size, hidden].
        Omitting `tp_group` selects TP=1 even if a default process group exists.

        For token_ids shaped [batch, sequence], the kernels process
        [batch * sequence] positions and the caller receives a tensor of
        shape [batch, sequence, hidden] in the weight dtype.
        """
        tp_rank = 0 if tp_group is None else dist.get_rank(tp_group)
        tp_world_size = 1 if tp_group is None else dist.get_world_size(tp_group)
        local_shard = _resolve_local_shard(sharding, tp_rank=tp_rank, tp_world_size=tp_world_size)
        tokens = _validate_and_flatten(
            token_ids,
            weight,
            token_mask,
            local_shard=local_shard,
            real_vocab_size=sharding.real_vocab_size,
        )
        local_ids = _to_local_ids(tokens, local_shard)
        reduction_group = tp_group if tp_world_size > 1 else None
        rows = _VocabParallelEmbedding.apply(local_ids, weight, reduction_group, self.kernels)
        return rows.reshape(*token_ids.shape, weight.size(1))


def _resolve_local_shard(
    sharding: EmbeddingShardingSpec, *, tp_rank: int, tp_world_size: int
) -> VocabShardBounds:
    """Match the partition to the TP group before selecting the local weight rows.

    A group containing global ranks 2 and 3 uses shard indices 0 and 1.
    Each group member must own exactly one range, even for uneven partitions.
    """
    if not isinstance(sharding, EmbeddingShardingSpec):
        raise TypeError(f"sharding must be an EmbeddingShardingSpec, got {type(sharding).__name__}")
    if tp_rank < 0:
        raise ValueError(
            f"current process is outside the tensor-parallel group, got tp_rank={tp_rank}"
        )
    num_shards = len(sharding.vocab_shard_bounds)
    if num_shards != tp_world_size:
        raise ValueError(
            "expected one vocabulary shard per rank in the tensor-parallel group, "
            f"got num_shards={num_shards}, tp_world_size={tp_world_size}"
        )
    return sharding.shard_for_rank(tp_rank)


def _validate_and_flatten(
    token_ids: torch.Tensor,
    weight: torch.Tensor,
    token_mask: torch.Tensor | None,
    *,
    local_shard: VocabShardBounds,
    real_vocab_size: int,
) -> _FlattenedTokens:
    """Check the local weight and global inputs, then flatten IDs and mask in the same order.

    For `token_ids=[[6, 2], [6, 7]]` with the last position masked, return
    `global_ids=[6, 2, 6, 7]` and `active_mask=[True, True, True, False]`.
    With `real_vocab_size=7`, ID 7 is padding. It passes validation only
    because the mask excludes it from lookup on every rank.

    With no mask, `active_mask` is `None` and every ID must be in the real vocabulary.
    """
    if weight.ndim != 2 or weight.size(0) != local_shard.size or weight.size(1) < 1:
        raise ValueError(
            "weight must have shape [local_vocab_size, hidden] with hidden > 0, "
            f"got weight.shape={weight.shape}, local_vocab_size={local_shard.size} "
            f"for shard [{local_shard.start}, {local_shard.end})"
        )
    if weight.dtype not in _SUPPORTED_WEIGHT_DTYPES:
        raise TypeError(
            f"embedding weight must have dtype in {_SUPPORTED_WEIGHT_DTYPES}, got {weight.dtype}"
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

    global_ids = token_ids.reshape(-1).to(torch.int64)
    active_mask = None if token_mask is None else token_mask.reshape(-1)
    # Check global ids before mapping remote tokens to -1. Otherwise an
    # out-of-range active id could silently produce zeros on every rank.
    valid = (global_ids >= 0) & (global_ids < real_vocab_size)
    if active_mask is not None:
        valid = valid | ~active_mask
    torch._assert_async(valid.all(), "active token_ids must be in the real vocabulary")
    return _FlattenedTokens(global_ids=global_ids, active_mask=active_mask)


def _to_local_ids(tokens: _FlattenedTokens, local_shard: VocabShardBounds) -> torch.Tensor:
    """Map active global ids to local weight rows, using -1 for skipped positions.

    With the last token masked, the two ranks map the same input as follows.

        global ids           [ 6,  2,  6,  7]
        rank 0 owns [0, 4)   [-1,  2, -1, -1]
        rank 1 owns [4, 8)   [ 2, -1,  2, -1]

    Local row 2 represents global id 2 on rank 0 and global id 6 on rank 1.
    """
    # Keep one slot per global token so every rank reduces the same positions.
    global_ids = tokens.global_ids
    owned = (global_ids >= local_shard.start) & (global_ids < local_shard.end)
    if tokens.active_mask is not None:
        owned = owned & tokens.active_mask
    return torch.where(owned, global_ids - local_shard.start, -1)
