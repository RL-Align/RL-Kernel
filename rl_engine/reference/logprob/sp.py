# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Sequence-parallel wrapper for fused selected-logprob operators."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from rl_engine.reference.definitions import (
    _normalize_seq_dim,
    _parse_token_shard_bounds,
    _require_sp_group_world_size,
)


class SPLogpOp:
    """SP/CP wrapper for a fused selected-logprob backend (issue #110).

    ``op`` is any fused logp backend exposing ``__call__(logits, token_ids)``
    (``FusedLogpGenericOp``, ``FusedLogpSM90Op``, ``FusedLogpAscendOp``,
    ``NativeLogpOp``, ``TritonLogpOp``, ...).  The wrapper computes selected
    token log-probabilities for the local token shard only, i.e. on the local
    slice of ``logits`` / ``token_ids`` along ``seq_dim``.

    When ``token_shard_bounds`` is provided, it must be a rank-indexed
    contiguous half-open table and the local sequence length is validated
    against ``[start, end) = token_shard_bounds[rank]`` (matching the #1253
    ``sp_masked_mean`` convention).  ``token_shard_bounds`` may also be omitted
    with a multi-rank ``sp_group``: the wrapper performs no cross-rank
    communication, so there is then no local bounds check and the downstream
    SP-aware reductions validate lengths through their rank-ordered gather.

    It is deliberately thin: no collective is launched, the backend, output
    dtype and numerical formula are unchanged, and no loss mask /
    ``ignore_index`` handling is added (padded rows stay the loss side's
    responsibility).  The output keeps the local leading shape
    ``[..., local_S]`` so it can feed the SP-aware reductions
    (``sp_masked_mean`` / ``sp_masked_sum``), which gather shards in rank order
    and keep only the local shard connected to autograd.

    Cross-rank error propagation is the caller's responsibility, following the
    #1253 convention (see ``_propagate_sp_error``; ``NativeGRPOLossOp`` already
    does this).  With ``sp_group=None`` the wrapper is a transparent
    passthrough.
    """

    def __init__(
        self,
        op: Any,
        *,
        sp_group: Any = None,
        token_shard_bounds: Sequence[tuple[int, int]] | None = None,
        seq_dim: int = -2,
    ) -> None:
        if not callable(op):
            raise TypeError("op must be a callable fused-logp backend instance")
        if not isinstance(seq_dim, int) or isinstance(seq_dim, bool):
            raise ValueError(f"seq_dim must be an integer; got {seq_dim!r}")

        world_size = _require_sp_group_world_size(sp_group)
        if sp_group is None and token_shard_bounds is not None:
            raise ValueError("token_shard_bounds requires a non-None sp_group")

        self._op = op
        self._sp_group = sp_group
        self._world_size = world_size
        self._token_shard_bounds = (
            _parse_token_shard_bounds(token_shard_bounds, world_size)
            if token_shard_bounds is not None
            else None
        )
        self._seq_dim = seq_dim
        if world_size > 0:
            import torch.distributed as dist

            self._rank = int(dist.get_rank(group=sp_group))
        else:
            self._rank = 0

    def __call__(self, logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        if logits.shape[:-1] != token_ids.shape:
            raise ValueError(
                f"logits leading shape {tuple(logits.shape[:-1])} must match "
                f"token_ids shape {tuple(token_ids.shape)}"
            )
        seq_dim = _normalize_seq_dim(logits.ndim, self._seq_dim)
        if seq_dim == logits.ndim - 1:
            raise ValueError(
                f"seq_dim={self._seq_dim} indexes the vocabulary dimension of "
                f"logits shape {tuple(logits.shape)}"
            )
        if self._token_shard_bounds is not None:
            start, end = self._token_shard_bounds[self._rank]
            declared_len = end - start
            local_len = int(logits.size(seq_dim))
            if local_len != declared_len:
                raise ValueError(
                    f"local sequence length {local_len} at seq_dim {seq_dim} does not match "
                    f"token_shard_bounds[{self._rank}] length {declared_len}"
                )
        return self._op(logits, token_ids)

    def forward(self, logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        return self(logits, token_ids)

    def apply(self, logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        return self(logits, token_ids)
