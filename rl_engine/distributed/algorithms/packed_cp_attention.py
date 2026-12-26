# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Correctness baseline for packed causal attention across zigzag CP ranks."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from rl_engine.distributed.algorithms.canonical_cp import packed_gather_indices
from rl_engine.reference.attention.cp_attention import DeterministicCPAttentionReferenceOp


@dataclass(frozen=True)
class _PackedRows:
    """A one-to-one mapping between unpadded time and rank-major storage."""

    group: dist.ProcessGroup | None
    """CP group, or None for single-rank execution."""

    order: torch.Tensor
    """Rank-major row for each real token in chronological sequence order."""

    local_rows: int
    """Number of rows allocated on each rank, including right padding."""

    lengths: tuple[int, ...]
    """Global token count per sequence. Empty sequences have no attention call."""

    def gather(self, local: torch.Tensor) -> torch.Tensor:
        """Copy every valid row exactly once, excluding all padding from attention."""
        if self.group is None or not local.numel():
            return local.index_select(0, self.order)
        buffers = [local.new_empty(local.shape) for _ in range(dist.get_world_size(self.group))]
        dist.all_gather(buffers, local.contiguous(), group=self.group)
        return torch.cat(buffers).index_select(0, self.order)

    def scatter(self, packed: torch.Tensor) -> torch.Tensor:
        """Inverse permutation with zeros in the unused local rows."""
        rank = 0 if self.group is None else dist.get_rank(self.group)
        positions = self.order - rank * self.local_rows
        owned = (positions >= 0) & (positions < self.local_rows)
        local = packed.new_zeros((self.local_rows, *packed.shape[1:]))
        return local.index_copy_(0, positions[owned], packed[owned])


def _heads_first(value: torch.Tensor) -> torch.Tensor:
    """Convert one sequence from [tokens, heads, dim] to [1, heads, tokens, dim]."""
    return value.transpose(0, 1).unsqueeze(0).contiguous()


def _tokens_first(value: torch.Tensor) -> torch.Tensor:
    """Return packed rows for the local scatter."""
    return value.squeeze(0).transpose(0, 1)


class _PackedAttention(torch.autograd.Function):
    """Reconstruct one canonical attention problem on each CP rank."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rows: _PackedRows,
        scale: float | None,
    ) -> torch.Tensor:
        query = rows.gather(q)
        key = rows.gather(k)
        value = rows.gather(v)
        ctx.save_for_backward(query, key, value)
        ctx.rows = rows
        ctx.scale = scale
        op = DeterministicCPAttentionReferenceOp(strict_bitwise=True)
        output = torch.empty_like(query)
        start = 0
        for length in rows.lengths:
            if not length:
                continue
            seq = slice(start, start + length)
            # Separate calls reset position zero and hide all other documents.
            result = op.forward(
                _heads_first(query[seq]),
                _heads_first(key[seq]),
                _heads_first(value[seq]),
                causal=True,
                scale=scale,
            )
            output[seq] = _tokens_first(result)
            start += length
        return rows.scatter(output)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        query, key, value = ctx.saved_tensors
        rows = ctx.rows
        # Each local loss owns disjoint query rows. Rebuild dO before computing
        # dK and dV so an earlier key receives contributions from later ranks.
        dout = rows.gather(grad_output)
        dq = torch.empty_like(query)
        dk = torch.empty_like(key)
        dv = torch.empty_like(value)
        op = DeterministicCPAttentionReferenceOp(strict_bitwise=True)
        start = 0
        for length in rows.lengths:
            if not length:
                continue
            seq = slice(start, start + length)
            grads = op.backward_reference(
                _heads_first(query[seq]),
                _heads_first(key[seq]),
                _heads_first(value[seq]),
                _heads_first(dout[seq]),
                causal=True,
                scale=ctx.scale,
            ).gradients
            dq[seq] = _tokens_first(grads.dq)
            dk[seq] = _tokens_first(grads.dk)
            dv[seq] = _tokens_first(grads.dv)
            start += length
        return rows.scatter(dq), rows.scatter(dk), rows.scatter(dv), None, None


def run_packed_cp_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sequence_lengths: tuple[int, ...],
    cp_group: dist.ProcessGroup | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """Run causal self-attention on packed [local_rows, heads, dim] zigzag shards.

    Every rank must supply the same sequence lengths, head sizes, scale and
    dtype, and participate in backward. This reference replicates valid QKV
    and output gradients. It is intended for small cross-layout comparisons.
    """
    world = 1 if cp_group is None else dist.get_world_size(cp_group)
    if world < 1 or any(type(length) is not int or length < 0 for length in sequence_lengths):
        raise ValueError(f"invalid CP group or sequence lengths: {world=}, {sequence_lengths=}")
    if (
        q.ndim != 3
        or k.ndim != 3
        or v.shape != k.shape
        or q.size(0) != k.size(0)
        or q.size(2) != k.size(2)
    ):
        raise ValueError(f"expected [rows, heads, dim], got {q.shape=}, {k.shape=}, {v.shape=}")
    if min(q.size(1), k.size(1), q.size(2)) < 1 or q.size(1) % k.size(1):
        raise ValueError(f"incompatible attention heads or width: {q.shape=}, {k.shape=}")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32) or any(
        tensor.device != q.device or tensor.dtype != q.dtype for tensor in (k, v)
    ):
        raise ValueError("QKV must share FP16, BF16 or FP32 dtype and device")
    order = packed_gather_indices(sequence_lengths, q.size(0), world)
    rows = _PackedRows(
        cp_group,
        torch.tensor(order, device=q.device, dtype=torch.long),
        q.size(0),
        sequence_lengths,
    )
    return _PackedAttention.apply(q, k, v, rows, scale)
