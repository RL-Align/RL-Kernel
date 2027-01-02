# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""TP-invariant Nemotron-3-Nano NoPE GQA attention (RFC #434 ``tp_invariance``, attention slice).

32 query heads share 2 KV heads (16 per group), head width 128, causal, no RoPE. Ownership
follows the ``NoPEGQAAttentionContract`` of the ``nope_gqa`` row: rank ``r`` owns
``32 / tp`` contiguous query heads and the KV heads they read, ``max(1, 2 / tp)`` of them.
At TP4/8 several ranks hold the same KV head; each computes it itself, so the copies are
bitwise equal.

* ``q_proj``: column parallel over query heads; the input gradient is all-reduced.
* ``kv_proj``: column parallel over the rank's KV heads, in head-major column order
  ``[k_0 v_0 | k_1 v_1]`` so a TP2 shard is a subtree of the TP1 input-gradient tree.
  Holders after the first send ``-0.0`` instead of their input gradient, so the
  all-reduce adds each KV head's contribution once. ``-0.0`` is the additive identity:
  it leaves every value, signed zeros included, unchanged.
* Core: query heads run in chunks of ``32 / 8`` heads, the TP8 slice, on freshly
  allocated tensors, so every op sees the same shapes at every TP. The K/V gradient of
  a KV head sums its chunks with a fixed balanced tree: locally over the rank's chunks,
  then across holders by an all-reduce in which the other ranks send ``-0.0``. The
  all-reduce's rank tree continues the local tree, so the sum is the TP1 tree.
* ``o_proj``: row parallel over query heads, fixed-tree all-reduce.
* KV cache: ``[B, S, kv_heads_local, 2, head_dim]`` (K then V), replicated like the heads.

The core is a plain torch reference (FP32 scores and softmax, BF16 output). It is
TP-invariant, not batch-invariant, and slow. The ``nope_gqa`` row owns the strict
kernel; swap it in per chunk when it lands.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from rl_engine.distributed.algorithms.tp_linear import (
    GemmFn,
    check_tp_aligned,
    column_parallel_linear,
    row_parallel_linear,
)

_MAX_TP = 8


@dataclass(frozen=True)
class AttentionShape:
    """Attention dimensions; the defaults are Nemotron-3-Nano's."""

    hidden: int = 2688
    q_heads: int = 32
    kv_heads: int = 2
    head_dim: int = 128

    @property
    def group(self) -> int:
        return self.q_heads // self.kv_heads

    @property
    def chunk_heads(self) -> int:
        return self.q_heads // _MAX_TP

    def check(self, tp: int) -> None:
        if tp not in (1, 2, 4, 8):
            raise ValueError(f"tp={tp} must be 1, 2, 4 or 8")
        if self.q_heads % (_MAX_TP * self.kv_heads) or self.kv_heads > _MAX_TP:
            raise ValueError(f"{self.q_heads} query heads do not split into {_MAX_TP} chunks")

    def q_heads_local(self, tp: int) -> int:
        return self.q_heads // tp

    def kv_heads_local(self, tp: int) -> int:
        return max(1, self.kv_heads // tp)

    def first_kv_head(self, tp: int, rank: int) -> int:
        return rank * self.q_heads_local(tp) // self.group

    def holds_first_copy(self, tp: int, rank: int) -> bool:
        """True for the lowest rank holding its KV heads (the one that sends dX)."""
        return rank == 0 or self.first_kv_head(tp, rank) != self.first_kv_head(tp, rank - 1)


def shard_attention_weights(
    full: dict[str, torch.Tensor], shape: AttentionShape, tp: int, rank: int
) -> dict[str, torch.Tensor]:
    """Slice ``q_proj [hidden, q_heads*D]``, ``k_proj``/``v_proj [hidden, kv_heads*D]`` and
    ``o_proj [q_heads*D, hidden]`` (``x @ W`` orientation) into rank ``rank``'s layout.

    Returns ``q_proj``, ``kv_proj`` (head-major ``[k_h v_h ...]``) and ``o_proj``.
    """

    shape.check(tp)
    if not 0 <= rank < tp:
        raise ValueError(f"rank={rank} is outside tp={tp}")
    d = shape.head_dim
    nq, nkv = shape.q_heads_local(tp), shape.kv_heads_local(tp)
    q = slice(rank * nq * d, (rank + 1) * nq * d)
    first = shape.first_kv_head(tp, rank)
    kv = []
    for h in range(first, first + nkv):
        kv += [full["k_proj"][:, h * d : (h + 1) * d], full["v_proj"][:, h * d : (h + 1) * d]]
    return {
        "q_proj": full["q_proj"][:, q].contiguous(),
        "kv_proj": torch.cat(kv, dim=1).contiguous(),
        "o_proj": full["o_proj"][q].contiguous(),
    }


class _KVInputGrad(torch.autograd.Function):
    """Identity forward; backward all-reduces dX with ``-0.0`` from repeat KV holders."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, collective: Any, first_copy: bool) -> torch.Tensor:
        ctx.collective, ctx.first_copy = collective, first_copy
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        if ctx.collective is None:
            return grad, None, None
        if not ctx.first_copy:
            grad = torch.full_like(grad, -0.0)
        return ctx.collective.all_reduce(grad.contiguous()), None, None


def _tree_sum(parts: list[torch.Tensor]) -> torch.Tensor:
    """Balanced adjacent-pair tree; ``len(parts)`` is a power of two."""

    while len(parts) > 1:
        parts = [parts[i] + parts[i + 1] for i in range(0, len(parts), 2)]
    return parts[0]


class _ShareKV(torch.autograd.Function):
    """Hand each query chunk a fresh copy of its KV head; sum their gradients on a fixed tree."""

    @staticmethod
    def forward(ctx, kv, collective, chunk_heads_of_kv, first_kv, total_kv):
        # kv [B, S, kv_local, 2, D]; chunk_heads_of_kv: local KV index of each chunk, in order.
        ctx.collective, ctx.index = collective, chunk_heads_of_kv
        ctx.first_kv, ctx.total_kv = first_kv, total_kv
        return tuple(
            kv[:, :, h].clone(memory_format=torch.contiguous_format) for h in chunk_heads_of_kv
        )

    @staticmethod
    def backward(ctx, *grads):
        kv_local = max(ctx.index) + 1
        per_head = [
            _tree_sum([g for g, h in zip(grads, ctx.index) if h == head])
            for head in range(kv_local)
        ]
        local = torch.stack(per_head, dim=2)  # [B, S, kv_local, 2, D]
        if ctx.collective is not None:
            full = local.new_full((*local.shape[:2], ctx.total_kv, *local.shape[3:]), -0.0)
            full[:, :, ctx.first_kv : ctx.first_kv + kv_local] = local
            full = ctx.collective.all_reduce(full)
            local = full[:, :, ctx.first_kv : ctx.first_kv + kv_local].contiguous()
        return local, None, None, None, None


def _chunk_attention(q: torch.Tensor, kv: torch.Tensor, scale: float) -> torch.Tensor:
    """``q [B, Sq, H, D]``, ``kv [B, Skv, 2, D]`` -> ``[B, Sq, H*D]``; causal on the trailing Sq."""

    bsz, sq, heads, d = q.shape
    skv = kv.shape[1]
    qf = q.float().transpose(1, 2)  # [B, H, Sq, D]
    k = kv[:, :, 0].float()[:, None]  # [B, 1, Skv, D]
    v = kv[:, :, 1].float()[:, None]
    scores = (qf @ k.transpose(-1, -2)) * scale
    query = torch.arange(sq, device=q.device) + skv - sq
    key = torch.arange(skv, device=q.device)
    scores = scores.masked_fill(key[None, :] > query[:, None], float("-inf"))
    out = scores.softmax(-1) @ v  # [B, H, Sq, D]
    return out.to(q.dtype).transpose(1, 2).reshape(bsz, sq, heads * d)


def _resolve_rank(collective: Any, tp: int, rank: int | None) -> int:
    """This worker's TP rank: ``rank`` if given, else ``collective.rank``; they must agree."""
    own = None if collective is None else getattr(collective, "rank", None)
    if rank is None:
        if own is None:
            if tp > 1:
                raise ValueError(
                    f"tp={tp}: pass rank=, the collective has no rank attribute to infer it from"
                )
            own = 0
        rank = int(own)
    elif own is not None and int(own) != rank:
        raise ValueError(f"rank={rank} does not match collective.rank={own}")
    if not 0 <= rank < tp:
        raise ValueError(f"rank={rank} is outside tp={tp}")
    return rank


def attention_tp(
    x: torch.Tensor,
    w: dict[str, torch.Tensor],
    shape: AttentionShape,
    gemm: GemmFn,
    collective: Any,
    *,
    rank: int | None = None,
    kv_cache: torch.Tensor | None = None,
    return_cache: bool = False,
):
    """NoPE GQA attention on ``x [B, S, hidden]`` with weights from ``shard_attention_weights``.

    ``rank`` is this worker's TP rank. When it is omitted it comes from ``collective.rank``;
    a collective without a ``rank`` attribute then needs it passed, and a ``rank`` that
    disagrees with ``collective.rank`` is an error.

    ``kv_cache [B, S_past, kv_heads_local, 2, head_dim]`` holds earlier positions (decode,
    chunked prefill); the new tokens attend to it and to themselves causally. With
    ``return_cache`` the extended cache comes back too.
    """

    tp = 1 if collective is None else collective.world_size
    rank = _resolve_rank(collective, tp, rank)
    shape.check(tp)
    d = shape.head_dim
    nq, nkv = shape.q_heads_local(tp), shape.kv_heads_local(tp)
    if w["q_proj"].shape[1] != nq * d or w["kv_proj"].shape[1] != 2 * nkv * d:
        raise ValueError(f"weights are not a tp={tp} shard")
    bsz, sq, hidden = x.shape
    if sq == 0:
        out = x.clone()
        return (out, kv_cache) if return_cache else out

    # Distinct KV shards (TP2) must be subtrees of the TP1 input-gradient tree over kv_proj.
    check_tp_aligned(2 * shape.kv_heads * d, min(tp, shape.kv_heads), what="kv_proj N")
    x2 = x.reshape(bsz * sq, hidden)
    q = column_parallel_linear(x2, w["q_proj"], gemm, collective)
    kv_in = _KVInputGrad.apply(x2, collective, shape.holds_first_copy(tp, rank))
    kv = gemm(kv_in, w["kv_proj"]).reshape(bsz, sq, nkv, 2, d)
    if kv_cache is not None:
        kv = torch.cat([kv_cache.to(kv.dtype), kv], dim=1)

    first_kv = shape.first_kv_head(tp, rank)
    chunks = nq // shape.chunk_heads
    first_chunk = rank * chunks
    chunk_kv = [
        (first_chunk + c) * shape.chunk_heads // shape.group - first_kv for c in range(chunks)
    ]
    kv_chunks = _ShareKV.apply(kv, collective, chunk_kv, first_kv, shape.kv_heads)
    q_chunks = q.reshape(bsz, sq, nq * d).split(shape.chunk_heads * d, dim=-1)
    outs = []
    with torch.autocast(device_type=x.device.type, enabled=False):
        for qc, kvc in zip(q_chunks, kv_chunks):
            qc = qc.reshape(bsz, sq, shape.chunk_heads, d).clone(
                memory_format=torch.contiguous_format
            )
            outs.append(_chunk_attention(qc, kvc, d**-0.5))
    attn = torch.cat(outs, dim=-1).reshape(bsz * sq, nq * d)
    out = row_parallel_linear(attn, w["o_proj"], gemm, collective).reshape(bsz, sq, hidden)
    return (out, kv.detach()) if return_cache else out
