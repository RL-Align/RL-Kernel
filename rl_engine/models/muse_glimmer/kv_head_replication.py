# SPDX-License-Identifier: Apache-2.0
"""Muse WS2 KV projection.

Each logical TP rank owns 32/TP queries and 256/TP projection channels.
Attention consumes complete KV heads, even when Megatron splits a head.
KVHeadLayout (ownership and replica-gradient reduction) lives in
``rl_engine.distributed.algorithms.kv_head_layout`` and is re-exported here.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from rl_engine.contracts.operators.gated_attention import HEAD_DIM, NUM_KV_HEADS
from rl_engine.distributed.algorithms.kv_head_layout import _ROWS, KVHeadLayout

from .workload import OFFICIAL_FINGERPRINT

_H = OFFICIAL_FINGERPRINT["hidden_size"]
_KV = NUM_KV_HEADS * HEAD_DIM


def _linear(x, weight, backend):
    from rl_engine.ops.gemm import fixed_leaf_linear

    return fixed_leaf_linear(x.contiguous(), weight.contiguous(), backend=backend)


def _fold_dx(roots, comm):
    # Each local matrix product is a complete BF16 subtree of the 32-term
    # leaf tree. Bound the transport by slicing independent token rows only.
    rows, width = roots[0].shape
    capacity = getattr(comm, "max_size_bytes", None)
    if capacity is not None:
        row_bytes = len(roots) * width * roots[0].element_size()
        if capacity < row_bytes:
            raise ValueError("TP staging cannot hold a single dX row")
        rows = min(rows, capacity // row_bytes)
    chunks = []
    for start in range(0, len(roots[0]), rows):
        lanes = torch.stack([r[start : start + rows] for r in roots])
        if comm is not None:
            lanes = comm.all_reduce(lanes)
        # q, k, v, gate in trace order. BF16 rank merges, then FP32 lane adds.
        total = lanes[0].float()
        for lane in lanes[1:]:
            total = total + lane.float()
        chunks.append(total.bfloat16())
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks)


class _ProjectQKVG(torch.autograd.Function):
    """One joint VJP keeps autograd from adding four separately rounded dX tensors."""

    @staticmethod
    def forward(ctx, x, comm, backend, *weights):
        ctx.save_for_backward(x, *weights)
        ctx.comm, ctx.backend = comm, backend
        return tuple(_linear(x, w, backend) for w in weights)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        x, *weights = ctx.saved_tensors
        # Unused output gradients are materialized as zeros by autograd.
        dx = None
        if ctx.needs_input_grad[0]:
            roots = [_linear(g, w.t(), ctx.backend) for g, w in zip(grads, weights, strict=True)]
            dx = _fold_dx(roots, ctx.comm)
        # Never partition the token reduction for dWeight.
        dw = tuple(
            _linear(g.t(), x.t(), ctx.backend) if need else None
            for g, need in zip(grads, ctx.needs_input_grad[3:], strict=True)
        )
        return dx, None, None, *dw


class _WholeHeads(torch.autograd.Function):
    """Materialize head channels before F2. The VJP receives an already
    reduced logical head from attention, so this boundary only slices it.
    """

    @staticmethod
    def forward(ctx, kv, layout):
        ctx.layout = layout
        pieces = []
        for chunk in kv.split(_ROWS):
            gathered = layout._gather(chunk.contiguous())
            # [copies, T, 2, C] -> [T, 2, 128]
            pieces.append(gathered.permute(1, 2, 0, 3).flatten(2))
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        layout = ctx.layout
        return grad.chunk(layout.copies, dim=-1)[layout.rank % layout.copies].contiguous(), None


class _UniqueChannels(torch.autograd.Function):
    """Train a replicated weight without counting its dX more than once."""

    @staticmethod
    def forward(ctx, kv, layout):
        ctx.layout = layout
        return kv.chunk(layout.copies, dim=1)[layout.rank % layout.copies].contiguous()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        # Assemble disjoint dW rows. Summing identical full-head gradients
        # here would multiply each update by the number of replicas.
        parts = ctx.layout._gather(grad.contiguous())
        return parts.transpose(0, 1).flatten(1, 2).contiguous(), None


def project_qkvg(x: Tensor, weights, *, layout: KVHeadLayout, kv_storage: str, backend: str):
    """Return local (q, k, v, gate) before F2, in #558 trace order.

    weights is (q_proj, k_proj, v_proj, gate_proj). 'column' is the trainer's
    256/TP-channel split. 'kv_replicated' is the complete-head runtime layout.
    Pass the same layout to attention to complete the VJP.
    """
    replicated = kv_storage == "kv_replicated" and layout.copies > 1
    width = HEAD_DIM if replicated else _KV // layout.tp
    error: Exception | None = None
    shards: tuple[Tensor, ...] = ()
    try:
        shards = tuple(weights)
        if len(shards) != 4 or not all(isinstance(w, Tensor) for w in shards):
            raise ValueError("expected four projection weight tensors")
        if not isinstance(x, Tensor):
            raise ValueError("expected a hidden state tensor")
        if kv_storage not in ("column", "kv_replicated") or backend not in ("cuda", "triton"):
            raise ValueError("declare column or kv_replicated KV storage and a strict backend")
        if (
            x.ndim != 2
            or not x.numel()
            or x.shape[1] != _H
            or x.dtype != torch.bfloat16
            or not x.is_cuda
        ):
            raise ValueError("expected packed BF16 GPU hidden states [T, 6656]")
        for w, size in zip(
            shards,
            (layout.q_heads * HEAD_DIM, width, width, layout.q_heads * HEAD_DIM),
            strict=True,
        ):
            if w.shape != (size, _H) or w.dtype != x.dtype or w.device != x.device:
                raise ValueError("invalid Muse projection shard")
    except (TypeError, ValueError) as exc:
        error = exc
    if torch.is_grad_enabled() or kv_storage == "column":
        layout.check_training(
            error,
            op=int(kv_storage == "kv_replicated"),
            backend=backend,
            tokens=x.numel() if error is None else 0,
            tensors=(x, *shards),
        )
    elif error is not None:
        raise error
    q, k, v, g = shards
    if replicated and not torch.is_grad_enabled():
        # Rollout owns complete heads and needs no TP communication.
        q, k, v, g = (_linear(x, w, backend) for w in shards)
    else:
        if replicated:
            k, v = _UniqueChannels.apply(torch.stack((k, v)), layout).unbind()
        q, k, v, g = _ProjectQKVG.apply(x, layout.collective, backend, q, k, v, g)
        if layout.copies > 1:
            k, v = _WholeHeads.apply(torch.stack((k, v), dim=1), layout).unbind(dim=1)
    return (
        q.view(-1, layout.q_heads, HEAD_DIM),
        k.contiguous().view(-1, layout.kv_heads, HEAD_DIM),
        v.contiguous().view(-1, layout.kv_heads, HEAD_DIM),
        g,
    )
