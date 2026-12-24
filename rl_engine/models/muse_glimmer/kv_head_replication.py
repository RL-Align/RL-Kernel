# SPDX-License-Identifier: Apache-2.0
"""Muse WS2 KV ownership, projection and replica-gradient reduction.

Each logical TP rank owns 32/TP queries and 256/TP projection channels.
Attention consumes complete KV heads, even when Megatron splits a head.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor
from torch.autograd.function import once_differentiable

from rl_engine.contracts.operators.gated_attention import (
    HEAD_DIM,
    NUM_KV_HEADS,
    NUM_Q_HEADS,
    SM_SCALE,
)

from .workload import CANONICAL_TP, OFFICIAL_FINGERPRINT

_H = OFFICIAL_FINGERPRINT["hidden_size"]
_KV = NUM_KV_HEADS * HEAD_DIM
_ROWS = 8192


def _check_group(comm):
    if comm is None:
        return 1
    if comm.backend_id not in (
        "cuda_ipc_fixed_tree",
        "rocm_ipc_fixed_tree",
        "torch_distributed_balanced_tree",
    ):
        raise ValueError("KV gradients require a deterministic collective")
    if comm.world_size not in (1, 2, 4, 8) or not 0 <= comm.rank < comm.world_size:
        raise ValueError("invalid Muse TP group or rank")
    return comm.world_size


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


@lru_cache(maxsize=32)
def _host_header(values):
    # Only immutable CPU metadata is cached. Revalidate and gather every time.
    return torch.tensor(values, dtype=torch.int64, device="cpu", pin_memory=True)


@dataclass(frozen=True)
class KVHeadLayout:
    """Derive ownership from the TP group, never from the global process rank.

    A replica subgroup is optional. Without it we transport the TP roots and
    select the appropriate contiguous subset before performing any additions.
    """

    collective: Any = None
    replica_collective: Any = None

    def __post_init__(self):
        if os.getenv("RL_KERNEL_STRICT_CANONICAL_TP", str(CANONICAL_TP)).strip() != str(
            CANONICAL_TP
        ):
            raise ValueError("Muse requires canonical TP=8")
        _check_group(self.collective)
        sub = self.replica_collective
        if sub is not None:
            if self.copies == 1 or _check_group(sub) != self.copies:
                raise ValueError("wrong KV replica group size")
            ranks = dist.get_process_group_ranks(self.collective.group)
            expected = [ranks[r] for r in self.replica_ranks]
            if (
                dist.get_process_group_ranks(sub.group) != expected
                or sub.rank != self.rank % self.copies
            ):
                raise ValueError("KV replica group must preserve contiguous TP rank order")

    @property
    def tp(self) -> int:
        return self.collective.world_size if self.collective is not None else 1

    @property
    def rank(self) -> int:
        return self.collective.rank if self.collective is not None else 0

    @property
    def copies(self) -> int:
        return max(1, self.tp // NUM_KV_HEADS)

    @property
    def q_heads(self) -> int:
        return NUM_Q_HEADS // self.tp

    @property
    def kv_heads(self) -> int:
        return max(1, NUM_KV_HEADS // self.tp)

    @property
    def replica_ranks(self) -> range:
        first = self.rank // self.copies * self.copies
        return range(first, first + self.copies)

    @property
    def kv_start(self) -> int:
        return self.rank // self.copies

    def provenance(self):
        return dict(
            tp=self.tp,
            rank=self.rank,
            first_query=self.rank * self.q_heads,
            q_heads=self.q_heads,
            kv_heads=self.kv_heads,
            kv_start=self.kv_start,
            replica_ranks=list(self.replica_ranks),
            collective=getattr(self.collective, "backend_id", None),
            replica_subgroup=self.replica_collective is not None,
        )

    def check_training(
        self, error, *, op, backend, tokens, tensors, offsets=None, host=None, layers=None
    ):
        """Fail together before entering a shape-dependent forward or VJP."""
        comm = self.collective
        if self.tp > 1:
            # Never inspect a failed call's payload. A missing tensor must
            # still rendezvous with peers sending their normal header.
            if error is not None:
                tensors, offsets, layers = (), None, None
            if any(t.device != comm.device for t in tensors):
                error = ValueError("inputs must be on the TP collective device")
            mask = sum(int(t.requires_grad) << i for i, t in enumerate(tensors))
            # For a single sequence, copy the two actual device offsets directly.
            # Piggyback common packed batches on the fixed-size handshake.
            # The packet size must not depend on a local validation failure.
            inline = 32
            count = offsets.numel() if offsets is not None else 0
            bounds = []
            if layers is not None:
                # Stack exit uses the offset slots for an exact transcript.
                # Ten 6-bit layer records per signed word, no hashing.
                if len(layers) > 10 * inline:
                    error = ValueError("too many layers in one attention stack")
                else:
                    bounds = [
                        sum(flag << (6 * i) for i, flag in enumerate(layers[j : j + 10]))
                        for j in range(0, len(layers), 10)
                    ]
            elif error is None and 2 < count <= inline:
                bounds = host if host is not None else offsets.tolist()
            meta = [
                error is None,
                op,
                backend == "cuda",
                tokens,
                mask,
                torch.is_grad_enabled(),
                self.replica_collective is not None,
                count,
            ]
            values = tuple(meta + bounds + [0] * (inline - len(bounds)))
            header = _host_header(values).to(comm.device, non_blocking=True)
            if error is None and count == 2:
                header[len(meta) : len(meta) + 2].copy_(offsets)
            peers = comm.all_gather(header).reshape(self.tp, -1).cpu()
            if not peers[0, 0] or not torch.equal(peers, peers[:1].expand_as(peers)):
                raise ValueError(
                    "invalid or inconsistent KV training inputs or boundaries"
                ) from error
            if count == 2:
                # A stack checks its immutable snapshot before the first Q exists.
                total = host[-1] if host is not None else tensors[0].shape[0]
                if peers[0, len(meta) : len(meta) + 2].tolist() != [0, total]:
                    raise ValueError("expected single sequence offsets [0, T]")
            if count > inline:
                packed = offsets.view(1, -1)
                if not (comm.all_gather(packed) == packed).all().item():
                    raise ValueError("packed sequence boundaries differ across ranks")
        if error is not None:
            raise error

    def _gather(self, tensor: Tensor) -> Tensor:
        sub = self.replica_collective
        if sub is not None:
            return sub.all_gather(tensor.unsqueeze(0).contiguous())
        full = self.collective.all_gather(tensor.unsqueeze(0).contiguous())
        ranks = self.replica_ranks
        return full[ranks.start : ranks.stop]

    def finish_dkv(self, dk: Tensor, dv: Tensor) -> tuple[Tensor, Tensor]:
        """Called inside attention.backward, before K norm and RoPE backward."""
        if self.copies == 1:
            return dk, dv
        if dk.dtype != torch.float32 or dv.dtype != torch.float32 or dk.shape != dv.shape:
            raise ValueError("expected unrounded FP32 KV subtrees")
        out_k = torch.empty_like(dk, dtype=torch.bfloat16)
        out_v = torch.empty_like(out_k)
        for i in range(0, len(dk), _ROWS):
            rows = slice(i, i + _ROWS)
            roots = torch.stack((dk[rows], dv[rows]))
            if self.replica_collective is not None:
                # IPC stages the input before writing its result. Reuse the
                # disposable packed buffer, never either caller-owned gradient.
                total = self.replica_collective.all_reduce(roots, out=roots)
            else:
                parts = self._gather(roots)
                total = parts[0] + parts[1]
                if self.copies == 4:
                    total = total + (parts[2] + parts[3])
            torch.mul(total[0], SM_SCALE, out=out_k[rows])
            out_v[rows].copy_(total[1])
        return out_k, out_v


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
