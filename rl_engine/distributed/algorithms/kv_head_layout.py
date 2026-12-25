# SPDX-License-Identifier: Apache-2.0
"""Muse WS2 KV head ownership and replica-gradient reduction.

Each logical TP rank owns 32/TP queries and 256/TP projection channels.
Attention consumes complete KV heads, even when Megatron splits a head.
The projection that uses this layout stays in
``rl_engine.models.muse_glimmer.kv_head_replication``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor

from rl_engine.contracts.operators.gated_attention import NUM_KV_HEADS, NUM_Q_HEADS, SM_SCALE

# Literal rather than an import, so this layer does not depend on rl_engine.models.
# test_kv_head_replication.py checks it against the Muse workload fingerprint.
CANONICAL_TP = 8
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


__all__ = ["KVHeadLayout"]
