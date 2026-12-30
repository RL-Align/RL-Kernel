# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict tensor/sequence parallel primitives for Vidu S3 (RFC #1015 rows 34-36).

The released ``engine/transformer/parallel.py`` shards tokens across TP ranks
(``sequence_counts``: lower ranks take the remainder), gathers them before the
column-parallel projections and reduce-scatters the row-parallel outputs with
an NCCL sum. That sum makes the released numerics depend on the TP size.

This module defines one canonical result for every TP size in {1, 2, 4, 8}:

* **Column-parallel GEMM** (:func:`col_linear`): one FP32-output GEMM that walks
  the full reduction axis in a fixed order, rounded to BF16 once. Slicing the
  output axis across ranks does not change any element.
* **Row-parallel GEMM** (:func:`unit_partial`): the reduction axis is cut into
  :data:`UNITS` = 8 equal units. Each unit is an FP32-output GEMM and the
  units are summed by the balanced tree ``((u0+u1)+(u2+u3))+((u4+u5)+(u6+u7))``.
  A TP rank owns a contiguous subtree, so the local tree plus the cross-rank
  tree in rank order (:func:`reduce_scatter_sequence`, :func:`all_reduce_tree`)
  is the same 8-leaf tree at every TP size. One BF16 cast follows.
* **Collectives** only move bytes (``all_gather``/``all_to_all``); every sum is
  a local :func:`tree_sum` in rank order. They work across nodes, unlike the
  IPC-only ``DeterministicCollective`` on main.

The GEMM is main's batch-invariant Triton kernel
(``rl_engine.backends.shared.triton.gemm.det_gemm._triton_gemm_fp32``); the
row statistics come from main's Triton RMSNorm (one program per row). On CPU
(unit tests of the data movement) both fall back to eager torch, which is
deterministic but carries no invariance claim.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import torch
import torch.distributed as dist
from torch import Tensor

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _row_dot_kernel(A, B, OUT, H: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < H
        a = tl.load(A + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(B + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(OUT + row, tl.sum(a * b, axis=0))

except ImportError:  # pragma: no cover - CPU-only installs
    triton = None

UNITS = 8
SUPPORTED_TP = (1, 2, 4, 8)


# ----------------------------------------------------------------------------- groups


@dataclass(frozen=True)
class TPGroup:
    """A TP group: ``size`` ranks, this process at ``rank`` (``group=None`` when size 1)."""

    size: int = 1
    rank: int = 0
    group: dist.ProcessGroup | None = None

    def __post_init__(self) -> None:
        if self.size not in SUPPORTED_TP:
            raise ValueError(f"TP size {self.size} not in {SUPPORTED_TP} (8 reduction units)")
        if not 0 <= self.rank < self.size:
            raise ValueError(f"rank {self.rank} outside TP size {self.size}")
        if self.size > 1 and self.group is None:
            raise ValueError("TP size > 1 needs a process group")

    @property
    def units_per_rank(self) -> int:
        return UNITS // self.size

    @property
    def local_units(self) -> range:
        u = self.units_per_rank
        return range(self.rank * u, (self.rank + 1) * u)


SINGLE = TPGroup()


class RankGroup(Protocol):
    """Anything with ``size``/``rank``/``group``: a :class:`TPGroup` or an EP group."""

    @property
    def size(self) -> int: ...

    @property
    def rank(self) -> int: ...

    @property
    def group(self) -> dist.ProcessGroup | None: ...


# ----------------------------------------------------------------------------- token layout


def sequence_counts(total: int, world: int) -> list[int]:
    """Tokens per rank; lower ranks take the remainder (released layout)."""
    if world < 1 or total < 0:
        raise ValueError(f"bad split: total={total}, world={world}")
    base, extra = divmod(total, world)
    return [base + (1 if r < extra else 0) for r in range(world)]


def sequence_offsets(counts: Sequence[int]) -> list[int]:
    out, acc = [], 0
    for c in counts:
        out.append(acc)
        acc += c
    return out


def split_sequence(x: Tensor, tp: RankGroup) -> Tensor:
    """This rank's token slice of a full ``[T, ...]`` tensor."""
    counts = sequence_counts(x.shape[0], tp.size)
    start = sequence_offsets(counts)[tp.rank]
    return x[start : start + counts[tp.rank]]


def head_slice(heads: int, tp: TPGroup) -> slice:
    if heads % tp.size:
        raise ValueError(f"{heads} heads not divisible by TP {tp.size}")
    per = heads // tp.size
    return slice(tp.rank * per, (tp.rank + 1) * per)


# ----------------------------------------------------------------------------- byte movement


def _all_gather_padded(x: Tensor, counts: Sequence[int], tp: RankGroup) -> list[Tensor]:
    """Each rank's ``[counts[r], ...]`` slice, exactly as that rank holds it."""
    width = max(counts) if counts else 0
    pad = x.new_zeros((width, *x.shape[1:]))
    pad[: x.shape[0]] = x
    bufs = [torch.empty_like(pad) for _ in range(tp.size)]
    dist.all_gather(bufs, pad.contiguous(), group=tp.group)
    return [b[:c] for b, c in zip(bufs, counts)]


def gather_sequence(x: Tensor, total: int, tp: RankGroup) -> Tensor:
    """Concatenate the token slices of all ranks into ``[total, ...]`` (bitwise copy)."""
    counts = sequence_counts(total, tp.size)
    if x.shape[0] != counts[tp.rank]:
        raise ValueError(f"rank {tp.rank} holds {x.shape[0]} tokens, layout says {counts}")
    if tp.size == 1:
        return x
    return torch.cat(_all_gather_padded(x, counts, tp))


def _all_to_all_tokens(
    chunks: Sequence[Tensor], recv_counts: Sequence[int], tp: TPGroup
) -> list[Tensor]:
    """Send ``chunks[j]`` to rank ``j``; return the chunk each rank sent here, in rank order."""
    send = torch.cat([c.contiguous() for c in chunks]).contiguous()
    tail = chunks[0].shape[1:]
    row = math.prod(tail)
    recv = send.new_empty((sum(recv_counts), *tail))
    dist.all_to_all_single(
        recv.view(-1),
        send.view(-1),
        output_split_sizes=[c * row for c in recv_counts],
        input_split_sizes=[c.shape[0] * row for c in chunks],
        group=tp.group,
    )
    return list(recv.split(list(recv_counts)))


def heads_to_sequence(x: Tensor, tp: TPGroup) -> Tensor:
    """``[T, H/tp, D]`` -> ``[T_local, H, D]``: local heads/all tokens to all heads/local tokens."""
    if tp.size == 1:
        return x
    counts = sequence_counts(x.shape[0], tp.size)
    parts = _all_to_all_tokens(list(x.split(counts)), [counts[tp.rank]] * tp.size, tp)
    return torch.cat(parts, dim=1)


def sequence_to_heads(x: Tensor, total: int, tp: TPGroup) -> Tensor:
    """Inverse of :func:`heads_to_sequence`: ``[T_local, H, D]`` -> ``[T, H/tp, D]``."""
    if tp.size == 1:
        return x
    counts = sequence_counts(total, tp.size)
    per = x.shape[1] // tp.size
    chunks = [x[:, r * per : (r + 1) * per] for r in range(tp.size)]
    return torch.cat(_all_to_all_tokens(chunks, counts, tp))


def gather_heads(x: Tensor, tp: TPGroup) -> Tensor:
    """``[T, H/tp, ...]`` -> ``[T, H, ...]``: every head on every rank (bitwise copy)."""
    if tp.size == 1:
        return x
    x = x.contiguous()  # before the buffers: empty_like keeps the strides of its input
    bufs = [torch.empty_like(x) for _ in range(tp.size)]
    dist.all_gather(bufs, x, group=tp.group)
    return torch.cat(bufs, dim=1)


# ----------------------------------------------------------------------------- canonical sums


def tree_sum(parts: Sequence[Tensor]) -> Tensor:
    """Balanced pairwise sum of ``2**k`` tensors: ``((p0+p1)+(p2+p3))+...``."""
    level = list(parts)
    if not level or len(level) & (len(level) - 1):
        raise ValueError(f"tree_sum needs a power-of-two count, got {len(level)}")
    while len(level) > 1:
        level = [level[i] + level[i + 1] for i in range(0, len(level), 2)]
    return level[0]


def reduce_scatter_sequence(partial: Tensor, tp: TPGroup) -> Tensor:
    """Sum rank subtrees in rank order and keep this rank's tokens.

    ``partial`` is ``[T, ...]`` FP32 holding this rank's subtree over its local
    units. Each rank receives every rank's subtree for its own token slice
    (``all_to_all``) and sums them with :func:`tree_sum`.
    """
    if tp.size == 1:
        return partial
    counts = sequence_counts(partial.shape[0], tp.size)
    parts = _all_to_all_tokens(list(partial.split(counts)), [counts[tp.rank]] * tp.size, tp)
    return tree_sum(parts)


_COLLECTIVES: dict[int, Any] = {}


def all_reduce_tree(partial: Tensor, tp: TPGroup) -> Tensor:
    """Every rank gets the balanced tree of all rank subtrees, in rank order.

    Main's :class:`~rl_engine.distributed.transports.rccl.TorchDistributedDeterministicCollective`
    (``all_gather`` + ``((r0+r1)+(r2+r3))+...``; TP 1/2/4/8 are nested prefixes)
    does exactly this on CUDA and gloo, so it is reused. One instance per group,
    created on the first call (a collective: every rank of ``tp`` calls in order).
    """
    if tp.size == 1:
        return partial
    key = id(tp.group)
    if key not in _COLLECTIVES:
        from rl_engine.distributed.transports.rccl import TorchDistributedDeterministicCollective

        _COLLECTIVES[key] = TorchDistributedDeterministicCollective(
            tp.group, partial.device, max_size_bytes=1 << 30
        )
    return _COLLECTIVES[key].all_reduce(partial.contiguous())


# ----------------------------------------------------------------------------- canonical GEMMs


def gemm_fp32(a: Tensor, b: Tensor) -> Tensor:
    """``a[M,K] @ b[K,N]`` with FP32 output and a fixed, M/N-independent K order."""
    if a.is_cuda:
        from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm_fp32

        if a.shape[0] == 0:
            return a.new_zeros((0, b.shape[1]), dtype=torch.float32)
        return _triton_gemm_fp32(a, b)
    return (a.double() @ b.double()).float()


def col_linear(x: Tensor, w_t: Tensor, *, out_dtype: torch.dtype | None = None) -> Tensor:
    """Column/replicated linear: one full-K FP32 GEMM, one cast; ``w_t`` is ``[K, N]``."""
    y = gemm_fp32(x, w_t)
    return y.to(out_dtype or x.dtype)


def unit_bounds(k_total: int, unit: int) -> slice:
    if k_total % UNITS:
        raise ValueError(f"reduction axis {k_total} is not divisible into {UNITS} units")
    width = k_total // UNITS
    return slice(unit * width, (unit + 1) * width)


def unit_partial(x_local: Tensor, w_t_local: Tensor, tp: TPGroup, k_total: int) -> Tensor:
    """This rank's FP32 subtree of a row-parallel GEMM.

    ``x_local`` is ``[M, K/tp]`` and ``w_t_local`` ``[K/tp, N]``: the slices for
    units :attr:`TPGroup.local_units`. Returns the local tree over those units.
    """
    width = k_total // UNITS
    if k_total % UNITS or x_local.shape[1] != width * tp.units_per_rank:
        raise ValueError(f"local K {x_local.shape[1]} != {tp.units_per_rank} units of {width}")
    parts = [
        gemm_fp32(x_local[:, i * width : (i + 1) * width], w_t_local[i * width : (i + 1) * width])
        for i in range(tp.units_per_rank)
    ]
    return tree_sum(parts)


def row_linear_scatter(x_local: Tensor, w_t_local: Tensor, tp: TPGroup, k_total: int) -> Tensor:
    """Row-parallel linear on all tokens, reduce-scattered: ``[T_local, N]`` BF16."""
    partial = unit_partial(x_local, w_t_local, tp, k_total)
    return reduce_scatter_sequence(partial, tp).to(x_local.dtype)


# ----------------------------------------------------------------------------- row statistics


def rstd_rows(x: Tensor, eps: float) -> Tensor:
    """``rsqrt(sum(x^2)/H + eps)`` per row in FP32, one program per row on CUDA."""
    x2 = x.reshape(-1, x.shape[-1])
    if x2.shape[0] == 0:
        return x2.new_empty((0,), dtype=torch.float32).view(*x.shape[:-1], 1)
    if x.is_cuda:
        from rl_engine.backends.shared.triton.norm.rmsnorm import rmsnorm_triton_forward_with_rstd

        ones = torch.ones(x2.shape[-1], device=x.device, dtype=x.dtype)
        _, rstd = rmsnorm_triton_forward_with_rstd(x2.contiguous(), ones, eps)
    else:
        f = x2.float()
        rstd = torch.rsqrt(f.square().sum(-1) / f.shape[-1] + eps)
    return rstd.view(*x.shape[:-1], 1)


def left_sum(x: Tensor) -> Tensor:
    """Sum over the last axis strictly left to right (elementwise adds, any row count)."""
    acc = x[..., 0]
    for i in range(1, x.shape[-1]):
        acc = acc + x[..., i]
    return acc


def row_dot_fp32(a: Tensor, b: Tensor) -> Tensor:
    """``sum(a * b, -1)`` in FP32, one program per row on CUDA (row-count invariant)."""
    if a.shape != b.shape:
        raise ValueError(f"row_dot shapes differ: {tuple(a.shape)} vs {tuple(b.shape)}")
    width = a.shape[-1]
    a2, b2 = a.reshape(-1, width).contiguous(), b.reshape(-1, width).contiguous()
    if not a.is_cuda or a2.shape[0] == 0:
        return (a2.double() * b2.double()).sum(-1).float().view(a.shape[:-1])
    out = torch.empty(a2.shape[0], device=a.device, dtype=torch.float32)
    _row_dot_kernel[(a2.shape[0],)](a2, b2, out, H=width, BLOCK=triton.next_power_of_2(width))
    return out.view(a.shape[:-1])


def rms_norm_pro(x: Tensor, weight: Tensor | None, eps: float) -> Tensor:
    """Pro cast order with row-invariant statistics: ``(x32*rstd).bf16 [* w.bf16]``."""
    y = (x.float() * rstd_rows(x, eps)).to(x.dtype)
    return y if weight is None else y * weight.to(x.dtype)
