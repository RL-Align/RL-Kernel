# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Chunked, fail-closed communication/computation overlap for EP MoE (Task 27).

This module implements RL-Kernel issue #563 Task 27 on top of the Task 23-26
infrastructure:

- :class:`NodeTopology` records a multi-node rank layout (node id / local rank /
  cross-node pairs) so every overlap plan is tied to an explicit topology instead of
  generalizing one node's result.
- :func:`build_ep_overlap_plan` derives a deterministic, globally consistent chunk
  partition of the variable-size all-to-all from the saved Task 24 ``global_send_matrix``.
  Chunk ``c`` of every rank covers global send rows ``[c*chunk_rows, (c+1)*chunk_rows)``
  of that rank's destination-major send buffer; per-peer chunk counts and receive
  offsets are therefore computable locally on every rank without extra coordination,
  and reassembling chunk receives restores the exact source-rank-major layout of an
  unchunked ``all_to_all_v``.
- :class:`ChunkedEPTransport` implements the Task 24 :class:`EPTransport` protocol by
  wrapping an existing transport (``HCCLEPTransport`` with async handles, or any sync
  transport as fallback). Each ``all_to_all_v`` call runs a chunk pipeline with bounded
  in-flight operations, reused scratch receive buffers, an optional per-chunk compute
  callback (communication/computation overlap), and fail-closed cross-rank metadata
  validation fused into the existing Task 24/26 EP handshakes (with explicit pre/post
  fallback for direct wrapper use and a final post-transfer error handshake for the
  last phase). When the underlying transport supports trusted chunk launches, per-chunk
  metadata/memory-preparation handshakes are skipped because the fused handshake
  already validated plan, counts, config, topology, and order. The numerical result is
  byte-for-byte identical to the unwrapped transport.
- :func:`dispatch_overlapped`, :func:`return_and_combine_overlapped`,
  :func:`ep_moe_forward_overlapped`, and :func:`ep_moe_backward_overlapped` reuse the
  Task 24/26 validation, handshakes, adapters, and fixed-order combine unchanged, so the
  synchronous baseline (Task 24 ``dispatch``/``return_and_combine`` and Task 26
  ``ep_moe_backward``) remains the reference.
"""

from __future__ import annotations

import hashlib
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from rl_engine.distributed.algorithms.expert_parallel import (
    _ERR_PLAN_INVARIANT,
    _OVERLAP_META_START,
    _OVERLAP_META_WIDTH,
    EPDispatchPlan,
    EPDispatchResult,
    EPPlanError,
    EPTransport,
    FixedSlotCombineAdapter,
    TokenDispatchAdapter,
    _make_handshake_vector,
    _resolve_transport_for_handshake,
    apply_local_experts,
    dispatch,
    return_and_combine,
)
from rl_engine.distributed.algorithms.expert_parallel_backward import (
    EPBackwardResult,
    ep_moe_backward,
)

_DIRECTIONS = ("dispatch", "return")
_DIRECTION_CODES = {"dispatch": 1, "return": 2}
_ERR_OVERLAP_LOCAL = 12
_ERR_OVERLAP_WORK = 13
_OVERLAP_ERROR_NAMES = {
    _ERR_PLAN_INVARIANT: "plan_invariant_violation",
    _ERR_OVERLAP_LOCAL: "overlap_validation_error",
    _ERR_OVERLAP_WORK: "overlap_work_callback_error",
}

_DEFAULT_NUM_CHUNKS = 2

WorkPerChunkFn = Callable[[int, int], None]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class NodeTopology:
    """Explicit rank-to-node placement for multi-node EP overlap validation."""

    world_size: int
    node_of_rank: tuple[int, ...]

    def __post_init__(self) -> None:
        if not _is_int(self.world_size) or self.world_size < 1:
            raise EPPlanError("NodeTopology.world_size must be an integer >= 1")
        if not isinstance(self.node_of_rank, tuple):
            raise EPPlanError("NodeTopology.node_of_rank must be a tuple of node ids")
        if len(self.node_of_rank) != self.world_size:
            raise EPPlanError(
                f"node_of_rank length ({len(self.node_of_rank)}) must equal "
                f"world_size ({self.world_size})"
            )
        for idx, node in enumerate(self.node_of_rank):
            if not _is_int(node) or node < 0:
                raise EPPlanError(f"node_of_rank[{idx}] must be a non-negative int; got {node!r}")
        nodes = sorted(set(self.node_of_rank))
        if nodes != list(range(len(nodes))):
            raise EPPlanError(f"node ids must be contiguous starting at 0; got {self.node_of_rank}")

    @classmethod
    def from_ranks_per_node(cls, world_size: int, ranks_per_node: int) -> NodeTopology:
        if not _is_int(world_size) or world_size < 1:
            raise EPPlanError("world_size must be an integer >= 1")
        if not _is_int(ranks_per_node) or ranks_per_node < 1:
            raise EPPlanError("ranks_per_node must be an integer >= 1")
        if world_size % ranks_per_node != 0:
            raise EPPlanError(
                f"world_size ({world_size}) must be divisible by ranks_per_node ({ranks_per_node})"
            )
        return cls(
            world_size=world_size,
            node_of_rank=tuple(r // ranks_per_node for r in range(world_size)),
        )

    @classmethod
    def single_node(cls, world_size: int) -> NodeTopology:
        return cls.from_ranks_per_node(world_size, world_size)

    @property
    def num_nodes(self) -> int:
        return len(set(self.node_of_rank))

    def node_id(self, rank: int) -> int:
        if not _is_int(rank) or not 0 <= rank < self.world_size:
            raise EPPlanError(f"rank must be in [0, {self.world_size}); got {rank!r}")
        return self.node_of_rank[rank]

    def local_rank(self, rank: int) -> int:
        node = self.node_id(rank)
        return sum(1 for r in range(rank) if self.node_of_rank[r] == node)

    def node_ranks(self, node: int) -> tuple[int, ...]:
        if not _is_int(node) or not 0 <= node < self.num_nodes:
            raise EPPlanError(f"node must be in [0, {self.num_nodes}); got {node!r}")
        return tuple(r for r in range(self.world_size) if self.node_of_rank[r] == node)

    def is_cross_node(self, rank_a: int, rank_b: int) -> bool:
        return self.node_id(rank_a) != self.node_id(rank_b)

    def signature_hash(self) -> int:
        payload = f"ep_node_topology_v1:{self.world_size}:{self.node_of_rank}".encode("ascii")
        digest = hashlib.sha256(payload).digest()
        return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_size": self.world_size,
            "node_of_rank": list(self.node_of_rank),
            "num_nodes": self.num_nodes,
            "signature_hash": self.signature_hash(),
        }


def _prefix_sums(values: Sequence[int]) -> tuple[int, ...]:
    out = [0]
    for value in values:
        out.append(out[-1] + value)
    return tuple(out)


def _validate_matrix(
    matrix: Sequence[Sequence[int]], world_size: int
) -> tuple[tuple[int, ...], ...]:
    if isinstance(matrix, (str, bytes)) or not isinstance(matrix, Sequence):
        raise EPPlanError("send matrix must be a sequence of per-rank rows")
    if len(matrix) != world_size:
        raise EPPlanError(f"send matrix must have {world_size} rows; got {len(matrix)}")
    resolved: list[tuple[int, ...]] = []
    for src, row in enumerate(matrix):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise EPPlanError(f"send matrix row {src} must be a sequence of counts")
        if len(row) != world_size:
            raise EPPlanError(
                f"send matrix row {src} must have {world_size} entries; got {len(row)}"
            )
        counts: list[int] = []
        for dst, value in enumerate(row):
            if not _is_int(value) or value < 0:
                raise EPPlanError(
                    f"send matrix[{src}][{dst}] must be a non-negative int; got {value!r}"
                )
            counts.append(int(value))
        resolved.append(tuple(counts))
    return tuple(resolved)


@dataclass(frozen=True)
class EPOverlapPlan:
    """Rank-local chunk partition of one EP all-to-all phase."""

    direction: str
    rank: int
    world_size: int
    hidden_dim: int
    row_bytes: int
    chunk_rows: int
    num_chunks: int
    max_inflight: int
    node_topology: NodeTopology
    plan_fingerprint: int
    send_rank_counts: tuple[int, ...]
    recv_rank_counts: tuple[int, ...]
    send_ranges: tuple[tuple[int, int], ...]
    chunk_send_counts: tuple[tuple[int, ...], ...]
    chunk_recv_counts: tuple[tuple[int, ...], ...]
    chunk_recv_row_counts: tuple[int, ...]
    chunk_recv_src_offsets: tuple[tuple[int, ...], ...]
    chunk_active: tuple[bool, ...]
    chunk_has_zero_split: tuple[bool, ...]
    chunk_cross_node_send_rows: tuple[int, ...]
    chunk_cross_node_recv_rows: tuple[int, ...]

    @property
    def total_send_rows(self) -> int:
        return sum(self.send_rank_counts)

    @property
    def total_recv_rows(self) -> int:
        return sum(self.recv_rank_counts)

    @property
    def send_row_offsets(self) -> tuple[int, ...]:
        return _prefix_sums(self.send_rank_counts)

    @property
    def recv_row_offsets(self) -> tuple[int, ...]:
        return _prefix_sums(self.recv_rank_counts)

    @property
    def active_chunks(self) -> int:
        return sum(1 for active in self.chunk_active if active)

    def to_provenance_dict(self) -> dict[str, Any]:
        return {
            "direction": self.direction,
            "rank": self.rank,
            "world_size": self.world_size,
            "hidden_dim": self.hidden_dim,
            "row_bytes": self.row_bytes,
            "chunk_rows": self.chunk_rows,
            "num_chunks": self.num_chunks,
            "active_chunks": self.active_chunks,
            "max_inflight": self.max_inflight,
            "node_topology": self.node_topology.to_dict(),
            "plan_fingerprint": self.plan_fingerprint,
            "send_rank_counts": list(self.send_rank_counts),
            "recv_rank_counts": list(self.recv_rank_counts),
            "chunk_send_counts": [list(row) for row in self.chunk_send_counts],
            "chunk_recv_counts": [list(row) for row in self.chunk_recv_counts],
            "chunk_cross_node_send_rows": list(self.chunk_cross_node_send_rows),
            "chunk_cross_node_recv_rows": list(self.chunk_cross_node_recv_rows),
        }


def _derive_chunk_rows(
    matrix: tuple[tuple[int, ...], ...],
    *,
    num_chunks: int | None,
    chunk_rows: int | None,
) -> tuple[int, int]:
    max_row_sum = max(sum(row) for row in matrix)
    if num_chunks is not None and chunk_rows is not None:
        raise EPPlanError("specify at most one of num_chunks and chunk_rows")
    if chunk_rows is not None:
        if not _is_int(chunk_rows) or chunk_rows < 1:
            raise EPPlanError(f"chunk_rows must be an integer >= 1; got {chunk_rows!r}")
        resolved_rows = int(chunk_rows)
    else:
        if num_chunks is None:
            requested_chunks = _DEFAULT_NUM_CHUNKS
        else:
            if not _is_int(num_chunks) or num_chunks < 1:
                raise EPPlanError(f"num_chunks must be an integer >= 1; got {num_chunks!r}")
            requested_chunks = int(num_chunks)
        resolved_rows = max(1, (max_row_sum + requested_chunks - 1) // requested_chunks)
    resolved_chunks = max(1, (max_row_sum + resolved_rows - 1) // resolved_rows)
    return resolved_rows, resolved_chunks


def build_ep_overlap_plan(
    plan: EPDispatchPlan,
    *,
    direction: str = "dispatch",
    num_chunks: int | None = None,
    chunk_rows: int | None = None,
    node_topology: NodeTopology | None = None,
    max_inflight: int = 2,
) -> EPOverlapPlan:
    """Build the deterministic chunk partition for one EP all-to-all phase.

    ``direction="dispatch"`` partitions the forward dispatch/backward gradient-dispatch
    all-to-all (rows grouped by destination expert rank); ``direction="return"``
    partitions the return all-to-all (rows grouped by origin rank, matrix transpose).
    All ranks using the same plan, direction, chunking, topology, and ``max_inflight``
    derive matching per-chunk peer counts, so chunk ``c`` is one global collective.
    """
    if not isinstance(plan, EPDispatchPlan):
        raise EPPlanError("plan must be an EPDispatchPlan instance")
    if direction not in _DIRECTIONS:
        raise EPPlanError(f"direction must be one of {_DIRECTIONS}; got {direction!r}")
    if not _is_int(max_inflight) or max_inflight < 1:
        raise EPPlanError(f"max_inflight must be an integer >= 1; got {max_inflight!r}")
    plan.verify_invariants()
    mappings = plan.mappings
    ws = mappings.topology.ep_world_size
    rank = mappings.topology.ep_rank
    matrix_fwd = _validate_matrix(plan.global_send_matrix, ws)
    if direction == "dispatch":
        matrix = matrix_fwd
        send_rank_counts = mappings.send_rank_counts
        recv_rank_counts = mappings.recv_rank_counts
    else:
        matrix = tuple(tuple(matrix_fwd[src][dst] for src in range(ws)) for dst in range(ws))
        send_rank_counts = mappings.recv_rank_counts
        recv_rank_counts = mappings.send_rank_counts
    if tuple(matrix[rank]) != tuple(send_rank_counts):
        raise EPPlanError(f"plan {direction} send row disagrees with saved rank counts")
    col = tuple(matrix[src][rank] for src in range(ws))
    if col != tuple(recv_rank_counts):
        raise EPPlanError(f"plan {direction} recv column disagrees with saved rank counts")
    node_topology = NodeTopology.single_node(ws) if node_topology is None else node_topology
    if not isinstance(node_topology, NodeTopology):
        raise EPPlanError("node_topology must be a NodeTopology instance or None")
    if node_topology.world_size != ws:
        raise EPPlanError(
            f"node_topology.world_size ({node_topology.world_size}) != ep_world_size ({ws})"
        )

    resolved_rows, resolved_chunks = _derive_chunk_rows(
        matrix, num_chunks=num_chunks, chunk_rows=chunk_rows
    )
    send_offsets = _prefix_sums(send_rank_counts)
    recv_offsets = _prefix_sums(recv_rank_counts)
    row_bytes = int(plan.hidden_dim) * int(torch.empty((), dtype=plan.dtype).element_size())
    send_ranges: list[tuple[int, int]] = []
    chunk_send_counts: list[tuple[int, ...]] = []
    chunk_recv_counts: list[tuple[int, ...]] = []
    chunk_recv_row_counts: list[int] = []
    chunk_recv_src_offsets: list[tuple[int, ...]] = []
    chunk_active: list[bool] = []
    chunk_has_zero_split: list[bool] = []
    chunk_cross_send: list[int] = []
    chunk_cross_recv: list[int] = []

    # Bucket offsets in every source rank's send buffer for a given destination rank.
    src_bucket_offsets: list[tuple[int, ...]] = [_prefix_sums(matrix[src]) for src in range(ws)]
    row_sums = [sum(matrix[src]) for src in range(ws)]

    for c in range(resolved_chunks):
        c_start = c * resolved_rows
        c_end = (c + 1) * resolved_rows
        s_start = min(c_start, row_sums[rank])
        s_end = min(c_end, row_sums[rank]) if c_start < row_sums[rank] else row_sums[rank]
        send_ranges.append((s_start, s_end))
        s_counts = []
        for dst in range(ws):
            bucket_start = send_offsets[dst]
            bucket_end = send_offsets[dst + 1]
            overlap = max(0, min(c_end, bucket_end) - max(c_start, bucket_start))
            s_counts.append(overlap)
        chunk_send_counts.append(tuple(s_counts))
        r_counts = []
        r_offsets = []
        for src in range(ws):
            bucket_start = src_bucket_offsets[src][rank]
            bucket_end = bucket_start + matrix[src][rank]
            overlap_start = max(c_start, bucket_start)
            overlap_end = min(c_end, bucket_end)
            overlap = max(0, overlap_end - overlap_start)
            r_counts.append(overlap)
            r_offsets.append(
                recv_offsets[src] + (overlap_start - bucket_start)
                if overlap > 0
                else recv_offsets[src]
            )
        chunk_recv_counts.append(tuple(r_counts))
        chunk_recv_src_offsets.append(tuple(r_offsets))
        chunk_recv_row_counts.append(sum(r_counts))
        global_rows = sum(max(0, min(c_end, row_sums[src]) - c_start) for src in range(ws))
        chunk_active.append(global_rows > 0)
        has_zero = False
        for src in range(ws):
            for dst in range(ws):
                bucket_start = src_bucket_offsets[src][dst]
                bucket_end = bucket_start + matrix[src][dst]
                overlap = max(0, min(c_end, bucket_end) - max(c_start, bucket_start))
                if overlap == 0:
                    has_zero = True
                    break
            if has_zero:
                break
        chunk_has_zero_split.append(has_zero)
        chunk_cross_send.append(
            sum(
                count
                for dst, count in enumerate(s_counts)
                if count > 0 and node_topology.is_cross_node(rank, dst)
            )
        )
        chunk_cross_recv.append(
            sum(
                count
                for src, count in enumerate(r_counts)
                if count > 0 and node_topology.is_cross_node(src, rank)
            )
        )

    if sum(s_end - s_start for s_start, s_end in send_ranges) != sum(send_rank_counts):
        raise EPPlanError("internal overlap plan error: send ranges do not cover all rows")
    for dst in range(ws):
        if sum(row[dst] for row in chunk_send_counts) != send_rank_counts[dst]:
            raise EPPlanError(
                "internal overlap plan error: per-chunk send counts disagree with matrix"
            )
    for src in range(ws):
        if sum(row[src] for row in chunk_recv_counts) != recv_rank_counts[src]:
            raise EPPlanError(
                "internal overlap plan error: per-chunk recv counts disagree with matrix"
            )

    return EPOverlapPlan(
        direction=direction,
        rank=rank,
        world_size=ws,
        hidden_dim=int(plan.hidden_dim),
        row_bytes=row_bytes,
        chunk_rows=resolved_rows,
        num_chunks=resolved_chunks,
        max_inflight=int(max_inflight),
        node_topology=node_topology,
        plan_fingerprint=plan.plan_fingerprint(),
        send_rank_counts=tuple(send_rank_counts),
        recv_rank_counts=tuple(recv_rank_counts),
        send_ranges=tuple(send_ranges),
        chunk_send_counts=tuple(chunk_send_counts),
        chunk_recv_counts=tuple(chunk_recv_counts),
        chunk_recv_row_counts=tuple(chunk_recv_row_counts),
        chunk_recv_src_offsets=tuple(chunk_recv_src_offsets),
        chunk_active=tuple(chunk_active),
        chunk_has_zero_split=tuple(chunk_has_zero_split),
        chunk_cross_node_send_rows=tuple(chunk_cross_send),
        chunk_cross_node_recv_rows=tuple(chunk_cross_recv),
    )


@dataclass(frozen=True)
class EPOverlapRunStats:
    """Accounting for one chunked all-to-all phase."""

    direction: str
    num_chunks: int
    active_chunks: int
    chunk_rows: int
    max_inflight: int
    used_async: bool
    buffer_allocations: int
    buffer_reuses: int
    peak_inflight_ops: int
    work_calls: int
    launch_ms: float
    wait_ms: float
    work_ms: float
    total_ms: float
    send_bytes: int
    recv_bytes: int
    cross_node_bytes: int
    num_nodes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "direction": self.direction,
            "num_chunks": self.num_chunks,
            "active_chunks": self.active_chunks,
            "chunk_rows": self.chunk_rows,
            "max_inflight": self.max_inflight,
            "used_async": self.used_async,
            "buffer_allocations": self.buffer_allocations,
            "buffer_reuses": self.buffer_reuses,
            "peak_inflight_ops": self.peak_inflight_ops,
            "work_calls": self.work_calls,
            "launch_ms": round(self.launch_ms, 6),
            "wait_ms": round(self.wait_ms, 6),
            "work_ms": round(self.work_ms, 6),
            "total_ms": round(self.total_ms, 6),
            "send_bytes": self.send_bytes,
            "recv_bytes": self.recv_bytes,
            "cross_node_bytes": self.cross_node_bytes,
            "num_nodes": self.num_nodes,
        }


def _transport_capacity_signature(transport: EPTransport) -> int:
    """Stable digest of capacity/ordering-relevant transport configuration."""
    parts = [
        type(transport).__name__,
        str(getattr(transport, "backend_id", "")),
        str(getattr(transport, "world_size", 0)),
    ]
    config = getattr(transport, "config", None)
    if config is not None:
        for name in (
            "mode",
            "max_buffer_bytes",
            "max_inflight_ops",
            "strict",
            "verify_counts",
            "use_dedicated_stream",
        ):
            value = getattr(config, name, None)
            parts.append(f"{name}={getattr(value, 'value', value)}")
    payload = "|".join(parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _overlap_handshake(
    transport: EPTransport,
    meta: tuple[int, ...],
    local_detail: str,
    *,
    device: torch.device,
    allow_fast: bool = False,
) -> None:
    """Atomic fixed-size cross-rank metadata exchange for one overlapped phase."""
    if len(meta) != 9:
        raise AssertionError("overlap meta vector must have 9 entries")
    ws = int(getattr(transport, "world_size", 0))
    local_vec = _make_handshake_vector(meta, ws, device=device)
    fast_handshake = getattr(transport, "all_gather_handshake_int64", None) if allow_fast else None
    if callable(fast_handshake):
        gathered = fast_handshake(local_vec).to("cpu")
    else:
        gathered = transport.all_gather_int64(local_vec).to("cpu")
    if gathered.size(0) != int(transport.world_size):
        raise EPPlanError("all_gather_int64 returned an inconsistent rank count")
    ws = int(transport.world_size)
    err_ranks = [
        (r, int(gathered[r, 0].item())) for r in range(ws) if int(gathered[r, 0].item()) != 0
    ]
    if err_ranks:
        summary = ", ".join(
            f"rank {r}: {_OVERLAP_ERROR_NAMES.get(code, f'code_{code}')}" for r, code in err_ranks
        )
        local_note = f" (local detail: {local_detail})" if local_detail else ""
        raise EPPlanError(
            f"overlapped EP transfer validation failed across ranks: {summary}{local_note}"
        )
    names = (
        (1, "stage"),
        (2, "plan fingerprint"),
        (3, "chunk_rows"),
        (4, "num_chunks"),
        (5, "direction"),
        (6, "max_inflight"),
        (7, "transport config"),
        (8, "node topology"),
    )
    for col, name in names:
        values = [int(gathered[r, col].item()) for r in range(ws)]
        if len(set(values)) != 1:
            raise EPPlanError(f"Cross-rank overlapped EP {name} mismatch: per-rank values={values}")


def _scatter_chunk(
    recv_full: torch.Tensor,
    chunk_out: torch.Tensor,
    plan: EPOverlapPlan,
    chunk_idx: int,
    *,
    out_device: torch.device,
) -> None:
    expected_rows = plan.chunk_recv_row_counts[chunk_idx]
    if chunk_out.ndim < 1 or int(chunk_out.size(0)) != expected_rows:
        raise EPPlanError(
            f"chunk {chunk_idx} recv rows {tuple(chunk_out.shape)} != expected {expected_rows}"
        )
    if chunk_out.dtype != recv_full.dtype or tuple(chunk_out.shape[1:]) != tuple(
        recv_full.shape[1:]
    ):
        raise EPPlanError(f"chunk {chunk_idx} recv dtype/trailing shape mismatch")
    if expected_rows == 0:
        return
    chunk_dev = chunk_out if chunk_out.device == out_device else chunk_out.to(out_device)
    local_off = 0
    for src, count in enumerate(plan.chunk_recv_counts[chunk_idx]):
        if count <= 0:
            continue
        full_off = plan.chunk_recv_src_offsets[chunk_idx][src]
        recv_full[full_off : full_off + count].copy_(chunk_dev[local_off : local_off + count])
        local_off += count


def _resolve_exec_device(transport: EPTransport, out_device: torch.device) -> torch.device:
    device = getattr(transport, "device", None)
    return device if isinstance(device, torch.device) else out_device


@dataclass(frozen=True)
class _PreallocatedChunkBuffers:
    """Chunk scratch and padding buffers pre-allocated before the fused handshake."""

    dtype: torch.dtype
    trailing: tuple[int, ...]
    out_device: torch.device
    comm_device: torch.device
    recv_full: torch.Tensor
    scratch: dict[int, torch.Tensor]
    padded_send: dict[int, torch.Tensor]
    padded_recv: dict[int, torch.Tensor]


def _preflight_capacity(
    plan: EPOverlapPlan,
    transport: EPTransport,
    *,
    hidden_dim: int,
) -> None:
    """Local capacity and live headroom checks performed before submitting any chunk."""
    snapshot_fn = getattr(transport, "overlap_preflight_snapshot", None)
    if callable(snapshot_fn):
        (
            poisoned,
            poison_reason,
            active_ops,
            active_bytes,
            max_inflight_ops,
            max_buffer_bytes,
        ) = snapshot_fn()
        if poisoned:
            raise EPPlanError(f"transport is poisoned: {poison_reason}")
    else:
        if bool(getattr(transport, "poisoned", False)):
            raise EPPlanError("transport is poisoned")
        config = getattr(transport, "config", None)
        if config is None:
            return
        active_ops = 0
        active_bytes = 0
        max_inflight_ops = getattr(config, "max_inflight_ops", None)
        max_buffer_bytes = getattr(config, "max_buffer_bytes", None)
    if _is_int(max_inflight_ops):
        if plan.max_inflight > max_inflight_ops:
            raise EPPlanError(
                f"max_inflight ({plan.max_inflight}) exceeds transport "
                f"max_inflight_ops ({max_inflight_ops})"
            )
        needed_ops = min(plan.max_inflight, plan.active_chunks)
        if active_ops + needed_ops > max_inflight_ops:
            raise EPPlanError(
                f"active in-flight ops ({active_ops}) + chunked overlap ops ({needed_ops}) "
                f"exceed transport max_inflight_ops ({max_inflight_ops})"
            )
    if max_buffer_bytes is None or not plan.chunk_active:
        return
    footprint_per_chunk: list[int] = []
    for c in range(plan.num_chunks):
        if not plan.chunk_active[c]:
            continue
        recv_rows = plan.chunk_recv_row_counts[c]
        recv_bytes = recv_rows * plan.row_bytes
        staging = 0
        if plan.world_size > 1 and plan.chunk_has_zero_split[c]:
            padded_send = sum(count if count > 0 else 1 for count in plan.chunk_send_counts[c])
            padded_recv = sum(count if count > 0 else 1 for count in plan.chunk_recv_counts[c])
            staging = (padded_send + padded_recv) * plan.row_bytes
        footprint_per_chunk.append(recv_bytes + staging)
    if len(footprint_per_chunk) > plan.max_inflight:
        peak = sum(sorted(footprint_per_chunk, reverse=True)[: plan.max_inflight])
    else:
        peak = sum(footprint_per_chunk)
    if active_bytes + peak > int(max_buffer_bytes):
        raise EPPlanError(
            f"chunked overlap peak in-flight bytes ({peak}) + active bytes ({active_bytes}) "
            f"exceed transport max_buffer_bytes ({max_buffer_bytes})"
        )
    del hidden_dim


def _preallocate_chunk_buffers(
    overlap_plan: EPOverlapPlan,
    transport: EPTransport,
    *,
    dtype: torch.dtype,
    trailing: tuple[int, ...],
    out_device: torch.device,
) -> _PreallocatedChunkBuffers:
    """Pre-allocate output, scratch, and padding buffers before the fused handshake."""
    comm_device = _resolve_exec_device(transport, out_device)
    recv_full = torch.empty(
        (overlap_plan.total_recv_rows, *trailing),
        dtype=dtype,
        device=out_device,
    )
    scratch: dict[int, torch.Tensor] = {}
    padded_send: dict[int, torch.Tensor] = {}
    padded_recv: dict[int, torch.Tensor] = {}
    has_async = callable(getattr(transport, "all_to_all_async_trusted", None)) or callable(
        getattr(transport, "all_to_all_async", None)
    )
    active_count = overlap_plan.active_chunks
    num_slots = min(overlap_plan.max_inflight, active_count) if has_async else 0
    if num_slots > 0:
        max_recv_rows = max(overlap_plan.chunk_recv_row_counts)
        if max_recv_rows > 0:
            for slot in range(num_slots):
                scratch[slot] = torch.empty(
                    (max_recv_rows, *trailing),
                    dtype=dtype,
                    device=comm_device,
                )
        if overlap_plan.world_size > 1:
            padded_chunks = [
                c
                for c in range(overlap_plan.num_chunks)
                if overlap_plan.chunk_active[c] and overlap_plan.chunk_has_zero_split[c]
            ]
            if padded_chunks:
                max_ps = max(
                    sum(cnt if cnt > 0 else 1 for cnt in overlap_plan.chunk_send_counts[c])
                    for c in padded_chunks
                )
                max_pr = max(
                    sum(cnt if cnt > 0 else 1 for cnt in overlap_plan.chunk_recv_counts[c])
                    for c in padded_chunks
                )
                for slot in range(num_slots):
                    padded_send[slot] = torch.zeros(
                        (max_ps, *trailing),
                        dtype=dtype,
                        device=comm_device,
                    )
                    padded_recv[slot] = torch.empty(
                        (max_pr, *trailing),
                        dtype=dtype,
                        device=comm_device,
                    )
    return _PreallocatedChunkBuffers(
        dtype=dtype,
        trailing=trailing,
        out_device=out_device,
        comm_device=comm_device,
        recv_full=recv_full,
        scratch=scratch,
        padded_send=padded_send,
        padded_recv=padded_recv,
    )


def _run_chunked_all_to_all(
    overlap_plan: EPOverlapPlan,
    transport: EPTransport,
    send_buf: torch.Tensor,
    *,
    out_device: torch.device,
    call_index: int,
    work_per_chunk: WorkPerChunkFn | None,
    allow_trusted: bool = False,
    preallocated: _PreallocatedChunkBuffers | None = None,
) -> tuple[torch.Tensor, EPOverlapRunStats, BaseException | None]:
    t_start = time.perf_counter()
    if not isinstance(overlap_plan, EPOverlapPlan):
        raise EPPlanError("overlap_plan must be an EPOverlapPlan")
    if not isinstance(send_buf, torch.Tensor) or send_buf.ndim < 1:
        raise EPPlanError("send_buf must be a tensor with at least one dimension")
    if int(send_buf.size(0)) != overlap_plan.total_send_rows:
        raise EPPlanError(
            f"send_buf leading dim ({send_buf.size(0)}) != plan total send rows "
            f"({overlap_plan.total_send_rows})"
        )
    trailing = tuple(int(d) for d in send_buf.shape[1:])
    trailing_elems = 1
    for dim in trailing:
        trailing_elems *= dim
    if trailing_elems * send_buf.element_size() != overlap_plan.row_bytes:
        raise EPPlanError("send_buf row bytes disagree with overlap plan")
    comm_device = _resolve_exec_device(transport, out_device)
    prealloc_matches = (
        preallocated is not None
        and preallocated.dtype == send_buf.dtype
        and preallocated.trailing == trailing
        and preallocated.out_device == out_device
        and preallocated.comm_device == comm_device
    )
    if prealloc_matches:
        assert preallocated is not None
        recv_full = preallocated.recv_full
    else:
        recv_full = torch.empty(
            (overlap_plan.total_recv_rows, *trailing),
            dtype=send_buf.dtype,
            device=out_device,
        )
    trusted_fn = getattr(transport, "all_to_all_async_trusted", None) if allow_trusted else None
    use_trusted = callable(trusted_fn)
    async_fn = trusted_fn if use_trusted else getattr(transport, "all_to_all_async", None)
    any_active = any(overlap_plan.chunk_active)
    use_async = callable(async_fn) and any_active

    launch_ms = 0.0
    wait_ms = 0.0
    work_ms = 0.0
    buffer_allocations = 0
    buffer_reuses = 0
    peak_inflight = 0
    work_calls = 0
    work_errors: list[BaseException] = []

    def _call_work(chunk_idx: int) -> None:
        nonlocal work_ms, work_calls
        if work_per_chunk is None or work_errors:
            return
        work_calls += 1
        t0 = time.perf_counter()
        try:
            work_per_chunk(call_index, chunk_idx)
        except BaseException as exc:  # noqa: BLE001 - fail closed via post handshake
            work_errors.append(exc)
        work_ms += (time.perf_counter() - t0) * 1000.0

    if use_async:
        assert callable(async_fn)
        send_exec = send_buf if send_buf.device == comm_device else send_buf.to(device=comm_device)
        if not send_exec.is_contiguous():
            send_exec = send_exec.contiguous()
        max_recv_rows = max(overlap_plan.chunk_recv_row_counts)
        scratch: dict[int, torch.Tensor] = dict(preallocated.scratch) if prealloc_matches else {}
        padded_send_pool: dict[int, torch.Tensor] = (
            dict(preallocated.padded_send) if prealloc_matches else {}
        )
        padded_recv_pool: dict[int, torch.Tensor] = (
            dict(preallocated.padded_recv) if prealloc_matches else {}
        )
        used_slots: set[int] = set()
        pending: deque[tuple[int, Any, int]] = deque()
        launch_counter = 0

        def _wait_and_scatter(chunk_idx: int, handle: Any) -> None:
            nonlocal wait_ms
            t0 = time.perf_counter()
            try:
                try:
                    chunk_out = handle.wait()
                finally:
                    wait_ms += (time.perf_counter() - t0) * 1000.0
                _scatter_chunk(
                    recv_full, chunk_out, overlap_plan, chunk_idx, out_device=out_device
                )
            finally:
                release = getattr(handle, "release", None)
                if callable(release):
                    release()

        def _drain_pending_handles() -> None:
            while pending:
                _, old_handle, _ = pending.popleft()
                try:
                    old_handle.wait()
                except Exception:
                    pass
                finally:
                    release = getattr(old_handle, "release", None)
                    if callable(release):
                        try:
                            release()
                        except Exception:
                            pass

        try:
            for c in range(overlap_plan.num_chunks):
                while len(pending) >= overlap_plan.max_inflight:
                    old_c, old_handle, _ = pending.popleft()
                    _wait_and_scatter(old_c, old_handle)
                if overlap_plan.chunk_active[c]:
                    slot = launch_counter % overlap_plan.max_inflight
                    rows = overlap_plan.chunk_recv_row_counts[c]
                    recv_arg: torch.Tensor | None = None
                    if rows > 0:
                        if max_recv_rows <= 0:
                            raise EPPlanError("internal error: positive chunk rows with zero max")
                        if slot not in used_slots:
                            if slot not in scratch:
                                scratch[slot] = torch.empty(
                                    (max_recv_rows, *trailing),
                                    dtype=send_buf.dtype,
                                    device=comm_device,
                                )
                            used_slots.add(slot)
                            buffer_allocations += 1
                        else:
                            buffer_reuses += 1
                        recv_arg = scratch[slot][:rows]
                    s_start, s_end = overlap_plan.send_ranges[c]
                    send_slice = send_exec[s_start:s_end]
                    if not send_slice.is_contiguous():
                        send_slice = send_slice.contiguous()
                    t0 = time.perf_counter()
                    if use_trusted:
                        ps_arg: torch.Tensor | None = None
                        pr_arg: torch.Tensor | None = None
                        if (
                            overlap_plan.world_size > 1
                            and overlap_plan.chunk_has_zero_split[c]
                            and slot in padded_send_pool
                            and slot in padded_recv_pool
                        ):
                            ps_rows = sum(
                                cnt if cnt > 0 else 1 for cnt in overlap_plan.chunk_send_counts[c]
                            )
                            pr_rows = sum(
                                cnt if cnt > 0 else 1 for cnt in overlap_plan.chunk_recv_counts[c]
                            )
                            ps_arg = padded_send_pool[slot][:ps_rows]
                            pr_arg = padded_recv_pool[slot][:pr_rows]
                        handle = async_fn(
                            send_slice,
                            overlap_plan.chunk_send_counts[c],
                            overlap_plan.chunk_recv_counts[c],
                            pad_all=overlap_plan.chunk_has_zero_split[c],
                            recv_buf=recv_arg,
                            padded_send_buf=ps_arg,
                            padded_recv_buf=pr_arg,
                        )
                    else:
                        handle = async_fn(
                            send_slice,
                            overlap_plan.chunk_send_counts[c],
                            overlap_plan.chunk_recv_counts[c],
                            recv_buf=recv_arg,
                        )
                    launch_ms += (time.perf_counter() - t0) * 1000.0
                    pending.append((c, handle, slot))
                    launch_counter += 1
                    peak_inflight = max(peak_inflight, len(pending))
                _call_work(c)
            while pending:
                old_c, old_handle, _ = pending.popleft()
                _wait_and_scatter(old_c, old_handle)
        finally:
            _drain_pending_handles()
    else:
        for c in range(overlap_plan.num_chunks):
            if overlap_plan.chunk_active[c]:
                s_start, s_end = overlap_plan.send_ranges[c]
                send_slice = send_buf[s_start:s_end]
                if not send_slice.is_contiguous():
                    send_slice = send_slice.contiguous()
                t0 = time.perf_counter()
                chunk_out = transport.all_to_all_v(
                    send_slice,
                    overlap_plan.chunk_send_counts[c],
                    overlap_plan.chunk_recv_counts[c],
                )
                wait_ms += (time.perf_counter() - t0) * 1000.0
                buffer_allocations += 1
                _scatter_chunk(recv_full, chunk_out, overlap_plan, c, out_device=out_device)
            _call_work(c)

    work_error = work_errors[0] if work_errors else None

    total_ms = (time.perf_counter() - t_start) * 1000.0
    cross_rows = sum(overlap_plan.chunk_cross_node_send_rows) + sum(
        overlap_plan.chunk_cross_node_recv_rows
    )
    stats = EPOverlapRunStats(
        direction=overlap_plan.direction,
        num_chunks=overlap_plan.num_chunks,
        active_chunks=overlap_plan.active_chunks,
        chunk_rows=overlap_plan.chunk_rows,
        max_inflight=overlap_plan.max_inflight,
        used_async=use_async,
        buffer_allocations=buffer_allocations,
        buffer_reuses=buffer_reuses,
        peak_inflight_ops=peak_inflight,
        work_calls=work_calls,
        launch_ms=launch_ms,
        wait_ms=wait_ms,
        work_ms=work_ms,
        total_ms=total_ms,
        send_bytes=int(overlap_plan.total_send_rows * overlap_plan.row_bytes),
        recv_bytes=int(overlap_plan.total_recv_rows * overlap_plan.row_bytes),
        cross_node_bytes=int(cross_rows * overlap_plan.row_bytes),
        num_nodes=overlap_plan.node_topology.num_nodes,
    )
    return recv_full, stats, work_error


class ChunkedEPTransport:
    """EPTransport wrapper that runs each ``all_to_all_v`` as a chunked async pipeline.

    ``overlap_plans`` lists one :class:`EPOverlapPlan` per expected ``all_to_all_v`` call
    on this wrapper (for example ``(dispatch_plan, return_plan)`` for a backward pass,
    or a single dispatch plan for a forward dispatch wrapper). Calls are matched in
    order. Overlap metadata is fused into the reserved tail of Task 24/26 fixed-length
    ``all_gather_int64`` handshakes and validated there; direct wrapper transfers (no
    preceding EP handshake) and the final phase still perform explicit pre/post metadata
    handshakes. Any unilateral validation error, work-callback failure, or cross-rank
    configuration/topology mismatch raises :class:`EPPlanError` on every rank.
    """

    def __init__(
        self,
        plan: Any,
        transport: EPTransport,
        *,
        overlap_plans: Sequence[EPOverlapPlan] = (),
        directions: Sequence[str] | None = None,
        init_error: BaseException | None = None,
        work_per_chunk: WorkPerChunkFn | None = None,
        max_inflight: int = 2,
        call_index_offset: int = 0,
        defer_last_error: bool = False,
    ) -> None:
        self._plan = plan
        self._transport = transport
        self._overlap_plans = tuple(overlap_plans)
        self._init_error = init_error
        if not _is_int(max_inflight) or max_inflight < 1:
            if self._init_error is None:
                self._init_error = EPPlanError(
                    f"max_inflight must be an integer >= 1; got {max_inflight!r}"
                )
            self._max_inflight = int(max_inflight) if _is_int(max_inflight) else 0
        else:
            self._max_inflight = int(max_inflight)
        self._directions = tuple(directions) if directions is not None else ()
        self._work_per_chunk = work_per_chunk
        self._call_index = int(call_index_offset)
        self._stats: list[EPOverlapRunStats] = []
        self._pending_error: BaseException | None = None
        self._defer_last_error = bool(defer_last_error)
        self._transport_sig = _transport_capacity_signature(transport)
        self._meta_verified_call = -1
        self._meta_tensor_cache: dict[tuple[tuple[int, ...], torch.device], torch.Tensor] = {}
        self._peer_wrapper_verified = False
        self._prepared_buffers: dict[int, _PreallocatedChunkBuffers] = {}
        self._prepared_call_idx = -1
        self._pre_error: BaseException | None = None

    def set_pending_error(self, error: BaseException) -> None:
        """Attach a local stage error to be exchanged at the next transfer handshake."""
        if not isinstance(error, BaseException):
            raise TypeError("pending error must be a BaseException instance")
        self._pending_error = error

    @property
    def pending_error(self) -> BaseException | None:
        return self._pending_error

    @property
    def world_size(self) -> int:
        return int(self._transport.world_size)

    @property
    def rank(self) -> int:
        return int(self._transport.rank)

    @property
    def backend_id(self) -> str:
        return f"chunked[{self._transport.backend_id}]"

    @property
    def device(self) -> torch.device | None:
        device = getattr(self._transport, "device", None)
        return device if isinstance(device, torch.device) else None

    @property
    def stats(self) -> tuple[EPOverlapRunStats, ...]:
        return tuple(self._stats)

    @property
    def transport(self) -> EPTransport:
        return self._transport

    def _clear_prepared_call(self, idx: int) -> None:
        self._prepared_buffers.pop(idx, None)
        if self._prepared_call_idx == idx:
            self._prepared_call_idx = -1
        self._pre_error = None

    def _prepare_for_call(self, idx: int, *, out_device: torch.device) -> None:
        """Validate plan/transport headroom and pre-allocate chunk buffers before handshake."""
        self._pre_error = None
        if self._init_error is not None or self._pending_error is not None:
            self._prepared_buffers.pop(idx, None)
            self._prepared_call_idx = -1
            return
        try:
            overlap_plan = (
                self._overlap_plans[idx]
                if 0 <= idx < len(self._overlap_plans)
                and isinstance(self._overlap_plans[idx], EPOverlapPlan)
                else None
            )
            if overlap_plan is None:
                raise EPPlanError(
                    "all_to_all_v called more times than overlap plans were configured"
                )
            if int(overlap_plan.world_size) != self.world_size:
                raise EPPlanError("overlap plan world_size disagrees with transport")
            if int(overlap_plan.rank) != self.rank:
                raise EPPlanError("overlap plan rank disagrees with transport")
            base_plan = self._plan if isinstance(self._plan, EPDispatchPlan) else None
            if base_plan is not None and overlap_plan.plan_fingerprint != (
                base_plan.plan_fingerprint()
            ):
                raise EPPlanError("overlap plan fingerprint disagrees with EP plan")
            _preflight_capacity(
                overlap_plan,
                self._transport,
                hidden_dim=overlap_plan.hidden_dim,
            )
            if base_plan is not None and self._prepared_call_idx != idx:
                plan_device = base_plan.mappings._raw("valid_flat_indices").device
                target_out_dev = out_device if out_device.type != "meta" else plan_device
                self._prepared_buffers[idx] = _preallocate_chunk_buffers(
                    overlap_plan,
                    self._transport,
                    dtype=base_plan.dtype,
                    trailing=(overlap_plan.hidden_dim,),
                    out_device=target_out_dev,
                )
                self._prepared_call_idx = idx
        except BaseException as exc:  # noqa: BLE001 - exchanged atomically in handshake
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            self._prepared_buffers.pop(idx, None)
            if self._prepared_call_idx == idx:
                self._prepared_call_idx = -1
            self._pre_error = exc

    def _overlap_meta_for_current_call(self) -> tuple[int, ...]:
        idx = self._call_index
        plan = (
            self._overlap_plans[idx]
            if 0 <= idx < len(self._overlap_plans)
            and isinstance(self._overlap_plans[idx], EPOverlapPlan)
            else None
        )
        if plan is not None:
            direction_code = _DIRECTION_CODES.get(plan.direction, 0)
            topology_sig = plan.node_topology.signature_hash()
        else:
            direction_code = (
                _DIRECTION_CODES.get(self._directions[idx], 0)
                if 0 <= idx < len(self._directions)
                else 0
            )
            topology_sig = 0
        if self._init_error is not None or self._pre_error is not None:
            err_code = _ERR_OVERLAP_LOCAL
        elif self._pending_error is not None:
            err_code = _ERR_OVERLAP_WORK
        else:
            err_code = 0
        return (
            err_code,
            plan.chunk_rows if plan is not None else 0,
            plan.num_chunks if plan is not None else 0,
            direction_code,
            plan.max_inflight if plan is not None else self._max_inflight,
            self._transport_sig,
            topology_sig,
        )

    def _local_meta_error_detail(self) -> str:
        error = (
            self._init_error
            if self._init_error is not None
            else (self._pre_error if self._pre_error is not None else self._pending_error)
        )
        if error is None:
            return ""
        return f" (local detail: {type(error).__name__}: {error})"

    def all_gather_int64(self, local_vec: torch.Tensor) -> torch.Tensor:
        """Exchange EP handshakes while fusing overlap metadata into reserved tail slots."""
        if (
            not isinstance(local_vec, torch.Tensor)
            or local_vec.ndim != 1
            or local_vec.dtype != torch.int64
            or local_vec.numel() < _OVERLAP_META_START + _OVERLAP_META_WIDTH
        ):
            return self._transport.all_gather_int64(local_vec)
        cur_idx = self._call_index
        self._prepare_for_call(cur_idx, out_device=local_vec.device)
        meta = self._overlap_meta_for_current_call()
        meta_key = (meta, local_vec.device)
        meta_tensor = self._meta_tensor_cache.get(meta_key)
        if meta_tensor is None:
            meta_tensor = torch.tensor(meta, dtype=torch.int64, device=local_vec.device)
            self._meta_tensor_cache[meta_key] = meta_tensor
        injected = local_vec.clone()
        injected[_OVERLAP_META_START : _OVERLAP_META_START + _OVERLAP_META_WIDTH].copy_(meta_tensor)
        fast_handshake = getattr(self._transport, "all_gather_handshake_int64", None)
        try:
            if self._peer_wrapper_verified and callable(fast_handshake):
                gathered_cpu = fast_handshake(injected).to("cpu")
            else:
                gathered_cpu = self._transport.all_gather_int64(injected).to("cpu")
        except BaseException:
            self._clear_prepared_call(cur_idx)
            raise
        ws = self.world_size
        if (
            gathered_cpu.ndim != 2
            or gathered_cpu.size(0) != ws
            or gathered_cpu.size(1) < _OVERLAP_META_START + _OVERLAP_META_WIDTH
        ):
            self._clear_prepared_call(cur_idx)
            raise EPPlanError("overlapped EP handshake returned malformed vector")
        rows = [
            tuple(
                int(gathered_cpu[r, c].item())
                for c in range(_OVERLAP_META_START, _OVERLAP_META_START + _OVERLAP_META_WIDTH)
            )
            for r in range(ws)
        ]
        detail = self._local_meta_error_detail()
        if len(set(rows)) != 1:
            self._clear_prepared_call(cur_idx)
            raise EPPlanError(
                "overlapped EP transfer validation failed across ranks: overlap metadata "
                f"mismatch (rows={rows}){detail}"
            )
        if rows[0][0] != 0:
            self._clear_prepared_call(cur_idx)
            raise EPPlanError(
                "overlapped EP transfer validation failed across ranks: overlap error "
                f"code={rows[0][0]}{detail}"
            )
        self._peer_wrapper_verified = True
        self._meta_verified_call = cur_idx
        return gathered_cpu

    def _next_plan(self) -> tuple[int, EPOverlapPlan | None]:
        idx = self._call_index
        self._call_index += 1
        if self._init_error is not None:
            return idx, None
        if idx >= len(self._overlap_plans):
            return idx, None
        plan = self._overlap_plans[idx]
        if not isinstance(plan, EPOverlapPlan):
            return idx, None
        return idx, plan

    def all_to_all_v(
        self,
        send_buf: torch.Tensor,
        send_counts: Sequence[int],
        recv_counts: Sequence[int],
    ) -> torch.Tensor:
        expected_call_idx = self._call_index
        meta_verified = self._meta_verified_call == expected_call_idx
        self._meta_verified_call = -1
        preallocated = self._prepared_buffers.pop(expected_call_idx, None)
        if self._prepared_call_idx == expected_call_idx:
            self._prepared_call_idx = -1
        call_idx, overlap_plan = self._next_plan()
        base_plan = self._plan if isinstance(self._plan, EPDispatchPlan) else None
        plan_device = (
            base_plan.mappings._raw("valid_flat_indices").device
            if base_plan is not None
            else torch.device("cpu")
        )
        send_device = (
            send_buf.device
            if isinstance(send_buf, torch.Tensor) and send_buf.device.type != "meta"
            else plan_device
        )
        err_code = 0
        err_detail = ""
        meta_values = (0, 0, 0, 0, 0, 0)
        direction_code = 0
        if call_idx < len(self._directions):
            direction_code = _DIRECTION_CODES.get(self._directions[call_idx], 0)
        transport_sig = self._transport_sig
        topology_sig = 0
        try:
            if self._init_error is not None:
                raise self._init_error
            if self._pending_error is not None:
                raise self._pending_error
            if overlap_plan is None:
                raise EPPlanError(
                    "all_to_all_v called more times than overlap plans were configured"
                )
            direction_code = _DIRECTION_CODES[overlap_plan.direction]
            topology_sig = overlap_plan.node_topology.signature_hash()
            if int(overlap_plan.world_size) != self.world_size:
                raise EPPlanError("overlap plan world_size disagrees with transport")
            if int(overlap_plan.rank) != self.rank:
                raise EPPlanError("overlap plan rank disagrees with transport")
            if base_plan is not None and overlap_plan.plan_fingerprint != (
                base_plan.plan_fingerprint()
            ):
                raise EPPlanError("overlap plan fingerprint disagrees with EP plan")
            send_tuple = tuple(int(c) for c in send_counts)
            recv_tuple = tuple(int(c) for c in recv_counts)
            if send_tuple != tuple(overlap_plan.send_rank_counts):
                raise EPPlanError(
                    f"send_counts {send_tuple} disagree with overlap plan "
                    f"{overlap_plan.send_rank_counts}"
                )
            if recv_tuple != tuple(overlap_plan.recv_rank_counts):
                raise EPPlanError(
                    f"recv_counts {recv_tuple} disagree with overlap plan "
                    f"{overlap_plan.recv_rank_counts}"
                )
            if not isinstance(send_buf, torch.Tensor) or send_buf.ndim < 1:
                raise EPPlanError("send_buf must be a tensor with at least one dimension")
            if base_plan is not None:
                if send_buf.dtype != base_plan.dtype:
                    raise EPPlanError("send_buf dtype disagrees with EP plan")
                if tuple(send_buf.shape[1:]) != (overlap_plan.hidden_dim,):
                    raise EPPlanError("send_buf trailing shape disagrees with overlap plan")
            if int(send_buf.size(0)) != sum(send_tuple):
                raise EPPlanError(
                    f"send_buf leading dim ({send_buf.size(0)}) != sum(send_counts) "
                    f"({sum(send_tuple)})"
                )
            trailing_elems = 1
            for dim in tuple(send_buf.shape[1:]):
                trailing_elems *= int(dim)
            if trailing_elems * send_buf.element_size() != overlap_plan.row_bytes:
                raise EPPlanError("send_buf row bytes disagree with overlap plan")
            _preflight_capacity(overlap_plan, self._transport, hidden_dim=overlap_plan.hidden_dim)
            if preallocated is None and not meta_verified:
                preallocated = _preallocate_chunk_buffers(
                    overlap_plan,
                    self._transport,
                    dtype=send_buf.dtype,
                    trailing=tuple(int(d) for d in send_buf.shape[1:]),
                    out_device=send_device,
                )
            meta_values = (
                overlap_plan.chunk_rows,
                overlap_plan.num_chunks,
                direction_code,
                overlap_plan.max_inflight,
                transport_sig,
                topology_sig,
            )
        except BaseException as exc:  # noqa: BLE001 - exchanged atomically below
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            err_code = _ERR_OVERLAP_LOCAL
            err_detail = f"{type(exc).__name__}: {exc}"
            if overlap_plan is not None:
                direction_code = _DIRECTION_CODES.get(overlap_plan.direction, 0)
                topology_sig = overlap_plan.node_topology.signature_hash()
            meta_values = (
                overlap_plan.chunk_rows if overlap_plan is not None else 0,
                overlap_plan.num_chunks if overlap_plan is not None else 0,
                direction_code,
                overlap_plan.max_inflight if overlap_plan is not None else self._max_inflight,
                transport_sig,
                topology_sig,
            )

        plan_fp = (
            overlap_plan.plan_fingerprint
            if overlap_plan is not None
            else (base_plan.plan_fingerprint() if base_plan is not None else -1)
        )
        if not meta_verified:
            pre_meta = (err_code, 100 + call_idx, plan_fp, *meta_values)
            try:
                _overlap_handshake(self._transport, pre_meta, err_detail, device=send_device)
            except BaseException:
                preallocated = None
                raise
            if err_code != 0:
                preallocated = None
                raise EPPlanError(err_detail)
        elif err_code != 0:
            # Metadata was already exchanged and validated through an EP handshake;
            # reaching here with a late local error means caller-side misuse or state
            # drift after handshake. Poison fail-closed on multi-rank transports.
            preallocated = None
            poison_fn = getattr(self._transport, "_poison_fail_closed", None)
            if self.world_size > 1 and callable(poison_fn):
                poison_fn(f"late post-handshake overlap validation error: {err_detail}")
            raise EPPlanError(err_detail)
        assert overlap_plan is not None

        runner_error: BaseException | None = None
        work_error: BaseException | None = None
        stats: EPOverlapRunStats | None = None
        recv_full: torch.Tensor | None = None
        try:
            recv_full, stats, work_error = _run_chunked_all_to_all(
                overlap_plan,
                self._transport,
                send_buf,
                out_device=send_device,
                call_index=call_idx,
                work_per_chunk=self._work_per_chunk,
                allow_trusted=isinstance(self._plan, EPDispatchPlan),
                preallocated=preallocated,
            )
        except BaseException as exc:  # noqa: BLE001 - exchanged atomically below
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            runner_error = exc
        finally:
            preallocated = None
        if runner_error is not None and bool(getattr(self._transport, "poisoned", False)):
            raise runner_error
        if work_error is not None:
            self.set_pending_error(work_error)
        is_last_call = call_idx >= max(0, len(self._overlap_plans) - 1)
        need_post = (
            (not meta_verified)
            or (not self._defer_last_error and is_last_call)
            or runner_error is not None
        )
        if need_post:
            post_err = 0
            post_detail = ""
            if runner_error is not None:
                post_err = _ERR_OVERLAP_LOCAL
                post_detail = f"{type(runner_error).__name__}: {runner_error}"
            elif work_error is not None:
                post_err = _ERR_OVERLAP_WORK
                post_detail = f"{type(work_error).__name__}: {work_error}"
            post_meta = (
                post_err,
                200 + call_idx,
                plan_fp,
                *meta_values,
            )
            _overlap_handshake(
                self._transport,
                post_meta,
                post_detail,
                device=send_device,
                allow_fast=bool(meta_verified and self._peer_wrapper_verified),
            )
            if post_err != 0:
                raise EPPlanError(post_detail)
        if stats is not None:
            self._stats.append(stats)
        if runner_error is not None:
            raise runner_error
        assert recv_full is not None
        return recv_full


def _build_plans_for(
    plan: EPDispatchPlan,
    directions: Sequence[str],
    *,
    num_chunks: int | None,
    chunk_rows: int | None,
    node_topology: NodeTopology | None,
    max_inflight: int,
) -> tuple[tuple[EPOverlapPlan, ...] | None, BaseException | None]:
    try:
        plans = tuple(
            build_ep_overlap_plan(
                plan,
                direction=direction,
                num_chunks=num_chunks,
                chunk_rows=chunk_rows,
                node_topology=node_topology,
                max_inflight=max_inflight,
            )
            for direction in directions
        )
        return plans, None
    except BaseException as exc:  # noqa: BLE001 - exchanged atomically at transfer
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return None, exc


def _resolve_overlap_plans(
    plan: EPDispatchPlan,
    directions: tuple[str, ...],
    provided: tuple[EPOverlapPlan | None, ...] | None,
    *,
    num_chunks: int | None,
    chunk_rows: int | None,
    node_topology: NodeTopology | None,
    max_inflight: int,
) -> tuple[tuple[EPOverlapPlan, ...] | None, BaseException | None]:
    if provided is None:
        return _build_plans_for(
            plan,
            directions,
            num_chunks=num_chunks,
            chunk_rows=chunk_rows,
            node_topology=node_topology,
            max_inflight=max_inflight,
        )
    try:
        if len(provided) != len(directions):
            raise EPPlanError("supplied overlap plans must match the requested direction list")
        row_bytes = int(plan.hidden_dim) * int(torch.empty((), dtype=plan.dtype).element_size())
        resolved: list[EPOverlapPlan] = []
        for candidate, direction in zip(provided, directions):
            if not isinstance(candidate, EPOverlapPlan):
                raise EPPlanError("supplied overlap plan must be an EPOverlapPlan")
            if candidate.direction != direction:
                raise EPPlanError(
                    f"supplied overlap plan direction {candidate.direction!r} != {direction!r}"
                )
            if candidate.plan_fingerprint != plan.plan_fingerprint():
                raise EPPlanError("supplied overlap plan fingerprint disagrees with EP plan")
            if (
                candidate.world_size != plan.topology.ep_world_size
                or candidate.rank != plan.topology.ep_rank
            ):
                raise EPPlanError("supplied overlap plan world_size/rank disagrees with EP plan")
            if candidate.max_inflight != max_inflight:
                raise EPPlanError("supplied overlap plan max_inflight disagrees with argument")
            if candidate.hidden_dim != plan.hidden_dim or candidate.row_bytes != row_bytes:
                raise EPPlanError(
                    "supplied overlap plan hidden_dim/row_bytes disagrees with EP plan"
                )
            if node_topology is not None and candidate.node_topology != node_topology:
                raise EPPlanError("supplied overlap plan node_topology disagrees with argument")
            if chunk_rows is not None and candidate.chunk_rows != chunk_rows:
                raise EPPlanError("supplied overlap plan chunk_rows disagrees with argument")
            resolved.append(candidate)
        return tuple(resolved), None
    except BaseException as exc:  # noqa: BLE001 - exchanged atomically at transfer
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return None, exc


def dispatch_overlapped(
    plan: EPDispatchPlan,
    hidden_states: torch.Tensor,
    transport: EPTransport | None = None,
    *,
    num_chunks: int | None = None,
    chunk_rows: int | None = None,
    node_topology: NodeTopology | None = None,
    max_inflight: int = 2,
    dispatch_adapter: TokenDispatchAdapter | None = None,
    work_per_chunk: WorkPerChunkFn | None = None,
) -> EPDispatchResult:
    """Task 24 ``dispatch`` executed through a chunked async EP pipeline."""
    resolved_transport = _resolve_transport_for_handshake(plan, transport)
    overlap_plans, init_error = _build_plans_for(
        plan,
        ("dispatch",),
        num_chunks=num_chunks,
        chunk_rows=chunk_rows,
        node_topology=node_topology,
        max_inflight=max_inflight,
    )
    wrapper = ChunkedEPTransport(
        plan,
        resolved_transport,
        overlap_plans=overlap_plans or (),
        directions=("dispatch",),
        init_error=init_error,
        work_per_chunk=work_per_chunk,
        max_inflight=max_inflight,
    )
    return dispatch(plan, hidden_states, wrapper, dispatch_adapter=dispatch_adapter)


def return_and_combine_overlapped(
    plan: EPDispatchPlan,
    expert_outputs: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    transport: EPTransport | None = None,
    *,
    num_chunks: int | None = None,
    chunk_rows: int | None = None,
    node_topology: NodeTopology | None = None,
    max_inflight: int = 2,
    dispatch_adapter: TokenDispatchAdapter | None = None,
    combine_adapter: FixedSlotCombineAdapter | None = None,
    output_dtype: torch.dtype | None = None,
    work_per_chunk: WorkPerChunkFn | None = None,
) -> torch.Tensor:
    """Task 24 ``return_and_combine`` executed through a chunked async EP pipeline."""
    resolved_transport = _resolve_transport_for_handshake(plan, transport)
    overlap_plans, init_error = _build_plans_for(
        plan,
        ("return",),
        num_chunks=num_chunks,
        chunk_rows=chunk_rows,
        node_topology=node_topology,
        max_inflight=max_inflight,
    )
    wrapper = ChunkedEPTransport(
        plan,
        resolved_transport,
        overlap_plans=overlap_plans or (),
        directions=("return",),
        init_error=init_error,
        work_per_chunk=work_per_chunk,
        max_inflight=max_inflight,
    )
    return return_and_combine(
        plan,
        expert_outputs,
        topk_ids,
        topk_weights,
        valid_mask,
        wrapper,
        dispatch_adapter=dispatch_adapter,
        combine_adapter=combine_adapter,
        output_dtype=output_dtype,
    )


@dataclass(frozen=True)
class EPOverlapForwardResult:
    """Result of :func:`ep_moe_forward_overlapped`."""

    output: torch.Tensor
    shared_output: torch.Tensor | None
    dispatch_result: EPDispatchResult
    overlap_plan_dispatch: EPOverlapPlan
    overlap_plan_return: EPOverlapPlan
    stats: tuple[EPOverlapRunStats, ...]


@dataclass(frozen=True)
class EPOverlapBackwardResult:
    """Result of :func:`ep_moe_backward_overlapped`."""

    result: EPBackwardResult
    overlap_plan_dispatch: EPOverlapPlan
    overlap_plan_return: EPOverlapPlan
    stats: tuple[EPOverlapRunStats, ...]


def ep_moe_forward_overlapped(
    plan: EPDispatchPlan,
    hidden_states: torch.Tensor,
    transport: EPTransport | None = None,
    *,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_fn: Callable[[int, torch.Tensor], torch.Tensor],
    valid_mask: torch.Tensor | None = None,
    dispatch_adapter: TokenDispatchAdapter | None = None,
    combine_adapter: FixedSlotCombineAdapter | None = None,
    output_dtype: torch.dtype | None = None,
    num_chunks: int | None = None,
    chunk_rows: int | None = None,
    node_topology: NodeTopology | None = None,
    max_inflight: int = 2,
    shared_branch_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    work_per_chunk: WorkPerChunkFn | None = None,
    dispatch_overlap_plan: EPOverlapPlan | None = None,
    return_overlap_plan: EPOverlapPlan | None = None,
) -> EPOverlapForwardResult:
    """Forward MoE layer with chunked async dispatch/return and overlapped work.

    ``shared_branch_fn(hidden_states)`` (for example the shared-expert branch) is
    invoked once while the first dispatch chunk is in flight on the async path. The
    routed output is produced by the unchanged Task 24 ``apply_local_experts`` +
    ``return_and_combine`` path, so it is bitwise identical to the synchronous baseline.
    """
    resolved_transport = _resolve_transport_for_handshake(plan, transport)
    provided_plans = (
        (dispatch_overlap_plan, return_overlap_plan)
        if dispatch_overlap_plan is not None or return_overlap_plan is not None
        else None
    )
    dispatch_plans, init_error = _resolve_overlap_plans(
        plan,
        ("dispatch", "return"),
        provided_plans,
        num_chunks=num_chunks,
        chunk_rows=chunk_rows,
        node_topology=node_topology,
        max_inflight=max_inflight,
    )
    if dispatch_plans is None:
        dispatch_plan = None
        return_plan = None
    else:
        dispatch_plan, return_plan = dispatch_plans
    shared_state: dict[str, Any] = {"value": None, "called": False}
    if dispatch_plan is None or return_plan is None:
        # Atomically abort at the first all-to-all meta handshake on every rank.
        dispatch_wrapper = ChunkedEPTransport(
            plan,
            resolved_transport,
            overlap_plans=(),
            directions=("dispatch",),
            init_error=init_error or EPPlanError("failed to build overlap plans"),
            work_per_chunk=work_per_chunk,
            max_inflight=max_inflight,
        )
        return_wrapper = ChunkedEPTransport(
            plan,
            resolved_transport,
            overlap_plans=(),
            directions=("return",),
            init_error=init_error or EPPlanError("failed to build overlap plans"),
            work_per_chunk=work_per_chunk,
            max_inflight=max_inflight,
        )
    else:

        def _dispatch_work(call_idx: int, chunk_idx: int) -> None:
            if work_per_chunk is not None:
                work_per_chunk(call_idx, chunk_idx)
            if shared_branch_fn is not None and not shared_state["called"]:
                shared_state["called"] = True
                shared_state["value"] = shared_branch_fn(hidden_states)

        dispatch_wrapper = ChunkedEPTransport(
            plan,
            resolved_transport,
            overlap_plans=(dispatch_plan,),
            directions=("dispatch",),
            work_per_chunk=_dispatch_work,
            max_inflight=max_inflight,
            defer_last_error=True,
        )
        return_wrapper = ChunkedEPTransport(
            plan,
            resolved_transport,
            overlap_plans=(return_plan,),
            directions=("return",),
            work_per_chunk=work_per_chunk,
            max_inflight=max_inflight,
        )

    dispatch_result = dispatch(
        plan, hidden_states, dispatch_wrapper, dispatch_adapter=dispatch_adapter
    )
    dispatch_error = dispatch_wrapper.pending_error
    if dispatch_error is not None and return_wrapper.pending_error is None:
        return_wrapper.set_pending_error(dispatch_error)
    if dispatch_error is not None:
        expert_outputs = torch.zeros_like(dispatch_result.expert_inputs)
    else:
        try:
            expert_outputs = apply_local_experts(dispatch_result, expert_fn)
        except BaseException as exc:  # noqa: BLE001 - fail closed via return handshake
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            if return_wrapper.pending_error is None:
                return_wrapper.set_pending_error(exc)
            expert_outputs = torch.zeros_like(dispatch_result.expert_inputs)
    output = return_and_combine(
        plan,
        expert_outputs,
        topk_ids,
        topk_weights,
        valid_mask,
        return_wrapper,
        dispatch_adapter=dispatch_adapter,
        combine_adapter=combine_adapter,
        output_dtype=output_dtype,
    )
    if dispatch_plan is None or return_plan is None:
        raise EPPlanError("overlap plan build failed without aborting")
    shared_output: torch.Tensor | None = None
    if shared_branch_fn is not None:
        if not shared_state["called"]:
            shared_output = shared_branch_fn(hidden_states)
        else:
            shared_output = shared_state["value"]
    return EPOverlapForwardResult(
        output=output,
        shared_output=shared_output,
        dispatch_result=dispatch_result,
        overlap_plan_dispatch=dispatch_plan,
        overlap_plan_return=return_plan,
        stats=tuple(dispatch_wrapper.stats) + tuple(return_wrapper.stats),
    )


def ep_moe_backward_overlapped(
    plan: EPDispatchPlan,
    dispatch_result: EPDispatchResult,
    *,
    grad_output: torch.Tensor,
    slot_outputs: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_vjp_fn: Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor],
    valid_mask: torch.Tensor | None = None,
    transport: EPTransport | None = None,
    other_branch_grads: Sequence[torch.Tensor] = (),
    output_dtype: torch.dtype | None = None,
    num_chunks: int | None = None,
    chunk_rows: int | None = None,
    node_topology: NodeTopology | None = None,
    max_inflight: int = 2,
    work_per_chunk: WorkPerChunkFn | None = None,
    dispatch_overlap_plan: EPOverlapPlan | None = None,
    return_overlap_plan: EPOverlapPlan | None = None,
) -> EPOverlapBackwardResult:
    """Task 26 ``ep_moe_backward`` with chunked async grad-dispatch/return pipelines.

    The returned :class:`EPBackwardResult` is bitwise identical to the synchronous
    Task 26 path; only the two all-to-all transfers are chunked, async, and optionally
    overlapped with ``work_per_chunk``.
    """
    resolved_transport = _resolve_transport_for_handshake(plan, transport)
    provided_plans = (
        (dispatch_overlap_plan, return_overlap_plan)
        if dispatch_overlap_plan is not None or return_overlap_plan is not None
        else None
    )
    overlap_plans, init_error = _resolve_overlap_plans(
        plan,
        ("dispatch", "return"),
        provided_plans,
        num_chunks=num_chunks,
        chunk_rows=chunk_rows,
        node_topology=node_topology,
        max_inflight=max_inflight,
    )
    if overlap_plans is None:
        dispatch_plan = None
        return_plan = None
    else:
        dispatch_plan, return_plan = overlap_plans
    wrapper = ChunkedEPTransport(
        plan,
        resolved_transport,
        overlap_plans=overlap_plans or (),
        directions=("dispatch", "return"),
        init_error=init_error,
        work_per_chunk=work_per_chunk,
        max_inflight=max_inflight,
    )
    result = ep_moe_backward(
        plan,
        dispatch_result,
        grad_output=grad_output,
        slot_outputs=slot_outputs,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        expert_vjp_fn=expert_vjp_fn,
        valid_mask=valid_mask,
        transport=wrapper,
        other_branch_grads=other_branch_grads,
        output_dtype=output_dtype,
    )
    if dispatch_plan is None or return_plan is None:
        raise EPPlanError("overlap plan build failed without aborting")
    return EPOverlapBackwardResult(
        result=result,
        overlap_plan_dispatch=dispatch_plan,
        overlap_plan_return=return_plan,
        stats=tuple(wrapper.stats),
    )


__all__ = [
    "ChunkedEPTransport",
    "EPOverlapBackwardResult",
    "EPOverlapForwardResult",
    "EPOverlapPlan",
    "EPOverlapRunStats",
    "NodeTopology",
    "build_ep_overlap_plan",
    "dispatch_overlapped",
    "ep_moe_backward_overlapped",
    "ep_moe_forward_overlapped",
    "return_and_combine_overlapped",
]
