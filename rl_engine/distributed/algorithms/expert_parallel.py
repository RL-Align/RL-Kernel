# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic, fail-closed variable-size Expert Parallel (EP) plans, dispatch, and return.

This module implements RL-Kernel issue #563 Task 24:
- Explicit EP topology and expert ownership validation (:class:`EPTopology`).
- Immutable forward routing and inverse-permutation mappings (:class:`EPForwardMappings`,
  :class:`EPDispatchPlan`) with defensive tensor isolation and full bijection/bucket
  verification, designed for direct reuse by Task 26 (EP backward).
- Atomic cross-rank metadata/count and pre-transport handshakes across
  :func:`build_ep_dispatch_plan`, :func:`dispatch`, and :func:`return_and_combine`,
  ensuring any unilateral local error or cross-rank mismatch aborts all ranks together
  without peer timeouts.
- Pluggable :class:`EPTransport` protocol (ready for Task 25 HCCL EP transport bindings)
  with a 0-numel-safe :class:`TorchDistributedEPTransport` for Gloo/HCCL/NCCL and an
  in-process :class:`SimulatedEPTransport` for deterministic peer arrival-order tests.
- Explicit adapter protocols for Task 15 (:class:`TokenDispatchAdapter`) and Task 16
  (:class:`FixedSlotCombineAdapter`), plus self-contained deterministic baselines that
  restore canonical ``(token_idx, slot_idx)`` order before fixed-order FP32 combine.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch
import torch.distributed as dist

_SUPPORTED_FLOAT_DTYPES: tuple[torch.dtype, ...] = (
    torch.float32,
    torch.bfloat16,
    torch.float16,
)
_SUPPORTED_INDEX_DTYPES: tuple[torch.dtype, ...] = (torch.int32, torch.int64)
_SUPPORTED_COMBINE_ORDERS: tuple[str, ...] = ("expert_id", "slot_index")

_DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.float32: 1,
    torch.bfloat16: 2,
    torch.float16: 3,
}
_CODE_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}
_COMBINE_ORDER_TO_CODE: dict[str, int] = {
    "expert_id": 1,
    "slot_index": 2,
}

# Error codes exchanged atomically during cross-rank handshakes so every rank
# fails closed together without hanging on a subsequent collective.
_ERR_NONE = 0
_ERR_TOPOLOGY_RANK = 1
_ERR_INPUT_SHAPE_DTYPE = 2
_ERR_INVALID_EXPERT_ID = 3
_ERR_DEVICE_MISMATCH = 4
_ERR_UNSUPPORTED_DTYPE = 5
_ERR_INVALID_DIM = 6
_ERR_INVALID_COMBINE_ORDER = 7
_ERR_PLAN_DRIFT = 8
_ERR_PLAN_INVARIANT = 9
_ERR_EXPERT_OWNER = 10

_ERROR_CODE_NAMES: dict[int, str] = {
    _ERR_TOPOLOGY_RANK: "topology_rank_or_world_size_mismatch",
    _ERR_INPUT_SHAPE_DTYPE: "invalid_input_shape_or_dtype",
    _ERR_INVALID_EXPERT_ID: "invalid_expert_id_out_of_range",
    _ERR_DEVICE_MISMATCH: "input_tensor_device_mismatch",
    _ERR_UNSUPPORTED_DTYPE: "unsupported_activation_dtype",
    _ERR_INVALID_DIM: "invalid_hidden_dim_or_top_k",
    _ERR_INVALID_COMBINE_ORDER: "unsupported_combine_order",
    _ERR_PLAN_DRIFT: "return_routing_drift_from_saved_plan",
    _ERR_PLAN_INVARIANT: "saved_plan_invariant_violation",
    _ERR_EXPERT_OWNER: "received expert IDs not owned by this rank",
}

_META_HEADER_LEN = 10
_STAGE_DISPATCH = 1
_STAGE_RETURN = 2
_STAGE_PLAN_READY = 3

_MAPPING_TENSOR_FIELDS: frozenset[str] = frozenset(
    {
        "valid_flat_indices",
        "valid_token_indices",
        "valid_slot_indices",
        "valid_expert_ids",
        "send_perm",
        "inv_send_perm",
        "send_token_indices",
        "send_expert_ids",
        "recv_expert_ids",
        "recv_local_expert_ids",
        "recv_expert_perm",
        "inv_recv_expert_perm",
    }
)


class EPPlanError(ValueError):
    """Fail-closed error raised on invalid EP topology, plan, or cross-rank contract."""


def _require_int(
    name: str,
    value: Any,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EPPlanError(f"{name} must be an int (got {type(value).__name__}: {value!r})")
    if min_value is not None and value < min_value:
        raise EPPlanError(f"{name} must be >= {min_value} (got {value})")
    if max_value is not None and value > max_value:
        raise EPPlanError(f"{name} must be <= {max_value} (got {value})")
    return value


def _prefix_sums(counts: Sequence[int]) -> tuple[int, ...]:
    offsets = [0]
    acc = 0
    for c in counts:
        acc += int(c)
        offsets.append(acc)
    return tuple(offsets)


def _invert_permutation(perm: torch.Tensor) -> torch.Tensor:
    inv = torch.empty_like(perm)
    if perm.numel() > 0:
        inv[perm] = torch.arange(perm.numel(), dtype=perm.dtype, device=perm.device)
    return inv


def _hash_local_route(
    *,
    topology: EPTopology,
    num_tokens: int,
    top_k: int,
    valid_flat_indices: torch.Tensor,
    valid_expert_ids: torch.Tensor,
    send_perm: torch.Tensor,
    send_expert_ids: torch.Tensor,
) -> int:
    """Deterministic 63-bit digest of one rank's local routing and send order."""
    hasher = hashlib.sha256()
    header = (
        f"route_v1:{topology.signature_hash()}:{topology.ep_rank}:"
        f"{num_tokens}:{top_k}:{valid_flat_indices.numel()}"
    ).encode("ascii")
    hasher.update(header)
    for tensor in (valid_flat_indices, valid_expert_ids, send_perm, send_expert_ids):
        cpu_i64 = tensor.detach().to(device="cpu", dtype=torch.int64).contiguous()
        hasher.update(cpu_i64.numpy().tobytes())
    return int.from_bytes(hasher.digest()[:8], "big") & ((1 << 63) - 1)


def _compute_plan_id(
    *,
    topology_sig: int,
    global_send_matrix: tuple[tuple[int, ...], ...],
    per_rank_route_digests: tuple[int, ...],
    top_k: int,
    hidden_dim: int,
    dtype_code: int,
    combine_code: int,
) -> int:
    """Deterministic 63-bit shared plan ID covering all ranks' routing digests."""
    payload = (
        f"plan_v2:{topology_sig}:{global_send_matrix}:{per_rank_route_digests}:"
        f"{top_k}:{hidden_dim}:{dtype_code}:{combine_code}"
    ).encode("ascii")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _tensors_bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Strict raw-byte equality (distinguishes +0.0 vs -0.0 and NaN bit patterns)."""
    if a.dtype != b.dtype or a.shape != b.shape or a.device != b.device:
        return False
    if a.numel() == 0:
        return True
    a_bytes = a.contiguous().view(torch.uint8)
    b_bytes = b.contiguous().view(torch.uint8)
    return bool(torch.equal(a_bytes, b_bytes))


@dataclass(frozen=True)
class EPTopology:
    """Immutable expert-parallel topology and expert-to-rank ownership map.

    Guarantees:
    - ``ep_world_size >= 1`` and ``0 <= ep_rank < ep_world_size``.
    - ``num_experts >= ep_world_size``.
    - Ownership bijection: every global expert ``e in [0, num_experts)`` is owned by
      exactly one rank ``expert_to_rank[e] in [0, ep_world_size)``, giving a unique
      ``(owner_rank, local_expert_idx)`` pair.
    """

    ep_world_size: int
    ep_rank: int
    num_experts: int
    expert_to_rank: tuple[int, ...]

    def __post_init__(self) -> None:
        ws = _require_int("ep_world_size", self.ep_world_size, min_value=1)
        _require_int("ep_rank", self.ep_rank, min_value=0, max_value=ws - 1)
        n_exp = _require_int("num_experts", self.num_experts, min_value=ws)
        if not isinstance(self.expert_to_rank, tuple):
            raise EPPlanError("expert_to_rank must be a tuple of ints")
        if len(self.expert_to_rank) != n_exp:
            raise EPPlanError(
                f"expert_to_rank length ({len(self.expert_to_rank)}) must equal "
                f"num_experts ({n_exp})"
            )
        for idx, owner in enumerate(self.expert_to_rank):
            _require_int(f"expert_to_rank[{idx}]", owner, min_value=0, max_value=ws - 1)

    @classmethod
    def contiguous(cls, num_experts: int, ep_world_size: int, ep_rank: int) -> EPTopology:
        """Build a contiguous block expert placement across ``ep_world_size`` ranks."""
        ws = _require_int("ep_world_size", ep_world_size, min_value=1)
        rank = _require_int("ep_rank", ep_rank, min_value=0, max_value=ws - 1)
        n_exp = _require_int("num_experts", num_experts, min_value=ws)
        base, rem = divmod(n_exp, ws)
        mapping: list[int] = []
        for r in range(ws):
            count = base + (1 if r < rem else 0)
            mapping.extend([r] * count)
        return cls(
            ep_world_size=ws,
            ep_rank=rank,
            num_experts=n_exp,
            expert_to_rank=tuple(mapping),
        )

    @classmethod
    def from_mapping(
        cls,
        expert_to_rank: Sequence[int],
        ep_world_size: int,
        ep_rank: int,
    ) -> EPTopology:
        """Build an EP topology from an explicit expert-to-rank ownership sequence."""
        if isinstance(expert_to_rank, (str, bytes)):
            raise EPPlanError("expert_to_rank must be a sequence of integer rank IDs")
        mapping = tuple(expert_to_rank)
        return cls(
            ep_world_size=ep_world_size,
            ep_rank=ep_rank,
            num_experts=len(mapping),
            expert_to_rank=mapping,
        )

    def owner_rank(self, expert_id: int) -> int:
        eid = _require_int("expert_id", expert_id, min_value=0, max_value=self.num_experts - 1)
        return self.expert_to_rank[eid]

    def local_expert_ids(self, rank: int | None = None) -> tuple[int, ...]:
        target = (
            self.ep_rank
            if rank is None
            else _require_int("rank", rank, min_value=0, max_value=self.ep_world_size - 1)
        )
        return tuple(eid for eid, owner in enumerate(self.expert_to_rank) if owner == target)

    def num_local_experts(self, rank: int | None = None) -> int:
        return len(self.local_expert_ids(rank))

    def rank_expert_counts(self) -> tuple[int, ...]:
        counts = [0] * self.ep_world_size
        for owner in self.expert_to_rank:
            counts[owner] += 1
        return tuple(counts)

    def global_to_local_expert(self, expert_id: int) -> tuple[int, int]:
        eid = _require_int("expert_id", expert_id, min_value=0, max_value=self.num_experts - 1)
        owner = self.expert_to_rank[eid]
        local_idx = 0
        for other in range(eid):
            if self.expert_to_rank[other] == owner:
                local_idx += 1
        return owner, local_idx

    def local_to_global_expert(self, local_expert_idx: int, rank: int | None = None) -> int:
        local_ids = self.local_expert_ids(rank)
        idx = _require_int(
            "local_expert_idx",
            local_expert_idx,
            min_value=0,
            max_value=len(local_ids) - 1,
        )
        return local_ids[idx]

    def signature_hash(self) -> int:
        """Deterministic 63-bit positive integer digest for cross-rank verification."""
        payload = f"ep_v1:{self.ep_world_size}:{self.num_experts}:{self.expert_to_rank}".encode(
            "ascii"
        )
        digest = hashlib.sha256(payload).digest()
        return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ep_world_size": self.ep_world_size,
            "ep_rank": self.ep_rank,
            "num_experts": self.num_experts,
            "expert_to_rank": list(self.expert_to_rank),
            "signature_hash": self.signature_hash(),
        }


ExpertPlacement = EPTopology


@runtime_checkable
class EPTransport(Protocol):
    """Pluggable EP collective transport interface (ready for Task 25 HCCL bindings).

    Transport Ordering Contract
    ---------------------------
    ``all_to_all_v`` is a bit-exact data-movement collective: regardless of the order in
    which peer messages arrive or complete over the wire, the returned buffer MUST place
    peer ``src_rank``'s payload at slice ``[recv_offsets[src_rank] : recv_offsets[src_rank + 1]]``
    preserving intra-peer row order. Arbitrary wire corruption (swapping rows across peers,
    reversing rows within a slice, or duplicating/dropping rows) violates this transport
    contract.
    """

    @property
    def backend_id(self) -> str: ...

    @property
    def world_size(self) -> int: ...

    @property
    def rank(self) -> int: ...

    def all_gather_int64(self, local_vec: torch.Tensor) -> torch.Tensor:
        """All-gather a 1D int64 tensor of shape ``[M]`` into ``[world_size, M]``."""
        ...

    def all_to_all_v(
        self,
        send_buf: torch.Tensor,
        send_counts: Sequence[int],
        recv_counts: Sequence[int],
    ) -> torch.Tensor:
        """Variable-size all-to-all along dim 0, guaranteed 0-numel-safe."""
        ...


class SingleRankEPTransport:
    """Identity transport for ``ep_world_size == 1`` without requiring torch.distributed."""

    @property
    def backend_id(self) -> str:
        return "single_rank_local"

    @property
    def world_size(self) -> int:
        return 1

    @property
    def rank(self) -> int:
        return 0

    def all_gather_int64(self, local_vec: torch.Tensor) -> torch.Tensor:
        if local_vec.ndim != 1 or local_vec.dtype != torch.int64:
            raise EPPlanError("all_gather_int64 expects a 1D torch.int64 tensor")
        return local_vec.contiguous().unsqueeze(0).clone()

    def all_to_all_v(
        self,
        send_buf: torch.Tensor,
        send_counts: Sequence[int],
        recv_counts: Sequence[int],
    ) -> torch.Tensor:
        if list(send_counts) != [send_buf.size(0)] or list(recv_counts) != [send_buf.size(0)]:
            raise EPPlanError(
                f"SingleRankEPTransport count mismatch: send_counts={list(send_counts)}, "
                f"recv_counts={list(recv_counts)}, rows={send_buf.size(0)}"
            )
        return send_buf.contiguous().clone()


class TorchDistributedEPTransport:
    """0-numel-safe EP transport backed by ``torch.distributed`` (Gloo / HCCL / NCCL).

    When any peer split in ``send_counts`` or ``recv_counts`` is zero, every zero-count
    peer slice is padded with 1 dummy row before ``dist.all_to_all_single`` and stripped
    afterwards. Because ``send_counts[i][j] == recv_counts[j][i]``,
    ``max(send_counts[i][j], 1) == max(recv_counts[j][i], 1)`` holds identically across
    all ranks without extra communication and prevents 0-numel HCCL errors or hangs.
    """

    def __init__(
        self,
        group: dist.ProcessGroup | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        if not dist.is_initialized():
            raise EPPlanError("torch.distributed process group must be initialized")
        self._group = group
        self._world_size = dist.get_world_size(group=group)
        self._rank = dist.get_rank(group=group)
        self._backend = str(dist.get_backend(group=group))
        if device is None:
            if self._backend == "gloo":
                self._device = torch.device("cpu")
            elif self._backend == "hccl":
                npu = getattr(torch, "npu", None)
                if npu is None:
                    raise EPPlanError(
                        "HCCL default device requires torch.npu. Import torch_npu before "
                        "constructing TorchDistributedEPTransport."
                    )
                self._device = torch.device("npu", npu.current_device())
            elif self._backend == "nccl":
                self._device = torch.device("cuda", torch.cuda.current_device())
            else:
                self._device = torch.device("cpu")
        else:
            self._device = torch.device(device)

    @property
    def backend_id(self) -> str:
        return f"torch_dist_{self._backend}"

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def device(self) -> torch.device:
        return self._device

    def all_gather_int64(self, local_vec: torch.Tensor) -> torch.Tensor:
        if local_vec.ndim != 1 or local_vec.dtype != torch.int64:
            raise EPPlanError("all_gather_int64 expects a 1D torch.int64 tensor")
        src_device = local_vec.device
        send = local_vec.to(device=self._device, dtype=torch.int64).contiguous()
        if self._world_size == 1:
            return send.unsqueeze(0).to(device=src_device)
        gathered = [torch.empty_like(send) for _ in range(self._world_size)]
        dist.all_gather(gathered, send, group=self._group)
        return torch.stack(gathered, dim=0).to(device=src_device)

    def all_to_all_v(
        self,
        send_buf: torch.Tensor,
        send_counts: Sequence[int],
        recv_counts: Sequence[int],
    ) -> torch.Tensor:
        send_list = [int(c) for c in send_counts]
        recv_list = [int(c) for c in recv_counts]
        if len(send_list) != self._world_size or len(recv_list) != self._world_size:
            raise EPPlanError(
                f"send_counts/recv_counts length must equal world_size ({self._world_size})"
            )
        if any(c < 0 for c in send_list) or any(c < 0 for c in recv_list):
            raise EPPlanError("send_counts and recv_counts must be non-negative")
        total_send = sum(send_list)
        total_recv = sum(recv_list)
        if send_buf.size(0) != total_send:
            raise EPPlanError(
                f"send_buf leading dim ({send_buf.size(0)}) != sum(send_counts) ({total_send})"
            )

        src_device = send_buf.device
        trailing = tuple(send_buf.shape[1:])
        send_contig = send_buf.to(device=self._device).contiguous()

        if self._world_size == 1:
            if len(recv_list) != 1 or recv_list[0] < 0 or total_recv != send_buf.size(0):
                raise EPPlanError(
                    f"Single-rank all_to_all_v count mismatch: send_counts={send_list}, "
                    f"recv_counts={recv_list}, rows={send_buf.size(0)}"
                )
            return send_contig.clone().to(device=src_device)

        has_zero = any(c == 0 for c in send_list) or any(c == 0 for c in recv_list)
        if not has_zero:
            recv_buf = torch.empty(
                (total_recv, *trailing),
                dtype=send_contig.dtype,
                device=self._device,
            )
            dist.all_to_all_single(
                recv_buf,
                send_contig,
                output_split_sizes=recv_list,
                input_split_sizes=send_list,
                group=self._group,
            )
            return recv_buf.to(device=src_device)

        # 0-numel-safe padded all_to_all_single: every peer split is >= 1.
        padded_send_counts = [c if c > 0 else 1 for c in send_list]
        padded_recv_counts = [c if c > 0 else 1 for c in recv_list]
        padded_send = torch.zeros(
            (sum(padded_send_counts), *trailing),
            dtype=send_contig.dtype,
            device=self._device,
        )
        src_off = 0
        pad_off = 0
        for c, pc in zip(send_list, padded_send_counts, strict=True):
            if c > 0:
                padded_send[pad_off : pad_off + c].copy_(send_contig[src_off : src_off + c])
            src_off += c
            pad_off += pc

        padded_recv = torch.empty(
            (sum(padded_recv_counts), *trailing),
            dtype=send_contig.dtype,
            device=self._device,
        )
        dist.all_to_all_single(
            padded_recv,
            padded_send,
            output_split_sizes=padded_recv_counts,
            input_split_sizes=padded_send_counts,
            group=self._group,
        )

        if total_recv == 0:
            return torch.empty((0, *trailing), dtype=send_contig.dtype, device=src_device)

        recv_buf = torch.empty(
            (total_recv, *trailing),
            dtype=send_contig.dtype,
            device=self._device,
        )
        dst_off = 0
        pad_off = 0
        for c, pc in zip(recv_list, padded_recv_counts, strict=True):
            if c > 0:
                recv_buf[dst_off : dst_off + c].copy_(padded_recv[pad_off : pad_off + c])
            dst_off += c
            pad_off += pc
        return recv_buf.to(device=src_device)


class SimulatedEPFabric:
    """In-process multi-rank fabric modeling peer completion order under the EP contract.

    Each rank obtains a :class:`SimulatedEPTransport` handle via :meth:`transport_for_rank`.
    Passing a custom ``arrival_order`` (e.g. reversed or rotated peer rank order) copies
    incoming peer chunks in that completion order into their designated source-rank
    offset slices (matching the :class:`EPTransport` contract: peer arrival timing does
    not alter the materialized peer-rank-major layout).
    """

    def __init__(
        self,
        world_size: int,
        *,
        arrival_order: Sequence[int] | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        ws = _require_int("world_size", world_size, min_value=1)
        if arrival_order is None:
            order = tuple(range(ws))
        else:
            order = tuple(
                _require_int("arrival_order[i]", r, min_value=0, max_value=ws - 1)
                for r in arrival_order
            )
            if len(order) != ws or len(set(order)) != ws:
                raise EPPlanError(
                    f"arrival_order must be a permutation of 0..{ws - 1} (got {order})"
                )
        self._world_size = ws
        self._arrival_order = order
        self._timeout = float(timeout_seconds)
        self._barrier = threading.Barrier(ws, timeout=self._timeout)
        self._gather_slots: list[torch.Tensor | None] = [None] * ws
        self._a2a_payloads: list[list[torch.Tensor] | None] = [None] * ws

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def arrival_order(self) -> tuple[int, ...]:
        return self._arrival_order

    def transport_for_rank(self, rank: int) -> SimulatedEPTransport:
        r = _require_int("rank", rank, min_value=0, max_value=self._world_size - 1)
        return SimulatedEPTransport(self, r)

    def _all_gather_int64(self, rank: int, local_vec: torch.Tensor) -> torch.Tensor:
        if local_vec.ndim != 1 or local_vec.dtype != torch.int64:
            raise EPPlanError("all_gather_int64 expects a 1D torch.int64 tensor")
        self._gather_slots[rank] = local_vec.detach().clone()
        self._barrier.wait()
        try:
            stacked = torch.stack([t.to(local_vec.device) for t in self._gather_slots], dim=0)
        finally:
            self._barrier.wait()
        return stacked

    def _all_to_all_v(
        self,
        rank: int,
        send_buf: torch.Tensor,
        send_counts: Sequence[int],
        recv_counts: Sequence[int],
    ) -> torch.Tensor:
        send_list = [int(c) for c in send_counts]
        recv_list = [int(c) for c in recv_counts]
        if len(send_list) != self._world_size or len(recv_list) != self._world_size:
            raise EPPlanError(
                f"send_counts/recv_counts length must equal world_size ({self._world_size})"
            )
        if sum(send_list) != send_buf.size(0):
            raise EPPlanError(
                f"send_buf leading dim ({send_buf.size(0)}) != sum(send_counts) ({sum(send_list)})"
            )

        chunks: list[torch.Tensor] = []
        off = 0
        for c in send_list:
            chunks.append(send_buf[off : off + c].detach().clone())
            off += c
        self._a2a_payloads[rank] = chunks
        self._barrier.wait()
        try:
            trailing = tuple(send_buf.shape[1:])
            total_recv = sum(recv_list)
            recv_offsets = _prefix_sums(recv_list)
            recv_buf = torch.empty(
                (total_recv, *trailing),
                dtype=send_buf.dtype,
                device=send_buf.device,
            )
            # Materialize incoming peer chunks in configured completion order into
            # each peer's fixed source-rank offset slice.
            for src_rank in self._arrival_order:
                src_chunks = self._a2a_payloads[src_rank]
                assert src_chunks is not None
                chunk = src_chunks[rank]
                expected = recv_list[src_rank]
                if chunk.size(0) != expected:
                    raise EPPlanError(
                        f"SimulatedEPFabric count mismatch from rank {src_rank} -> {rank}: "
                        f"sent {chunk.size(0)}, expected {expected}"
                    )
                if expected > 0:
                    start = recv_offsets[src_rank]
                    recv_buf[start : start + expected].copy_(chunk.to(send_buf.device))
        finally:
            self._barrier.wait()
        return recv_buf


class SimulatedEPTransport:
    """Per-rank view of :class:`SimulatedEPFabric`."""

    def __init__(self, fabric: SimulatedEPFabric, rank: int) -> None:
        self._fabric = fabric
        self._rank = rank

    @property
    def backend_id(self) -> str:
        return f"simulated_ep_order_{'_'.join(str(r) for r in self._fabric.arrival_order)}"

    @property
    def world_size(self) -> int:
        return self._fabric.world_size

    @property
    def rank(self) -> int:
        return self._rank

    def all_gather_int64(self, local_vec: torch.Tensor) -> torch.Tensor:
        return self._fabric._all_gather_int64(self._rank, local_vec)

    def all_to_all_v(
        self,
        send_buf: torch.Tensor,
        send_counts: Sequence[int],
        recv_counts: Sequence[int],
    ) -> torch.Tensor:
        return self._fabric._all_to_all_v(self._rank, send_buf, send_counts, recv_counts)


@runtime_checkable
class TokenDispatchAdapter(Protocol):
    """Adapter protocol for Task 15 (token dispatch & inverse mapping)."""

    def pack_for_dispatch(
        self,
        hidden_states: torch.Tensor,
        send_token_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Pack local token rows into rank/expert-ordered send buffer."""
        ...

    def unpack_from_return(
        self,
        returned_slots: torch.Tensor,
        inv_send_perm: torch.Tensor,
        valid_flat_indices: torch.Tensor,
        num_tokens: int,
        top_k: int,
    ) -> torch.Tensor:
        """Restore returned packed slots into canonical ``[num_tokens, top_k, hidden_dim]``."""
        ...


class DefaultTokenDispatchAdapter:
    """Self-contained deterministic baseline for Task 15 token dispatch & inverse mapping."""

    def pack_for_dispatch(
        self,
        hidden_states: torch.Tensor,
        send_token_indices: torch.Tensor,
    ) -> torch.Tensor:
        hidden_dim = hidden_states.size(1)
        if send_token_indices.numel() == 0:
            return torch.empty(
                (0, hidden_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
        return hidden_states.index_select(0, send_token_indices).contiguous()

    def unpack_from_return(
        self,
        returned_slots: torch.Tensor,
        inv_send_perm: torch.Tensor,
        valid_flat_indices: torch.Tensor,
        num_tokens: int,
        top_k: int,
    ) -> torch.Tensor:
        hidden_dim = returned_slots.size(1)
        flat = torch.zeros(
            (num_tokens * top_k, hidden_dim),
            dtype=returned_slots.dtype,
            device=returned_slots.device,
        )
        if inv_send_perm.numel() > 0:
            canonical_valid = returned_slots.index_select(0, inv_send_perm)
            flat.index_copy_(0, valid_flat_indices, canonical_valid)
        return flat.view(num_tokens, top_k, hidden_dim)


@runtime_checkable
class FixedSlotCombineAdapter(Protocol):
    """Adapter protocol for Task 16 (fixed-slot combine after expert return)."""

    def combine(
        self,
        slot_outputs: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        output_dtype: torch.dtype,
        combine_order: str = "expert_id",
    ) -> torch.Tensor:
        """Deterministically combine canonical ``[T, K, H]`` slots into ``[T, H]``."""
        ...


class DefaultFixedSlotCombineAdapter:
    """Self-contained deterministic baseline for Task 16 fixed-slot combine.

    Always accumulates in FP32 in a declared, arrival-order-independent order
    (``"expert_id"`` ascending by default, or ``"slot_index"``), masks dropped slots
    before multiplication so invalid data cannot leak, and downcasts once at final write.
    """

    def combine(
        self,
        slot_outputs: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        output_dtype: torch.dtype,
        combine_order: str = "expert_id",
    ) -> torch.Tensor:
        if combine_order not in _SUPPORTED_COMBINE_ORDERS:
            raise EPPlanError(
                f"Unsupported combine_order {combine_order!r}; "
                f"expected one of {_SUPPORTED_COMBINE_ORDERS}"
            )
        if output_dtype not in _SUPPORTED_FLOAT_DTYPES:
            raise EPPlanError(f"Unsupported output_dtype {output_dtype}")

        num_tokens, top_k, hidden_dim = slot_outputs.shape
        if num_tokens == 0:
            return torch.empty(
                (0, hidden_dim),
                dtype=output_dtype,
                device=slot_outputs.device,
            )

        if combine_order == "expert_id":
            # Sort each token's slots stably by (not valid, expert_id, slot_idx) so
            # valid slots accumulate strictly in ascending expert_id order regardless
            # of peer arrival order or input slot permutation.
            if valid_mask.any().item():
                max_sentinel = int(topk_ids[valid_mask].to(torch.int64).max().item()) + 1
            else:
                max_sentinel = 1
            safe_ids = torch.where(
                valid_mask,
                topk_ids.to(torch.int64),
                torch.full_like(topk_ids, max_sentinel, dtype=torch.int64),
            )
            order = torch.argsort(safe_ids, dim=1, stable=True)
            gather_idx = order.unsqueeze(-1).expand(-1, -1, hidden_dim)
            ordered_slots = torch.gather(slot_outputs, dim=1, index=gather_idx)
            ordered_weights = torch.gather(topk_weights, dim=1, index=order)
            ordered_valid = torch.gather(valid_mask, dim=1, index=order)
        else:
            ordered_slots = slot_outputs
            ordered_weights = topk_weights
            ordered_valid = valid_mask

        acc = torch.zeros(
            (num_tokens, hidden_dim),
            dtype=torch.float32,
            device=slot_outputs.device,
        )
        zero = torch.zeros((), dtype=torch.float32, device=slot_outputs.device)
        for k in range(top_k):
            v_k = ordered_valid[:, k].unsqueeze(-1)
            # Zero masked slots before multiplying so NaN/Inf in dropped slots cannot leak.
            safe_slot = torch.where(v_k, ordered_slots[:, k, :].to(torch.float32), zero)
            safe_weight = torch.where(
                v_k, ordered_weights[:, k].to(torch.float32).unsqueeze(-1), zero
            )
            acc = acc + (safe_slot * safe_weight)

        return acc.to(dtype=output_dtype)


@dataclass(frozen=True)
class EPForwardMappings:
    """Immutable forward routing/permutation metadata reusable by Task 26 backward.

    All tensor fields are snapshotted on construction and returned as defensive clones on
    public attribute access so external in-place mutation cannot corrupt saved routing or
    coverage invariants.
    """

    topology: EPTopology
    num_tokens: int
    top_k: int
    num_valid_slots: int
    valid_flat_indices: torch.Tensor
    valid_token_indices: torch.Tensor
    valid_slot_indices: torch.Tensor
    valid_expert_ids: torch.Tensor
    send_perm: torch.Tensor
    inv_send_perm: torch.Tensor
    send_token_indices: torch.Tensor
    send_expert_ids: torch.Tensor
    send_rank_counts: tuple[int, ...]
    send_rank_offsets: tuple[int, ...]
    recv_rank_counts: tuple[int, ...]
    recv_rank_offsets: tuple[int, ...]
    total_recv_slots: int
    recv_expert_ids: torch.Tensor
    recv_local_expert_ids: torch.Tensor
    recv_expert_perm: torch.Tensor
    inv_recv_expert_perm: torch.Tensor
    local_expert_counts: tuple[int, ...]
    local_expert_offsets: tuple[int, ...]

    def __post_init__(self) -> None:
        # Clone every tensor field into private detached storage so mutating caller
        # tensors after construction cannot alter saved mappings.
        for name in _MAPPING_TENSOR_FIELDS:
            val = object.__getattribute__(self, name)
            if not isinstance(val, torch.Tensor):
                raise EPPlanError(f"EPForwardMappings.{name} must be a torch.Tensor")
            object.__setattr__(self, name, val.detach().clone())

    def __getattribute__(self, name: str) -> Any:
        val = object.__getattribute__(self, name)
        if name in _MAPPING_TENSOR_FIELDS:
            return val.clone()
        return val

    def _raw(self, name: str) -> torch.Tensor:
        """Internal read-only access to snapshotted tensor (never exposed to callers)."""
        return object.__getattribute__(self, name)

    def reconstruct_valid_mask(self) -> torch.Tensor:
        """Reconstruct the canonical ``[num_tokens, top_k]`` bool mask from saved slots."""
        vflat = self._raw("valid_flat_indices")
        mask = torch.zeros(
            (self.num_tokens * self.top_k,),
            dtype=torch.bool,
            device=vflat.device,
        )
        if vflat.numel() > 0:
            mask.index_fill_(0, vflat, True)
        return mask.view(self.num_tokens, self.top_k)

    def verify_invariants(self) -> None:
        """Fail closed if any permutation bijection, coverage, or bucket invariant fails."""
        ws = self.topology.ep_world_size
        n_exp = self.topology.num_experts
        _require_int("num_tokens", self.num_tokens, min_value=0)
        _require_int("top_k", self.top_k, min_value=1)
        _require_int("num_valid_slots", self.num_valid_slots, min_value=0)
        _require_int("total_recv_slots", self.total_recv_slots, min_value=0)

        if len(self.send_rank_counts) != ws or any(c < 0 for c in self.send_rank_counts):
            raise EPPlanError("send_rank_counts must have length ep_world_size with values >= 0")
        if len(self.recv_rank_counts) != ws or any(c < 0 for c in self.recv_rank_counts):
            raise EPPlanError("recv_rank_counts must have length ep_world_size with values >= 0")

        if sum(self.send_rank_counts) != self.num_valid_slots:
            raise EPPlanError(
                f"Conservation violation: sum(send_rank_counts)={sum(self.send_rank_counts)} "
                f"!= num_valid_slots={self.num_valid_slots}"
            )
        if self.send_rank_offsets != _prefix_sums(self.send_rank_counts):
            raise EPPlanError("send_rank_offsets do not match prefix sums of send_rank_counts")
        if sum(self.recv_rank_counts) != self.total_recv_slots:
            raise EPPlanError(
                f"Conservation violation: sum(recv_rank_counts)={sum(self.recv_rank_counts)} "
                f"!= total_recv_slots={self.total_recv_slots}"
            )
        if self.recv_rank_offsets != _prefix_sums(self.recv_rank_counts):
            raise EPPlanError("recv_rank_offsets do not match prefix sums of recv_rank_counts")
        n_local_experts = self.topology.num_local_experts()
        if (
            not isinstance(self.local_expert_counts, tuple)
            or len(self.local_expert_counts) != n_local_experts
            or any(
                isinstance(c, bool) or not isinstance(c, int) or c < 0
                for c in self.local_expert_counts
            )
        ):
            raise EPPlanError(
                f"local_expert_counts must be a tuple of {n_local_experts} non-negative ints"
            )
        if sum(self.local_expert_counts) != self.total_recv_slots:
            raise EPPlanError(
                f"Conservation violation: sum(local_expert_counts)="
                f"{sum(self.local_expert_counts)} != total_recv_slots={self.total_recv_slots}"
            )
        if self.local_expert_offsets != _prefix_sums(self.local_expert_counts):
            raise EPPlanError(
                "local_expert_offsets do not match prefix sums of local_expert_counts"
            )

        vflat = self._raw("valid_flat_indices")
        vtok = self._raw("valid_token_indices")
        vslot = self._raw("valid_slot_indices")
        veid = self._raw("valid_expert_ids")
        sperm = self._raw("send_perm")
        isperm = self._raw("inv_send_perm")
        stok = self._raw("send_token_indices")
        seid = self._raw("send_expert_ids")
        reid = self._raw("recv_expert_ids")
        rleid = self._raw("recv_local_expert_ids")
        rperm = self._raw("recv_expert_perm")
        irperm = self._raw("inv_recv_expert_perm")

        device = vflat.device
        for name, tensor, expected_len in (
            ("valid_flat_indices", vflat, self.num_valid_slots),
            ("valid_token_indices", vtok, self.num_valid_slots),
            ("valid_slot_indices", vslot, self.num_valid_slots),
            ("valid_expert_ids", veid, self.num_valid_slots),
            ("send_perm", sperm, self.num_valid_slots),
            ("inv_send_perm", isperm, self.num_valid_slots),
            ("send_token_indices", stok, self.num_valid_slots),
            ("send_expert_ids", seid, self.num_valid_slots),
            ("recv_expert_ids", reid, self.total_recv_slots),
            ("recv_local_expert_ids", rleid, self.total_recv_slots),
            ("recv_expert_perm", rperm, self.total_recv_slots),
            ("inv_recv_expert_perm", irperm, self.total_recv_slots),
        ):
            if tensor.ndim != 1 or tensor.dtype != torch.int64 or tensor.numel() != expected_len:
                raise EPPlanError(
                    f"EPForwardMappings.{name} must be 1D int64 of length {expected_len}"
                )
            if tensor.device != device:
                raise EPPlanError(f"EPForwardMappings.{name} device mismatch")

        max_flat = self.num_tokens * self.top_k
        if self.num_valid_slots > 0:
            if int(vflat.min().item()) < 0 or int(vflat.max().item()) >= max_flat:
                raise EPPlanError(f"valid_flat_indices out of bounds [0, {max_flat})")
            # Strict ascending order guarantees both uniqueness and canonical (token, slot) order.
            if self.num_valid_slots > 1 and not bool((vflat[1:] > vflat[:-1]).all().item()):
                raise EPPlanError(
                    "valid_flat_indices must be strictly increasing (unique canonical slots)"
                )
            expected_tok = torch.div(vflat, self.top_k, rounding_mode="floor")
            expected_slot = torch.remainder(vflat, self.top_k)
            if not torch.equal(vtok, expected_tok) or not torch.equal(vslot, expected_slot):
                raise EPPlanError(
                    "valid_token_indices/valid_slot_indices disagree with valid_flat_indices"
                )
            if int(veid.min().item()) < 0 or int(veid.max().item()) >= n_exp:
                raise EPPlanError(f"valid_expert_ids out of bounds [0, {n_exp})")

            if (
                int(sperm.min().item()) < 0
                or int(sperm.max().item()) >= self.num_valid_slots
                or int(isperm.min().item()) < 0
                or int(isperm.max().item()) >= self.num_valid_slots
            ):
                raise EPPlanError("send_perm/inv_send_perm out of bounds")
            ident_send = torch.arange(self.num_valid_slots, dtype=torch.int64, device=device)
            if not torch.equal(sperm.index_select(0, isperm), ident_send):
                raise EPPlanError("send_perm and inv_send_perm are not exact inverses")
            if not torch.equal(isperm.index_select(0, sperm), ident_send):
                raise EPPlanError("inv_send_perm and send_perm are not exact inverses")
            if not torch.equal(stok, vtok.index_select(0, sperm)):
                raise EPPlanError(
                    "send_token_indices disagrees with valid_token_indices[send_perm]"
                )
            if not torch.equal(seid, veid.index_select(0, sperm)):
                raise EPPlanError("send_expert_ids disagrees with valid_expert_ids[send_perm]")

            # Verify every send bucket routes exclusively to experts owned by that target rank.
            owner_lut = torch.tensor(self.topology.expert_to_rank, dtype=torch.int64, device=device)
            send_owners = owner_lut.index_select(0, seid)
            for dst_r in range(ws):
                start = self.send_rank_offsets[dst_r]
                end = self.send_rank_offsets[dst_r + 1]
                if end > start and not bool((send_owners[start:end] == dst_r).all().item()):
                    raise EPPlanError(
                        f"send_expert_ids bucket for rank {dst_r} contains non-owned expert"
                    )

        if self.total_recv_slots > 0:
            if int(reid.min().item()) < 0 or int(reid.max().item()) >= n_exp:
                raise EPPlanError(f"recv_expert_ids out of bounds [0, {n_exp})")
            local_ids = self.topology.local_expert_ids()
            global_to_local = torch.full((n_exp,), -1, dtype=torch.int64, device=device)
            for li, geid in enumerate(local_ids):
                global_to_local[geid] = li
            expected_rleid = global_to_local.index_select(0, reid)
            if bool((expected_rleid < 0).any().item()):
                raise EPPlanError("recv_expert_ids contains expert not owned by this rank")
            if not torch.equal(rleid, expected_rleid):
                raise EPPlanError("recv_local_expert_ids disagrees with recv_expert_ids")

            if (
                int(rperm.min().item()) < 0
                or int(rperm.max().item()) >= self.total_recv_slots
                or int(irperm.min().item()) < 0
                or int(irperm.max().item()) >= self.total_recv_slots
            ):
                raise EPPlanError("recv_expert_perm/inv_recv_expert_perm out of bounds")
            ident_recv = torch.arange(self.total_recv_slots, dtype=torch.int64, device=device)
            if not torch.equal(rperm.index_select(0, irperm), ident_recv):
                raise EPPlanError(
                    "recv_expert_perm and inv_recv_expert_perm are not exact inverses"
                )
            if not torch.equal(irperm.index_select(0, rperm), ident_recv):
                raise EPPlanError(
                    "inv_recv_expert_perm and recv_expert_perm are not exact inverses"
                )

            grouped_rleid = rleid.index_select(0, rperm)
            for le in range(len(local_ids)):
                start = self.local_expert_offsets[le]
                end = self.local_expert_offsets[le + 1]
                if end > start and not bool((grouped_rleid[start:end] == le).all().item()):
                    raise EPPlanError(
                        f"recv_expert_perm bucket for local expert {le} contains wrong expert"
                    )


@dataclass(frozen=True)
class EPDispatchPlan:
    """Complete, verified variable-size EP dispatch plan for one MoE layer step."""

    mappings: EPForwardMappings
    hidden_dim: int
    dtype: torch.dtype
    combine_order: str
    acc_dtype: torch.dtype
    transport_backend_id: str
    global_send_matrix: tuple[tuple[int, ...], ...]
    per_rank_route_digests: tuple[int, ...] = ()
    plan_id: int = -1

    def __post_init__(self) -> None:
        if self.plan_id == -1:
            computed = _compute_plan_id(
                topology_sig=self.topology.signature_hash(),
                global_send_matrix=self.global_send_matrix,
                per_rank_route_digests=self.per_rank_route_digests,
                top_k=self.mappings.top_k,
                hidden_dim=self.hidden_dim,
                dtype_code=_DTYPE_TO_CODE.get(self.dtype, -1),
                combine_code=_COMBINE_ORDER_TO_CODE.get(self.combine_order, -1),
            )
            object.__setattr__(self, "plan_id", computed)

    @property
    def topology(self) -> EPTopology:
        return self.mappings.topology

    @property
    def saved_route(self) -> EPForwardMappings:
        """Immutable forward mappings ready for Task 26 backward routing."""
        return self.mappings

    def plan_fingerprint(self) -> int:
        """Deterministic 63-bit plan digest identical across all ranks for the same step."""
        return self.plan_id

    def verify_invariants(self) -> None:
        self.mappings.verify_invariants()
        ws = self.topology.ep_world_size
        rank = self.topology.ep_rank
        if len(self.global_send_matrix) != ws or any(
            len(row) != ws for row in self.global_send_matrix
        ):
            raise EPPlanError("global_send_matrix must have shape [ep_world_size, ep_world_size]")
        if any(c < 0 for row in self.global_send_matrix for c in row):
            raise EPPlanError("global_send_matrix entries must be non-negative")
        if self.global_send_matrix[rank] != self.mappings.send_rank_counts:
            raise EPPlanError("Local send_rank_counts disagrees with global_send_matrix")
        expected_recv = tuple(self.global_send_matrix[src][rank] for src in range(ws))
        if expected_recv != self.mappings.recv_rank_counts:
            raise EPPlanError("Local recv_rank_counts disagrees with global_send_matrix")
        if sum(self.global_send_matrix[rank]) != self.mappings.num_valid_slots:
            raise EPPlanError("Local valid slot count disagrees with global_send_matrix row sum")
        if sum(expected_recv) != self.mappings.total_recv_slots:
            raise EPPlanError("Local recv slot count disagrees with global_send_matrix column sum")

    def to_provenance_dict(self) -> dict[str, Any]:
        return {
            "topology": self.topology.to_dict(),
            "num_tokens": self.mappings.num_tokens,
            "top_k": self.mappings.top_k,
            "num_valid_slots": self.mappings.num_valid_slots,
            "total_recv_slots": self.mappings.total_recv_slots,
            "hidden_dim": self.hidden_dim,
            "dtype": str(self.dtype),
            "acc_dtype": str(self.acc_dtype),
            "combine_order": self.combine_order,
            "transport_backend_id": self.transport_backend_id,
            "plan_fingerprint": self.plan_fingerprint(),
            "send_rank_counts": list(self.mappings.send_rank_counts),
            "recv_rank_counts": list(self.mappings.recv_rank_counts),
            "local_expert_counts": list(self.mappings.local_expert_counts),
        }


@dataclass(frozen=True)
class EPDispatchResult:
    """Result of executing forward EP dispatch."""

    expert_inputs: torch.Tensor
    local_expert_counts: tuple[int, ...]
    local_expert_offsets: tuple[int, ...]
    recv_expert_ids: torch.Tensor
    recv_local_expert_ids: torch.Tensor
    saved_route: EPForwardMappings


def _atomic_plan_handshake(
    transport: EPTransport,
    *,
    stage: str,
    stage_code: int,
    local_err_code: int,
    local_err_detail: str,
    plan_fp: int,
    device: torch.device,
) -> None:
    """Exchange ``(local_err_code, stage_code, plan_fp)`` at a plan or payload boundary.

    Guarantees that any unilateral local validation failure, stage mismatch
    (dispatch vs return), or cross-rank plan mismatch aborts all ranks simultaneously
    with :class:`EPPlanError` instead of timing out peers.
    """
    ws = transport.world_size
    local_vec = torch.tensor(
        [local_err_code, stage_code, plan_fp], dtype=torch.int64, device=device
    )
    gathered = transport.all_gather_int64(local_vec).to("cpu")

    err_ranks = [
        (r, int(gathered[r, 0].item()))
        for r in range(ws)
        if int(gathered[r, 0].item()) != _ERR_NONE
    ]
    if err_ranks:
        summary = ", ".join(
            f"rank {r}: {_ERROR_CODE_NAMES.get(code, f'code_{code}')}" for r, code in err_ranks
        )
        local_note = f" (local detail: {local_err_detail})" if local_err_detail else ""
        raise EPPlanError(f"EP {stage} validation failed across ranks: {summary}{local_note}")

    stages = [int(gathered[r, 1].item()) for r in range(ws)]
    if len(set(stages)) != 1:
        raise EPPlanError(f"Cross-rank EP collective stage mismatch: per-rank stage_codes={stages}")

    fps = [int(gathered[r, 2].item()) for r in range(ws)]
    if len(set(fps)) != 1:
        raise EPPlanError(f"Cross-rank EP {stage} plan fingerprint mismatch: per-rank values={fps}")


def _validate_local_plan_inputs(
    topology: EPTopology,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
    hidden_dim: int,
    dtype: torch.dtype,
    combine_order: str,
    transport_world_size: int,
    transport_rank: int,
) -> tuple[int, str, torch.Tensor | None, int, int]:
    """Validate local inputs without raising prematurely so cross-rank handshake stays atomic."""
    if not isinstance(topology, EPTopology):
        return _ERR_TOPOLOGY_RANK, "topology must be an EPTopology instance", None, 0, 0
    if topology.ep_world_size != transport_world_size or topology.ep_rank != transport_rank:
        return (
            _ERR_TOPOLOGY_RANK,
            f"topology (world_size={topology.ep_world_size}, rank={topology.ep_rank}) "
            f"!= transport (world_size={transport_world_size}, rank={transport_rank})",
            None,
            0,
            0,
        )
    if combine_order not in _SUPPORTED_COMBINE_ORDERS:
        return (
            _ERR_INVALID_COMBINE_ORDER,
            f"unsupported combine_order {combine_order!r}; "
            f"expected one of {_SUPPORTED_COMBINE_ORDERS}",
            None,
            0,
            0,
        )
    if dtype not in _DTYPE_TO_CODE:
        return _ERR_UNSUPPORTED_DTYPE, f"unsupported activation dtype: {dtype}", None, 0, 0
    if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
        return (
            _ERR_INVALID_DIM,
            f"hidden_dim must be a positive int (got {hidden_dim!r})",
            None,
            0,
            0,
        )

    if not isinstance(topk_ids, torch.Tensor) or topk_ids.ndim != 2:
        return (
            _ERR_INPUT_SHAPE_DTYPE,
            "topk_ids must be a 2D tensor [num_tokens, top_k]",
            None,
            0,
            0,
        )
    if topk_ids.dtype not in _SUPPORTED_INDEX_DTYPES:
        return (
            _ERR_INPUT_SHAPE_DTYPE,
            f"topk_ids dtype must be int32 or int64 (got {topk_ids.dtype})",
            None,
            0,
            0,
        )
    num_tokens, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    if top_k < 1:
        return _ERR_INVALID_DIM, f"top_k must be >= 1 (got {top_k})", None, num_tokens, top_k

    device = topk_ids.device
    if topk_weights is not None:
        if not isinstance(topk_weights, torch.Tensor) or topk_weights.shape != topk_ids.shape:
            return (
                _ERR_INPUT_SHAPE_DTYPE,
                "topk_weights must match topk_ids shape [num_tokens, top_k]",
                None,
                num_tokens,
                top_k,
            )
        if topk_weights.device != device:
            return (
                _ERR_DEVICE_MISMATCH,
                f"topk_weights device ({topk_weights.device}) != topk_ids device ({device})",
                None,
                num_tokens,
                top_k,
            )
        if topk_weights.dtype not in _SUPPORTED_FLOAT_DTYPES:
            return (
                _ERR_INPUT_SHAPE_DTYPE,
                f"topk_weights dtype must be float32/bfloat16/float16 (got {topk_weights.dtype})",
                None,
                num_tokens,
                top_k,
            )

    if valid_mask is None:
        resolved_mask = torch.ones((num_tokens, top_k), dtype=torch.bool, device=device)
    else:
        if not isinstance(valid_mask, torch.Tensor) or valid_mask.shape != topk_ids.shape:
            return (
                _ERR_INPUT_SHAPE_DTYPE,
                "valid_mask must match topk_ids shape [num_tokens, top_k]",
                None,
                num_tokens,
                top_k,
            )
        if valid_mask.device != device:
            return (
                _ERR_DEVICE_MISMATCH,
                f"valid_mask device ({valid_mask.device}) != topk_ids device ({device})",
                None,
                num_tokens,
                top_k,
            )
        if valid_mask.dtype != torch.bool:
            return (
                _ERR_INPUT_SHAPE_DTYPE,
                f"valid_mask dtype must be torch.bool (got {valid_mask.dtype})",
                None,
                num_tokens,
                top_k,
            )
        resolved_mask = valid_mask

    if num_tokens > 0 and resolved_mask.any().item():
        valid_ids = topk_ids[resolved_mask]
        min_id = int(valid_ids.min().item())
        max_id = int(valid_ids.max().item())
        if min_id < 0 or max_id >= topology.num_experts:
            return (
                _ERR_INVALID_EXPERT_ID,
                f"valid expert id out of range [0, {topology.num_experts}): "
                f"min={min_id}, max={max_id}",
                None,
                num_tokens,
                top_k,
            )

    return _ERR_NONE, "", resolved_mask, num_tokens, top_k


def build_ep_dispatch_plan(
    topology: EPTopology,
    topk_ids: torch.Tensor,
    *,
    hidden_dim: int,
    dtype: torch.dtype,
    topk_weights: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    transport: EPTransport | None = None,
    combine_order: str = "expert_id",
) -> EPDispatchPlan:
    """Build and atomically cross-rank-verify a deterministic variable-size EP dispatch plan.

    All ranks participate in a single fixed-size ``int64`` metadata exchange before any
    data movement, ensuring topology, ``num_experts``, ``top_k``, ``hidden_dim``, ``dtype``,
    ``combine_order``, or unilateral invalid expert IDs fail closed on all ranks without
    hanging. After exchanging expert IDs, ranks confirm ownership and plan invariants
    together before any rank can return a plan.
    """
    if transport is None:
        if isinstance(topology, EPTopology) and topology.ep_world_size == 1:
            resolved_transport: EPTransport = SingleRankEPTransport()
        else:
            raise EPPlanError("EPTransport is required when ep_world_size > 1")
    else:
        resolved_transport = transport

    ws = resolved_transport.world_size
    rank = resolved_transport.rank
    device = topk_ids.device if isinstance(topk_ids, torch.Tensor) else torch.device("cpu")

    err_code, err_detail, resolved_mask, num_tokens, top_k = _validate_local_plan_inputs(
        topology=topology,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        valid_mask=valid_mask,
        hidden_dim=hidden_dim,
        dtype=dtype,
        combine_order=combine_order,
        transport_world_size=ws,
        transport_rank=rank,
    )

    if err_code == _ERR_NONE:
        assert resolved_mask is not None
        flat_mask = resolved_mask.reshape(-1)
        valid_flat_indices = torch.nonzero(flat_mask, as_tuple=False).reshape(-1).to(torch.int64)
        num_valid_slots = int(valid_flat_indices.numel())
        valid_token_indices = torch.div(valid_flat_indices, top_k, rounding_mode="floor")
        valid_slot_indices = torch.remainder(valid_flat_indices, top_k)
        valid_expert_ids = topk_ids.reshape(-1).index_select(0, valid_flat_indices).to(torch.int64)

        owner_lut = torch.tensor(topology.expert_to_rank, dtype=torch.int64, device=device)
        if num_valid_slots > 0:
            valid_dest_ranks = owner_lut.index_select(0, valid_expert_ids)
            # Canonical deterministic sort key: (dest_rank, expert_id, canonical_valid_index).
            # Stable argsort on (dest_rank * num_experts + expert_id) preserves canonical
            # (token_idx, slot_idx) order within each (dest_rank, expert_id) bucket.
            sort_key = valid_dest_ranks * topology.num_experts + valid_expert_ids
            send_perm = torch.argsort(sort_key, stable=True).to(torch.int64)
            inv_send_perm = _invert_permutation(send_perm)
            send_token_indices = valid_token_indices.index_select(0, send_perm)
            send_expert_ids = valid_expert_ids.index_select(0, send_perm)
            counts_tensor = torch.bincount(valid_dest_ranks, minlength=ws)
            send_rank_counts = tuple(int(counts_tensor[r].item()) for r in range(ws))
        else:
            empty_i64 = torch.empty((0,), dtype=torch.int64, device=device)
            send_perm = empty_i64
            inv_send_perm = empty_i64
            send_token_indices = empty_i64
            send_expert_ids = empty_i64
            send_rank_counts = tuple(0 for _ in range(ws))
        local_route_digest = _hash_local_route(
            topology=topology,
            num_tokens=num_tokens,
            top_k=top_k,
            valid_flat_indices=valid_flat_indices,
            valid_expert_ids=valid_expert_ids,
            send_perm=send_perm,
            send_expert_ids=send_expert_ids,
        )
    else:
        num_valid_slots = 0
        send_rank_counts = tuple(0 for _ in range(ws))
        local_route_digest = -1

    topo_ws = topology.ep_world_size if isinstance(topology, EPTopology) else -1
    topo_rank = topology.ep_rank if isinstance(topology, EPTopology) else -1
    topo_num_experts = topology.num_experts if isinstance(topology, EPTopology) else -1
    topo_sig = topology.signature_hash() if isinstance(topology, EPTopology) else -1
    dtype_code = _DTYPE_TO_CODE.get(dtype, -1)
    combine_code = _COMBINE_ORDER_TO_CODE.get(combine_order, -1)
    safe_hidden_dim = (
        hidden_dim if (not isinstance(hidden_dim, bool) and isinstance(hidden_dim, int)) else -1
    )

    local_meta = torch.tensor(
        [
            err_code,
            topo_ws,
            topo_rank,
            topo_num_experts,
            topo_sig,
            top_k,
            safe_hidden_dim,
            dtype_code,
            combine_code,
            local_route_digest,
            *send_rank_counts,
        ],
        dtype=torch.int64,
        device=device,
    )
    gathered_meta = resolved_transport.all_gather_int64(local_meta).to("cpu")

    # Atomic fail-closed check 1: did any rank encounter a local validation error?
    err_ranks = [
        (r, int(gathered_meta[r, 0].item()))
        for r in range(ws)
        if int(gathered_meta[r, 0].item()) != _ERR_NONE
    ]
    if err_ranks:
        summary = ", ".join(
            f"rank {r}: {_ERROR_CODE_NAMES.get(code, f'code_{code}')}" for r, code in err_ranks
        )
        local_note = f" (local detail: {err_detail})" if err_detail else ""
        raise EPPlanError(f"EP plan validation failed across ranks: {summary}{local_note}")

    # Atomic fail-closed check 2: all ranks must agree on topology, top_k, hidden_dim, dtype, order.
    field_names = (
        (1, "ep_world_size"),
        (3, "num_experts"),
        (4, "topology_signature"),
        (5, "top_k"),
        (6, "hidden_dim"),
        (7, "dtype_code"),
        (8, "combine_order"),
    )
    for col, fname in field_names:
        vals = [int(gathered_meta[r, col].item()) for r in range(ws)]
        if len(set(vals)) != 1:
            raise EPPlanError(f"Cross-rank EP contract mismatch on {fname}: per-rank values={vals}")
    reported_ranks = [int(gathered_meta[r, 2].item()) for r in range(ws)]
    if reported_ranks != list(range(ws)):
        raise EPPlanError(
            f"Cross-rank EP rank identity mismatch: reported={reported_ranks}, "
            f"expected={list(range(ws))}"
        )

    global_send_matrix = tuple(
        tuple(int(gathered_meta[src, _META_HEADER_LEN + dst].item()) for dst in range(ws))
        for src in range(ws)
    )
    per_rank_route_digests = tuple(int(gathered_meta[src, 9].item()) for src in range(ws))
    recv_rank_counts = tuple(global_send_matrix[src][rank] for src in range(ws))
    total_recv_slots = sum(recv_rank_counts)

    # Exchange routed global expert IDs using the 0-numel-safe transport.
    recv_expert_ids = resolved_transport.all_to_all_v(
        send_expert_ids,
        send_rank_counts,
        recv_rank_counts,
    ).to(dtype=torch.int64, device=device)

    # A rank must not start dispatch while another rejects its received IDs or mappings.
    plan = None
    try:
        if recv_expert_ids.shape != (total_recv_slots,):
            raise EPPlanError(f"Expected {total_recv_slots} received expert IDs in a 1D tensor")
        local_ids = topology.local_expert_ids(rank)
        num_local_experts = len(local_ids)
        global_to_local_lut = torch.full(
            (topology.num_experts,), -1, dtype=torch.int64, device=device
        )
        for local_idx, global_eid in enumerate(local_ids):
            global_to_local_lut[global_eid] = local_idx

        if total_recv_slots > 0:
            if ((recv_expert_ids < 0) | (recv_expert_ids >= topology.num_experts)).any().item():
                err_code = _ERR_INVALID_EXPERT_ID
                raise EPPlanError("Received expert IDs out of range")
            recv_local_expert_ids = global_to_local_lut.index_select(0, recv_expert_ids)
            if (recv_local_expert_ids < 0).any().item():
                err_code = _ERR_EXPERT_OWNER
                raise EPPlanError(f"Rank {rank} received expert IDs not owned by this rank")
            # Group received slots stably by local_expert_idx (preserves source-rank &
            # canonical token order within each local expert).
            recv_expert_perm = torch.argsort(recv_local_expert_ids, stable=True).to(torch.int64)
            inv_recv_expert_perm = _invert_permutation(recv_expert_perm)
            local_counts_t = torch.bincount(recv_local_expert_ids, minlength=num_local_experts)
            local_expert_counts = tuple(
                int(local_counts_t[e].item()) for e in range(num_local_experts)
            )
        else:
            empty_i64 = torch.empty((0,), dtype=torch.int64, device=device)
            recv_local_expert_ids = empty_i64
            recv_expert_perm = empty_i64
            inv_recv_expert_perm = empty_i64
            local_expert_counts = tuple(0 for _ in range(num_local_experts))

        mappings = EPForwardMappings(
            topology=topology,
            num_tokens=num_tokens,
            top_k=top_k,
            num_valid_slots=num_valid_slots,
            valid_flat_indices=valid_flat_indices,
            valid_token_indices=valid_token_indices,
            valid_slot_indices=valid_slot_indices,
            valid_expert_ids=valid_expert_ids,
            send_perm=send_perm,
            inv_send_perm=inv_send_perm,
            send_token_indices=send_token_indices,
            send_expert_ids=send_expert_ids,
            send_rank_counts=send_rank_counts,
            send_rank_offsets=_prefix_sums(send_rank_counts),
            recv_rank_counts=recv_rank_counts,
            recv_rank_offsets=_prefix_sums(recv_rank_counts),
            total_recv_slots=total_recv_slots,
            recv_expert_ids=recv_expert_ids,
            recv_local_expert_ids=recv_local_expert_ids,
            recv_expert_perm=recv_expert_perm,
            inv_recv_expert_perm=inv_recv_expert_perm,
            local_expert_counts=local_expert_counts,
            local_expert_offsets=_prefix_sums(local_expert_counts),
        )

        plan = EPDispatchPlan(
            mappings=mappings,
            hidden_dim=hidden_dim,
            dtype=dtype,
            combine_order=combine_order,
            acc_dtype=torch.float32,
            transport_backend_id=resolved_transport.backend_id,
            global_send_matrix=global_send_matrix,
            per_rank_route_digests=per_rank_route_digests,
        )
        plan.verify_invariants()
    except Exception as exc:
        plan = None
        if err_code == _ERR_NONE:
            err_code = _ERR_PLAN_INVARIANT
        err_detail = str(exc)

    _atomic_plan_handshake(
        resolved_transport,
        stage="plan finalization",
        stage_code=_STAGE_PLAN_READY,
        local_err_code=err_code,
        local_err_detail=err_detail,
        plan_fp=plan.plan_fingerprint() if plan is not None else -1,
        device=device,
    )
    assert plan is not None
    return plan


def dispatch(
    plan: EPDispatchPlan,
    hidden_states: torch.Tensor,
    transport: EPTransport | None = None,
    *,
    dispatch_adapter: TokenDispatchAdapter | None = None,
) -> EPDispatchResult:
    """Dispatch local tokens to owning EP ranks and group them by local expert.

    Runs an atomic pre-transport handshake on the actual transport so any unilateral
    input, topology/rank mismatch, stage mismatch, or plan mismatch aborts all ranks
    together without peer timeouts.
    """
    resolved_transport = _resolve_transport_for_handshake(plan, transport)
    err_code = _ERR_NONE
    err_detail = ""
    plan_fp = -1
    plan_device = torch.device("cpu")

    if not isinstance(plan, EPDispatchPlan):
        err_code = _ERR_PLAN_INVARIANT
        err_detail = "plan must be an EPDispatchPlan instance"
    else:
        mappings = plan.mappings
        plan_device = mappings._raw("send_token_indices").device
        plan_fp = plan.plan_fingerprint()
        if (
            resolved_transport.world_size != plan.topology.ep_world_size
            or resolved_transport.rank != plan.topology.ep_rank
        ):
            err_code = _ERR_TOPOLOGY_RANK
            err_detail = (
                f"Transport (world_size={resolved_transport.world_size}, "
                f"rank={resolved_transport.rank}) does not match plan topology "
                f"(world_size={plan.topology.ep_world_size}, rank={plan.topology.ep_rank})"
            )
        else:
            try:
                plan.verify_invariants()
            except Exception as exc:
                err_code = _ERR_PLAN_INVARIANT
                err_detail = str(exc)

    if err_code == _ERR_NONE:
        mappings = plan.mappings
        if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 2:
            err_code = _ERR_INPUT_SHAPE_DTYPE
            err_detail = "hidden_states must be a 2D tensor [num_tokens, hidden_dim]"
        elif hidden_states.shape != (mappings.num_tokens, plan.hidden_dim):
            err_code = _ERR_INPUT_SHAPE_DTYPE
            err_detail = (
                f"hidden_states shape {tuple(hidden_states.shape)} != expected "
                f"{(mappings.num_tokens, plan.hidden_dim)}"
            )
        elif hidden_states.dtype != plan.dtype:
            err_code = _ERR_UNSUPPORTED_DTYPE
            err_detail = f"hidden_states dtype ({hidden_states.dtype}) != plan.dtype ({plan.dtype})"
        elif hidden_states.device != plan_device:
            err_code = _ERR_DEVICE_MISMATCH
            err_detail = (
                f"hidden_states device ({hidden_states.device}) != plan device ({plan_device})"
            )

    send_buf: torch.Tensor | None = None
    if err_code == _ERR_NONE:
        mappings = plan.mappings
        try:
            if dispatch_adapter is None:
                adapter: TokenDispatchAdapter = DefaultTokenDispatchAdapter()
                send_token_indices = mappings._raw("send_token_indices")
            else:
                adapter = dispatch_adapter
                # Pass defensive clone to external adapters so in-place mutation cannot corrupt
                # plan.
                send_token_indices = mappings.send_token_indices
            packed = adapter.pack_for_dispatch(hidden_states, send_token_indices)
            expected_send_shape = (sum(mappings.send_rank_counts), plan.hidden_dim)
            if not isinstance(packed, torch.Tensor) or packed.ndim != 2:
                err_code = _ERR_INPUT_SHAPE_DTYPE
                err_detail = (
                    "dispatch_adapter.pack_for_dispatch must return a 2D tensor "
                    f"of shape {expected_send_shape}"
                )
            elif tuple(packed.shape) != expected_send_shape:
                err_code = _ERR_INPUT_SHAPE_DTYPE
                err_detail = (
                    f"packed send_buf shape {tuple(packed.shape)} != expected "
                    f"{expected_send_shape}"
                )
            elif packed.dtype != plan.dtype:
                err_code = _ERR_UNSUPPORTED_DTYPE
                err_detail = (
                    f"packed send_buf dtype ({packed.dtype}) != plan.dtype ({plan.dtype})"
                )
            elif packed.device != plan_device:
                err_code = _ERR_DEVICE_MISMATCH
                err_detail = (
                    f"packed send_buf device ({packed.device}) != plan device ({plan_device})"
                )
            else:
                send_buf = packed.contiguous()
        except Exception as exc:
            err_code = _ERR_PLAN_INVARIANT
            err_detail = f"dispatch_adapter.pack_for_dispatch failed: {exc}"

    _atomic_plan_handshake(
        resolved_transport,
        stage="dispatch",
        stage_code=_STAGE_DISPATCH,
        local_err_code=err_code,
        local_err_detail=err_detail,
        plan_fp=plan_fp,
        device=plan_device,
    )

    assert send_buf is not None
    mappings = plan.mappings
    recv_expert_perm = mappings._raw("recv_expert_perm")

    recv_buf = resolved_transport.all_to_all_v(
        send_buf,
        mappings.send_rank_counts,
        mappings.recv_rank_counts,
    )

    if mappings.total_recv_slots > 0:
        expert_inputs = recv_buf.index_select(0, recv_expert_perm).contiguous()
        grouped_expert_ids = mappings._raw("recv_expert_ids").index_select(0, recv_expert_perm)
        grouped_local_ids = mappings._raw("recv_local_expert_ids").index_select(0, recv_expert_perm)
    else:
        expert_inputs = torch.empty(
            (0, plan.hidden_dim),
            dtype=plan.dtype,
            device=hidden_states.device,
        )
        grouped_expert_ids = mappings.recv_expert_ids
        grouped_local_ids = mappings.recv_local_expert_ids

    return EPDispatchResult(
        expert_inputs=expert_inputs,
        local_expert_counts=mappings.local_expert_counts,
        local_expert_offsets=mappings.local_expert_offsets,
        recv_expert_ids=grouped_expert_ids,
        recv_local_expert_ids=grouped_local_ids,
        saved_route=mappings,
    )


def return_and_combine(
    plan: EPDispatchPlan,
    expert_outputs: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    transport: EPTransport | None = None,
    *,
    dispatch_adapter: TokenDispatchAdapter | None = None,
    combine_adapter: FixedSlotCombineAdapter | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Return local expert outputs to origin ranks and perform fixed-order combine.

    Restores the saved forward ``valid_mask`` when ``valid_mask is None``, verifies any
    explicitly supplied ``valid_mask`` and valid ``topk_ids`` against the saved forward
    plan (preventing return-path routing drift), and performs an atomic pre-transport
    handshake on the actual transport so unilateral local errors or topology/plan/stage
    mismatches abort all ranks without peer timeouts.
    """
    resolved_transport = _resolve_transport_for_handshake(plan, transport)
    err_code = _ERR_NONE
    err_detail = ""
    resolved_mask: torch.Tensor | None = None
    plan_fp = -1
    plan_device = torch.device("cpu")
    out_dtype: torch.dtype | None = None

    if not isinstance(plan, EPDispatchPlan):
        err_code = _ERR_PLAN_INVARIANT
        err_detail = "plan must be an EPDispatchPlan instance"
    else:
        mappings = plan.mappings
        plan_device = mappings._raw("inv_send_perm").device
        plan_fp = plan.plan_fingerprint()
        expected_shape = (mappings.num_tokens, mappings.top_k)
        out_dtype = plan.dtype if output_dtype is None else output_dtype
        if (
            resolved_transport.world_size != plan.topology.ep_world_size
            or resolved_transport.rank != plan.topology.ep_rank
        ):
            err_code = _ERR_TOPOLOGY_RANK
            err_detail = (
                f"Transport (world_size={resolved_transport.world_size}, "
                f"rank={resolved_transport.rank}) does not match plan topology "
                f"(world_size={plan.topology.ep_world_size}, rank={plan.topology.ep_rank})"
            )
        else:
            try:
                plan.verify_invariants()
            except Exception as exc:
                err_code = _ERR_PLAN_INVARIANT
                err_detail = str(exc)

    if err_code == _ERR_NONE:
        mappings = plan.mappings
        saved_mask = mappings.reconstruct_valid_mask()
        saved_vflat = mappings._raw("valid_flat_indices")
        saved_veid = mappings._raw("valid_expert_ids")

        if out_dtype not in _SUPPORTED_FLOAT_DTYPES:
            err_code = _ERR_UNSUPPORTED_DTYPE
            err_detail = f"unsupported output_dtype: {out_dtype}"
        elif not isinstance(expert_outputs, torch.Tensor) or expert_outputs.ndim != 2:
            err_code = _ERR_INPUT_SHAPE_DTYPE
            err_detail = "expert_outputs must be a 2D tensor [total_recv_slots, hidden_dim]"
        elif expert_outputs.shape != (mappings.total_recv_slots, plan.hidden_dim):
            err_code = _ERR_INPUT_SHAPE_DTYPE
            err_detail = (
                f"expert_outputs shape {tuple(expert_outputs.shape)} != expected "
                f"{(mappings.total_recv_slots, plan.hidden_dim)}"
            )
        elif expert_outputs.dtype != plan.dtype:
            err_code = _ERR_UNSUPPORTED_DTYPE
            err_detail = (
                f"expert_outputs dtype ({expert_outputs.dtype}) != plan.dtype ({plan.dtype})"
            )
        elif expert_outputs.device != plan_device:
            err_code = _ERR_DEVICE_MISMATCH
            err_detail = (
                f"expert_outputs device ({expert_outputs.device}) != plan device ({plan_device})"
            )
        elif not isinstance(topk_ids, torch.Tensor) or topk_ids.shape != expected_shape:
            err_code = _ERR_INPUT_SHAPE_DTYPE
            err_detail = f"topk_ids must be a tensor of shape {expected_shape}"
        elif topk_ids.dtype not in _SUPPORTED_INDEX_DTYPES:
            err_code = _ERR_INPUT_SHAPE_DTYPE
            err_detail = f"topk_ids dtype must be int32 or int64 (got {topk_ids.dtype})"
        elif topk_ids.device != plan_device:
            err_code = _ERR_DEVICE_MISMATCH
            err_detail = f"topk_ids device ({topk_ids.device}) != plan device ({plan_device})"
        elif not isinstance(topk_weights, torch.Tensor) or topk_weights.shape != expected_shape:
            err_code = _ERR_INPUT_SHAPE_DTYPE
            err_detail = f"topk_weights must be a tensor of shape {expected_shape}"
        elif topk_weights.dtype not in _SUPPORTED_FLOAT_DTYPES:
            err_code = _ERR_UNSUPPORTED_DTYPE
            err_detail = (
                f"topk_weights dtype must be float32/bfloat16/float16 (got {topk_weights.dtype})"
            )
        elif topk_weights.device != plan_device:
            err_code = _ERR_DEVICE_MISMATCH
            err_detail = (
                f"topk_weights device ({topk_weights.device}) != plan device ({plan_device})"
            )
        elif valid_mask is None:
            resolved_mask = saved_mask
        else:
            if (
                not isinstance(valid_mask, torch.Tensor)
                or valid_mask.shape != expected_shape
                or valid_mask.dtype != torch.bool
            ):
                err_code = _ERR_INPUT_SHAPE_DTYPE
                err_detail = f"valid_mask must be a bool tensor of shape {expected_shape}"
            elif valid_mask.device != plan_device:
                err_code = _ERR_DEVICE_MISMATCH
                err_detail = (
                    f"valid_mask device ({valid_mask.device}) != plan device ({plan_device})"
                )
            elif not torch.equal(valid_mask, saved_mask):
                err_code = _ERR_PLAN_DRIFT
                err_detail = "valid_mask disagrees with saved forward plan valid slots"
            else:
                resolved_mask = valid_mask

        # Verify valid topk_ids match the saved forward plan expert IDs exactly.
        if err_code == _ERR_NONE and mappings.num_valid_slots > 0:
            cur_veid = topk_ids.reshape(-1).index_select(0, saved_vflat).to(torch.int64)
            if not torch.equal(cur_veid, saved_veid):
                err_code = _ERR_PLAN_DRIFT
                err_detail = "topk_ids on valid slots disagree with saved forward plan expert IDs"

    _atomic_plan_handshake(
        resolved_transport,
        stage="return_and_combine",
        stage_code=_STAGE_RETURN,
        local_err_code=err_code,
        local_err_detail=err_detail,
        plan_fp=plan_fp,
        device=plan_device,
    )

    assert resolved_mask is not None
    assert out_dtype is not None
    mappings = plan.mappings
    if dispatch_adapter is None:
        d_adapter: TokenDispatchAdapter = DefaultTokenDispatchAdapter()
        inv_send_perm = mappings._raw("inv_send_perm")
        valid_flat_indices = mappings._raw("valid_flat_indices")
    else:
        d_adapter = dispatch_adapter
        # Pass defensive clones to external adapters so in-place mutation cannot corrupt plan.
        inv_send_perm = mappings.inv_send_perm
        valid_flat_indices = mappings.valid_flat_indices
    c_adapter = combine_adapter if combine_adapter is not None else DefaultFixedSlotCombineAdapter()

    inv_recv_perm = mappings._raw("inv_recv_expert_perm")

    if mappings.total_recv_slots > 0:
        return_send_buf = expert_outputs.index_select(0, inv_recv_perm).contiguous()
    else:
        return_send_buf = torch.empty((0, plan.hidden_dim), dtype=plan.dtype, device=plan_device)

    returned_packed = resolved_transport.all_to_all_v(
        return_send_buf,
        mappings.recv_rank_counts,
        mappings.send_rank_counts,
    )

    slot_outputs = d_adapter.unpack_from_return(
        returned_packed,
        inv_send_perm,
        valid_flat_indices,
        mappings.num_tokens,
        mappings.top_k,
    )

    return c_adapter.combine(
        slot_outputs,
        topk_ids,
        topk_weights,
        resolved_mask,
        output_dtype=out_dtype,
        combine_order=plan.combine_order,
    )


def apply_local_experts(
    dispatch_result: EPDispatchResult,
    expert_fn: Callable[[int, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Apply ``expert_fn(global_expert_id, x_e)`` to each contiguous local-expert slice."""
    mappings = dispatch_result.saved_route
    local_ids = mappings.topology.local_expert_ids()
    offsets = dispatch_result.local_expert_offsets
    inputs = dispatch_result.expert_inputs
    if inputs.size(0) == 0:
        return torch.empty_like(inputs)
    outputs = torch.empty_like(inputs)
    for local_idx, global_eid in enumerate(local_ids):
        start = offsets[local_idx]
        end = offsets[local_idx + 1]
        if end > start:
            out_slice = expert_fn(global_eid, inputs[start:end])
            if out_slice.shape != (end - start, inputs.size(1)) or out_slice.dtype != inputs.dtype:
                raise EPPlanError(
                    f"expert_fn({global_eid}) returned shape={tuple(out_slice.shape)}, "
                    f"dtype={out_slice.dtype}; expected {(end - start, inputs.size(1))}, "
                    f"{inputs.dtype}"
                )
            outputs[start:end].copy_(out_slice)
    return outputs


def reference_single_device_moe_forward(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_mask: torch.Tensor | None,
    expert_fn: Callable[[int, torch.Tensor], torch.Tensor],
    *,
    combine_order: str = "expert_id",
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Independent single-device golden oracle for EP dispatch + expert + fixed-order combine."""
    if hidden_states.ndim != 2:
        raise EPPlanError("hidden_states must be 2D [num_tokens, hidden_dim]")
    num_tokens, hidden_dim = hidden_states.shape
    top_k = topk_ids.shape[1]
    out_dtype = hidden_states.dtype if output_dtype is None else output_dtype
    if combine_order not in _SUPPORTED_COMBINE_ORDERS:
        raise EPPlanError(
            f"Unsupported combine_order {combine_order!r}; "
            f"expected one of {_SUPPORTED_COMBINE_ORDERS}"
        )
    if num_tokens == 0:
        return torch.empty((0, hidden_dim), dtype=out_dtype, device=hidden_states.device)
    resolved_mask = (
        torch.ones((num_tokens, top_k), dtype=torch.bool, device=hidden_states.device)
        if valid_mask is None
        else valid_mask
    )

    out = torch.empty((num_tokens, hidden_dim), dtype=out_dtype, device=hidden_states.device)
    for t in range(num_tokens):
        active_slots: list[tuple[int, int]] = []
        for k in range(top_k):
            if bool(resolved_mask[t, k].item()):
                active_slots.append((int(topk_ids[t, k].item()), k))
        if combine_order == "expert_id":
            active_slots.sort(key=lambda pair: (pair[0], pair[1]))

        acc = torch.zeros((hidden_dim,), dtype=torch.float32, device=hidden_states.device)
        for eid, k in active_slots:
            expert_y = expert_fn(eid, hidden_states[t : t + 1]).squeeze(0).to(torch.float32)
            weight = topk_weights[t, k].to(torch.float32)
            acc = acc + (expert_y * weight)
        out[t] = acc.to(dtype=out_dtype)
    return out


def _resolve_transport_for_handshake(
    plan: EPDispatchPlan,
    transport: EPTransport | None,
) -> EPTransport:
    """Return the actual transport for the pre-transport handshake without raising early.

    Never short-circuits on ``plan.topology.ep_world_size == 1`` when a multi-rank
    ``transport`` is supplied; topology-vs-transport mismatches are checked inside the
    synchronized pre-transport handshake so all ranks abort together.
    """
    if transport is not None:
        return transport
    if isinstance(plan, EPDispatchPlan) and plan.topology.ep_world_size == 1:
        return SingleRankEPTransport()
    raise EPPlanError("EPTransport is required when ep_world_size > 1")


__all__ = [
    "DefaultFixedSlotCombineAdapter",
    "DefaultTokenDispatchAdapter",
    "EPDispatchPlan",
    "EPDispatchResult",
    "EPForwardMappings",
    "EPPlanError",
    "EPTopology",
    "EPTransport",
    "ExpertPlacement",
    "FixedSlotCombineAdapter",
    "SimulatedEPFabric",
    "SimulatedEPTransport",
    "SingleRankEPTransport",
    "TokenDispatchAdapter",
    "TorchDistributedEPTransport",
    "apply_local_experts",
    "build_ep_dispatch_plan",
    "dispatch",
    "reference_single_device_moe_forward",
    "return_and_combine",
]
