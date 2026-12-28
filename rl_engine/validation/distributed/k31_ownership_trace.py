# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 distributed ownership & comm-order provenance trace (RFC #924 item 36).

Validates and records per-rank TP/PP/EP/CP/SP ownership, collective communication
schedules, kernel IDs, fallback provenance, and GPU tensor-shard checksums for
moonshotai/Kimi-K3.1-Pro (93 layers: 69 KDA + 24 DSA, 896 routed experts, 96
attention heads, 32 DSA indexer heads, 163840 vocab, AttnRes block size 12).

Enforces strict fail-closed rejection for unsupported routes, non-canonical
collectives, fallback kernels in strict mode, or silent topology drift.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import torch

DISTRIBUTED_OWNERSHIP_TRACE_SCHEMA_VERSION = "rlkernel.k31.distributed_ownership_trace.v1"

# Official pinned moonshotai/Kimi-K3.1-Pro architectural dimensions
K31_NUM_LAYERS = 93
K31_NUM_ROUTED_EXPERTS = 896
K31_TOP_K_EXPERTS = 16
K31_NUM_ATTN_HEADS = 96
K31_DSA_INDEX_HEADS = 32
K31_VOCAB_SIZE = 163840
K31_ATTNRES_BLOCK_SIZE = 12
K31_DSA_LAYERS_1BASED = tuple(list(range(4, 93, 4)) + [93])

SUPPORTED_STRICT_COMM_ORDERS = frozenset(
    {
        "fixed_tree_fp32_rank_asc",
        "rank_ordered_all_gather",
        "ep_fixed_expert_id_combine",
        "cp_zigzag_canonical_merge",
        "pp_stage_p2p_ordered",
        "local_only",
    }
)

SUPPORTED_STRICT_KERNEL_PREFIXES = (
    "rlk_cuda_strict_",
    "rlk_rocm_strict_",
    "rlk_k31_",
)


class DistributedOwnershipError(ValueError):
    """Fail-closed exception for unsupported distributed routes, topologies, or fallbacks."""


def _to_i64(val: int) -> int:
    u = int(val) & 0xFFFFFFFFFFFFFFFF
    return u if u < (1 << 63) else u - (1 << 64)


def _to_u64(val: int) -> int:
    return int(val) & 0xFFFFFFFFFFFFFFFF


def _load_c_ext():
    from rl_engine import _C

    return _C


def has_cuda_kernels() -> bool:
    try:
        ext = _load_c_ext()
        return (
            torch.cuda.is_available()
            and hasattr(ext, "k31_rank_slice_provenance_hash")
            and hasattr(ext, "k31_ep_token_ownership_map")
        )
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 5D Parallel Topology & Exact Ownership Mapping (TP/PP/EP/CP/SP)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class K31ParallelTopology:
    """Validated 5D parallel topology for Kimi-K3.1-Pro."""

    world_size: int
    dp_size: int
    tp_size: int
    pp_size: int
    ep_size: int
    cp_size: int
    sequence_parallel: bool = False
    mode: str = "strict"

    def __post_init__(self) -> None:
        if self.mode not in {"strict", "audit", "native"}:
            raise DistributedOwnershipError(f"unsupported trace mode {self.mode!r}")
        for name in ("world_size", "dp_size", "tp_size", "pp_size", "ep_size", "cp_size"):
            if getattr(self, name) < 1:
                raise DistributedOwnershipError(f"{name} must be >= 1")
        if self.dp_size * self.tp_size * self.pp_size * self.cp_size != self.world_size:
            raise DistributedOwnershipError(
                f"dp({self.dp_size}) * tp({self.tp_size}) * pp({self.pp_size}) * "
                f"cp({self.cp_size}) != world_size({self.world_size})"
            )
        if self.ep_size > self.world_size or (self.world_size % self.ep_size != 0):
            raise DistributedOwnershipError(
                f"ep_size={self.ep_size} must divide world_size={self.world_size}"
            )
        if K31_NUM_ROUTED_EXPERTS % self.ep_size != 0:
            raise DistributedOwnershipError(
                f"K3.1 896 experts not divisible by ep_size={self.ep_size}"
            )
        if K31_NUM_ATTN_HEADS % self.tp_size != 0:
            raise DistributedOwnershipError(
                f"K3.1 96 attention heads not divisible by tp_size={self.tp_size}"
            )
        if K31_DSA_INDEX_HEADS % self.tp_size != 0:
            raise DistributedOwnershipError(
                f"K3.1 32 DSA indexer heads not divisible by tp_size={self.tp_size}"
            )
        if K31_VOCAB_SIZE % self.tp_size != 0:
            raise DistributedOwnershipError(
                f"K3.1 163840 vocab not divisible by tp_size={self.tp_size}"
            )
        if self.sequence_parallel and self.tp_size == 1:
            raise DistributedOwnershipError(
                "sequence_parallel=True requires tp_size > 1 (fail-closed)"
            )
        if self.pp_size > K31_NUM_LAYERS:
            raise DistributedOwnershipError(f"pp_size={self.pp_size} exceeds 93 K3.1 layers")

    def rank_coords(self, global_rank: int) -> dict[str, int]:
        """Decompose global_rank into canonical (tp, cp, dp, pp, ep) coordinates."""
        if global_rank < 0 or global_rank >= self.world_size:
            raise DistributedOwnershipError(
                f"global_rank={global_rank} out of range [0, {self.world_size})"
            )
        tp_rank = global_rank % self.tp_size
        rem = global_rank // self.tp_size
        cp_rank = rem % self.cp_size
        rem //= self.cp_size
        dp_rank = rem % self.dp_size
        pp_rank = rem // self.dp_size
        # MoE EP spans contiguous (tp, cp, dp) ranks within a PP stage or across world
        ep_rank = global_rank % self.ep_size
        return {
            "global_rank": global_rank,
            "tp_rank": tp_rank,
            "cp_rank": cp_rank,
            "dp_rank": dp_rank,
            "pp_rank": pp_rank,
            "ep_rank": ep_rank,
        }

    def pp_layer_range(self, pp_rank: int) -> tuple[int, int]:
        """Partition 93 layers cleanly across pp_size stages (0-based [start, end))."""
        if pp_rank < 0 or pp_rank >= self.pp_size:
            raise DistributedOwnershipError(f"pp_rank={pp_rank} out of range")
        base = K31_NUM_LAYERS // self.pp_size
        rem = K31_NUM_LAYERS % self.pp_size
        start = pp_rank * base + min(pp_rank, rem)
        end = start + base + (1 if pp_rank < rem else 0)
        return start, end

    def ep_expert_range(self, ep_rank: int) -> tuple[int, int]:
        if ep_rank < 0 or ep_rank >= self.ep_size:
            raise DistributedOwnershipError(f"ep_rank={ep_rank} out of range")
        per = K31_NUM_ROUTED_EXPERTS // self.ep_size
        return ep_rank * per, (ep_rank + 1) * per

    def tp_head_range(self, tp_rank: int) -> tuple[int, int]:
        if tp_rank < 0 or tp_rank >= self.tp_size:
            raise DistributedOwnershipError(f"tp_rank={tp_rank} out of range")
        per = K31_NUM_ATTN_HEADS // self.tp_size
        return tp_rank * per, (tp_rank + 1) * per

    def tp_vocab_range(self, tp_rank: int) -> tuple[int, int]:
        if tp_rank < 0 or tp_rank >= self.tp_size:
            raise DistributedOwnershipError(f"tp_rank={tp_rank} out of range")
        per = K31_VOCAB_SIZE // self.tp_size
        return tp_rank * per, (tp_rank + 1) * per

    def verify_full_coverage(self) -> dict[str, bool]:
        """Prove zero-gap, zero-overlap ownership across PP layers, EP experts, TP heads/vocab."""
        layers_seen: list[int] = []
        for p in range(self.pp_size):
            lo, hi = self.pp_layer_range(p)
            layers_seen.extend(range(lo, hi))
        experts_seen: list[int] = []
        for e in range(self.ep_size):
            lo, hi = self.ep_expert_range(e)
            experts_seen.extend(range(lo, hi))
        heads_seen: list[int] = []
        vocab_seen: list[int] = []
        for t in range(self.tp_size):
            hl, hh = self.tp_head_range(t)
            heads_seen.extend(range(hl, hh))
            vl, vh = self.tp_vocab_range(t)
            vocab_seen.extend(range(vl, vh))
        ok = {
            "pp_93_layers_exact": layers_seen == list(range(K31_NUM_LAYERS)),
            "ep_896_experts_exact": experts_seen == list(range(K31_NUM_ROUTED_EXPERTS)),
            "tp_96_heads_exact": heads_seen == list(range(K31_NUM_ATTN_HEADS)),
            "tp_163840_vocab_exact": vocab_seen == list(range(K31_VOCAB_SIZE)),
        }
        if not all(ok.values()):
            raise DistributedOwnershipError(f"incomplete ownership partition: {ok}")
        return ok


# ---------------------------------------------------------------------------
# GPU Provenance Hash & EP Ownership Map (CUDA + Golden References)
# ---------------------------------------------------------------------------


def rank_slice_provenance_hash_ref(tensor: torch.Tensor, salt: int = 0) -> tuple[int, int]:
    """Deterministic CPU reference counting non-finite elements and SHA256-64 digest.

    Note: The CUDA kernel uses a fast 2-stage SplitMix64 digest; this CPU helper
    is provided as a fallback/non-finite golden reference and timing baseline.
    """
    t = tensor.detach().contiguous().cpu()
    if t.dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        nf = int((~torch.isfinite(t.float())).sum().item())
    else:
        nf = 0
    raw = t.view(torch.uint8).numpy().tobytes()
    h = hashlib.sha256(_to_u64(salt).to_bytes(8, "little") + raw).digest()
    digest_u64 = int.from_bytes(h[:8], "little")
    return digest_u64, nf


def rank_slice_provenance_hash(
    tensor: torch.Tensor,
    salt: int = 0,
    *,
    use_cuda_kernel: bool = True,
) -> tuple[int, int]:
    """Compute (digest_u64, non_finite_count) for a rank tensor shard."""
    if use_cuda_kernel and tensor.is_cuda and has_cuda_kernels():
        ext = _load_c_ext()
        d_t, nf_t = ext.k31_rank_slice_provenance_hash(tensor.contiguous(), _to_i64(salt))
        return _to_u64(int(d_t.item())), int(nf_t.item())
    return rank_slice_provenance_hash_ref(tensor, salt)


def _splitmix64_py(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


@dataclass(frozen=True)
class EPTokenOwnershipResult:
    owner_ranks: torch.Tensor
    local_expert_ids: torch.Tensor
    rank_counts: torch.Tensor
    rank_digests_u64: list[int]
    invalid_expert_count: int


def ep_token_ownership_map_ref(
    topk_ids: torch.Tensor,
    num_experts: int = K31_NUM_ROUTED_EXPERTS,
    ep_world: int = 16,
) -> EPTokenOwnershipResult:
    """Bit-exact PyTorch/Python reference for k31_ep_token_ownership_map."""
    if topk_ids.dim() != 2:
        raise DistributedOwnershipError("topk_ids must be 2D [T, K]")
    if ep_world < 1 or ep_world > 64 or num_experts % ep_world != 0:
        raise DistributedOwnershipError(
            f"num_experts={num_experts} must be divisible by ep_world={ep_world} in [1, 64]"
        )
    per = num_experts // ep_world
    ids = topk_ids.detach().to(torch.int32).cpu()
    flat = ids.reshape(-1).tolist()
    owners = [-1] * len(flat)
    locals_ = [-1] * len(flat)
    counts = [0] * ep_world
    digests = [0] * ep_world
    invalid = 0
    for idx, eid in enumerate(flat):
        if eid < 0 or eid >= num_experts:
            invalid += 1
        else:
            o = eid // per
            owners[idx] = o
            locals_[idx] = eid - o * per
            counts[o] += 1
            h = _splitmix64_py(((idx << 16) ^ eid) & 0xFFFFFFFFFFFFFFFF)
            digests[o] ^= h
    dev = topk_ids.device
    return EPTokenOwnershipResult(
        owner_ranks=torch.tensor(owners, dtype=torch.int32, device=dev).view_as(topk_ids),
        local_expert_ids=torch.tensor(locals_, dtype=torch.int32, device=dev).view_as(topk_ids),
        rank_counts=torch.tensor(counts, dtype=torch.int64, device=dev),
        rank_digests_u64=digests,
        invalid_expert_count=invalid,
    )


def ep_token_ownership_map(
    topk_ids: torch.Tensor,
    num_experts: int = K31_NUM_ROUTED_EXPERTS,
    ep_world: int = 16,
    *,
    fail_on_invalid: bool = True,
    use_cuda_kernel: bool = True,
) -> EPTokenOwnershipResult:
    """Map [T, K] routed experts to EP owners, counts, and deterministic per-EP digests."""
    if ep_world < 1 or ep_world > 64 or num_experts % ep_world != 0:
        raise DistributedOwnershipError(
            f"num_experts={num_experts} must be divisible by ep_world={ep_world} in [1, 64]"
        )
    if use_cuda_kernel and topk_ids.is_cuda and has_cuda_kernels():
        ext = _load_c_ext()
        owners, local_ids, counts, digests, inv = ext.k31_ep_token_ownership_map(
            topk_ids.to(torch.int32).contiguous(), int(num_experts), int(ep_world)
        )
        inv_cnt = int(inv.item())
        res = EPTokenOwnershipResult(
            owner_ranks=owners,
            local_expert_ids=local_ids,
            rank_counts=counts,
            rank_digests_u64=[_to_u64(v) for v in digests.detach().cpu().tolist()],
            invalid_expert_count=inv_cnt,
        )
    else:
        res = ep_token_ownership_map_ref(topk_ids, num_experts, ep_world)

    if fail_on_invalid and res.invalid_expert_count > 0:
        raise DistributedOwnershipError(
            f"detected {res.invalid_expert_count} out-of-range expert IDs "
            f"(expected 0..{num_experts - 1})"
        )
    return res


# ---------------------------------------------------------------------------
# Distributed Trace Recorder & Fail-Closed Route Verifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RankTraceEvent:
    step: int
    layer_id: int
    op_name: str
    rank_coords: dict[str, int]
    comm_order: str
    kernel_id: str
    fallback_used: bool
    slice_digest_u64: int
    non_finite_count: int
    tensor_shape: tuple[int, ...]
    dtype: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "layer_id": self.layer_id,
            "op_name": self.op_name,
            "rank_coords": dict(self.rank_coords),
            "comm_order": self.comm_order,
            "kernel_id": self.kernel_id,
            "fallback_used": self.fallback_used,
            "slice_digest_hex": f"0x{self.slice_digest_u64:016x}",
            "non_finite_count": self.non_finite_count,
            "tensor_shape": list(self.tensor_shape),
            "dtype": self.dtype,
        }


@dataclass
class DistributedOwnershipTracer:
    """Records and validates distributed execution provenance per rank."""

    topology: K31ParallelTopology
    global_rank: int
    events: list[RankTraceEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._coords = self.topology.rank_coords(self.global_rank)
        self._pp_range = self.topology.pp_layer_range(self._coords["pp_rank"])

    def record(
        self,
        *,
        step: int,
        layer_id: int,
        op_name: str,
        tensor: torch.Tensor,
        comm_order: str,
        kernel_id: str,
        fallback_used: bool = False,
    ) -> RankTraceEvent:
        """Validate ownership/route/fallback fail-closed and record GPU slice provenance."""
        lo_layer, hi_layer = self._pp_range
        if layer_id < lo_layer or layer_id >= hi_layer:
            raise DistributedOwnershipError(
                f"rank {self.global_rank} (pp_rank={self._coords['pp_rank']}) owns layers "
                f"[{lo_layer}, {hi_layer}), cannot execute layer {layer_id}"
            )

        if self.topology.mode == "strict":
            if comm_order not in SUPPORTED_STRICT_COMM_ORDERS:
                raise DistributedOwnershipError(
                    f"strict mode rejects unsupported comm_order={comm_order!r}"
                )
            if fallback_used:
                raise DistributedOwnershipError(
                    f"strict mode rejects fallback kernel={kernel_id!r} on op={op_name!r}"
                )
            if not kernel_id.startswith(SUPPORTED_STRICT_KERNEL_PREFIXES):
                raise DistributedOwnershipError(
                    f"strict mode rejects unqualified kernel_id={kernel_id!r}"
                )

        # Salt combines topology coordinates + layer + step so swapping rank/layer changes hash
        salt = (
            (self._coords["global_rank"] << 40)
            ^ (self._coords["tp_rank"] << 32)
            ^ (self._coords["ep_rank"] << 24)
            ^ (self._coords["cp_rank"] << 16)
            ^ (layer_id << 8)
            ^ _splitmix64_py(step)
        )
        digest, nf = rank_slice_provenance_hash(tensor, salt=salt)
        if self.topology.mode == "strict" and nf > 0:
            raise DistributedOwnershipError(
                f"strict mode detected {nf} non-finite values in op={op_name!r} layer={layer_id}"
            )

        ev = RankTraceEvent(
            step=step,
            layer_id=layer_id,
            op_name=op_name,
            rank_coords=dict(self._coords),
            comm_order=comm_order,
            kernel_id=kernel_id,
            fallback_used=fallback_used,
            slice_digest_u64=digest,
            non_finite_count=nf,
            tensor_shape=tuple(int(s) for s in tensor.shape),
            dtype=str(tensor.dtype),
        )
        self.events.append(ev)
        return ev


def compare_distributed_traces(
    train_events: list[RankTraceEvent],
    rollout_events: list[RankTraceEvent],
) -> dict[str, Any]:
    """Compare trainer vs rollout provenance traces and locate first mismatch."""
    if len(train_events) != len(rollout_events):
        return {
            "aligned": False,
            "mismatch_kind": "event_count_mismatch",
            "first_mismatch_index": min(len(train_events), len(rollout_events)),
            "train_count": len(train_events),
            "rollout_count": len(rollout_events),
        }
    for idx, (te, re) in enumerate(zip(train_events, rollout_events, strict=True)):
        if (te.step, te.layer_id, te.op_name) != (re.step, re.layer_id, re.op_name):
            return {
                "aligned": False, "mismatch_kind": "event_identity_drift",
                "first_mismatch_index": idx, "layer_id": te.layer_id, "op_name": te.op_name,
            }
        if (te.dtype, te.tensor_shape, te.non_finite_count) != (
            re.dtype, re.tensor_shape, re.non_finite_count
        ):
            return {
                "aligned": False, "mismatch_kind": "tensor_metadata_drift",
                "first_mismatch_index": idx, "layer_id": te.layer_id, "op_name": te.op_name,
            }
        if te.rank_coords != re.rank_coords:
            return {
                "aligned": False,
                "mismatch_kind": "rank_ownership_drift",
                "first_mismatch_index": idx,
                "layer_id": te.layer_id,
                "op_name": te.op_name,
            }
        if te.comm_order != re.comm_order:
            return {
                "aligned": False,
                "mismatch_kind": "comm_order_drift",
                "first_mismatch_index": idx,
                "layer_id": te.layer_id,
                "op_name": te.op_name,
            }
        if te.kernel_id != re.kernel_id or te.fallback_used != re.fallback_used:
            return {
                "aligned": False,
                "mismatch_kind": "kernel_or_fallback_drift",
                "first_mismatch_index": idx,
                "layer_id": te.layer_id,
                "op_name": te.op_name,
            }
        if te.slice_digest_u64 != re.slice_digest_u64:
            return {
                "aligned": False,
                "mismatch_kind": "tensor_slice_digest_mismatch",
                "first_mismatch_index": idx,
                "layer_id": te.layer_id,
                "op_name": te.op_name,
            }
    return {
        "aligned": True,
        "mismatch_kind": "none",
        "first_mismatch_index": -1,
        "events_verified": len(train_events),
    }


__all__ = [
    "DISTRIBUTED_OWNERSHIP_TRACE_SCHEMA_VERSION",
    "DistributedOwnershipError",
    "DistributedOwnershipTracer",
    "EPTokenOwnershipResult",
    "K31ParallelTopology",
    "K31_ATTNRES_BLOCK_SIZE",
    "K31_DSA_INDEX_HEADS",
    "K31_DSA_LAYERS_1BASED",
    "K31_NUM_ATTN_HEADS",
    "K31_NUM_LAYERS",
    "K31_NUM_ROUTED_EXPERTS",
    "K31_TOP_K_EXPERTS",
    "K31_VOCAB_SIZE",
    "RankTraceEvent",
    "SUPPORTED_STRICT_COMM_ORDERS",
    "SUPPORTED_STRICT_KERNEL_PREFIXES",
    "compare_distributed_traces",
    "ep_token_ownership_map",
    "ep_token_ownership_map_ref",
    "has_cuda_kernels",
    "rank_slice_provenance_hash",
    "rank_slice_provenance_hash_ref",
]
