# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Expert-head ownership and dummy-slot plan for MAGI-2 Preview (RFC #1114 row 21).

Pure index- and metadata-only planning module with **zero** ``torch.distributed``
initialization or collectives. Matches the released SandAI ``magi2_preview.py`` and
``magi2_checkpointing.py`` head-sharding contract:

- Real MoE heads ``0..num_heads - 1`` are padded up to the next multiple of ``ep_size``:
  ``padded_num_heads = ceil(num_heads / ep_size) * ep_size``,
  ``ep_pad_heads = padded_num_heads - num_heads``,
  ``local_num_heads = padded_num_heads // ep_size``.
- At the released 12-head configuration with ``EP8``, heads are padded to 16 slots
  (2 local slots per rank); ranks 0..5 own real heads 0..11 and ranks 6..7 hold the
  4 dummy slots (``has_real_moe_heads=False``, no checkpoint owner).
- Generalizes cleanly to reduced-head fixtures that produce partially-dummy ranks
  (for example ``3 heads @ EP2``, where rank 1 owns 1 real head and 1 dummy slot, or
  ``6 heads @ EP4``, where rank 3 holds 2 dummy slots) for Row 22 validation.
- Every dummy slot carries ``global_head=None``, ``checkpoint_head=None``,
  ``expert_row_start=None``, and ``expert_row_end=None`` so no checkpoint slice is
  ever assigned to a dummy slot.
- Provides pure tensor dispatch/undispatch simulators matching SandAI
  ``ep_dispatch`` and ``ep_undispatch`` exactly, discarding dummy slots on restore.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import torch

from rl_engine.models.magi2.checkpoint_identity import (
    MODEL_ID,
    PREVIEW_MOE_LAYERS,
    PREVIEW_MOE_NUM_EXPERTS,
    PREVIEW_MOE_NUM_HEADS,
)

EP_HEAD_PLAN_SCHEMA_VERSION = "magi2-ep-head-plan-v1"

# MoE parameter suffixes concatenated over (head, expert) along dim 0 and
# sharded across EP ranks (SandAI magi2_checkpointing.py).
EP_SHARDED_SUFFIXES: tuple[str, ...] = (
    "moe_mlp.gate",
    "moe_mlp.W_gate",
    "moe_mlp.W_up",
    "moe_mlp.W_down",
    "moe_mlp.router.expert_bias",
    "moe_mlp.router.expert_bias_ema",
)

CheckpointKeyClass = Literal["ep_sharded", "replicated"]


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int (got {value!r})")
    return value


def _require_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int (got {value!r})")
    return value


def is_ep_sharded_key(key: str) -> bool:
    """Return True iff ``key`` is concatenated over ``(head, expert)`` along dim 0."""
    return isinstance(key, str) and ".moe_mlp." in key and key.endswith(EP_SHARDED_SUFFIXES)


def classify_checkpoint_key(key: str) -> CheckpointKeyClass:
    """Classify a MAGI-2 checkpoint tensor key as ``ep_sharded`` or ``replicated``."""
    if not isinstance(key, str) or not key:
        raise ValueError(f"checkpoint key must be a non-empty string (got {key!r})")
    return "ep_sharded" if is_ep_sharded_key(key) else "replicated"


@dataclass(frozen=True)
class HeadSlotAssignment:
    """Ownership record for one padded MoE head slot."""

    padded_slot: int
    ep_rank: int
    local_slot: int
    is_dummy: bool
    global_head: int | None
    checkpoint_head: int | None
    expert_row_start: int | None
    expert_row_end: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "padded_slot": self.padded_slot,
            "ep_rank": self.ep_rank,
            "local_slot": self.local_slot,
            "is_dummy": self.is_dummy,
            "global_head": self.global_head,
            "checkpoint_head": self.checkpoint_head,
            "expert_row_start": self.expert_row_start,
            "expert_row_end": self.expert_row_end,
        }


@dataclass(frozen=True)
class RankHeadOwnership:
    """Aggregated expert-head ownership and checkpoint row slice for one EP rank."""

    ep_rank: int
    local_num_heads: int
    slots: tuple[HeadSlotAssignment, ...]
    real_global_heads: tuple[int, ...]
    dummy_padded_slots: tuple[int, ...]
    has_real_moe_heads: bool
    checkpoint_expert_row_slice: tuple[int, int] | None
    local_valid_expert_rows: int
    local_pad_expert_rows: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "ep_rank": self.ep_rank,
            "local_num_heads": self.local_num_heads,
            "slots": [slot.to_dict() for slot in self.slots],
            "real_global_heads": list(self.real_global_heads),
            "dummy_padded_slots": list(self.dummy_padded_slots),
            "has_real_moe_heads": self.has_real_moe_heads,
            "checkpoint_expert_row_slice": (
                list(self.checkpoint_expert_row_slice)
                if self.checkpoint_expert_row_slice is not None
                else None
            ),
            "local_valid_expert_rows": self.local_valid_expert_rows,
            "local_pad_expert_rows": self.local_pad_expert_rows,
        }


@dataclass(frozen=True)
class EPHeadPlan:
    """Complete expert-head ownership and dummy-slot plan for one EP topology."""

    schema_version: str
    model_id: str
    num_heads: int
    ep_size: int
    num_experts: int
    padded_num_heads: int
    ep_pad_heads: int
    local_num_heads: int
    slots: tuple[HeadSlotAssignment, ...]
    ranks: tuple[RankHeadOwnership, ...]

    def rank_ownership(self, ep_rank: int) -> RankHeadOwnership:
        """Return ownership metadata for ``ep_rank``."""
        rank = _require_non_negative_int(ep_rank, "ep_rank")
        if rank >= self.ep_size:
            raise ValueError(f"ep_rank {rank} out of range for ep_size={self.ep_size}")
        return self.ranks[rank]

    def owner_of_head(self, global_head: int) -> HeadSlotAssignment:
        """Return the slot assignment owning real head ``global_head``."""
        head = _require_non_negative_int(global_head, "global_head")
        if head >= self.num_heads:
            raise ValueError(f"global_head {head} out of range for num_heads={self.num_heads}")
        slot = self.slots[head]
        if slot.is_dummy or slot.global_head != head:
            raise ValueError(f"plan invariant violated for global_head={head}: {slot}")
        return slot

    def slot_assignment(self, padded_slot: int) -> HeadSlotAssignment:
        """Return the slot assignment for padded slot index ``padded_slot``."""
        idx = _require_non_negative_int(padded_slot, "padded_slot")
        if idx >= self.padded_num_heads:
            raise ValueError(
                f"padded_slot {idx} out of range for padded_num_heads={self.padded_num_heads}"
            )
        return self.slots[idx]

    def checkpoint_slice_for_rank(self, ep_rank: int) -> tuple[int, int] | None:
        """Return ``(start_row, end_row)`` in the unsharded MoE tensor, or ``None``."""
        return self.rank_ownership(ep_rank).checkpoint_expert_row_slice

    def checkpoint_key_owner_map(self, key: str) -> dict[int, tuple[int, int] | None]:
        """Return per-rank checkpoint row slices for an EP-sharded MoE key.

        Raises ``ValueError`` for replicated keys so callers cannot accidentally
        shard a replicated dense/adapter weight.
        """
        key_cls = classify_checkpoint_key(key)
        if key_cls != "ep_sharded":
            raise ValueError(
                f"checkpoint key {key!r} is replicated, not EP-sharded; "
                f"expected suffix in {EP_SHARDED_SUFFIXES}"
            )
        return {rank.ep_rank: rank.checkpoint_expert_row_slice for rank in self.ranks}

    def build_dispatch_index_map(
        self, seq_len_per_rank: int
    ) -> tuple[tuple[tuple[int, int, int | None], ...], ...]:
        """Build inverse index map for SandAI ``ep_dispatch`` without collectives.

        For each destination rank ``dst_rank``, returns a tuple of length
        ``ep_size * seq_len_per_rank * local_num_heads`` flattened over
        ``(dst_token_idx, dst_local_slot)`` where ``dst_token_idx = src_rank * S + src_tok``.
        Each entry is ``(src_rank, src_token_idx, global_head_or_None)``.
        """
        seq_len = _require_non_negative_int(seq_len_per_rank, "seq_len_per_rank")
        per_rank: list[tuple[tuple[int, int, int | None], ...]] = []
        for dst_rank in range(self.ep_size):
            rank_info = self.ranks[dst_rank]
            entries: list[tuple[int, int, int | None]] = []
            for src_rank in range(self.ep_size):
                for src_tok in range(seq_len):
                    for slot in rank_info.slots:
                        entries.append((src_rank, src_tok, slot.global_head))
            per_rank.append(tuple(entries))
        return tuple(per_rank)

    def simulate_dispatch(self, rank_inputs: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """Simulate SandAI ``ep_dispatch`` locally across ``ep_size`` rank inputs.

        Parameters
        ----------
        rank_inputs:
            Sequence of ``ep_size`` tensors, each shaped ``(S, num_heads, D)`` with
            matching shape, dtype, and device.
        """
        if len(rank_inputs) != self.ep_size:
            raise ValueError(f"expected {self.ep_size} rank input tensors, got {len(rank_inputs)}")
        ref = rank_inputs[0]
        if ref.ndim != 3:
            raise ValueError(
                f"expected 3D input tensors (S, num_heads, D), got shape {tuple(ref.shape)}"
            )
        seq_len, heads, d_head = ref.shape
        if heads != self.num_heads:
            raise ValueError(f"expected num_heads={self.num_heads}, got {heads}")

        padded_per_rank: list[torch.Tensor] = []
        for rank_idx, tensor in enumerate(rank_inputs):
            if tensor.shape != ref.shape:
                raise ValueError(
                    f"rank {rank_idx} shape {tuple(tensor.shape)} does not match "
                    f"rank 0 shape {tuple(ref.shape)}"
                )
            if tensor.dtype != ref.dtype or tensor.device != ref.device:
                raise ValueError(
                    f"rank {rank_idx} dtype/device ({tensor.dtype}, {tensor.device}) "
                    f"does not match rank 0 ({ref.dtype}, {ref.device})"
                )
            if self.ep_pad_heads > 0:
                pad = torch.zeros(
                    (seq_len, self.ep_pad_heads, d_head),
                    dtype=tensor.dtype,
                    device=tensor.device,
                )
                tensor = torch.cat([tensor, pad], dim=1)
            # (S, ep_size, local_num_heads, D) -> (ep_size, S, local_num_heads, D)
            padded_per_rank.append(
                tensor.contiguous()
                .view(seq_len, self.ep_size, self.local_num_heads, d_head)
                .permute(1, 0, 2, 3)
                .contiguous()
            )

        outputs: list[torch.Tensor] = []
        for dst_rank in range(self.ep_size):
            gathered = torch.stack([buf[dst_rank] for buf in padded_per_rank], dim=0)
            outputs.append(gathered.reshape(self.ep_size * seq_len, self.local_num_heads, d_head))
        return tuple(outputs)

    def simulate_undispatch(
        self, dispatched_outputs: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, ...]:
        """Simulate SandAI ``ep_undispatch`` locally and discard all dummy slots.

        Parameters
        ----------
        dispatched_outputs:
            Sequence of ``ep_size`` tensors, each shaped
            ``(ep_size * S, local_num_heads, D)`` with matching shape, dtype, device.
        """
        if len(dispatched_outputs) != self.ep_size:
            raise ValueError(
                f"expected {self.ep_size} dispatched tensors, got {len(dispatched_outputs)}"
            )
        ref = dispatched_outputs[0]
        if ref.ndim != 3:
            raise ValueError(
                "expected 3D dispatched tensors (ep_size * S, local_num_heads, D), "
                f"got shape {tuple(ref.shape)}"
            )
        total_s, local_heads, d_head = ref.shape
        if local_heads != self.local_num_heads:
            raise ValueError(f"expected local_num_heads={self.local_num_heads}, got {local_heads}")
        if total_s % self.ep_size != 0:
            raise ValueError(
                f"total sequence length {total_s} must be divisible by ep_size={self.ep_size}"
            )
        seq_len = total_s // self.ep_size

        per_rank_chunks: list[torch.Tensor] = []
        for rank_idx, tensor in enumerate(dispatched_outputs):
            if tensor.shape != ref.shape:
                raise ValueError(
                    f"rank {rank_idx} shape {tuple(tensor.shape)} does not match "
                    f"rank 0 shape {tuple(ref.shape)}"
                )
            if tensor.dtype != ref.dtype or tensor.device != ref.device:
                raise ValueError(
                    f"rank {rank_idx} dtype/device ({tensor.dtype}, {tensor.device}) "
                    f"does not match rank 0 ({ref.dtype}, {ref.device})"
                )
            per_rank_chunks.append(
                tensor.contiguous().view(self.ep_size, seq_len, self.local_num_heads, d_head)
            )

        restored: list[torch.Tensor] = []
        for src_rank in range(self.ep_size):
            # Gather dst_rank slices for src_rank -> (ep_size, S, local_num_heads, D)
            gathered = torch.stack([buf[src_rank] for buf in per_rank_chunks], dim=0)
            # -> (S, ep_size, local_num_heads, D) -> (S, padded_num_heads, D)
            full = (
                gathered.permute(1, 0, 2, 3)
                .contiguous()
                .view(seq_len, self.padded_num_heads, d_head)
            )
            # Strictly discard dummy head slots so they cannot affect restored outputs.
            restored.append(full[:, : self.num_heads, :].contiguous())
        return tuple(restored)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "num_heads": self.num_heads,
            "ep_size": self.ep_size,
            "num_experts": self.num_experts,
            "padded_num_heads": self.padded_num_heads,
            "ep_pad_heads": self.ep_pad_heads,
            "local_num_heads": self.local_num_heads,
            "moe_layers": list(PREVIEW_MOE_LAYERS),
            "ep_sharded_suffixes": list(EP_SHARDED_SUFFIXES),
            "ranks": [rank.to_dict() for rank in self.ranks],
        }


def build_ep_head_plan(
    *,
    ep_size: int,
    num_heads: int = PREVIEW_MOE_NUM_HEADS,
    num_experts: int = PREVIEW_MOE_NUM_EXPERTS,
    model_id: str = MODEL_ID,
) -> EPHeadPlan:
    """Build and validate a deterministic MAGI-2 expert-head ownership plan."""
    ep_size_i = _require_positive_int(ep_size, "ep_size")
    num_heads_i = _require_positive_int(num_heads, "num_heads")
    num_experts_i = _require_positive_int(num_experts, "num_experts")
    if not isinstance(model_id, str) or not model_id:
        raise ValueError(f"model_id must be a non-empty string (got {model_id!r})")

    padded_num_heads = math.ceil(num_heads_i / ep_size_i) * ep_size_i
    ep_pad_heads = padded_num_heads - num_heads_i
    local_num_heads = padded_num_heads // ep_size_i

    slots: list[HeadSlotAssignment] = []
    ranks: list[RankHeadOwnership] = []

    for ep_rank in range(ep_size_i):
        rank_slots: list[HeadSlotAssignment] = []
        real_heads: list[int] = []
        dummy_slots: list[int] = []
        for local_slot in range(local_num_heads):
            padded_slot = ep_rank * local_num_heads + local_slot
            is_dummy = padded_slot >= num_heads_i
            if is_dummy:
                assignment = HeadSlotAssignment(
                    padded_slot=padded_slot,
                    ep_rank=ep_rank,
                    local_slot=local_slot,
                    is_dummy=True,
                    global_head=None,
                    checkpoint_head=None,
                    expert_row_start=None,
                    expert_row_end=None,
                )
                dummy_slots.append(padded_slot)
            else:
                row_start = padded_slot * num_experts_i
                row_end = row_start + num_experts_i
                assignment = HeadSlotAssignment(
                    padded_slot=padded_slot,
                    ep_rank=ep_rank,
                    local_slot=local_slot,
                    is_dummy=False,
                    global_head=padded_slot,
                    checkpoint_head=padded_slot,
                    expert_row_start=row_start,
                    expert_row_end=row_end,
                )
                real_heads.append(padded_slot)
            rank_slots.append(assignment)
            slots.append(assignment)

        has_real = len(real_heads) > 0
        if has_real:
            slice_start = real_heads[0] * num_experts_i
            slice_end = (real_heads[-1] + 1) * num_experts_i
            ckpt_slice: tuple[int, int] | None = (slice_start, slice_end)
        else:
            ckpt_slice = None

        ranks.append(
            RankHeadOwnership(
                ep_rank=ep_rank,
                local_num_heads=local_num_heads,
                slots=tuple(rank_slots),
                real_global_heads=tuple(real_heads),
                dummy_padded_slots=tuple(dummy_slots),
                has_real_moe_heads=has_real,
                checkpoint_expert_row_slice=ckpt_slice,
                local_valid_expert_rows=len(real_heads) * num_experts_i,
                local_pad_expert_rows=len(dummy_slots) * num_experts_i,
            )
        )

    plan = EPHeadPlan(
        schema_version=EP_HEAD_PLAN_SCHEMA_VERSION,
        model_id=model_id,
        num_heads=num_heads_i,
        ep_size=ep_size_i,
        num_experts=num_experts_i,
        padded_num_heads=padded_num_heads,
        ep_pad_heads=ep_pad_heads,
        local_num_heads=local_num_heads,
        slots=tuple(slots),
        ranks=tuple(ranks),
    )
    validate_ep_head_plan(plan)
    return plan


def validate_ep_head_plan(plan: EPHeadPlan) -> None:
    """Fail-closed validation of all ownership, padding, and checkpoint invariants."""
    if not isinstance(plan, EPHeadPlan):
        raise ValueError(f"expected EPHeadPlan instance, got {type(plan).__name__}")
    if plan.schema_version != EP_HEAD_PLAN_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported schema_version {plan.schema_version!r}; "
            f"expected {EP_HEAD_PLAN_SCHEMA_VERSION!r}"
        )
    ep_size = _require_positive_int(plan.ep_size, "ep_size")
    num_heads = _require_positive_int(plan.num_heads, "num_heads")
    num_experts = _require_positive_int(plan.num_experts, "num_experts")

    expected_padded = math.ceil(num_heads / ep_size) * ep_size
    expected_pad = expected_padded - num_heads
    expected_local = expected_padded // ep_size
    if plan.padded_num_heads != expected_padded:
        raise ValueError(
            f"padded_num_heads mismatch: got {plan.padded_num_heads}, expected {expected_padded}"
        )
    if plan.ep_pad_heads != expected_pad:
        raise ValueError(f"ep_pad_heads mismatch: got {plan.ep_pad_heads}, expected {expected_pad}")
    if plan.local_num_heads != expected_local:
        raise ValueError(
            f"local_num_heads mismatch: got {plan.local_num_heads}, expected {expected_local}"
        )
    if len(plan.slots) != expected_padded:
        raise ValueError(f"expected {expected_padded} slot entries, got {len(plan.slots)}")
    if len(plan.ranks) != ep_size:
        raise ValueError(f"expected {ep_size} rank entries, got {len(plan.ranks)}")

    seen_real_heads: dict[int, int] = {}
    for expected_slot, slot in enumerate(plan.slots):
        expected_rank = expected_slot // expected_local
        expected_local_slot = expected_slot % expected_local
        if slot.padded_slot != expected_slot:
            raise ValueError(
                f"slot index mismatch: got padded_slot={slot.padded_slot}, "
                f"expected {expected_slot}"
            )
        if slot.ep_rank != expected_rank or slot.local_slot != expected_local_slot:
            raise ValueError(
                f"slot {expected_slot} rank/local_slot mismatch: "
                f"got ({slot.ep_rank}, {slot.local_slot}), "
                f"expected ({expected_rank}, {expected_local_slot})"
            )

        expected_dummy = expected_slot >= num_heads
        if slot.is_dummy != expected_dummy:
            raise ValueError(
                f"slot {expected_slot} is_dummy={slot.is_dummy}, expected {expected_dummy}"
            )

        if slot.is_dummy:
            if any(
                val is not None
                for val in (
                    slot.global_head,
                    slot.checkpoint_head,
                    slot.expert_row_start,
                    slot.expert_row_end,
                )
            ):
                raise ValueError(
                    f"dummy slot {expected_slot} must not own any global head or "
                    f"checkpoint slice (got {slot})"
                )
        else:
            if (
                slot.global_head is None
                or slot.checkpoint_head is None
                or slot.expert_row_start is None
                or slot.expert_row_end is None
            ):
                raise ValueError(
                    f"real slot {expected_slot} is missing ownership or checkpoint metadata: {slot}"
                )
            if slot.global_head < 0 or slot.global_head >= num_heads:
                raise ValueError(
                    f"real slot {expected_slot} has out-of-range global_head={slot.global_head}"
                )
            if slot.global_head in seen_real_heads:
                raise ValueError(
                    f"duplicate owner for real head {slot.global_head}: slots "
                    f"{seen_real_heads[slot.global_head]} and {expected_slot}"
                )
            seen_real_heads[slot.global_head] = expected_slot
            if slot.checkpoint_head != slot.global_head or slot.global_head != expected_slot:
                raise ValueError(f"slot {expected_slot} checkpoint/global head mismatch: {slot}")
            expected_start = slot.checkpoint_head * num_experts
            expected_end = expected_start + num_experts
            if slot.expert_row_start != expected_start or slot.expert_row_end != expected_end:
                raise ValueError(
                    f"slot {expected_slot} expert row slice mismatch: "
                    f"got ({slot.expert_row_start}, {slot.expert_row_end}), "
                    f"expected ({expected_start}, {expected_end})"
                )

    if len(seen_real_heads) != num_heads:
        missing = sorted(set(range(num_heads)) - set(seen_real_heads))
        raise ValueError(f"missing real head assignment(s): {missing}")

    for ep_rank, rank in enumerate(plan.ranks):
        if rank.ep_rank != ep_rank:
            raise ValueError(f"rank index mismatch: got ep_rank={rank.ep_rank}, expected {ep_rank}")
        if rank.local_num_heads != expected_local or len(rank.slots) != expected_local:
            raise ValueError(
                f"rank {ep_rank} local_num_heads/slots mismatch: "
                f"local_num_heads={rank.local_num_heads}, len(slots)={len(rank.slots)}, "
                f"expected {expected_local}"
            )
        start = ep_rank * expected_local
        expected_rank_slots = plan.slots[start : start + expected_local]
        if rank.slots != expected_rank_slots:
            raise ValueError(f"rank {ep_rank} slots do not match plan.slots slice")

        expected_reals = tuple(s.global_head for s in expected_rank_slots if not s.is_dummy)
        expected_dummies = tuple(s.padded_slot for s in expected_rank_slots if s.is_dummy)
        if rank.real_global_heads != expected_reals:
            raise ValueError(f"rank {ep_rank} real_global_heads mismatch")
        if rank.dummy_padded_slots != expected_dummies:
            raise ValueError(f"rank {ep_rank} dummy_padded_slots mismatch")
        expected_has_real = len(expected_reals) > 0
        if rank.has_real_moe_heads != expected_has_real:
            raise ValueError(f"rank {ep_rank} has_real_moe_heads mismatch")
        if expected_has_real:
            expected_slice: tuple[int, int] | None = (
                expected_reals[0] * num_experts,
                (expected_reals[-1] + 1) * num_experts,
            )
        else:
            expected_slice = None
        if rank.checkpoint_expert_row_slice != expected_slice:
            raise ValueError(
                f"rank {ep_rank} checkpoint_expert_row_slice mismatch: "
                f"got {rank.checkpoint_expert_row_slice}, expected {expected_slice}"
            )
        if rank.local_valid_expert_rows != len(expected_reals) * num_experts:
            raise ValueError(f"rank {ep_rank} local_valid_expert_rows mismatch")
        if rank.local_pad_expert_rows != len(expected_dummies) * num_experts:
            raise ValueError(f"rank {ep_rank} local_pad_expert_rows mismatch")


__all__ = [
    "EP_HEAD_PLAN_SCHEMA_VERSION",
    "EP_SHARDED_SUFFIXES",
    "CheckpointKeyClass",
    "EPHeadPlan",
    "HeadSlotAssignment",
    "RankHeadOwnership",
    "build_ep_head_plan",
    "classify_checkpoint_key",
    "is_ep_sharded_key",
    "validate_ep_head_plan",
]
