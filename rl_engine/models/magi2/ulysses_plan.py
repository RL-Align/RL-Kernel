# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ulysses context-parallel rank, token, head, and padding plan (RFC #1114 row 19).

Pure index- and metadata-only planning module with **zero** ``torch.distributed``
initialization or collectives. Consumes Row 06's ``PackedLayoutContract`` (strict
``int32`` ``cu_seqlens`` and ``modality_mapping``) and prepares the exact layout
contract required by Row 20 (``ulysses_cp_exchange``):

- **Explicit separation of padding classes:**
  - ``TokenKind.VALID`` (``0``): real sequence tokens in canonical packed order
    ``[0, total_valid_tokens)``.
  - ``TokenKind.LAYOUT_PAD`` (``1``): right-padding already present in the Row 06
    ``PackedLayoutContract`` in ``[total_valid_tokens, layout_total_tokens)``.
  - ``TokenKind.CP_PAD`` (``2``): additional rows appended solely to round
    ``layout_total_tokens`` up to a multiple of ``cp_size`` in
    ``[layout_total_tokens, cp_padded_tokens)``.
  Both padding classes carry ``PAD_SENTINEL = -1`` in global token / modality /
  segment ID maps and are tracked separately on every rank and on the plan.
- **Explicit ``rank_order``:**
  ``rank_order[pos] = cp_rank`` defines the exact logical order in which token
  chunks and head chunks are concatenated during forward and inverse Ulysses
  all-to-all exchanges. Row 20 compares its actual collective rank order directly
  against ``plan.rank_order`` and ``plan.exchange_schedule``.
- **Head partitioning:**
  Query heads (default ``PREVIEW_NUM_QUERY_GROUPS = 24``) and optional KV heads
  (default equal to ``num_heads``) must divide evenly by ``cp_size``.
- **Index-only and tensor simulators:**
  ``round_trip_global_ids`` proves index-only restoration of every valid
  ``(global_token_id, global_head_id)`` pair without allocating attention weights;
  ``shard_tokens``, ``simulate_forward_exchange``, ``simulate_inverse_exchange``,
  and ``unshard_tokens`` provide exact zero-collective reference exchanges.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Sequence

import torch

from rl_engine.models.magi2.checkpoint_identity import (
    MODEL_ID,
    PREVIEW_HEAD_DIM,
    PREVIEW_NUM_QUERY_GROUPS,
)
from rl_engine.models.magi2.evidence import TensorRecord
from rl_engine.models.magi2.packed_layout import PackedLayoutContract, build_packed_layout

ULYSSES_PLAN_SCHEMA_VERSION = "magi2-ulysses-plan-v1"
ROW_NUMBER = "19"
ROW_NAME = "ulysses_plan"
PAD_SENTINEL = -1


class TokenKind(IntEnum):
    """Per-row classification distinguishing packed-layout pad from CP-split pad."""

    VALID = 0
    LAYOUT_PAD = 1
    CP_PAD = 2


class UlyssesPlanError(ValueError):
    """Raised when a Ulysses CP split, rank order, layout, or exchange is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise UlyssesPlanError(message)


def _require_positive_int(value: Any, name: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value >= 1,
        f"{name} must be a positive int, got {value!r}",
    )
    return int(value)


def _require_non_negative_int(value: Any, name: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0,
        f"{name} must be a non-negative int, got {value!r}",
    )
    return int(value)


def _normalize_rank_order(cp_size: int, rank_order: Sequence[int] | None) -> tuple[int, ...]:
    if rank_order is None:
        return tuple(range(cp_size))
    order = tuple(rank_order)
    _require(
        len(order) == cp_size,
        f"rank_order length {len(order)} must equal cp_size {cp_size}",
    )
    for item in order:
        _require(
            isinstance(item, int) and not isinstance(item, bool),
            f"rank_order entries must be ints, got {item!r}",
        )
    _require(
        sorted(order) == list(range(cp_size)),
        f"rank_order must be a permutation of range({cp_size}), got {order}",
    )
    return order


def _invert_rank_order(rank_order: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(rank_order)
    for pos, rank in enumerate(rank_order):
        inv[rank] = pos
    return tuple(inv)


def _require_int32_1d(tensor: Any, name: str) -> torch.Tensor:
    _require(isinstance(tensor, torch.Tensor), f"{name} must be a torch.Tensor")
    _require(tensor.ndim == 1, f"{name} must be 1-D, got shape {tuple(tensor.shape)}")
    _require(
        tensor.dtype == torch.int32,
        f"{name} must have dtype int32, got {tensor.dtype}",
    )
    return tensor


def _build_global_segment_ids(cu_seqlens: torch.Tensor, total_valid: int) -> torch.Tensor:
    seg_ids = torch.full((total_valid,), PAD_SENTINEL, dtype=torch.int32)
    cu = cu_seqlens.detach().cpu().tolist()
    for seg_idx in range(len(cu) - 1):
        start, end = int(cu[seg_idx]), int(cu[seg_idx + 1])
        if end > start:
            seg_ids[start:end] = seg_idx
    return seg_ids


def _build_exchange_schedule(
    rank_order: tuple[int, ...],
) -> tuple[tuple[int, int, int, int], ...]:
    """Build deterministic ring-style schedule entries ``(step, src_rank, dst_rank, slot)``.

    Step ``s`` sends chunk at logical position ``(pos + s) % cp_size`` between
    ``src_rank = rank_order[pos]`` and ``dst_rank = rank_order[(pos + s) % cp_size]``.
    """
    cp_size = len(rank_order)
    entries: list[tuple[int, int, int, int]] = []
    for step in range(cp_size):
        for pos in range(cp_size):
            dst_pos = (pos + step) % cp_size
            entries.append((step, rank_order[pos], rank_order[dst_pos], dst_pos))
    return tuple(entries)


@dataclass(frozen=True)
class RankUlyssesAssignment:
    """Token shard, head shard, and padding accounting for one Ulysses CP rank."""

    cp_rank: int
    logical_pos: int
    token_start: int
    token_end: int
    valid_tokens: int
    layout_pad_tokens: int
    cp_pad_tokens: int
    head_start: int
    head_end: int
    kv_head_start: int
    kv_head_end: int
    local_global_token_ids: torch.Tensor
    local_token_kinds: torch.Tensor
    local_modality_ids: torch.Tensor
    local_segment_ids: torch.Tensor

    @property
    def total_tokens(self) -> int:
        return self.token_end - self.token_start

    @property
    def local_num_heads(self) -> int:
        return self.head_end - self.head_start

    @property
    def local_num_kv_heads(self) -> int:
        return self.kv_head_end - self.kv_head_start

    def to_dict(self) -> dict[str, Any]:
        return {
            "cp_rank": self.cp_rank,
            "logical_pos": self.logical_pos,
            "token_start": self.token_start,
            "token_end": self.token_end,
            "total_tokens": self.total_tokens,
            "valid_tokens": self.valid_tokens,
            "layout_pad_tokens": self.layout_pad_tokens,
            "cp_pad_tokens": self.cp_pad_tokens,
            "head_start": self.head_start,
            "head_end": self.head_end,
            "kv_head_start": self.kv_head_start,
            "kv_head_end": self.kv_head_end,
        }


@dataclass(frozen=True)
class UlyssesPlan:
    """Complete Ulysses CP rank, token, head, and padding plan without collectives."""

    schema_version: str
    row_number: str
    row_name: str
    model_id: str
    cp_size: int
    rank_order: tuple[int, ...]
    rank_position: tuple[int, ...]
    num_heads: int
    num_kv_heads: int
    head_dim: int
    local_num_heads: int
    local_num_kv_heads: int
    total_valid_tokens: int
    layout_pad_tokens: int
    layout_total_tokens: int
    cp_pad_tokens: int
    cp_padded_tokens: int
    tokens_per_rank: int
    attention_cu_seqlens: torch.Tensor
    attention_modality_mapping: torch.Tensor
    ranks: tuple[RankUlyssesAssignment, ...]
    exchange_schedule: tuple[tuple[int, int, int, int], ...]

    def rank_assignment(self, cp_rank: int) -> RankUlyssesAssignment:
        rank = _require_non_negative_int(cp_rank, "cp_rank")
        _require(rank < self.cp_size, f"cp_rank {rank} out of range for cp_size={self.cp_size}")
        return self.ranks[rank]

    def owner_of_global_token(self, global_token_id: int) -> tuple[int, int]:
        """Return ``(cp_rank, local_token_idx)`` owning valid token ``global_token_id``."""
        tok = _require_non_negative_int(global_token_id, "global_token_id")
        _require(
            tok < self.total_valid_tokens,
            f"global_token_id {tok} out of range for total_valid_tokens={self.total_valid_tokens}",
        )
        pos = tok // self.tokens_per_rank
        local_idx = tok % self.tokens_per_rank
        return self.rank_order[pos], local_idx

    def owner_of_head(self, global_head: int) -> tuple[int, int]:
        """Return ``(cp_rank, local_head_idx)`` owning query head ``global_head``."""
        head = _require_non_negative_int(global_head, "global_head")
        _require(
            head < self.num_heads,
            f"global_head {head} out of range for num_heads={self.num_heads}",
        )
        pos = head // self.local_num_heads
        local_head = head % self.local_num_heads
        return self.rank_order[pos], local_head

    def _validate_token_shards(
        self, shards: Sequence[torch.Tensor], *, expected_heads: int | None = None
    ) -> torch.Tensor:
        _require(
            len(shards) == self.cp_size,
            f"expected {self.cp_size} local token shards, got {len(shards)}",
        )
        ref = shards[0]
        _require(isinstance(ref, torch.Tensor), "shards must contain torch.Tensor objects")
        _require(
            ref.ndim == 3,
            f"expected 3-D token shard (tokens_per_rank, num_heads, D), got {tuple(ref.shape)}",
        )
        _require(
            ref.shape[0] == self.tokens_per_rank,
            f"token shard dim 0 ({ref.shape[0]}) != tokens_per_rank ({self.tokens_per_rank})",
        )
        if expected_heads is not None:
            _require(
                ref.shape[1] == expected_heads,
                f"token shard dim 1 ({ref.shape[1]}) != expected num_heads ({expected_heads})",
            )
        for rank_idx, shard in enumerate(shards):
            _require(isinstance(shard, torch.Tensor), f"shard {rank_idx} must be a torch.Tensor")
            _require(
                shard.shape == ref.shape,
                f"shard {rank_idx} shape {tuple(shard.shape)} != rank 0 shape {tuple(ref.shape)}",
            )
            _require(
                shard.dtype == ref.dtype and shard.device == ref.device,
                f"shard {rank_idx} dtype/device ({shard.dtype}, {shard.device}) "
                f"!= rank 0 ({ref.dtype}, {ref.device})",
            )
        return ref

    def _validate_head_shards(self, shards: Sequence[torch.Tensor]) -> torch.Tensor:
        _require(
            len(shards) == self.cp_size,
            f"expected {self.cp_size} local head shards, got {len(shards)}",
        )
        ref = shards[0]
        _require(isinstance(ref, torch.Tensor), "head shards must contain torch.Tensor objects")
        _require(
            ref.ndim == 3,
            f"expected 3-D head shard (cp_padded_tokens, local_num_heads, D), "
            f"got {tuple(ref.shape)}",
        )
        _require(
            ref.shape[0] == self.cp_padded_tokens,
            f"head shard dim 0 ({ref.shape[0]}) != cp_padded_tokens ({self.cp_padded_tokens})",
        )
        _require(
            ref.shape[1] == self.local_num_heads,
            f"head shard dim 1 ({ref.shape[1]}) != local_num_heads ({self.local_num_heads})",
        )
        for rank_idx, shard in enumerate(shards):
            _require(
                isinstance(shard, torch.Tensor), f"head shard {rank_idx} must be a torch.Tensor"
            )
            _require(
                shard.shape == ref.shape,
                f"head shard {rank_idx} shape {tuple(shard.shape)} "
                f"!= rank 0 shape {tuple(ref.shape)}",
            )
            _require(
                shard.dtype == ref.dtype and shard.device == ref.device,
                f"head shard {rank_idx} dtype/device ({shard.dtype}, {shard.device}) "
                f"!= rank 0 ({ref.dtype}, {ref.device})",
            )
        return ref

    def shard_tokens(self, global_tensor: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Split a packed global tensor into per-rank shards in ``rank_order``.

        Accepts ``(layout_total_tokens, num_heads, D)``, or
        ``(total_valid_tokens, num_heads, D)`` when ``layout_pad_tokens == 0``.
        Appends zero-filled ``CP_PAD`` rows separately without mutating input.
        """
        _require(isinstance(global_tensor, torch.Tensor), "global_tensor must be a torch.Tensor")
        _require(
            global_tensor.ndim == 3,
            f"expected 3-D global_tensor (T, num_heads, D), got {tuple(global_tensor.shape)}",
        )
        t_len, heads, d_dim = global_tensor.shape
        _require(
            heads == self.num_heads,
            f"global_tensor heads ({heads}) != num_heads ({self.num_heads})",
        )
        _require(
            t_len == self.layout_total_tokens,
            f"global_tensor length ({t_len}) != layout_total_tokens ({self.layout_total_tokens})",
        )
        if self.cp_pad_tokens > 0:
            cp_pad = torch.zeros(
                (self.cp_pad_tokens, heads, d_dim),
                dtype=global_tensor.dtype,
                device=global_tensor.device,
            )
            padded = torch.cat([global_tensor, cp_pad], dim=0)
        else:
            padded = global_tensor

        shards: list[torch.Tensor] = [padded[:0]] * self.cp_size
        for rank in range(self.cp_size):
            info = self.ranks[rank]
            shards[rank] = padded[info.token_start : info.token_end].contiguous()
        return tuple(shards)

    def simulate_forward_exchange(
        self, local_token_shards: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, ...]:
        """Simulate Ulysses all-to-all #1: token-sharded -> head-sharded in ``rank_order``."""
        self._validate_token_shards(local_token_shards, expected_heads=self.num_heads)
        ordered = [local_token_shards[r] for r in self.rank_order]
        head_shards: list[torch.Tensor] = [ordered[0][:0]] * self.cp_size
        for dst_rank in range(self.cp_size):
            info = self.ranks[dst_rank]
            chunks = [src[:, info.head_start : info.head_end, :] for src in ordered]
            head_shards[dst_rank] = torch.cat(chunks, dim=0).contiguous()
        return tuple(head_shards)

    def simulate_inverse_exchange(
        self, local_head_shards: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, ...]:
        """Simulate Ulysses all-to-all #2: head-sharded -> token-sharded in ``rank_order``."""
        self._validate_head_shards(local_head_shards)
        ordered_heads = [local_head_shards[r] for r in self.rank_order]
        token_shards: list[torch.Tensor] = [ordered_heads[0][:0]] * self.cp_size
        for dst_rank in range(self.cp_size):
            info = self.ranks[dst_rank]
            chunks = [src[info.token_start : info.token_end, :, :] for src in ordered_heads]
            token_shards[dst_rank] = torch.cat(chunks, dim=1).contiguous()
        return tuple(token_shards)

    def unshard_tokens(
        self,
        local_token_shards: Sequence[torch.Tensor],
        *,
        strip_layout_pad: bool = False,
    ) -> torch.Tensor:
        """Reassemble token shards in ``rank_order`` and strip CP (and optionally layout) pad."""
        self._validate_token_shards(local_token_shards, expected_heads=self.num_heads)
        ordered = [local_token_shards[r] for r in self.rank_order]
        full = torch.cat(ordered, dim=0)
        end = self.total_valid_tokens if strip_layout_pad else self.layout_total_tokens
        return full[:end].contiguous()

    def round_trip_global_ids(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Run index-only forward + inverse exchange on ``(global_token_id, global_head_id)``.

        Returns ``(restored_token_ids, restored_head_ids)``, both shaped
        ``(total_valid_tokens, num_heads)`` with dtype ``int32``, isolating pure
        index movement with zero floating-point math or collectives.
        """
        t_ids = torch.full(
            (self.layout_total_tokens, self.num_heads), PAD_SENTINEL, dtype=torch.int32
        )
        if self.total_valid_tokens > 0:
            t_ids[: self.total_valid_tokens] = torch.arange(
                self.total_valid_tokens, dtype=torch.int32
            )[:, None].expand(self.total_valid_tokens, self.num_heads)
        h_ids = torch.full(
            (self.layout_total_tokens, self.num_heads), PAD_SENTINEL, dtype=torch.int32
        )
        if self.total_valid_tokens > 0:
            h_ids[: self.total_valid_tokens] = torch.arange(self.num_heads, dtype=torch.int32)[
                None, :
            ].expand(self.total_valid_tokens, self.num_heads)

        packed = torch.stack([t_ids, h_ids], dim=-1)
        sharded = self.shard_tokens(packed)
        # Mark CP_PAD rows explicitly with PAD_SENTINEL (not 0) for index-only proof.
        sentinel_shards: list[torch.Tensor] = []
        for rank in range(self.cp_size):
            info = self.ranks[rank]
            shard = sharded[rank].clone()
            cp_mask = info.local_token_kinds == int(TokenKind.CP_PAD)
            if bool(cp_mask.any().item()):
                shard[cp_mask] = PAD_SENTINEL
            sentinel_shards.append(shard)

        head_sharded = self.simulate_forward_exchange(sentinel_shards)
        token_restored = self.simulate_inverse_exchange(head_sharded)
        restored = self.unshard_tokens(token_restored, strip_layout_pad=True)
        return restored[..., 0].contiguous(), restored[..., 1].contiguous()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "row_number": self.row_number,
            "row_name": self.row_name,
            "model_id": self.model_id,
            "cp_size": self.cp_size,
            "rank_order": list(self.rank_order),
            "rank_position": list(self.rank_position),
            "num_heads": self.num_heads,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "local_num_heads": self.local_num_heads,
            "local_num_kv_heads": self.local_num_kv_heads,
            "total_valid_tokens": self.total_valid_tokens,
            "layout_pad_tokens": self.layout_pad_tokens,
            "layout_total_tokens": self.layout_total_tokens,
            "cp_pad_tokens": self.cp_pad_tokens,
            "cp_padded_tokens": self.cp_padded_tokens,
            "tokens_per_rank": self.tokens_per_rank,
            "attention_cu_seqlens": self.attention_cu_seqlens.detach().cpu().tolist(),
            "exchange_schedule": [list(entry) for entry in self.exchange_schedule],
            "ranks": [r.to_dict() for r in self.ranks],
        }


def build_ulysses_plan(
    layout: PackedLayoutContract,
    *,
    cp_size: int,
    num_heads: int = PREVIEW_NUM_QUERY_GROUPS,
    num_kv_heads: int | None = None,
    head_dim: int = PREVIEW_HEAD_DIM,
    rank_order: Sequence[int] | None = None,
) -> UlyssesPlan:
    """Build a validated Ulysses CP plan from a Row 06 ``PackedLayoutContract``."""
    _require(
        isinstance(layout, PackedLayoutContract),
        f"layout must be a PackedLayoutContract, got {type(layout).__name__}",
    )
    cp = _require_positive_int(cp_size, "cp_size")
    heads = _require_positive_int(num_heads, "num_heads")
    kv_heads = (
        heads if num_kv_heads is None else _require_positive_int(num_kv_heads, "num_kv_heads")
    )
    h_dim = _require_positive_int(head_dim, "head_dim")
    _require(
        heads % cp == 0,
        f"num_heads ({heads}) must be divisible by cp_size ({cp})",
    )
    _require(
        kv_heads % cp == 0,
        f"num_kv_heads ({kv_heads}) must be divisible by cp_size ({cp})",
    )
    _require(
        heads % kv_heads == 0,
        f"num_heads ({heads}) must be divisible by num_kv_heads ({kv_heads})",
    )

    cu = _require_int32_1d(layout.cu_seqlens, "layout.cu_seqlens").detach().cpu().contiguous()
    mm = (
        _require_int32_1d(layout.modality_mapping, "layout.modality_mapping")
        .detach()
        .cpu()
        .contiguous()
    )
    order = _normalize_rank_order(cp, rank_order)
    inv_order = _invert_rank_order(order)

    total_valid = int(layout.total_valid_tokens)
    layout_total = int(layout.total_tokens)
    layout_pad = int(layout.pad_tokens)
    _require(
        layout_total == total_valid + layout_pad and layout_pad >= 0,
        f"inconsistent layout token counts: total={layout_total}, valid={total_valid}, "
        f"layout_pad={layout_pad}",
    )
    _require(
        int(cu[-1].item()) == total_valid and int(mm.numel()) == total_valid,
        "layout cu_seqlens[-1] and modality_mapping length must equal total_valid_tokens",
    )

    tokens_per_rank = math.ceil(layout_total / cp) if layout_total > 0 else 0
    cp_padded = tokens_per_rank * cp
    cp_pad = cp_padded - layout_total
    local_heads = heads // cp
    local_kv_heads = kv_heads // cp

    # Build global classification arrays keeping LAYOUT_PAD and CP_PAD strictly distinct.
    global_ids = torch.full((cp_padded,), PAD_SENTINEL, dtype=torch.int32)
    token_kinds = torch.full((cp_padded,), int(TokenKind.CP_PAD), dtype=torch.int32)
    global_mods = torch.full((cp_padded,), PAD_SENTINEL, dtype=torch.int32)
    global_segs = torch.full((cp_padded,), PAD_SENTINEL, dtype=torch.int32)

    if total_valid > 0:
        global_ids[:total_valid] = torch.arange(total_valid, dtype=torch.int32)
        token_kinds[:total_valid] = int(TokenKind.VALID)
        global_mods[:total_valid] = mm
        global_segs[:total_valid] = _build_global_segment_ids(cu, total_valid)
    if layout_pad > 0:
        token_kinds[total_valid:layout_total] = int(TokenKind.LAYOUT_PAD)

    ranks: list[RankUlyssesAssignment | None] = [None] * cp
    for pos, cp_rank in enumerate(order):
        t_start = pos * tokens_per_rank
        t_end = t_start + tokens_per_rank
        local_kinds = token_kinds[t_start:t_end].contiguous()
        n_valid = int((local_kinds == int(TokenKind.VALID)).sum().item())
        n_lpad = int((local_kinds == int(TokenKind.LAYOUT_PAD)).sum().item())
        n_cpad = int((local_kinds == int(TokenKind.CP_PAD)).sum().item())
        ranks[cp_rank] = RankUlyssesAssignment(
            cp_rank=cp_rank,
            logical_pos=pos,
            token_start=t_start,
            token_end=t_end,
            valid_tokens=n_valid,
            layout_pad_tokens=n_lpad,
            cp_pad_tokens=n_cpad,
            head_start=pos * local_heads,
            head_end=(pos + 1) * local_heads,
            kv_head_start=pos * local_kv_heads,
            kv_head_end=(pos + 1) * local_kv_heads,
            local_global_token_ids=global_ids[t_start:t_end].contiguous(),
            local_token_kinds=local_kinds,
            local_modality_ids=global_mods[t_start:t_end].contiguous(),
            local_segment_ids=global_segs[t_start:t_end].contiguous(),
        )

    plan = UlyssesPlan(
        schema_version=ULYSSES_PLAN_SCHEMA_VERSION,
        row_number=ROW_NUMBER,
        row_name=ROW_NAME,
        model_id=MODEL_ID,
        cp_size=cp,
        rank_order=order,
        rank_position=inv_order,
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=h_dim,
        local_num_heads=local_heads,
        local_num_kv_heads=local_kv_heads,
        total_valid_tokens=total_valid,
        layout_pad_tokens=layout_pad,
        layout_total_tokens=layout_total,
        cp_pad_tokens=cp_pad,
        cp_padded_tokens=cp_padded,
        tokens_per_rank=tokens_per_rank,
        attention_cu_seqlens=cu,
        attention_modality_mapping=mm,
        ranks=tuple(r for r in ranks if r is not None),
        exchange_schedule=_build_exchange_schedule(order),
    )
    validate_ulysses_plan(plan)
    return plan


def build_ulysses_plan_from_offsets(
    cu_seqlens: torch.Tensor,
    modality_mapping: torch.Tensor,
    *,
    cp_size: int,
    total_tokens: int | None = None,
    num_heads: int = PREVIEW_NUM_QUERY_GROUPS,
    num_kv_heads: int | None = None,
    head_dim: int = PREVIEW_HEAD_DIM,
    rank_order: Sequence[int] | None = None,
    segment_names: Sequence[str] | None = None,
) -> UlyssesPlan:
    """Validate strict ``int32`` offsets/tags via Row 06 and build a ``UlyssesPlan``."""
    cu = _require_int32_1d(cu_seqlens, "cu_seqlens")
    mm = _require_int32_1d(modality_mapping, "modality_mapping")
    layout = build_packed_layout(
        cu,
        mm,
        total_tokens=total_tokens,
        segment_names=segment_names,
    )
    return build_ulysses_plan(
        layout,
        cp_size=cp_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rank_order=rank_order,
    )


def validate_ulysses_plan(plan: UlyssesPlan) -> None:
    """Re-verify every structural, rank-order, head-split, and padding-isolation invariant."""
    _require(
        plan.schema_version == ULYSSES_PLAN_SCHEMA_VERSION,
        f"unexpected schema_version {plan.schema_version!r}",
    )
    _require(plan.cp_size >= 1, f"cp_size must be >= 1, got {plan.cp_size}")
    order = _normalize_rank_order(plan.cp_size, plan.rank_order)
    _require(
        plan.rank_position == _invert_rank_order(order),
        "rank_position is not the inverse of rank_order",
    )
    _require(
        plan.exchange_schedule == _build_exchange_schedule(order),
        "exchange_schedule does not match rank_order",
    )
    _require(
        plan.num_heads % plan.cp_size == 0
        and plan.local_num_heads == plan.num_heads // plan.cp_size,
        "inconsistent query head sharding",
    )
    _require(
        plan.num_kv_heads % plan.cp_size == 0
        and plan.local_num_kv_heads == plan.num_kv_heads // plan.cp_size,
        "inconsistent KV head sharding",
    )
    _require(
        plan.layout_total_tokens == plan.total_valid_tokens + plan.layout_pad_tokens
        and plan.layout_pad_tokens >= 0,
        "inconsistent layout_total_tokens / layout_pad_tokens",
    )
    _require(
        plan.cp_padded_tokens == plan.layout_total_tokens + plan.cp_pad_tokens
        and plan.cp_pad_tokens >= 0
        and plan.cp_pad_tokens < plan.cp_size
        and plan.cp_padded_tokens == plan.tokens_per_rank * plan.cp_size,
        "inconsistent cp_padded_tokens / cp_pad_tokens / tokens_per_rank",
    )
    _require(
        plan.attention_cu_seqlens.dtype == torch.int32
        and plan.attention_modality_mapping.dtype == torch.int32,
        "attention_cu_seqlens and attention_modality_mapping must be int32",
    )
    _require(
        int(plan.attention_cu_seqlens[-1].item()) == plan.total_valid_tokens
        and int(plan.attention_modality_mapping.numel()) == plan.total_valid_tokens,
        "attention metadata length does not match total_valid_tokens",
    )
    _require(len(plan.ranks) == plan.cp_size, "ranks length must equal cp_size")

    sum_valid = 0
    sum_lpad = 0
    sum_cpad = 0
    seen_valid_ids: list[torch.Tensor] = []
    for cp_rank, info in enumerate(plan.ranks):
        _require(info.cp_rank == cp_rank, f"rank slot {cp_rank} holds cp_rank={info.cp_rank}")
        pos = plan.rank_position[cp_rank]
        _require(info.logical_pos == pos, f"rank {cp_rank} logical_pos mismatch")
        _require(
            info.token_start == pos * plan.tokens_per_rank
            and info.token_end == (pos + 1) * plan.tokens_per_rank,
            f"rank {cp_rank} token span mismatch",
        )
        _require(
            info.head_start == pos * plan.local_num_heads
            and info.head_end == (pos + 1) * plan.local_num_heads,
            f"rank {cp_rank} query head span mismatch",
        )
        _require(
            info.kv_head_start == pos * plan.local_num_kv_heads
            and info.kv_head_end == (pos + 1) * plan.local_num_kv_heads,
            f"rank {cp_rank} KV head span mismatch",
        )
        kinds = _require_int32_1d(info.local_token_kinds, f"rank[{cp_rank}].local_token_kinds")
        gids = _require_int32_1d(
            info.local_global_token_ids, f"rank[{cp_rank}].local_global_token_ids"
        )
        mods = _require_int32_1d(info.local_modality_ids, f"rank[{cp_rank}].local_modality_ids")
        segs = _require_int32_1d(info.local_segment_ids, f"rank[{cp_rank}].local_segment_ids")
        _require(
            kinds.numel() == gids.numel() == mods.numel() == segs.numel() == plan.tokens_per_rank,
            f"rank {cp_rank} local metadata length mismatch",
        )
        v_mask = kinds == int(TokenKind.VALID)
        l_mask = kinds == int(TokenKind.LAYOUT_PAD)
        c_mask = kinds == int(TokenKind.CP_PAD)
        _require(
            int(v_mask.sum().item()) == info.valid_tokens
            and int(l_mask.sum().item()) == info.layout_pad_tokens
            and int(c_mask.sum().item()) == info.cp_pad_tokens
            and info.valid_tokens + info.layout_pad_tokens + info.cp_pad_tokens
            == plan.tokens_per_rank,
            f"rank {cp_rank} token kind counts mismatch",
        )
        _require(
            bool((gids[~v_mask] == PAD_SENTINEL).all().item())
            and bool((mods[~v_mask] == PAD_SENTINEL).all().item())
            and bool((segs[~v_mask] == PAD_SENTINEL).all().item()),
            f"rank {cp_rank} padding rows must carry PAD_SENTINEL=-1 in id/modality/segment maps",
        )
        sum_valid += info.valid_tokens
        sum_lpad += info.layout_pad_tokens
        sum_cpad += info.cp_pad_tokens
        if info.valid_tokens > 0:
            seen_valid_ids.append(gids[v_mask])

    _require(sum_valid == plan.total_valid_tokens, "sum of valid_tokens mismatch")
    _require(sum_lpad == plan.layout_pad_tokens, "sum of layout_pad_tokens mismatch")
    _require(sum_cpad == plan.cp_pad_tokens, "sum of cp_pad_tokens mismatch")
    if plan.total_valid_tokens > 0:
        all_ids = torch.cat(seen_valid_ids, dim=0)
        expected_ids = torch.arange(plan.total_valid_tokens, dtype=torch.int32)
        _require(
            torch.equal(torch.sort(all_ids).values, expected_ids),
            "valid global token IDs do not cover [0, total_valid_tokens) exactly once",
        )


def ulysses_plan_evidence_records(plan: UlyssesPlan) -> dict[str, TensorRecord]:
    """Build deterministic Row 04 ``TensorRecord`` entries for a ``UlyssesPlan``."""
    validate_ulysses_plan(plan)
    records = {
        "ulysses_plan.rank_order": TensorRecord.from_tensor(
            torch.tensor(plan.rank_order, dtype=torch.int32),
            key="ulysses_plan.rank_order",
            modality="shared",
        ),
        "ulysses_plan.attention_cu_seqlens": TensorRecord.from_tensor(
            plan.attention_cu_seqlens,
            key="ulysses_plan.attention_cu_seqlens",
            modality="shared",
        ),
        "ulysses_plan.attention_modality_mapping": TensorRecord.from_tensor(
            plan.attention_modality_mapping,
            key="ulysses_plan.attention_modality_mapping",
            modality="shared",
        ),
    }
    for info in plan.ranks:
        records[f"ulysses_plan.rank{info.cp_rank}.token_kinds"] = TensorRecord.from_tensor(
            info.local_token_kinds,
            key=f"ulysses_plan.rank{info.cp_rank}.token_kinds",
            modality="shared",
        )
        records[f"ulysses_plan.rank{info.cp_rank}.global_token_ids"] = TensorRecord.from_tensor(
            info.local_global_token_ids,
            key=f"ulysses_plan.rank{info.cp_rank}.global_token_ids",
            modality="shared",
        )
    return records


__all__ = [
    "PAD_SENTINEL",
    "ROW_NAME",
    "ROW_NUMBER",
    "TokenKind",
    "ULYSSES_PLAN_SCHEMA_VERSION",
    "UlyssesPlan",
    "UlyssesPlanError",
    "RankUlyssesAssignment",
    "build_ulysses_plan",
    "build_ulysses_plan_from_offsets",
    "ulysses_plan_evidence_records",
    "validate_ulysses_plan",
]
