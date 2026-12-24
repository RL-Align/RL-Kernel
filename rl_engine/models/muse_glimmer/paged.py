# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Token layout and paged KV for the L1 Muse Glimmer model; engine neutral.

:class:`MuseStepLayout` describes the tokens of one forward: packed sequences with absolute
positions. Training packs whole sequences from position 0 (Miles THD); a paged step appends
``q_len`` tokens to sequences that already hold ``start`` tokens.

:class:`MuseStepKV` is a serving engine's paged caches for one step, the role
``integrations/dsv41/engine_caches.py`` plays for DeepSeek V4.1: every layer's
``k_cache``/``v_cache`` (``[pages, 16, local KV heads, 128]`` BF16, the layout of
``write_kv_cache`` and the paged F3/F4 kernels), one block table per attention kind, the
sliding layers' ``kv_origin`` and the step's write slots. Engines fill it from their own
allocator. :class:`MuseKVPool` is the reference allocator used by tests and engine-less runs:
full layers keep every page; sliding layers drop pages in 512-token chunks once no new query
can see them, so a sequence holds at most ``2047 + 511 + q_len`` local keys.

Nothing here imports an engine. Host work (allocation, tables, slots, validation) happens
while a step is prepared or opened, never inside the per-layer loop.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from rl_engine.contracts.operators.gated_attention import (
    CHUNK_KV,
    HEAD_DIM,
    LOCAL_WINDOW,
    MAX_CONTEXT,
    PAGE_SIZE,
)
from rl_engine.models.muse_glimmer.workload import FULL_ATTENTION, SLIDING_ATTENTION
from rl_engine.ops.attention.gated_attention import paged_attention_step

__all__ = [
    "MuseKVPool",
    "MuseLayerKV",
    "MuseStepKV",
    "MuseStepLayout",
]

KINDS = (SLIDING_ATTENTION, FULL_ATTENTION)


@dataclass(frozen=True)
class MuseStepLayout:
    """Packed query tokens of one forward.

    ``cu_seqlens`` int32 ``[B + 1]`` query offsets, ``positions`` int64 ``[T]`` absolute
    positions, ``seq_lens`` int32 ``[B]`` absolute lengths after this step, ``max_seqlen``
    the longest query run; ``q_lens`` and ``starts`` are the host values they came from.
    """

    cu_seqlens: Tensor
    positions: Tensor
    seq_lens: Tensor
    max_seqlen: int
    q_lens: tuple[int, ...]
    starts: tuple[int, ...]

    @property
    def num_tokens(self) -> int:
        return int(self.positions.shape[0])

    @property
    def training(self) -> bool:
        """Every sequence is whole: it starts at position 0."""
        return not any(self.starts)

    @classmethod
    def from_lens(
        cls,
        q_lens: Sequence[int],
        *,
        starts: Sequence[int] | None = None,
        device: torch.device | str = "cpu",
    ) -> MuseStepLayout:
        """``q_lens[i]`` new tokens at positions ``starts[i] ..`` (default 0: whole sequences)."""
        lens = tuple(int(n) for n in q_lens)
        first = tuple(0 for _ in lens) if starts is None else tuple(int(s) for s in starts)
        if not lens or len(first) != len(lens):
            raise ValueError("need one start per sequence and at least one sequence")
        if min(lens) < 1 or min(first) < 0:
            raise ValueError("every sequence needs at least one new token and a start >= 0")
        ends = [s + n for s, n in zip(first, lens)]
        if max(ends) > MAX_CONTEXT:
            raise ValueError(f"positions exceed the certified context {MAX_CONTEXT}")
        offsets = [0]
        for n in lens:
            offsets.append(offsets[-1] + n)
        positions = torch.cat([torch.arange(s, e, dtype=torch.int64) for s, e in zip(first, ends)])
        return cls(
            cu_seqlens=torch.tensor(offsets, dtype=torch.int32, device=device),
            positions=positions.to(device),
            seq_lens=torch.tensor(ends, dtype=torch.int32, device=device),
            max_seqlen=max(lens),
            q_lens=lens,
            starts=first,
        )

    @classmethod
    def from_positions(cls, positions: Tensor) -> MuseStepLayout:
        """Miles THD packing: each position 0 starts a segment, numbered ``0 .. len - 1``."""
        if positions.ndim != 1 or positions.numel() == 0 or positions.is_floating_point():
            raise ValueError("positions must be a non-empty 1-D integer tensor")
        host = positions.tolist()
        if host[0] != 0:
            raise ValueError("packed positions must start a segment with position 0")
        lens: list[int] = []
        for p in host:
            if p == 0:
                lens.append(1)
            elif p == lens[-1]:
                lens[-1] += 1
            else:
                raise ValueError(
                    "every packed segment must be numbered 0 .. len - 1; "
                    f"segment {len(lens) - 1} has position {p} at offset {lens[-1]}"
                )
        return cls.from_lens(lens, device=positions.device)


@dataclass
class MuseLayerKV:
    """One layer's paged KV for this step, as ``write_kv_cache`` and the paged kernels take it.

    ``block_table`` int32 ``[B, pages]`` and ``kv_origin`` int32 ``[B]`` (sliding layers;
    ``None`` on full layers) are shared by all layers of one kind; ``write_slots`` int64
    ``[T]`` are the cache slots of the step's new tokens (negative: skip). ``metadata`` is the
    step's validated ``paged_attention_step`` handle for this kind.
    """

    k_cache: Tensor
    v_cache: Tensor
    block_table: Tensor
    write_slots: Tensor
    kv_origin: Tensor | None = None
    metadata: Any = None


@dataclass
class MuseStepKV:
    """Every layer's caches for one step; tables and slots per attention kind.

    ``k_caches[i]`` / ``v_caches[i]`` belong to layer ``i`` with kind ``layer_types[i]``.
    ``tables``/``slots`` map a kind to its block table and write slots; ``kv_origin`` is the
    sliding kind's page-zero position per sequence.
    """

    layer_types: tuple[str, ...]
    k_caches: list[Tensor]
    v_caches: list[Tensor]
    tables: dict[str, Tensor]
    slots: dict[str, Tensor]
    kv_origin: Tensor

    @contextmanager
    def open(self, layout: MuseStepLayout, *, backend: str) -> Iterator[list[MuseLayerKV]]:
        """Validate each kind's metadata once and yield every layer's :class:`MuseLayerKV`."""
        if len(self.k_caches) != len(self.layer_types) or len(self.v_caches) != len(
            self.layer_types
        ):
            raise ValueError("need one K and one V cache per layer")
        handles: dict[str, Any] = {}
        with ExitStack() as stack:
            for kind in sorted(set(self.layer_types)):
                first = self.layer_types.index(kind)
                handles[kind] = stack.enter_context(
                    paged_attention_step(
                        cu_seqlens_q=layout.cu_seqlens,
                        block_table=self.tables[kind],
                        seq_lens=layout.seq_lens,
                        max_seqlen_q=layout.max_seqlen,
                        num_pages=int(self.k_caches[first].shape[0]),
                        backend=backend,
                        kv_origin=self.kv_origin if kind == SLIDING_ATTENTION else None,
                    )
                )
            yield [
                MuseLayerKV(
                    k_cache=k,
                    v_cache=v,
                    block_table=self.tables[kind],
                    write_slots=self.slots[kind],
                    kv_origin=self.kv_origin if kind == SLIDING_ATTENTION else None,
                    metadata=handles[kind],
                )
                for kind, k, v in zip(self.layer_types, self.k_caches, self.v_caches, strict=True)
            ]


@dataclass
class _Sequence:
    length: int = 0
    origin: int = 0  # absolute position of the sliding kind's logical page 0
    pages: dict[str, list[int]] = field(default_factory=lambda: {k: [] for k in KINDS})


class MuseKVPool:
    """Reference paged KV allocator: one page pool per attention kind, a cache per layer.

    ``pages[kind]`` pages of 16 tokens each; every layer of that kind has its own
    ``[pages, 16, kv_heads, 128]`` BF16 K and V caches sharing one page assignment.
    """

    def __init__(
        self,
        layer_types: Sequence[str],
        *,
        kv_heads: int,
        pages: dict[str, int],
        device: torch.device | str = "cpu",
    ):
        self.layer_types = tuple(layer_types)
        if set(self.layer_types) - set(KINDS):
            raise ValueError(f"unknown layer kinds {set(self.layer_types) - set(KINDS)}")
        self.device = torch.device(device)
        self.num_pages = {kind: int(pages.get(kind, 0)) for kind in KINDS}
        shape = (PAGE_SIZE, int(kv_heads), HEAD_DIM)

        def cache(kind: str) -> Tensor:
            return torch.zeros(
                (self.num_pages[kind], *shape), dtype=torch.bfloat16, device=self.device
            )

        self.k_caches = [cache(kind) for kind in self.layer_types]
        self.v_caches = [cache(kind) for kind in self.layer_types]
        self._free = {kind: list(range(self.num_pages[kind]))[::-1] for kind in KINDS}
        self._seqs: dict[object, _Sequence] = {}

    def add(self, seq_id: object) -> None:
        if seq_id in self._seqs:
            raise ValueError(f"sequence {seq_id!r} already exists")
        self._seqs[seq_id] = _Sequence()

    def release(self, seq_id: object) -> None:
        seq = self._seqs.pop(seq_id)
        for kind in KINDS:
            self._free[kind].extend(reversed(seq.pages[kind]))

    def length(self, seq_id: object) -> int:
        return self._seqs[seq_id].length

    def _grow(self, kind: str, pages: list[int], tokens: int) -> None:
        need = -(-tokens // PAGE_SIZE) - len(pages)
        if need > len(self._free[kind]):
            raise RuntimeError(f"out of {kind} KV pages")
        pages.extend(self._free[kind].pop() for _ in range(max(need, 0)))

    def prepare(
        self, seq_ids: Sequence[object], q_lens: Sequence[int]
    ) -> tuple[MuseStepLayout, MuseStepKV]:
        """Append ``q_lens[i]`` tokens to ``seq_ids[i]``: evict, allocate, build the step."""
        if len(set(seq_ids)) != len(seq_ids) or len(seq_ids) != len(q_lens):
            raise ValueError("need distinct sequences and one length each")
        seqs = [self._seqs[s] for s in seq_ids]
        starts = [s.length for s in seqs]
        layout = MuseStepLayout.from_lens(q_lens, starts=starts, device=self.device)
        for seq, start, q in zip(seqs, starts, layout.q_lens, strict=True):
            keep = max(start - (LOCAL_WINDOW - 1), 0) // CHUNK_KV * CHUNK_KV
            drop = (keep - seq.origin) // PAGE_SIZE
            local = seq.pages[SLIDING_ATTENTION]
            self._free[SLIDING_ATTENTION].extend(reversed(local[:drop]))
            del local[:drop]
            seq.origin = keep
            self._grow(SLIDING_ATTENTION, local, start + q - keep)
            self._grow(FULL_ATTENTION, seq.pages[FULL_ATTENTION], start + q)
        tables, slots = {}, {}
        for kind in KINDS:
            origins = [s.origin if kind == SLIDING_ATTENTION else 0 for s in seqs]
            rows = [s.pages[kind] for s in seqs]
            width = max(1, max(len(r) for r in rows))
            tables[kind] = torch.tensor(
                [r + [0] * (width - len(r)) for r in rows], dtype=torch.int32, device=self.device
            )
            flat = []
            for row, origin, start, q in zip(rows, origins, starts, layout.q_lens, strict=True):
                p = torch.arange(start - origin, start - origin + q)
                flat.append(torch.tensor(row, dtype=torch.int64)[p // PAGE_SIZE] * PAGE_SIZE)
                flat[-1] += p % PAGE_SIZE
            slots[kind] = torch.cat(flat).to(self.device)
        for seq, end in zip(seqs, layout.seq_lens.tolist(), strict=True):
            seq.length = int(end)
        step = MuseStepKV(
            layer_types=self.layer_types,
            k_caches=self.k_caches,
            v_caches=self.v_caches,
            tables=tables,
            slots=slots,
            kv_origin=torch.tensor([s.origin for s in seqs], dtype=torch.int32, device=self.device),
        )
        return layout, step
