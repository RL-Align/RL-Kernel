# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Token layout and paged KV for the L1 Muse Glimmer model; engine neutral.

:class:`MuseStepLayout` describes the tokens of one forward: packed sequences with absolute
positions. Training packs whole sequences from position 0 (Miles THD); a paged step appends
``q_len`` tokens to sequences that already hold ``start`` tokens.

:class:`MuseLayerKV` is one layer's paged KV for a step, as ``write_kv_cache`` and the paged
F3/F4 kernels take it: ``k_cache``/``v_cache`` (``[pages, 16, local KV heads, 128]`` BF16), a
block table, write slots, the sliding layers' ``kv_origin`` and the validated
``paged_attention_step`` handle. ``forward_paged`` takes one per layer, or a
:class:`MuseStepKV`, which opens them (the role ``integrations/dsv41/engine_caches.py`` plays
for DeepSeek V4.1). A :class:`MuseStepKV` keys block tables, slots and origins by KV-cache
group; a group holds layers of one attention kind that share a page assignment. The default
group is the kind (one table per kind, as :class:`MuseKVPool` allocates). vLLM's hybrid
allocator makes more groups, each with its own table over one shared block pool (vLLM 0.18.1
puts Muse's 13 full layers in one group and its 39 sliding layers in three, ``sliding[j::3]``),
so engines pass ``layer_groups``.

:class:`MuseKVPool` is the reference allocator used by tests and engine-less runs: full layers
keep every page; sliding layers drop pages in 512-token chunks once no new query can see them,
so a sequence holds at most ``2047 + 511 + q_len`` local keys.

Nothing here imports an engine. Allocation, tables, slots and metadata validation are host work
done while a step is prepared or opened. The layer loop is still not free of host reads:
``write_kv_cache`` checks its slots on every layer (SM100 builds: once per step) and the Triton F2
checks positions on every sliding layer, so a step can be neither graph-captured nor padded yet.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from itertools import accumulate
from typing import Any

import numpy as np
import torch
from torch import Tensor

from rl_engine.backends.extension import sm100_build
from rl_engine.contracts.operators.gated_attention import (
    CHUNK_KV,
    HEAD_DIM,
    LOCAL_WINDOW,
    MAX_CONTEXT,
    PAGE_SIZE,
)
from rl_engine.models.muse_glimmer.workload import FULL_ATTENTION, SLIDING_ATTENTION
from rl_engine.ops.attention.gated_attention import paged_attention_step, paged_attention_steps

__all__ = [
    "MuseKVPool",
    "MuseLayerKV",
    "MuseStepKV",
    "MuseStepLayout",
]

KINDS = (SLIDING_ATTENTION, FULL_ATTENTION)


def to_device(host: Sequence[Tensor], device: torch.device | str) -> list[Tensor]:
    """CPU tensors on ``device``. One pinned, non-blocking copy carries them all to a GPU: a pageable
    copy synchronizes the stream, and every copy costs a launch."""
    if torch.device(device).type != "cuda":
        return [t.to(device) for t in host]
    spans, end = [], 0
    for t in host:
        size = t.numel() * t.element_size()
        spans.append(slice(end, end + size))
        end += -(-size // 8) * 8
    pinned = torch.empty(end, dtype=torch.uint8, pin_memory=True)
    for t, span in zip(host, spans):
        pinned[span].view(t.dtype).copy_(t.reshape(-1))
    moved = pinned.to(device, non_blocking=True)
    return [moved[span].view(t.dtype).view(t.shape) for t, span in zip(host, spans)]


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
        offsets = list(accumulate(lens, initial=0))
        # NumPy: torch's repeat_interleave wakes the intra-op threads for two sequences already
        shift = np.repeat([s - o for s, o in zip(first, offsets)], lens)
        positions = torch.from_numpy(np.arange(offsets[-1], dtype=np.int64) + shift)
        cu_seqlens, positions, seq_lens = to_device(
            (
                torch.tensor(offsets, dtype=torch.int32),
                positions,
                torch.tensor(ends, dtype=torch.int32),
            ),
            device,
        )
        return cls(
            cu_seqlens=cu_seqlens,
            positions=positions,
            seq_lens=seq_lens,
            max_seqlen=max(lens),
            q_lens=lens,
            starts=first,
        )

    @classmethod
    def from_positions(cls, positions: Tensor) -> MuseStepLayout:
        """Miles THD packing: each position 0 starts a segment, numbered ``0 .. len - 1``."""
        if positions.ndim != 1 or positions.numel() == 0 or positions.is_floating_point():
            raise ValueError("positions must be a non-empty 1-D integer tensor")
        host = positions.detach().cpu().long()
        index = torch.arange(host.numel())
        starts = (host == 0).nonzero().flatten()
        if starts.numel() == 0 or int(starts[0]) != 0:
            raise ValueError("packed positions must start a segment with position 0")
        segment = torch.cumsum((host == 0).long(), 0) - 1
        offset = index - starts[segment]
        bad = (host != offset).nonzero().flatten()
        if bad.numel():
            i = int(bad[0])
            raise ValueError(
                "every packed segment must be numbered 0 .. len - 1; "
                f"segment {int(segment[i])} has position {int(host[i])} at offset {int(offset[i])}"
            )
        lens = torch.diff(starts, append=torch.tensor([host.numel()])).tolist()
        return cls.from_lens(lens, device=positions.device)


@dataclass
class MuseLayerKV:
    """One layer's paged KV for this step, as ``write_kv_cache`` and the paged kernels take it.

    ``block_table`` int32 ``[B, pages]`` and ``kv_origin`` int32 ``[B]`` (sliding layers;
    ``None`` on full layers) are shared by all layers of one KV-cache group; ``write_slots``
    int64 ``[T]`` are the cache slots of the step's new tokens (negative: skip). ``metadata`` is
    the group's validated ``paged_attention_step`` handle for this step; the paged kernels read
    the table and origin from it.
    """

    k_cache: Tensor
    v_cache: Tensor
    block_table: Tensor
    write_slots: Tensor
    kv_origin: Tensor | None = None
    metadata: Any = None


@dataclass
class MuseStepKV:
    """Every layer's caches for one step; block tables, slots and origins per KV-cache group.

    ``k_caches[i]`` / ``v_caches[i]`` belong to layer ``i`` with kind ``layer_types[i]``, which
    uses group ``layer_groups[i]`` (default: its kind). ``tables``/``slots`` map each group to
    its block table and write slots; ``kv_origin`` maps each sliding group to its page-zero
    position per sequence. A group's layers must share one kind and one cache capacity.
    """

    layer_types: tuple[str, ...]
    k_caches: Sequence[Tensor]
    v_caches: Sequence[Tensor]
    tables: Mapping[Hashable, Tensor]
    slots: Mapping[Hashable, Tensor]
    kv_origin: Mapping[Hashable, Tensor] = field(default_factory=dict)
    layer_groups: tuple[Hashable, ...] | None = None

    def _groups(self) -> dict[Hashable, list[int]]:
        n = len(self.layer_types)
        groups = self.layer_types if self.layer_groups is None else tuple(self.layer_groups)
        if len(self.k_caches) != n or len(self.v_caches) != n or len(groups) != n:
            raise ValueError("need one K cache, one V cache and one group per layer")
        members: dict[Hashable, list[int]] = {}
        for i, group in enumerate(groups):
            members.setdefault(group, []).append(i)
        for group, layers in members.items():
            kinds = {self.layer_types[i] for i in layers}
            if len(kinds) != 1:
                raise ValueError(f"KV-cache group {group!r} mixes attention kinds {sorted(kinds)}")
            if len({self.k_caches[i].shape[0] for i in layers}) != 1 or any(
                self.v_caches[i].shape != self.k_caches[i].shape for i in layers
            ):
                raise ValueError(f"KV-cache group {group!r} needs one cache capacity")
            if group not in self.tables or group not in self.slots:
                raise ValueError(f"KV-cache group {group!r} has no block table or write slots")
            sliding = SLIDING_ATTENTION in kinds
            if sliding != (group in self.kv_origin):
                raise ValueError(
                    f"KV-cache group {group!r}: kv_origin is required for sliding groups "
                    "and refused for full ones"
                )
        return members

    @contextmanager
    def open(self, layout: MuseStepLayout, *, backend: str) -> Iterator[list[MuseLayerKV]]:
        """Validate each group's metadata once and yield every layer's :class:`MuseLayerKV`.

        SM100 builds check the write slots here too, and read the results of all groups at once;
        elsewhere ``write_kv_cache`` checks them on every layer."""
        members = self._groups()
        requests = [
            dict(
                cu_seqlens_q=layout.cu_seqlens,
                block_table=self.tables[group],
                seq_lens=layout.seq_lens,
                max_seqlen_q=layout.max_seqlen,
                num_pages=int(self.k_caches[layers[0]].shape[0]),
                backend=backend,
                kv_origin=self.kv_origin.get(group),
            )
            for group, layers in members.items()
        ]
        with ExitStack() as stack:
            if backend == "cuda" and sm100_build():
                slots = [
                    (self.slots[group], request["num_pages"] * PAGE_SIZE)
                    for group, request in zip(members, requests)
                ]
                steps = stack.enter_context(paged_attention_steps(requests, slots))
            else:
                steps = [stack.enter_context(paged_attention_step(**r)) for r in requests]
            yield self.layers(dict(zip(members, steps)))

    def layers(self, steps: Mapping[Hashable, Any]) -> list[MuseLayerKV]:
        """Every layer's :class:`MuseLayerKV`, given each group's metadata handle."""
        layer_kv: list[MuseLayerKV | None] = [None] * len(self.layer_types)
        for group, layers in self._groups().items():
            for i in layers:
                layer_kv[i] = MuseLayerKV(
                    k_cache=self.k_caches[i],
                    v_cache=self.v_caches[i],
                    block_table=self.tables[group],
                    write_slots=self.slots[group],
                    kv_origin=self.kv_origin.get(group),
                    metadata=steps[group],
                )
        return [kv for kv in layer_kv if kv is not None]


@dataclass
class _Sequence:
    length: int = 0
    origin: int = 0  # absolute position of the sliding kind's logical page 0
    pages: dict[str, list[int]] = field(default_factory=lambda: {k: [] for k in KINDS})


class MuseKVPool:
    """Reference paged KV allocator: one page pool per attention kind, a cache per layer.

    ``pages[kind]`` pages of 16 tokens each for every kind in ``layer_types``; every layer of a
    kind has its own ``[pages, 16, kv_heads, 128]`` BF16 K and V caches sharing one page
    assignment. Kinds absent from ``layer_types`` get no pages, tables or slots.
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
        if not self.layer_types or set(self.layer_types) - set(KINDS):
            raise ValueError(f"need layer kinds from {KINDS}, got {sorted(set(self.layer_types))}")
        self.kinds = tuple(kind for kind in KINDS if kind in self.layer_types)
        if set(pages) - set(self.kinds):
            raise ValueError(
                f"pages given for kinds {sorted(set(pages) - set(self.kinds))} "
                "that no layer uses"
            )
        self.device = torch.device(device)
        self.num_pages = {kind: int(pages.get(kind, 0)) for kind in self.kinds}
        shape = (PAGE_SIZE, int(kv_heads), HEAD_DIM)

        def cache(kind: str) -> Tensor:
            return torch.zeros(
                (self.num_pages[kind], *shape), dtype=torch.bfloat16, device=self.device
            )

        self.k_caches = [cache(kind) for kind in self.layer_types]
        self.v_caches = [cache(kind) for kind in self.layer_types]
        self._free = {kind: list(range(n))[::-1] for kind, n in self.num_pages.items()}
        self._seqs: dict[object, _Sequence] = {}

    def add(self, seq_id: object) -> None:
        if seq_id in self._seqs:
            raise ValueError(f"sequence {seq_id!r} already exists")
        self._seqs[seq_id] = _Sequence()

    def release(self, seq_id: object) -> None:
        seq = self._seqs.pop(seq_id)
        for kind in self.kinds:
            self._free[kind].extend(reversed(seq.pages[kind]))

    def length(self, seq_id: object) -> int:
        return self._seqs[seq_id].length

    def prepare(
        self, seq_ids: Sequence[object], q_lens: Sequence[int]
    ) -> tuple[MuseStepLayout, MuseStepKV]:
        """Append ``q_lens[i]`` tokens to ``seq_ids[i]``: evict, allocate, build the step.

        All-or-nothing: a step that does not fit raises and leaves the pool unchanged. A step
        that fits is committed before any forward runs (lengths advance, pages are assigned),
        as an engine scheduler does; if the forward then fails, release those sequences.
        """
        if len(set(seq_ids)) != len(seq_ids) or len(seq_ids) != len(q_lens):
            raise ValueError("need distinct sequences and one length each")
        seqs = [self._seqs[s] for s in seq_ids]
        starts = [s.length for s in seqs]
        layout = MuseStepLayout.from_lens(q_lens, starts=starts, device=self.device)
        local = SLIDING_ATTENTION in self.kinds
        # Plan first: the new sliding origin, the pages each kind drops and still needs.
        keeps = [
            max(start - (LOCAL_WINDOW - 1), 0) // CHUNK_KV * CHUNK_KV if local else 0
            for start in starts
        ]
        drops = [
            min((keep - seq.origin) // PAGE_SIZE, len(seq.pages[SLIDING_ATTENTION]))
            for seq, keep in zip(seqs, keeps)
        ]
        ends = [start + q for start, q in zip(starts, layout.q_lens)]
        for kind in self.kinds:
            sliding = kind == SLIDING_ATTENTION
            need = sum(
                max(
                    -(-(end - (keep if sliding else 0)) // PAGE_SIZE)
                    - (len(seq.pages[kind]) - (drop if sliding else 0)),
                    0,
                )
                for seq, keep, drop, end in zip(seqs, keeps, drops, ends)
            )
            if need > len(self._free[kind]) + (sum(drops) if sliding else 0):
                raise RuntimeError(f"out of {kind} KV pages")
        # Commit: every eviction, then every allocation.
        for seq, keep, drop in zip(seqs, keeps, drops):
            if local:
                held = seq.pages[SLIDING_ATTENTION]
                self._free[SLIDING_ATTENTION].extend(reversed(held[:drop]))
                del held[:drop]
                seq.origin = keep
        for seq, end in zip(seqs, ends):
            for kind in self.kinds:
                held = seq.pages[kind]
                tokens = end - (seq.origin if kind == SLIDING_ATTENTION else 0)
                held.extend(
                    self._free[kind].pop() for _ in range(-(-tokens // PAGE_SIZE) - len(held))
                )
            seq.length = end
        tables: dict[Hashable, Tensor] = {}
        slots: dict[Hashable, Tensor] = {}
        for kind in self.kinds:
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
        kv_origin: dict[Hashable, Tensor] = {}
        if local:
            kv_origin[SLIDING_ATTENTION] = torch.tensor(
                [s.origin for s in seqs], dtype=torch.int32, device=self.device
            )
        step = MuseStepKV(
            layer_types=self.layer_types,
            k_caches=self.k_caches,
            v_caches=self.v_caches,
            tables=tables,
            slots=slots,
            kv_origin=kv_origin,
        )
        return layout, step
