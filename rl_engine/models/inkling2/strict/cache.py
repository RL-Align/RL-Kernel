# SPDX-License-Identifier: Apache-2.0
"""Per-visit paged KV pool and per-sequence conv state for strict inference.

Every logical visit (48 for Inkling 2 Mini) owns its own K/V buffer and its
own short-convolution histories, as SGLang allocates one KV layer per visit.

``StrictCache`` is the protocol ``StrictInkling2Model.forward_cached`` reads;
an engine binding (SGLang) implements it over its own storage.
``PagedSequenceCache`` implements it over ``StrictKVPool`` /
``StrictSequenceState`` for standalone runs and tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import torch

from .config import StrictInkling2Config

CONV_STREAMS = ("k", "v", "attn", "mlp")


class StrictKVPool:
    def __init__(
        self,
        config: StrictInkling2Config,
        *,
        num_pages: int,
        page_size: int = 128,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if num_pages <= 0 or page_size <= 0:
            raise ValueError("pool needs positive page count and size")
        self.config = config
        self.page_size = page_size
        self.num_pages = num_pages
        shape = (config.num_visits, num_pages * page_size, config.n_kv_heads, config.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self._free = list(range(num_pages))

    def allocate(self, count: int) -> list[int]:
        if count > len(self._free):
            raise RuntimeError(f"KV pool exhausted: need {count}, have {len(self._free)}")
        pages, self._free = self._free[:count], self._free[count:]
        return pages

    def release(self, pages: list[int]) -> None:
        self._free.extend(pages)
        self._free.sort()

    def kv_buffers(self, visit: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k[visit], self.v[visit]

    def visit_is_local(self, visit: int) -> bool:
        return self.config.is_local(self.config.visits()[visit].physical)


@dataclass
class StrictSequenceState:
    """One inference sequence: token count, KV pages and conv histories (oldest first)."""

    pool: StrictKVPool
    length: int = 0
    pages: list[int] = field(default_factory=list)
    conv: dict[str, torch.Tensor] = field(default_factory=dict)
    # Optional separate page list for local (sliding-window) visits; None = ``pages``.
    local_pages: list[int] | None = None

    @classmethod
    def new(cls, pool: StrictKVPool) -> "StrictSequenceState":
        cfg = pool.config
        taps = cfg.sconv_kernel - 1
        device = pool.k.device
        conv = {
            name: torch.zeros(
                (cfg.num_visits, taps, cfg.kv_dim if name in ("k", "v") else cfg.hidden),
                device=device,
                dtype=torch.bfloat16,
            )
            for name in CONV_STREAMS
        }
        return cls(pool=pool, conv=conv)

    def reserve(self, new_tokens: int) -> None:
        need = -(-(self.length + new_tokens) // self.pool.page_size) - len(self.pages)
        if need > 0:
            self.pages.extend(self.pool.allocate(need))

    def release(self) -> None:
        self.pool.release(self.pages)
        self.pages = []
        self.length = 0
        for tensor in self.conv.values():
            tensor.zero_()


class StrictCache(Protocol):
    """What the cached forward needs from an inference engine.

    * ``segments``: ``(row_start, row_end, prefix_len)`` per request in row
      order; a decode row is ``(i, i + 1, seq_len - 1)``.
    * ``kv_buffers(visit)``: ``(k [M, Hkv, D], v [M, Hkv, D])`` BF16 buffers of
      that logical visit. The model writes the new rows itself (post conv,
      clip and v-norm) at the slots given by ``block_table``.
    * ``block_table(visit)``: ``(table [S, B] int, block_size)``; document
      position ``j`` of segment ``s`` lives at row
      ``table[s, j // block_size] * block_size + j % block_size``. Local
      (window) visits may use a different table; entries for pages that left
      the window may point at any valid page, they are never read.
    * ``conv_state(visit, name)``: ``[S, taps-1, C]`` raw inputs of the last
      positions, oldest first (zeros for ``prefix_len == 0``); ``name`` in
      ``k, v`` (C = Hkv * D) and ``attn, mlp`` (C = hidden).
      ``set_conv_state(visit, name, value)`` stores the next state.
    """

    segments: list[tuple[int, int, int]]

    def kv_buffers(self, visit: int) -> tuple[torch.Tensor, torch.Tensor]: ...

    def block_table(self, visit: int) -> tuple[torch.Tensor, int]: ...

    def conv_state(self, visit: int, name: str) -> torch.Tensor: ...

    def set_conv_state(self, visit: int, name: str, value: torch.Tensor) -> None: ...


class PagedSequenceCache:
    """``StrictCache`` over ``StrictSequenceState`` objects sharing one pool."""

    def __init__(self, states: list[StrictSequenceState], counts: list[int]) -> None:
        if not states or len(states) != len(counts) or min(counts) <= 0:
            raise ValueError("need one nonempty token chunk per sequence")
        pool = states[0].pool
        if any(state.pool is not pool for state in states):
            raise ValueError("all sequences of one call must share a KV pool")
        for state, count in zip(states, counts, strict=True):
            state.reserve(count)
        self.pool = pool
        self.states = states
        self.counts = counts
        self.segments = []
        row = 0
        for state, count in zip(states, counts, strict=True):
            self.segments.append((row, row + count, state.length))
            row += count
        device = pool.k.device
        self._tables = {}
        for local in (False, True):
            pages = [
                (s.local_pages if local and s.local_pages is not None else s.pages) for s in states
            ]
            width = max(len(p) for p in pages)
            self._tables[local] = torch.tensor(
                [p + [p[0]] * (width - len(p)) for p in pages], device=device, dtype=torch.int32
            )

    def kv_buffers(self, visit: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.pool.kv_buffers(visit)

    def block_table(self, visit: int) -> tuple[torch.Tensor, int]:
        local = self.pool.visit_is_local(visit)
        return self._tables[local], self.pool.page_size

    def conv_state(self, visit: int, name: str) -> torch.Tensor:
        return torch.stack([s.conv[name][visit] for s in self.states])

    def set_conv_state(self, visit: int, name: str, value: torch.Tensor) -> None:
        for state, row in zip(self.states, value, strict=True):
            state.conv[name][visit].copy_(row)

    def commit(self) -> None:
        """Advance every sequence by its chunk after a successful forward."""
        for state, count in zip(self.states, self.counts, strict=True):
            state.length += count
