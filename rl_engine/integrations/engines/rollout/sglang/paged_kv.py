# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""L1 ``MuseStepLayout`` + ``MuseStepKV`` over SGLang's own KV pool, for one forward (plan 6.1
"Paged KV").

Ported from [I] origin/test-Inkling ae646522b
``rl_engine/integrations/engines/rollout/sglang/inkling2_strict/cache.py:49-186``
(``Request`` rows, EXTEND/DECODE only, ``[S, W]`` page tables built on the GPU from
``req_to_token // page``, ``_check_slots``), minus the conv state and the SWA sub-pool (hybrid
SWA memory is off in v1, so every layer shares one page assignment), plus Muse's sliding-layer
origin: ``kv_origin = floor(max(start - 2047, 0) / 512) * 512`` with the sliding table rows
starting there (contract [E] ``docs/contracts/local-gated-attention.md:20-28``; the same rule
as L1 ``MuseKVPool.prepare``). Write slots are SGLang's ``out_cache_loc``; each layer buffer
``[slots, Hkv_local, 128]`` is viewed as ``[pages, 16, Hkv_local, 128]`` (no copy).
"""

from __future__ import annotations

import dataclasses

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from rl_engine.contracts.operators.gated_attention import CHUNK_KV, HEAD_DIM, LOCAL_WINDOW, PAGE_SIZE
from rl_engine.models.muse_glimmer.paged import MuseStepKV, MuseStepLayout
from rl_engine.models.muse_glimmer.workload import FULL_ATTENTION, SLIDING_ATTENTION

from .guards import forward_mode_name


@dataclass(frozen=True)
class Request:
    row_start: int
    row_end: int
    prefix_len: int

    @property
    def seq_len(self) -> int:
        return self.prefix_len + self.row_end - self.row_start


def _h2d(t: torch.Tensor, device) -> torch.Tensor:
    """Host -> device without a stream sync (caching pinned allocator; the copy's event guards reuse)."""
    if torch.device(device).type != "cuda":
        return t.to(device)
    return t.pin_memory().to(device, non_blocking=True)


def sliding_origin(prefix_len: int) -> int:
    return max(prefix_len - (LOCAL_WINDOW - 1), 0) // CHUNK_KV * CHUNK_KV


def requests_of(forward_batch) -> tuple[str, tuple[Request, ...]]:
    name = forward_mode_name(forward_batch)
    if name == "DECODE":
        counts = [1] * int(forward_batch.batch_size)
        prefixes = [int(n) - 1 for n in forward_batch.seq_lens_cpu.tolist()]
    else:
        counts = [int(n) for n in forward_batch.extend_seq_lens_cpu]
        prefixes = [int(n) for n in forward_batch.extend_prefix_lens_cpu]
    out, row = [], 0
    for n, p in zip(counts, prefixes, strict=True):
        out.append(Request(row, row + n, p))
        row += n
    return name, tuple(out)


class SGLangPagedKV:
    """One forward's L1 layout and paged KV over SGLang's storage."""

    def __init__(
        self,
        forward_batch,
        *,
        layer_types: Sequence[str],
        layer_ids: Sequence[int],
        kv_heads_local: int,
        check_slots: bool = False,
        pool=None,
        req_to_token: torch.Tensor | None = None,
    ):
        if pool is None or req_to_token is None:
            from sglang.srt.model_executor.forward_context import (
                get_req_to_token_pool,
                get_token_to_kv_pool,
            )

            pool = get_token_to_kv_pool() if pool is None else pool
            req_to_token = get_req_to_token_pool().req_to_token if req_to_token is None else req_to_token
        page = int(getattr(pool, "page_size", 0) or 0)
        if page != PAGE_SIZE:
            raise RuntimeError(f"strict Muse Glimmer needs page size {PAGE_SIZE}, pool has {page}")
        self.mode, self.requests = requests_of(forward_batch)
        self.num_rows = self.requests[-1].row_end
        device = req_to_token.device
        host = MuseStepLayout.from_lens(
            [r.row_end - r.row_start for r in self.requests],
            starts=[r.prefix_len for r in self.requests],
        )
        # host-built, then pinned + non_blocking: a pageable H2D copy (``torch.tensor(.., device=cuda)``)
        # synchronizes the stream every forward and serializes SGLang's CPU scheduling with the GPU
        self.layout = dataclasses.replace(
            host, cu_seqlens=_h2d(host.cu_seqlens, device), positions=_h2d(host.positions, device),
            seq_lens=_h2d(host.seq_lens, device),
        )
        n = len(self.requests)
        req_index = forward_batch.req_pool_indices[:n].to(torch.int64)
        ends = [r.seq_len for r in self.requests]
        kinds = [k for k in (SLIDING_ATTENTION, FULL_ATTENTION) if k in set(layer_types)]
        origins = {
            SLIDING_ATTENTION: [sliding_origin(r.prefix_len) for r in self.requests],
            FULL_ATTENTION: [0] * n,
        }
        tables = {}
        for kind in kinds:
            tables[kind] = self._table(req_to_token, req_index, origins[kind], ends, device)
        slots = forward_batch.out_cache_loc.to(torch.int64)
        if slots.shape[0] != self.num_rows:
            raise RuntimeError(f"out_cache_loc has {slots.shape[0]} slots for {self.num_rows} rows")
        if check_slots:
            self._check_slots(req_to_token, req_index, tables, origins, slots, kinds)
        k_caches, v_caches = [], []
        for lid in layer_ids:
            k_caches.append(self._paged(pool.get_key_buffer(lid), kv_heads_local))
            v_caches.append(self._paged(pool.get_value_buffer(lid), kv_heads_local))
        self.step_kv = MuseStepKV(
            layer_types=tuple(layer_types),
            k_caches=k_caches,
            v_caches=v_caches,
            tables=tables,
            slots={kind: slots for kind in kinds},
            kv_origin=(
                {SLIDING_ATTENTION: _h2d(torch.tensor(origins[SLIDING_ATTENTION], dtype=torch.int32), device)}
                if SLIDING_ATTENTION in kinds
                else {}
            ),
        )

    @staticmethod
    def _paged(buf: torch.Tensor, heads: int) -> torch.Tensor:
        if buf.dtype != torch.bfloat16 or buf.ndim != 3 or tuple(buf.shape[1:]) != (heads, HEAD_DIM):
            raise RuntimeError(f"unexpected SGLang KV buffer {tuple(buf.shape)} {buf.dtype}")
        if buf.shape[0] % PAGE_SIZE or not buf.is_contiguous():
            raise RuntimeError(f"KV buffer of {buf.shape[0]} slots is not whole contiguous pages")
        return buf.view(-1, PAGE_SIZE, heads, HEAD_DIM)

    @staticmethod
    def _table(req_to_token, req_index, origin, ends, device) -> torch.Tensor:
        width = max(-(-(e - o) // PAGE_SIZE) for e, o in zip(ends, origin))
        o = _h2d(torch.tensor(origin, dtype=torch.int64), device)
        e = _h2d(torch.tensor(ends, dtype=torch.int64), device)
        pos = o[:, None] + torch.arange(width, device=device, dtype=torch.int64)[None, :] * PAGE_SIZE
        valid = pos < e[:, None]
        safe = torch.where(valid, pos, (e[:, None] - 1) // PAGE_SIZE * PAGE_SIZE)
        slots = req_to_token[req_index[:, None], safe].to(torch.int64)
        return (slots // PAGE_SIZE).to(torch.int32)

    def _check_slots(self, req_to_token, req_index, tables, origins, slots, kinds) -> None:
        """Debug (host sync): SGLang's own slots == the table-derived ones for every row."""
        device = slots.device
        seg = torch.cat([torch.full((r.row_end - r.row_start,), i) for i, r in enumerate(self.requests)]).to(device)
        pos = torch.cat([torch.arange(r.prefix_len, r.seq_len) for r in self.requests]).to(device)
        if not torch.equal(pos, self.layout.positions):
            raise RuntimeError("strict layout positions disagree with the request rows")
        written = req_to_token[req_index[seg], pos].to(torch.int64)
        if not torch.equal(written, slots):
            raise RuntimeError("out_cache_loc disagrees with req_to_token for this forward's rows")
        for kind in kinds:
            o = torch.tensor(origins[kind], dtype=torch.int64, device=device)[seg]
            derived = tables[kind].to(torch.int64)[seg, (pos - o) // PAGE_SIZE] * PAGE_SIZE + pos % PAGE_SIZE
            if not torch.equal(derived, slots):
                raise RuntimeError(f"SGLang {kind} KV slots are not page-aligned (page {PAGE_SIZE})")
