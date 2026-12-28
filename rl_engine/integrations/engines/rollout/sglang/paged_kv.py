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

from rl_engine.backends.cuda.logprob.softcap_linear_logp import SoftcapSampleBuffers
from rl_engine.backends.extension import _C, sm100_build
from rl_engine.contracts.operators.gated_attention import (
    CHUNK_KV,
    HEAD_DIM,
    LOCAL_WINDOW,
    MAX_CONTEXT,
    PAGE_SIZE,
)
from rl_engine.models.muse_glimmer.paged import MuseStepKV, MuseStepLayout, to_device
from rl_engine.models.muse_glimmer.workload import FULL_ATTENTION, SLIDING_ATTENTION
from rl_engine.ops.attention.gated_attention import device_checked_step

from .guards import forward_mode_name

# device error bits of a step (graphs.check_flags reads them before the step's outputs are used)
FLAG_SLOT_RANGE = 1
FLAG_SLOT_DUPLICATE = 2
FLAG_PAGE_FULL = 4
FLAG_PAGE_SLIDING = 8
FLAG_SLOT_MISMATCH = 16
FLAG_ROW_RANGE = 64  # (32: graphs.FLAG_TARGET)
_FLAG_NAMES = {
    FLAG_SLOT_RANGE: "write slot outside the cache",
    FLAG_SLOT_DUPLICATE: "duplicate write slots",
    FLAG_PAGE_FULL: "full-attention page outside the cache",
    FLAG_PAGE_SLIDING: "sliding page outside the cache",
    FLAG_SLOT_MISMATCH: "out_cache_loc disagrees with req_to_token",
    FLAG_ROW_RANGE: "request index or length outside req_to_token",
}
_PAGE_FLAGS = {FULL_ATTENTION: FLAG_PAGE_FULL, SLIDING_ATTENTION: FLAG_PAGE_SLIDING}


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
    """One forward's L1 layout and paged KV over SGLang's storage.

    ``defer_checks``: the page and slot checks go into ``flag`` (int32 ``[1]``, the ``FLAG_*`` bits), to be
    read before any output of the step is used, and ``layer_kv`` holds the layers' KV. The forward then has
    no host read, so SGLang can launch it while the previous one still runs. Pages outside the cache are
    clamped, so no kernel reads there; the KV write skips such slots itself."""

    def __init__(
        self,
        forward_batch,
        *,
        layer_types: Sequence[str],
        layer_ids: Sequence[int],
        kv_heads_local: int,
        check_slots: bool = False,
        defer_checks: bool = False,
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
        n = len(self.requests)
        req_index = forward_batch.req_pool_indices[:n].to(torch.int64)
        ends = [r.seq_len for r in self.requests]
        kinds = [k for k in (SLIDING_ATTENTION, FULL_ATTENTION) if k in set(layer_types)]
        origins = {
            SLIDING_ATTENTION: [sliding_origin(r.prefix_len) for r in self.requests],
            FULL_ATTENTION: [0] * n,
        }
        # host-built, then one pinned + non_blocking copy: a pageable one would synchronize the stream
        # every forward and serialize SGLang's CPU scheduling with the GPU
        bits = [FLAG_SLOT_RANGE, FLAG_SLOT_DUPLICATE, *(_PAGE_FLAGS[kind] for kind in kinds)]
        cu, positions, seq_lens, sliding, lengths, bits, *firsts = to_device(
            (host.cu_seqlens, host.positions, host.seq_lens,
             torch.tensor(origins[SLIDING_ATTENTION], dtype=torch.int32),
             torch.tensor([[e - o for e, o in zip(ends, origins[kind])] for kind in kinds], dtype=torch.int32),
             torch.tensor(bits, dtype=torch.int32),
             *(self._page_starts(origins[kind], ends) for kind in kinds)),
            device,
        )
        self.layout = dataclasses.replace(host, cu_seqlens=cu, positions=positions, seq_lens=seq_lens)
        tables = {
            kind: (req_to_token[req_index[:, None], first] // PAGE_SIZE).to(torch.int32)
            for kind, first in zip(kinds, firsts, strict=True)
        }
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
            kv_origin={SLIDING_ATTENTION: sliding} if SLIDING_ATTENTION in kinds else {},
        )
        self.flag = self.layer_kv = None
        if defer_checks:
            pages = int(k_caches[0].shape[0])
            self.flag = self._flag_errors(slots, [tables[kind] for kind in kinds], pages, bits)
            steps = {
                kind: device_checked_step(
                    cu_seqlens_q=cu, block_table=tables[kind].clamp_(0, pages - 1), lengths=lengths[i],
                    offsets=[0, *(r.row_end for r in self.requests)],
                    host_lengths=[e - o for e, o in zip(ends, origins[kind])],
                    max_seqlen_q=host.max_seqlen, num_pages=pages,
                    origins=origins[kind] if kind == SLIDING_ATTENTION else None,
                )
                for i, kind in enumerate(kinds)
            }
            self.layer_kv = self.step_kv.layers(steps)

    @staticmethod
    def _flag_errors(slots, tables, pages: int, bits: torch.Tensor) -> torch.Tensor:
        """int32 ``[1]``: the sum of ``bits`` (slot range, duplicate slots, each table's page range) of the
        checks that fail. Every row of a scheduled forward is written, so a negative slot is an error."""
        ordered = slots.sort().values
        errors = [(ordered[0] < 0) | (ordered[-1] >= pages * PAGE_SIZE), (ordered[1:] == ordered[:-1]).any()]
        errors += [((t < 0) | (t >= pages)).any() for t in tables]
        return (torch.stack(errors) * bits).sum(dtype=torch.int32).view(1)

    @staticmethod
    def _paged(buf: torch.Tensor, heads: int) -> torch.Tensor:
        if buf.dtype != torch.bfloat16 or buf.ndim != 3 or tuple(buf.shape[1:]) != (heads, HEAD_DIM):
            raise RuntimeError(f"unexpected SGLang KV buffer {tuple(buf.shape)} {buf.dtype}")
        if buf.shape[0] % PAGE_SIZE or not buf.is_contiguous():
            raise RuntimeError(f"KV buffer of {buf.shape[0]} slots is not whole contiguous pages")
        return buf.view(-1, PAGE_SIZE, heads, HEAD_DIM)

    @staticmethod
    def _page_starts(origin: list[int], ends: list[int]) -> torch.Tensor:
        """Host int64 ``[requests, pages]``: the first position of every page from the row's origin (a
        page boundary); a shorter row repeats its last page."""
        width = max(-(-(e - o) // PAGE_SIZE) for e, o in zip(ends, origin))
        last = [(e - 1) // PAGE_SIZE * PAGE_SIZE for e in ends]
        starts = torch.tensor(origin)[:, None] + torch.arange(width) * PAGE_SIZE
        return torch.minimum(starts, torch.tensor(last)[:, None])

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


# ------------------------------------------------------------------------- strict decode graphs (item 25)
SLIDING_TABLE_PAGES = -(-(LOCAL_WINDOW - 1 + CHUNK_KV - 1 + 1) // PAGE_SIZE)  # 160: a decode row's rebased keys


class StrictDecodeGraph:
    """Static device state of the strict decode CUDA graphs (plan item 25).

    Buffers written in place before every replay (``fill``) and read by the captured forward
    (``capture_step``): ``meta`` int64 ``[3, max_bs]`` (positions, post-append lengths, sliding
    origins), ``slots`` int64 (padded rows ``-1``: the KV write skips them), ``req`` int64 (padded
    rows ``0``), ``flag`` int32 ``[1]`` device error bits. The captured geometry comes from upper
    bounds: the full table is ``req_to_token``'s width, the sliding table 160 pages (2047 + 511 + 1
    keys); the split kernels then launch the upper-bound chunk count and the chunks past a row's
    device ``kv_len`` exit (bits unchanged). ``sample_buffers`` (with ``sample_vocab``) holds what the
    sampler hook reads of a one-pass LM head after a replay, one set for every captured batch size: in
    the graphs' memory pool each size would keep its own.
    """

    def __init__(
        self,
        *,
        max_bs: int,
        layer_types: Sequence[str],
        layer_ids: Sequence[int],
        kv_heads_local: int,
        rope_rows: int,
        check_slots: bool,
        pool=None,
        req_to_token: torch.Tensor | None = None,
        sample_vocab: int | None = None,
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
        self.max_bs = int(max_bs)
        if not 1 <= self.max_bs <= 4096:
            raise RuntimeError(f"strict decode graphs: max bs {self.max_bs} out of range")
        self.device = req_to_token.device
        self.req_to_token = req_to_token
        self.layer_types = tuple(layer_types)
        self.kinds = [k for k in (SLIDING_ATTENTION, FULL_ATTENTION) if k in set(self.layer_types)]
        self.k_caches = [SGLangPagedKV._paged(pool.get_key_buffer(lid), kv_heads_local) for lid in layer_ids]
        self.v_caches = [SGLangPagedKV._paged(pool.get_value_buffer(lid), kv_heads_local) for lid in layer_ids]
        self.num_pages = int(self.k_caches[0].shape[0])
        self.capacity = self.num_pages * PAGE_SIZE
        self.full_pages = -(-int(req_to_token.shape[1]) // PAGE_SIZE)
        self.rope_rows = int(rope_rows)
        self.check_slots = bool(check_slots)
        m, dev = self.max_bs, self.device
        self.meta = torch.zeros((3, m), dtype=torch.int64, device=dev)
        self.meta[1].fill_(1)
        self.slots = torch.full((m,), -1, dtype=torch.int64, device=dev)
        self.req = torch.zeros((m,), dtype=torch.int64, device=dev)
        self.cu = torch.arange(m + 1, dtype=torch.int32, device=dev)
        self.flag = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.cols = {
            FULL_ATTENTION: torch.arange(self.full_pages, dtype=torch.int64, device=dev) * PAGE_SIZE,
            SLIDING_ATTENTION: torch.arange(SLIDING_TABLE_PAGES, dtype=torch.int64, device=dev) * PAGE_SIZE,
        }
        self.sample_buffers = None if sample_vocab is None else SoftcapSampleBuffers(m, sample_vocab, dev)

    @staticmethod
    def describe(code: int) -> str:
        return ", ".join(name for bit, name in _FLAG_NAMES.items() if code & bit) or "unknown"

    def reset_for_capture(self) -> None:
        """Capture-time contents: every row padded (no KV write, one valid key at page 0)."""
        self.meta.zero_()
        self.meta[1].fill_(1)
        self.slots.fill_(-1)
        self.req.zero_()
        self.flag.zero_()

    # ------------------------------------------------------------------ host side, before a replay
    def fill(self, forward_batch) -> int:
        """ONE host check of the scheduler's CPU metadata, then the in-place buffer writes."""
        name = forward_mode_name(forward_batch)
        if name != "DECODE":
            raise RuntimeError(f"strict decode graph replay of a {name} batch")
        raw = int(forward_batch.batch_size)
        if not 1 <= raw <= self.max_bs:
            raise RuntimeError(f"strict decode graph: batch {raw} outside 1..{self.max_bs}")
        lens = forward_batch.seq_lens_cpu
        if lens is None or lens.device.type != "cpu" or lens.shape[0] < raw:
            raise RuntimeError("strict decode graph needs the scheduler's CPU seq_lens")
        ends = lens[:raw].to(torch.int64)
        lo, hi = int(ends.min()), int(ends.max())
        if lo < 1:
            raise RuntimeError("strict decode graph: a decode row has no token")
        if hi > MAX_CONTEXT or hi > self.full_pages * PAGE_SIZE:
            raise RuntimeError(f"strict decode graph: length {hi} exceeds the context / table width")
        if hi - 1 >= self.rope_rows:
            raise RuntimeError(f"strict decode graph: position {hi - 1} outside the RoPE table ({self.rope_rows})")
        slots = forward_batch.out_cache_loc
        req = forward_batch.req_pool_indices
        if slots is None or slots.shape[0] != raw or req is None or req.shape[0] < raw:
            raise RuntimeError("strict decode graph: out_cache_loc / req_pool_indices do not match the batch")
        host = torch.zeros((3, self.max_bs), dtype=torch.int64)
        host[1].fill_(1)
        host[0, :raw] = ends - 1
        host[1, :raw] = ends
        host[2, :raw] = (ends - LOCAL_WINDOW).clamp(min=0) // CHUNK_KV * CHUNK_KV
        self.meta.copy_(_h2d(host, self.device))
        self.slots[:raw].copy_(slots)
        self.req[:raw].copy_(req[:raw])
        if raw < self.max_bs:
            self.slots[raw:].fill_(-1)
            self.req[raw:].zero_()
        self.flag.zero_()
        return raw

    # ------------------------------------------------------------------ device side, captured
    def _tables(self, slots, req, positions, ends) -> dict:
        """Per kind (block table, key count, key origin or ``None``), int32; sets the error flags."""
        flag, bs = self.flag, int(slots.shape[0])
        bad = (slots >= self.capacity) | (slots < -1)
        flag.bitwise_or_(bad.any().to(torch.int32).view(1) * FLAG_SLOT_RANGE)
        if bs > 1:
            ordered = slots.sort().values
            dup = (ordered[1:] == ordered[:-1]) & (ordered[1:] >= 0)
            flag.bitwise_or_(dup.any().to(torch.int32).view(1) * FLAG_SLOT_DUPLICATE)
        if self.check_slots:
            written = self.req_to_token[req, positions].to(torch.int64)
            mismatch = (written != slots) & (slots >= 0)
            flag.bitwise_or_(mismatch.any().to(torch.int32).view(1) * FLAG_SLOT_MISMATCH)
        out = {FULL_ATTENTION: (None, ends.to(torch.int32), None)}
        for kind in self.kinds:
            local = kind == SLIDING_ATTENTION
            origin = self.meta[2, :bs] if local else torch.zeros_like(ends)
            pos = origin[:, None] + self.cols[kind][None, :]
            valid = pos < ends[:, None]
            safe = torch.where(valid, pos, (ends[:, None] - 1) // PAGE_SIZE * PAGE_SIZE)
            pages = self.req_to_token[req[:, None], safe].to(torch.int64) // PAGE_SIZE
            outside = valid & ((pages < 0) | (pages >= self.num_pages))
            bit = FLAG_PAGE_SLIDING if local else FLAG_PAGE_FULL
            flag.bitwise_or_(outside.any().to(torch.int32).view(1) * bit)
            table = pages.to(torch.int32)
            if local:
                lengths = (ends - origin).clamp(-1, MAX_CONTEXT + 1).to(torch.int32)
                out[kind] = (table, lengths, origin.to(torch.int32))
            else:
                out[kind] = (table, out[kind][1], None)
        return out

    def _tables_sm100(self, slots, req, positions, ends) -> dict:
        """:meth:`_tables` as one kernel. It also flags a request row or length outside
        ``req_to_token``, where PyTorch's indexing would stop the device."""
        pages = {kind: int(self.cols[kind].shape[0]) if kind in self.kinds else 0 for kind in self.cols}
        seq, lengths, origin, full, sliding = _C.muse_decode_tables_sm100(
            self.meta, slots, req, self.req_to_token, self.flag, self.capacity,
            pages[FULL_ATTENTION], pages[SLIDING_ATTENTION], MAX_CONTEXT, self.check_slots,
        )
        return {FULL_ATTENTION: (full, seq, None), SLIDING_ATTENTION: (sliding, lengths, origin)}

    def capture_step(self, bs: int):
        """The step's layout and per-layer KV for a ``bs``-row graph, built on the device only."""
        from rl_engine.ops.attention.gated_attention import _PagedInputs, _PagedStep
        from rl_engine.models.muse_glimmer.paged import MuseLayerKV

        if not 1 <= bs <= self.max_bs:
            raise RuntimeError(f"strict decode graph capture bs {bs} outside 1..{self.max_bs}")
        positions = self.meta[0, :bs]
        ends = self.meta[1, :bs]
        cu = self.cu[: bs + 1]
        slots = self.slots[:bs]
        req = self.req[:bs]
        tables = (self._tables_sm100 if sm100_build() else self._tables)(slots, req, positions, ends)
        seq32 = tables[FULL_ATTENTION][1]
        layout = MuseStepLayout(
            cu_seqlens=cu, positions=positions, seq_lens=seq32, max_seqlen=1,
            q_lens=(1,) * bs, starts=(0,) * bs,
        )
        handles = {}
        for kind in self.kinds:
            local = kind == SLIDING_ATTENTION
            table, lengths, origin = tables[kind]
            width = int(table.shape[1]) * PAGE_SIZE
            inputs = _PagedInputs(
                cu, table, lengths, 1, list(range(bs + 1)), [width] * bs, width,
                self.num_pages, "cuda", local,
            )
            handles[kind] = (_PagedStep(inputs), table, origin)
        layer_kv = []
        for i, kind in enumerate(self.layer_types):
            step, table, origin = handles[kind]
            layer_kv.append(MuseLayerKV(
                k_cache=self.k_caches[i], v_cache=self.v_caches[i], block_table=table,
                write_slots=slots, kv_origin=origin, metadata=step,
            ))
        return layout, layer_kv
