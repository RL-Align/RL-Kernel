# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA graphs for the DSv4.1 rollout's decode steps (design doc ``dsv41-design.md`` 10.1).

vLLM runs the plugin eagerly (``enforce_eager=True``); the plugin captures its own graphs of
:meth:`Dsv41Model.forward_batch` for decode-only steps, one per padded request count
("bucket"), and replays them. Everything a graph reads lives in static buffers that the
eager part of the step fills:

- token ids and sequence lengths (padded requests: id 0, length 1);
- the block tables, one buffer per distinct engine table (padded rows: zeros, vLLM's null
  block), at least as wide as ``max_model_len`` needs, so the packed indexer entries of
  :meth:`Dsv41Batch.decode_static` stay in the table;
- each ratio-2 compressor ring's block per request (``-1``: none);
- each Engram layer's table rows (:meth:`Dsv41Model.engram_rows`): the tables are host memory.

The step's layout is rebuilt on the device inside the graph (:meth:`Dsv41Batch.decode_static`)
and the ratio-2 compressor's scratch state is the one block per request of
``engine_caches.StepCaches``, filled from and written back to the ring with fixed shapes (rows
of padded requests rewrite the first real request's row with its own bytes, so no write
races). The MoE uses the static expert-parallel exchange (``Dsv4MoE.ep_static_tokens``) at
the bucket size, so every rank must replay the same bucket: the caller agrees on it across
ranks first. Same kernels, same bytes as the eager forward.

Nothing here imports vLLM.
"""

from __future__ import annotations

import logging
import math

import torch
from torch import Tensor

from rl_engine.integrations.dsv41.engine_caches import STATE_BLOCK, EngineLayer, _flat
from rl_engine.models.deepseek_v41.attention import Dsv41Batch, LayerCaches

__all__ = ["DecodeGraphs", "DEFAULT_SIZES"]

DEFAULT_SIZES = (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128)


class DecodeGraphs:
    """Decode-step CUDA graphs of one :class:`Dsv41Model` over one engine's caches."""

    def __init__(self, model, max_model_len: int, sizes=DEFAULT_SIZES):
        self.model = model
        self.max_len = int(max_model_len)
        self.sizes = sorted({int(s) for s in sizes if int(s) > 0})
        if not self.sizes:
            raise ValueError("no CUDA graph sizes")
        self.max_reqs = self.sizes[-1]
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.pool = None
        self._bound: tuple | None = None  # cache data pointers the graphs were captured on
        self.captures = self.replays = 0

    def captured(self) -> list[int]:
        """1 per size whose graph is missing, in :attr:`sizes` order (for the ranks' vote)."""
        return [0 if s in self.graphs else 1 for s in self.sizes]

    def bucket(self, reqs: int) -> int | None:
        for s in self.sizes:
            if s >= reqs:
                return s
        return None

    def reset(self) -> None:
        """Drop the graphs (new adapters layout, new caches); the next steps recapture."""
        self.graphs.clear()
        self.pool = None
        self._bound = None

    # ------------------------------------------------------------------ static buffers
    def _bind(self, layers: list[EngineLayer]) -> None:
        """Allocate the static buffers for these engine caches (first step, or new caches)."""
        m, cfg = self.model, self.model.config
        dev = m.embed.device
        B = self.max_reqs
        self.layers = layers
        self.ids = torch.zeros(B, dtype=torch.long, device=dev)
        self.seq = torch.ones(B, dtype=torch.int32, device=dev)
        self.out = torch.zeros(B, cfg.hidden_size, dtype=torch.bfloat16, device=dev)
        # One static table per distinct engine table: (layer, kind) -> group index.
        self.table_key: dict[tuple[int, str], int] = {}
        self.tables: list[Tensor] = []
        self._table_src: list[tuple[int, str]] = []
        group_of: dict[int, int] = {}
        for i, el in enumerate(layers):
            role = cfg.layer_role(i)
            kinds = [("swa", el.swa_table, el.swa.shape[1], 1)]
            if el.kv is not None:
                assert el.idx_k is not None
                kinds.append(("kv", el.kv_table, el.kv.shape[1], max(role.ratio, 1)))
                kinds.append(("idx", el.idx_k_table, el.idx_k.shape[1], max(role.ratio, 1)))
            for kind, src, block, ratio in kinds:
                key = src.data_ptr()
                need = math.ceil(max(self.max_len // ratio, 1) / block)
                if key not in group_of:
                    group_of[key] = len(self.tables)
                    width = max(src.shape[1], need)
                    self.tables.append(torch.zeros(B, width, dtype=torch.int32, device=dev))
                    self._table_src.append((i, kind))
                g = group_of[key]
                if self.tables[g].shape[1] < need:
                    grown = torch.zeros(B, need, dtype=torch.int32, device=dev)
                    self.tables[g] = grown
                self.table_key[(i, kind)] = g
        self.ring_blocks = {
            i: torch.full((B,), -1, dtype=torch.long, device=dev)
            for i, el in enumerate(layers)
            if el.ring is not None
        }
        self._state_bufs = {
            i: torch.full(
                (B + 1, STATE_BLOCK, el.ring.shape[2]),
                float("nan"),
                dtype=torch.float32,
                device=dev,
            )
            for i, el in enumerate(layers)
            if el.ring is not None
        }
        self.rows = {
            layer.index: torch.zeros(
                B, layer.engram.wkv.in_features, dtype=torch.bfloat16, device=dev
            )
            for layer in m.layers
            if layer.engram is not None
        }
        self._bound = self._pointers(layers)

    @staticmethod
    def _pointers(layers: list[EngineLayer]) -> tuple:
        out = []
        for el in layers:
            for t in (el.swa, el.kv, el.idx_k, el.ring):
                out.append(None if t is None else (t.data_ptr(), tuple(t.shape)))
        return tuple(out)

    @staticmethod
    def _table(el: EngineLayer, kind: str) -> Tensor:
        return {"swa": el.swa_table, "kv": el.kv_table, "idx": el.idx_k_table}[kind]

    def _fill(self, reqs, bucket, input_ids, seq_lens, layers, engram_rows) -> None:
        """Copy one step's inputs into the static buffers; rows ``reqs:bucket`` are padding."""
        if reqs:
            self.ids[:reqs].copy_(input_ids[:reqs])
            self.seq[:reqs].copy_(seq_lens[:reqs])
        self.ids[reqs:bucket].zero_()
        self.seq[reqs:bucket].fill_(1)
        for g, (i, kind) in enumerate(self._table_src):
            src = self._table(layers[i], kind)[:reqs]
            dst = self.tables[g]
            w = min(src.shape[1], dst.shape[1])
            dst[:reqs, :w].copy_(src[:, :w])
            if w < dst.shape[1]:
                dst[:reqs, w:].zero_()
            dst[reqs:bucket].zero_()
        for i, buf in self.ring_blocks.items():
            buf[:reqs].copy_(layers[i].ring_blocks[:reqs])
            buf[reqs:bucket].fill_(-1)
        for i, buf in self.rows.items():
            if reqs:
                buf[:reqs].copy_(engram_rows[i][:reqs])

    # ------------------------------------------------------------------ the captured step
    def _caches(self, B: int, seq: Tensor) -> tuple[list[LayerCaches], list]:
        cfg = self.model.config
        caches: list[LayerCaches] = []
        rings = []
        for i, el in enumerate(self.layers):
            role = cfg.layer_role(i)
            swa_table = self.tables[self.table_key[(i, "swa")]][:B]
            c = LayerCaches(swa=_flat(el.swa), swa_table=swa_table)
            c.extra["swa_block"] = el.swa.shape[1]
            if role.ratio:
                j = role.kv_source
                src = self.layers[j]
                c.kv, c.kv_table = _flat(src.kv), self.tables[self.table_key[(j, "kv")]][:B]
                c.idx_k = _flat(src.idx_k)
                c.idx_k_table = self.tables[self.table_key[(j, "idx")]][:B]
                c.extra["kv_block"] = src.kv.shape[1]
                c.extra["idx_block"] = src.idx_k.shape[1]
                if j == i and role.ratio > 1:
                    rings.append(self._state(i, c, el, self.ring_blocks[i][:B], role.ratio, seq, B))
            caches.append(c)
        return caches, rings

    def _state(
        self, layer_idx: int, c: LayerCaches, el: EngineLayer, rb: Tensor, ratio: int, seq, B: int
    ):
        """``StepCaches._scratch_state`` with fixed shapes: one scratch block per request
        (block ``r + 1``; a decode step's open group lies in one block). Reuses pre-allocated
        static state buffers so graph capture avoids extra allocator churn and preserves exact
        odd/even ratio-2 prefix-cache carry."""
        ring = el.ring
        assert ring is not None
        cap = ring.shape[1]
        if cap < ratio or STATE_BLOCK % ratio:
            raise ValueError(f"compressor ring of {cap} rows, ratio {ratio}")
        dev = ring.device
        state = self._state_bufs[layer_idx][: B + 1]
        blk = torch.arange(1, B + 1, dtype=torch.int32, device=dev)
        cols = max(math.ceil(self.max_len / STATE_BLOCK), 1)
        c.state = state
        c.state_table = blk[:, None].expand(B, cols).contiguous()
        s = seq.long()
        start = s - 1
        valid = rb >= 0
        rbc = rb.clamp(min=0)
        ar = torch.arange(B, device=dev)
        for j in range(1, ratio):  # rows first .. start - 1 of the open group
            p = (start - j).clamp(min=0)
            take = valid & (start % ratio >= j)
            src = ring[rbc, p % cap]
            old = state[ar + 1, p % STATE_BLOCK]
            state[ar + 1, p % STATE_BLOCK] = torch.where(take[:, None], src, old)
        return ring, state, rb, valid, rbc, s, ratio

    @staticmethod
    def _ring_out(ring, state, rb, valid, rbc, s, ratio) -> None:
        """Rows of the group still open after the step go back to the ring."""
        B = s.shape[0]
        dev = s.device
        ar = torch.arange(B, device=dev)
        cap = ring.shape[1]
        # The first request with a ring (0 if none), as a 1-element index: indexing with a
        # 0-d tensor would read it on the host.
        first = torch.argmax(valid.int()).view(1)
        for j in range(ratio - 1):  # positions end .. s - 1
            p = (s - 1 - j).clamp(min=0)
            put = valid & (s % ratio > j)
            row = p % cap
            old = ring[rbc, row]
            new = torch.where(put[:, None], state[ar + 1, p % STATE_BLOCK], old)
            # Rows without a ring rewrite the first ring row's target with its own new bytes.
            tb = torch.where(valid, rbc, rbc.index_select(0, first))
            tr = torch.where(valid, row, row.index_select(0, first))
            new = torch.where(valid[:, None], new, new.index_select(0, first))
            ring[tb, tr] = new

    def _body(self, B: int) -> None:
        m = self.model
        seq = self.seq[:B]
        batch = Dsv41Batch.decode_static(seq, m.config.sliding_window, self.max_len)
        caches, rings = self._caches(B, seq)
        rows = {i: buf[:B] for i, buf in self.rows.items()} if self.rows else None
        h = m.forward_batch(self.ids[:B], batch, caches, engram_rows=rows)
        for args in rings:
            self._ring_out(*args)
        self.out[:B].copy_(h)

    def _set_static_ep(self, tokens: int | None) -> None:
        for layer in self.model.layers:
            if getattr(layer.moe, "ep_group", None) is not None:
                layer.moe.ep_static_tokens = tokens

    # ------------------------------------------------------------------ entry point
    def run(
        self,
        bucket: int,
        reqs: int,
        input_ids: Tensor,
        seq_lens: Tensor,
        layers: list[EngineLayer] | None,
        engram_rows: dict[int, Tensor] | None,
        recapture: bool = False,
    ) -> Tensor:
        """Hidden BF16 ``[reqs, H]`` of a decode step (``reqs`` requests, one token each,
        padded to ``bucket``); every rank of the expert-parallel group calls this with the
        same ``bucket`` and ``recapture`` (any rank lacking the graph: all capture, since a
        capture runs the step's collectives once eagerly). ``layers`` None: an idle rank
        (no requests; the bound caches)."""
        if layers is not None and (self._bound is None or self._pointers(layers) != self._bound):
            self.reset()
            self._bind(layers)
        if self._bound is None:
            raise RuntimeError("decode graphs: no engine caches bound yet")
        self._fill(reqs, bucket, input_ids, seq_lens, layers or self.layers, engram_rows)
        g = None if recapture else self.graphs.get(bucket)
        if g is None:
            g = self._capture(bucket)
        g.replay()
        self.replays += 1
        return self.out[:reqs]

    def _capture(self, B: int) -> torch.cuda.CUDAGraph:
        """Run the step once eagerly on a side stream (warm-up: the same writes the replay
        repeats), then capture it. Every expert-parallel rank captures together."""
        self._set_static_ep(B)
        try:
            cur = torch.cuda.current_stream()
            side = torch.cuda.Stream()
            side.wait_stream(cur)
            with torch.cuda.stream(side), torch.no_grad():
                self._body(B)
            cur.wait_stream(side)
            torch.cuda.synchronize()
            if self.pool is None:
                self.pool = torch.cuda.graph_pool_handle()
            g = torch.cuda.CUDAGraph()
            with (
                torch.no_grad(),
                torch.cuda.graph(g, pool=self.pool, capture_error_mode="thread_local"),
            ):
                self._body(B)
        finally:
            self._set_static_ep(None)
        self.graphs[B] = g
        self.captures += 1
        logging.getLogger(__name__).warning(
            "RL-Kernel DSv4.1: captured the decode graph of %d requests", B
        )
        return g
