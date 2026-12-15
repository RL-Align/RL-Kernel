# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""A serving engine's paged caches as :class:`Dsv41Model` caches, one forward at a time,
with multi-turn parallel-tool-call prefix-cache snapshot/restore (#1125 Task 07).

The rollout plugin (design doc ``dsv41-design.md`` 10.1) keeps vLLM's scheduler, cache
allocation and block tables and runs every computation as :class:`Dsv41Model`. vLLM's
caches differ from :meth:`Dsv41Model.new_caches` only in ways the kernels take as
arguments, except one:

- Block sizes (32 window rows, ``64 / ratio`` compressed entries) and block strides (one
  hybrid allocation, every layer's block a slice of a larger page): the kernels take both
  (``attention.block_sizes``, the tensors' ``stride(0)``).
- The ratio-2 compressor state. vLLM keeps a ring of ``capacity`` rows per request (row
  ``p % capacity``), enough for its kernels, which pool a chunk's complete groups straight
  from the chunk's scores. :class:`Dsv41Attention` saves every token's state first and then
  pools, so a prefill chunk needs a row per token. Each step gets a scratch state paged per
  request; the open group's rows (``p >= ratio * (start // ratio)``) come from the ring
  before the forward, and the rows of a group still open after it go back
  (:meth:`StepCaches.finish`). The ring's row layout is RL-Kernel's (``kv | score``):
  nothing of vLLM's reads it.

Prefix-cache HIT replay (:class:`PrefixCacheStore` / :class:`PrefixCacheSnapshot`):
- Captures the immutable prefix state at any boundary length ``P`` (both **even** and **odd**):
  SWA block IDs covering ``[0, P)``, compressed KV / indexer-K block IDs covering
  ``[0, P // ratio)``, the open ratio-2 compressor pair row(s) when ``P % ratio != 0``, and
  the trailing ``max_ngram - 1`` tokens for Engram 2/3/4-gram lookback across the boundary.
- Restores full prefix blocks zero-copy read-only and copy-on-write (CoW) clones any partial
  tail block (``P % block_rows != 0``) into a fresh physical block so parallel tool-call
  branches never mutate shared cached prefix blocks.
- :class:`ScratchStatePool` reuses ratio-2 scratch tensors across steps and avoids redundant
  host-device syncs on ``ring_blocks`` when ``all_rings_valid=True``.

Nothing here imports vLLM; ``vllm_model.py`` fills :class:`EngineLayer` from vLLM's forward
context.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor

from rl_engine.models.deepseek_v41.attention import LayerCaches

__all__ = [
    "EngineLayer",
    "PrefixCacheSnapshot",
    "PrefixCacheStore",
    "PrefixLayerSnapshot",
    "ScratchStatePool",
    "StepCaches",
    "build_prefix_lookback",
    "engram_windows",
]

STATE_BLOCK = 16  # rows per block of the step's scratch state


@dataclass
class EngineLayer:
    """One layer's caches in the engine for this step; tables have a row per request.

    ``swa`` uint8 ``[blocks, swa_block, 584]``; a KV source also has ``kv``
    ``[blocks, kv_block, 584]`` and ``idx_k`` ``[blocks, idx_block, 132]`` (other layers of
    the group alias the source's), and at ratio 2 ``ring`` FP32
    ``[blocks, capacity, 2 * head_dim]`` with ``ring_blocks`` int64 ``[R]`` (each request's
    ring block; negative: none, as a padded slot of a dummy forward). Any block stride."""

    swa: Tensor
    swa_table: Tensor
    kv: Tensor | None = None
    kv_table: Tensor | None = None
    idx_k: Tensor | None = None
    idx_k_table: Tensor | None = None
    ring: Tensor | None = None
    ring_blocks: Tensor | None = None


def _flat(cache: Tensor) -> Tensor:
    """``[blocks, rows, bytes]`` -> ``[blocks, rows * bytes]``, keeping the block stride."""
    return cache.view(cache.shape[0], -1)


def _cow_copy_prefix_rows(cache: Tensor, src_blk: int, dst_blk: int, rem: int) -> None:
    """Copy ``rem`` leading logical rows from ``src_blk`` to ``dst_blk`` (CoW partial tail).

    In DSv4.1's paged caches, each physical block is split-section (data section followed by
    scale section at the tail of the block, NOT row-interleaved):
    - ``fp8_ds_mla`` (``swa`` / ``kv``, width ``584`` B): ``[block_rows * 576 | block_rows * 8]``
    - ``indexer_k`` (``idx_k``, width ``132`` B): ``[block_rows * 128 | block_rows * 4]``
    Copying both sections keeps prefix scales bit-identical while leaving suffix rows isolated.
    """
    if rem <= 0 or dst_blk == src_blk:
        return
    block_rows = cache.shape[1]
    row_bytes = cache.shape[2]
    if cache.dtype == torch.uint8 and row_bytes == 584:
        data_b, scale_b = 576, 8
    elif cache.dtype == torch.uint8 and row_bytes == 132:
        data_b, scale_b = 128, 4
    else:
        cache[dst_blk, :rem].copy_(cache[src_blk, :rem])
        return
    flat = _flat(cache)
    flat[dst_blk, : rem * data_b].copy_(flat[src_blk, : rem * data_b])
    s_off = block_rows * data_b
    flat[dst_blk, s_off : s_off + rem * scale_b].copy_(flat[src_blk, s_off : s_off + rem * scale_b])


class ScratchStatePool:
    """Reusable per-layer scratch buffers for :class:`StepCaches` ratio-2 compressor state.

    Eliminates repeated CUDA allocator calls for ``[n, STATE_BLOCK, 2 * head_dim]`` buffers
    across consecutive prefill/decode steps while keeping bytes identical to fresh allocation.
    """

    def __init__(self) -> None:
        self._bufs: dict[tuple[int, torch.device, int], Tensor] = {}

    def acquire(self, layer_idx: int, blocks: int, width: int, device: torch.device) -> Tensor:
        key = (layer_idx, device, width)
        buf = self._bufs.get(key)
        if buf is None or buf.shape[0] < blocks:
            cap = max(blocks, 8 if buf is None else max(blocks, buf.shape[0] * 2))
            buf = torch.empty((cap, STATE_BLOCK, width), dtype=torch.float32, device=device)
            self._bufs[key] = buf
        return buf[:blocks]

    def clear(self) -> None:
        self._bufs.clear()


class StepCaches:
    """:class:`LayerCaches` for every layer of one forward over the engine's caches.

    ``seq_lens`` / ``query_lens``: host lists, one per request in step order (the tables'
    row order). Call :meth:`finish` after the forward.

    Performance options:
    - ``scratch_pool``: optional :class:`ScratchStatePool` to reuse ratio-2 scratch tensors.
    - ``all_rings_valid``: when ``True`` (all active requests own valid ring blocks ``>= 0``),
      skips the per-layer ``ring_blocks.tolist()`` host-device sync.
    """

    def __init__(
        self,
        config,
        layers: list[EngineLayer],
        seq_lens: list[int],
        query_lens: list[int],
        *,
        scratch_pool: ScratchStatePool | None = None,
        all_rings_valid: bool = False,
        validate_prefix_carry: bool = False,
    ):
        self.layers = layers
        self.caches: list[LayerCaches] = []
        self._ring_out: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] = []
        reqs = len(seq_lens)
        for i, el in enumerate(layers):
            role = config.layer_role(i)
            c = LayerCaches(swa=_flat(el.swa), swa_table=el.swa_table[:reqs])
            c.extra["swa_block"] = el.swa.shape[1]
            if role.ratio:
                src = layers[role.kv_source]
                if src.kv is None or src.idx_k is None:
                    raise ValueError(f"layer {i}: KV source {role.kv_source} has no caches")
                c.kv, c.kv_table = _flat(src.kv), src.kv_table[:reqs]
                c.idx_k, c.idx_k_table = _flat(src.idx_k), src.idx_k_table[:reqs]
                c.extra["kv_block"] = src.kv.shape[1]
                c.extra["idx_block"] = src.idx_k.shape[1]
                if role.kv_source == i and role.ratio > 1:
                    self._scratch_state(
                        i,
                        c,
                        el,
                        role.ratio,
                        seq_lens,
                        query_lens,
                        scratch_pool=scratch_pool,
                        all_rings_valid=all_rings_valid,
                        validate_prefix_carry=validate_prefix_carry,
                    )
            self.caches.append(c)

    def _scratch_state(
        self,
        layer_idx: int,
        c: LayerCaches,
        el: EngineLayer,
        ratio: int,
        seq_lens: list[int],
        query_lens: list[int],
        *,
        scratch_pool: ScratchStatePool | None = None,
        all_rings_valid: bool = False,
        validate_prefix_carry: bool = False,
    ) -> None:
        if el.ring is None or el.ring_blocks is None:
            raise ValueError("a ratio-2 KV source needs its compressor ring")
        ring_blocks = el.ring_blocks
        cap = el.ring.shape[1]
        if cap < ratio:
            raise ValueError(f"compressor ring of {cap} rows < ratio {ratio}")
        dev = el.ring.device
        width = max(-(-s // STATE_BLOCK) for s in seq_lens) if seq_lens else 1
        table = torch.zeros(len(seq_lens), width, dtype=torch.int32)
        n = 1  # block 0: scratch for the table's unused entries
        carry_req, carry_pos, out_req, out_pos = [], [], [], []
        if all_rings_valid:
            has_ring = [True] * len(seq_lens)
        else:
            has_ring = [b >= 0 for b in el.ring_blocks[: len(seq_lens)].tolist()]
        for r, (s, q) in enumerate(zip(seq_lens, query_lens, strict=True)):
            start = s - q
            first = start - start % ratio  # the open group's first position
            lo, hi = first // STATE_BLOCK, -(-s // STATE_BLOCK)
            if hi > lo:
                table[r, lo:hi] = torch.arange(n, n + hi - lo, dtype=torch.int32)
                n += hi - lo
            if not has_ring[r]:
                continue  # no ring row to read or keep (a dummy forward's padded slot)
            carry_req += [r] * (start - first)
            carry_pos += list(range(first, start))
            end = s - s % ratio
            out_req += [r] * (s - end)
            out_pos += list(range(end, s))
        if scratch_pool is not None:
            state = scratch_pool.acquire(layer_idx, n, el.ring.shape[2], dev)
        else:
            state = torch.full(
                (n, STATE_BLOCK, el.ring.shape[2]), float("nan"), dtype=torch.float32, device=dev
            )
        table = table.to(dev)
        c.state, c.state_table = state, table
        flat = state.view(-1, state.shape[2])

        def slots(req: list[int], pos: list[int]):
            rq = torch.tensor(req, dtype=torch.long, device=dev)
            p = torch.tensor(pos, dtype=torch.long, device=dev)
            scratch = table[rq, p // STATE_BLOCK].long() * STATE_BLOCK + p % STATE_BLOCK
            return ring_blocks[rq].long(), p % cap, scratch

        if carry_req:
            rb, row, scratch = slots(carry_req, carry_pos)
            carried = el.ring[rb, row]
            if validate_prefix_carry and not bool(torch.isfinite(carried).all()):
                raise RuntimeError(
                    f"layer {layer_idx}: ratio-{ratio} prefix-cache carry row is non-finite "
                    f"(odd prefix cut requires restoring open-pair compressor state into ring)"
                )
            flat[scratch] = carried
        if out_req:
            self._ring_out.append((el.ring, flat, *slots(out_req, out_pos)))

    def finish(self) -> None:
        """Copy the rows of groups still open after the forward into the rings."""
        for ring, flat, rb, row, scratch in self._ring_out:
            ring[rb, row] = flat[scratch]
        self._ring_out.clear()


# --------------------------------------------------------------------------- Prefix Cache Replay


@dataclass
class PrefixLayerSnapshot:
    """Immutable cached prefix state of one layer at prefix length ``P``."""

    swa_blocks: Tensor  # int32 [n_swa_blocks]
    kv_blocks: Tensor | None = None  # int32 [n_kv_blocks] (KV source only)
    idx_k_blocks: Tensor | None = None  # int32 [n_idx_blocks] (KV source only)
    # Ratio-2 open-pair carry state when P % ratio != 0: FP32 [P % ratio, 2 * head_dim]
    open_pair_state: Tensor | None = None
    open_pair_positions: tuple[int, ...] = ()


@dataclass
class PrefixCacheSnapshot:
    """Complete multi-layer prefix-cache entry keyed by exact token IDs ``prefix_ids``."""

    prefix_ids: tuple[int, ...]
    prefix_len: int
    layers: list[PrefixLayerSnapshot]
    lookback_tail: Tensor  # int64 [max_ngram - 1]: [P-1, P-2, ...], -1 before start
    swa_block_rows: list[int] = field(default_factory=list)
    kv_block_rows: list[int | None] = field(default_factory=list)
    idx_block_rows: list[int | None] = field(default_factory=list)


class PrefixCacheStore:
    """Token-ID-prefix-keyed KV + ratio-2 ring + Engram lookback cache for multi-turn replay.

    Supports:
    - Exact and longest-common-prefix lookup across multi-turn parallel-tool-call trajectories.
    - Both **even** and **odd** prefix cut lengths (capturing/restoring open ratio-2 compressor
      pairs into the target request's ring before suffix prefill).
    - Zero-copy sharing of full prefix blocks plus copy-on-write (CoW) cloning of partial tail
      blocks so parallel branches never overwrite cached prefix bytes.
    """

    def __init__(self, config) -> None:
        self.config = config
        self._entries: dict[tuple[int, ...], PrefixCacheSnapshot] = {}
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._entries)

    def capture(
        self,
        prefix_ids: Tensor | list[int] | tuple[int, ...],
        engine_layers: list[EngineLayer],
        req_row: int,
    ) -> PrefixCacheSnapshot:
        """Snapshot request ``req_row``'s computed caches at ``P = len(prefix_ids)``."""
        ids_tuple = (
            tuple(int(x) for x in prefix_ids.tolist())
            if isinstance(prefix_ids, Tensor)
            else tuple(int(x) for x in prefix_ids)
        )
        p_len = len(ids_tuple)
        if p_len == 0:
            raise ValueError("cannot capture an empty prefix")

        snaps: list[PrefixLayerSnapshot] = []
        swa_rows_list: list[int] = []
        kv_rows_list: list[int | None] = []
        idx_rows_list: list[int | None] = []

        for i, el in enumerate(engine_layers):
            role = self.config.layer_role(i)
            swa_blk = el.swa.shape[1]
            swa_rows_list.append(swa_blk)
            n_swa = math.ceil(p_len / swa_blk)
            swa_blocks = el.swa_table[req_row, :n_swa].detach().clone()

            kv_blocks = idx_blocks = open_state = None
            open_pos: tuple[int, ...] = ()
            kv_blk = idx_blk = None
            if role.ratio and role.kv_source == i:
                assert el.kv is not None and el.kv_table is not None
                assert el.idx_k is not None and el.idx_k_table is not None
                kv_blk = el.kv.shape[1]
                idx_blk = el.idx_k.shape[1]
                entries = p_len // role.ratio
                n_kv = math.ceil(entries / kv_blk) if entries > 0 else 0
                n_idx = math.ceil(entries / idx_blk) if entries > 0 else 0
                kv_blocks = el.kv_table[req_row, :n_kv].detach().clone()
                idx_blocks = el.idx_k_table[req_row, :n_idx].detach().clone()
                if role.ratio > 1:
                    rem = p_len % role.ratio
                    if rem > 0:
                        assert el.ring is not None and el.ring_blocks is not None
                        rb = int(el.ring_blocks[req_row].item())
                        if rb < 0:
                            raise ValueError(
                                f"layer {i}: request {req_row} has invalid ring block {rb}"
                            )
                        cap = el.ring.shape[1]
                        pos_list = tuple(range(p_len - rem, p_len))
                        rows = torch.tensor(
                            [p % cap for p in pos_list], dtype=torch.long, device=el.ring.device
                        )
                        open_state = el.ring[rb, rows].detach().clone()
                        open_pos = pos_list
            kv_rows_list.append(kv_blk)
            idx_rows_list.append(idx_blk)
            snaps.append(
                PrefixLayerSnapshot(
                    swa_blocks=swa_blocks,
                    kv_blocks=kv_blocks,
                    idx_k_blocks=idx_blocks,
                    open_pair_state=open_state,
                    open_pair_positions=open_pos,
                )
            )

        depth = max(self.config.engram_max_ngram_size - 1, 0)
        dev = engine_layers[0].swa.device
        lookback_tail = build_prefix_lookback(ids_tuple, depth, device=dev)
        snap = PrefixCacheSnapshot(
            prefix_ids=ids_tuple,
            prefix_len=p_len,
            layers=snaps,
            lookback_tail=lookback_tail,
            swa_block_rows=swa_rows_list,
            kv_block_rows=kv_rows_list,
            idx_block_rows=idx_rows_list,
        )
        self._entries[ids_tuple] = snap
        return snap

    def lookup(
        self, full_ids: Tensor | list[int] | tuple[int, ...], *, allow_full_match: bool = False
    ) -> PrefixCacheSnapshot | None:
        """Find the longest cached prefix of ``full_ids``.

        By default leaves at least 1 suffix token (``prefix_len < len(full_ids)``) so a
        suffix forward always has ``query_len >= 1``.
        """
        seq = (
            tuple(int(x) for x in full_ids.tolist())
            if isinstance(full_ids, Tensor)
            else tuple(int(x) for x in full_ids)
        )
        max_len = len(seq) if allow_full_match else len(seq) - 1
        best: PrefixCacheSnapshot | None = None
        for key, snap in self._entries.items():
            klen = snap.prefix_len
            if klen <= max_len and seq[:klen] == key:
                if best is None or klen > best.prefix_len:
                    best = snap
        if best is not None:
            self.hits += 1
        else:
            self.misses += 1
        return best

    def restore(
        self,
        snap: PrefixCacheSnapshot,
        engine_layers: list[EngineLayer],
        target_row: int,
    ) -> Tensor:
        """Bind ``snap`` onto ``target_row`` of ``engine_layers`` and return Engram lookback.

        - Full prefix blocks are shared zero-copy by writing their physical block IDs into
          ``target_row``'s block tables.
        - Partial tail blocks (``P % block_rows != 0`` for SWA, ``(P // ratio) % block_rows != 0``
          for compressed KV / indexer K) are copy-on-write (CoW) cloned into ``target_row``'s
          existing physical tail block so suffix writes NEVER mutate the cached snapshot.
        - Open ratio-2 compressor pair rows (when ``P % ratio != 0``) are restored into
          ``target_row``'s ring block before suffix execution.
        """
        p_len = snap.prefix_len
        for i, (el, lsnap) in enumerate(zip(engine_layers, snap.layers, strict=True)):
            role = self.config.layer_role(i)
            swa_blk = el.swa.shape[1]
            full_swa = p_len // swa_blk
            rem_swa = p_len % swa_blk
            if full_swa > 0:
                el.swa_table[target_row, :full_swa].copy_(lsnap.swa_blocks[:full_swa])
            if rem_swa > 0:
                src_blk = int(lsnap.swa_blocks[full_swa].item())
                dst_blk = int(el.swa_table[target_row, full_swa].item())
                _cow_copy_prefix_rows(el.swa, src_blk, dst_blk, rem_swa)

            if role.ratio and role.kv_source == i:
                assert el.kv is not None and el.kv_table is not None
                assert el.idx_k is not None and el.idx_k_table is not None
                assert lsnap.kv_blocks is not None and lsnap.idx_k_blocks is not None
                entries = p_len // role.ratio
                kv_blk = el.kv.shape[1]
                idx_blk = el.idx_k.shape[1]
                full_kv, rem_kv = divmod(entries, kv_blk)
                full_idx, rem_idx = divmod(entries, idx_blk)

                # When kv_table and idx_k_table alias the same backing tensor (vLLM hybrid
                # allocation), update shared full blocks once and CoW partial rows into dst.
                tables_aliased = el.kv_table.data_ptr() == el.idx_k_table.data_ptr()
                if full_kv > 0:
                    el.kv_table[target_row, :full_kv].copy_(lsnap.kv_blocks[:full_kv])
                if rem_kv > 0:
                    src_b = int(lsnap.kv_blocks[full_kv].item())
                    dst_b = int(el.kv_table[target_row, full_kv].item())
                    _cow_copy_prefix_rows(el.kv, src_b, dst_b, rem_kv)
                if not tables_aliased and full_idx > 0:
                    el.idx_k_table[target_row, :full_idx].copy_(lsnap.idx_k_blocks[:full_idx])
                if rem_idx > 0:
                    src_b = int(lsnap.idx_k_blocks[full_idx].item())
                    dst_b = int(el.idx_k_table[target_row, full_idx].item())
                    _cow_copy_prefix_rows(el.idx_k, src_b, dst_b, rem_idx)

                if role.ratio > 1 and lsnap.open_pair_state is not None:
                    assert el.ring is not None and el.ring_blocks is not None
                    rb = int(el.ring_blocks[target_row].item())
                    if rb < 0:
                        raise ValueError(
                            f"layer {i}: target_row {target_row} has invalid ring block {rb}"
                        )
                    cap = el.ring.shape[1]
                    rows = torch.tensor(
                        [p % cap for p in lsnap.open_pair_positions],
                        dtype=torch.long,
                        device=el.ring.device,
                    )
                    el.ring[rb, rows] = lsnap.open_pair_state.to(el.ring.device)
        return snap.lookback_tail


def build_prefix_lookback(
    prefix_ids: Tensor | list[int] | tuple[int, ...],
    depth: int,
    device: str | torch.device = "cpu",
) -> Tensor:
    """Return int64 ``[depth]`` lookback tail ``[P-1, P-2, ..., P-depth]`` (``-1`` before start)."""
    if depth <= 0:
        return torch.empty(0, dtype=torch.long, device=device)
    seq = prefix_ids.tolist() if isinstance(prefix_ids, Tensor) else [int(x) for x in prefix_ids]
    p_len = len(seq)
    vals = [seq[p_len - 1 - k] if p_len - 1 - k >= 0 else -1 for k in range(depth)]
    return torch.tensor(vals, dtype=torch.long, device=device)


def engram_windows(
    input_ids: Tensor, query_start_loc: Tensor, lookback: Tensor, max_ngram: int
) -> Tensor:
    """int64 ``[T, max_ngram]`` n-gram windows (``engram.ngram_windows``) of a step's tokens.

    ``input_ids`` ``[T]`` grouped by request; ``query_start_loc`` int ``[R + 1]``;
    ``lookback`` int ``[>= R, depth >= max_ngram - 1]``: row ``r`` column ``k`` is the token
    ``k + 1`` places before request ``r``'s first token of the step, ``-1`` before the
    sequence (vLLM's ``lookback_token_ids``). Column ``k`` of a window is the token ``k``
    places back."""
    dev = input_ids.device
    tokens = input_ids.shape[0]
    if tokens == 0:
        return torch.empty((0, max_ngram), dtype=torch.long, device=dev)
    qsl = query_start_loc if query_start_loc.device == dev else query_start_loc.to(dev)
    qsl = qsl.long()
    reqs = qsl.shape[0] - 1
    req = torch.repeat_interleave(torch.arange(reqs, device=dev), qsl[1:] - qsl[:-1])
    j = torch.arange(tokens, device=dev) - qsl[req]  # index within the request's chunk
    k = torch.arange(max_ngram, device=dev)
    back = j[:, None] - k[None]  # >= 0: inside the chunk
    inside = input_ids.long()[(qsl[req][:, None] + back).clamp(min=0, max=max(tokens - 1, 0))]
    before = lookback.long()[req[:, None], (-back - 1).clamp(min=0, max=lookback.shape[1] - 1)]
    return torch.where(back >= 0, inside, before)
