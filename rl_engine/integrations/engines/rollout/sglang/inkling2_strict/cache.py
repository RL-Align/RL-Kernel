# SPDX-License-Identifier: Apache-2.0
"""``StrictCache`` (``rl_engine.models.inkling2.strict.cache``) over SGLang's own storage.

SGLang already allocates one KV cache layer and one conv-state layer per logical
visit (``Inkling2ModelConfig.cache_layer_id`` / ``conv_layer_id``; 48 for
Inkling-2-Mini) and frees them with the request. This adapter only addresses
those slots, for one forward:

* ``segments``: ``(row_start, row_end, prefix_len)`` per request. A forward is an
  EXTEND (prefill chunk, possibly after a cached prefix) or a DECODE (one row per
  request); other modes (mixed chunks, speculative verify) are refused.
* ``kv_buffers(visit)``: the visit's KV layer. Sliding-window visits live in
  SGLang's SWA sub-pool, whose slot numbers differ from the full pool's.
* ``block_table(visit)``: page ids from ``req_to_token`` (full pool) or their
  ``translate_loc_from_full_to_swa`` image (SWA sub-pool). The strict model
  derives every slot as ``page * page_size + pos % page_size``; with
  ``RL_KERNEL_INKLING2_SGLANG_CHECK_SLOTS=1`` that is checked against SGLang's own
  slots for every row this forward writes. SWA pages that left the window may be
  freed: they are replaced by the request's current page and never read.
* ``conv_state(visit, name)`` / ``set_conv_state``: the request rows of the
  backend's ``sconv_state(layer_id=visit, stream)`` buffer (``[slots, taps, C]``
  BF16). A request's first forward reads zeros: its slot may hold stale values.

The strict model writes the new K/V rows and conv states itself; in strict mode
nothing else in SGLang reads these buffers.
"""

import os
from dataclasses import dataclass

import torch

from .conv_state import gather_conv_rows, scatter_conv_rows

# debug: check every slot the strict model writes against SGLang's (host sync per table)
CHECK_SLOTS = "RL_KERNEL_INKLING2_SGLANG_CHECK_SLOTS"

# SconvType values (sglang.srt.models.inkling_common.sconv.SconvType)
_STREAMS = {
    ("k", False): 0,
    ("v", False): 1,
    ("k", True): 2,
    ("v", True): 3,
    ("attn", True): 4,
    ("attn", False): 4,
    ("mlp", True): 5,
    ("mlp", False): 5,
}


@dataclass(frozen=True)
class Request:
    """One request's rows in the flattened batch."""

    row_start: int
    row_end: int
    prefix_len: int  # tokens of this request already in the cache before this forward

    @property
    def seq_len(self) -> int:
        return self.prefix_len + self.row_end - self.row_start


class SGLangStrictCache:
    """One forward's view of SGLang's storage.

    ``decode_positions`` (GPU, one per request) selects the graph-safe decode form used
    under decode CUDA graphs: nothing is derived from host values (SGLang captures the
    forward once and replays it with new batch contents), the page tables have a fixed
    width (``req_to_token``'s, unused entries point at the request's current page) and
    the strict model reads ``positions`` instead of ``segments``.
    """

    def __init__(self, forward_batch, text_config, *, decode_positions=None):
        from sglang.srt.model_executor.forward_context import (
            get_attn_backend,
            get_req_to_token_pool,
            get_token_to_kv_pool,
        )

        name = getattr(forward_batch.forward_mode, "name", "")
        self.graph_safe = decode_positions is not None
        if self.graph_safe and name != "DECODE":
            raise RuntimeError(f"the graph-safe strict cache serves DECODE only, not {name}")
        self.local_layers = frozenset(text_config.local_layer_ids)
        self.text_config = text_config
        self.pool = get_token_to_kv_pool()
        self.page_size = int(getattr(self.pool, "page_size", 0) or 0)
        if self.page_size <= 0:
            raise RuntimeError("strict Inkling2 needs a paged KV pool")
        self.req_to_token = get_req_to_token_pool().req_to_token
        self.backend = get_attn_backend()
        self.is_decode = name == "DECODE"
        self._tables: dict[bool, torch.Tensor] = {}
        if self.graph_safe:
            batch = forward_batch.batch_size
            # segments are not read by forward_cached(..., decode=True)
            self.requests = tuple(Request(i, i + 1, 0) for i in range(batch))
            self.segments = [(r.row_start, r.row_end, r.prefix_len) for r in self.requests]
            self.num_rows = batch
            self.seq_lens = decode_positions.to(torch.int64) + 1
            self.keep_state = None  # a decode row always continues its request's state
            self.width = -(-self.req_to_token.shape[1] // self.page_size)
            self.check_slots = False
        else:
            if name == "DECODE":
                counts = [1] * forward_batch.batch_size
                prefixes = [int(n) - 1 for n in forward_batch.seq_lens_cpu.tolist()]
            elif name == "EXTEND":  # not MIXED, TARGET_VERIFY, DRAFT_EXTEND_V2, ...
                counts = list(forward_batch.extend_seq_lens_cpu)
                prefixes = list(forward_batch.extend_prefix_lens_cpu)
            else:
                raise NotImplementedError(f"strict Inkling2 serves EXTEND and DECODE, not {name}")
            requests, row = [], 0
            for n, p in zip(counts, prefixes, strict=True):
                requests.append(Request(row, row + int(n), int(p)))
                row += int(n)
            self.requests = tuple(requests)
            self.segments = [(r.row_start, r.row_end, r.prefix_len) for r in requests]
            self.num_rows = row
            device = self.req_to_token.device
            host = torch.tensor([(r.prefix_len, r.seq_len) for r in requests], dtype=torch.int64)
            prefix, seq = host.to(device, non_blocking=True).unbind(1)
            self.seq_lens = seq
            self.keep_state = (prefix > 0).view(-1, 1, 1)  # False: the request's first forward
            self.width = max(-(-r.seq_len // self.page_size) for r in requests)
            self.check_slots = os.environ.get(CHECK_SLOTS) == "1"
        n = self.num_rows if self.graph_safe else len(self.requests)
        self.req_index = forward_batch.req_pool_indices[:n].to(torch.int64)
        meta = self.backend.conv_state_metadata(0, forward_batch)
        self.conv_rows = meta.cache_indices[:n].to(torch.int64)
        # one int32 flag per request: 0 = its first forward (conv state reads as zeros)
        self.keep_flags = (
            None if self.keep_state is None else self.keep_state.view(-1).to(torch.int32)
        )

    # ---- visits -------------------------------------------------------------------
    def physical_layer(self, visit: int) -> int:
        cfg = self.text_config
        if visit < cfg.num_hidden_layers:
            return visit
        core = cfg.loop_core_layers
        return core.start + (visit - cfg.num_hidden_layers) % len(core)

    def is_local(self, visit: int) -> bool:
        return self.physical_layer(visit) in self.local_layers

    # ---- KV -----------------------------------------------------------------------
    def kv_buffers(self, visit: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.pool.get_key_buffer(visit), self.pool.get_value_buffer(visit)

    def block_table(self, visit: int) -> tuple[torch.Tensor, int]:
        local = self.is_local(visit) and hasattr(self.pool, "translate_loc_from_full_to_swa")
        if local not in self._tables:
            self._tables[local] = self._build_table(local)
        return self._tables[local], self.page_size

    def _translate(self, slots: torch.Tensor) -> torch.Tensor:
        return self.pool.translate_loc_from_full_to_swa(slots).to(torch.int64)

    def _build_table(self, local: bool) -> torch.Tensor:
        """``[S, width]`` page ids, built on the GPU from ``req_to_token``."""
        ps = self.page_size
        starts = torch.arange(self.width, device=self.req_to_token.device) * ps
        slots = self.req_to_token[self.req_index[:, None], starts[None, :]].to(torch.int64)
        # the request's last page is always live: it fills unused and freed entries
        last = self.req_to_token[self.req_index, (self.seq_lens - 1) // ps * ps].to(torch.int64)
        valid = starts[None, :] < self.seq_lens[:, None]
        if local:
            slots, last = self._translate(slots), self._translate(last)
            # SWA pages that left the window may be freed (-1): never read
            valid &= slots >= 0
        pages = torch.where(valid, slots, last[:, None]) // ps
        if self.check_slots:
            self._check_slots(pages, local)
        return pages.to(torch.int32)

    def _check_slots(self, pages: torch.Tensor, local: bool) -> None:
        """Debug (``RL_KERNEL_INKLING2_SGLANG_CHECK_SLOTS=1``; syncs the host): the slots the
        strict model derives for this forward's rows equal SGLang's own."""
        ps, device = self.page_size, pages.device
        seg = torch.cat(
            [torch.full((r.row_end - r.row_start,), i) for i, r in enumerate(self.requests)]
        )
        pos = torch.cat([torch.arange(r.prefix_len, r.seq_len) for r in self.requests])
        seg, pos = seg.to(device), pos.to(device)
        written = self.req_to_token[self.req_index[seg], pos].to(torch.int64)
        if local:
            written = self._translate(written)
        if not torch.equal(pages[seg, pos // ps] * ps + pos % ps, written):
            kind = "sliding-window" if local else "full"
            raise RuntimeError(f"SGLang {kind} KV slots are not page-aligned (page size {ps})")

    # ---- conv state ------------------------------------------------------------------
    def conv_buffer(self, visit: int, name: str) -> torch.Tensor:
        stream = _STREAMS[(name, self.is_local(visit))]
        return self.backend.sconv_state(layer_id=visit, stream=stream)

    def conv_state_ref(self, visit: int, name: str):
        """``(pool, rows, keep)`` for the in-place short convolution, or ``None`` when the
        pool's slots are not contiguous ``[taps, C]`` blocks (then the gather/scatter pair
        serves). ``keep`` is 0 for a request's first forward, whose slot may hold stale values."""
        buf = self.conv_buffer(visit, name)
        if not (
            buf.is_cuda and buf.dim() == 3 and buf.stride(1) == buf.shape[2] and buf.stride(2) == 1
        ):
            return None
        return buf, self.conv_rows, self.keep_flags

    def conv_state(self, visit: int, name: str) -> torch.Tensor:
        return gather_conv_rows(self.conv_buffer(visit, name), self.conv_rows, self.keep_flags)

    def set_conv_state(self, visit: int, name: str, value: torch.Tensor) -> None:
        scatter_conv_rows(self.conv_buffer(visit, name), self.conv_rows, value)
