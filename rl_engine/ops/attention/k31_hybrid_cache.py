# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1-Pro 93-layer hybrid state cache (RFC #924 item 19).

Manages the interleaved hybrid cache geometry for Kimi-K3.1-Pro:
  - 69 KDA layers: slot-major FP32 recurrent state ``[S, H, Dk, Dv]`` and
    short-conv window ``[S, H, W, Dk]``.
  - 24 Gated DSA layers: paged latent KV ``[P, B, D_kv]`` (BF16) and paged
    32-head FP8 indexer keys ``[P, B, H_idx, D_idx]`` (uint8/fp8) with
    ``[P, B, H_idx]`` (FP32) scales.

Provides CUDA bit-exact scatter/gather bindings, golden references, prefix
cache snapshot/fork helpers, and exact KDA/DSA prefill-decode handoff paths
that preserve 0-bit parity across:
  1. Full prefill vs prefill + token-by-token decode handoff
  2. Full prefill vs arbitrary chunked prefill schedules
  3. Cold-start cache miss vs prefix cache hit
  4. Arbitrary physical slot / page-table permutations
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch

PROFILE = "k31-hybrid-cache-v1"


class HybridCacheContractError(RuntimeError):
    """Fail-closed error for hybrid cache geometry, layer-kind, or slot violations."""


def default_k31_schedule() -> tuple[str, ...]:
    """93-layer Kimi-K3.1-Pro interleaved schedule (69 KDA + 24 Gated DSA)."""
    sched = ["kda"] * 93
    for idx in list(range(3, 92, 4)) + [92]:
        sched[idx] = "dsa"
    return tuple(sched)


def _get_cuda_ext():
    try:
        from rl_engine import _C
    except ImportError:
        return None
    if not hasattr(_C, "k31_kda_state_scatter"):
        return None
    return _C


def kda_state_scatter(
    src_recurrent: torch.Tensor,
    src_conv: torch.Tensor,
    pool_recurrent: torch.Tensor,
    pool_conv: torch.Tensor,
    slots: torch.Tensor,
    *,
    allow_fallback: bool = True,
) -> None:
    """Bit-exact scatter of KDA recurrent + conv states into the slot pool."""
    sr = src_recurrent.contiguous()
    sc = src_conv.contiguous()
    sl = slots.contiguous()
    if pool_recurrent.is_cuda:
        ext = _get_cuda_ext()
        if ext is not None:
            ext.k31_kda_state_scatter(sr, sc, pool_recurrent, pool_conv, sl)
            return
        if not allow_fallback:
            raise HybridCacheContractError("CUDA k31_kda_state_scatter unavailable")
    max_slots = pool_recurrent.size(0)
    valid = (sl >= 0) & (sl < max_slots)
    if bool(valid.any().item()):
        v_slots = sl[valid]
        pool_recurrent[v_slots] = sr[valid]
        pool_conv[v_slots] = sc[valid]


def kda_state_gather(
    pool_recurrent: torch.Tensor,
    pool_conv: torch.Tensor,
    slots: torch.Tensor,
    out_recurrent: torch.Tensor | None = None,
    out_conv: torch.Tensor | None = None,
    *,
    allow_fallback: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact gather of KDA recurrent + conv states (slots < 0 -> exact zeros)."""
    sl = slots.contiguous()
    b = int(sl.size(0))
    if out_recurrent is None:
        out_recurrent = torch.empty(
            (b, *pool_recurrent.shape[1:]),
            dtype=pool_recurrent.dtype,
            device=pool_recurrent.device,
        )
    if out_conv is None:
        out_conv = torch.empty(
            (b, *pool_conv.shape[1:]),
            dtype=pool_conv.dtype,
            device=pool_conv.device,
        )
    if pool_recurrent.is_cuda:
        ext = _get_cuda_ext()
        if ext is not None:
            ext.k31_kda_state_gather(pool_recurrent, pool_conv, sl, out_recurrent, out_conv)
            return out_recurrent, out_conv
        if not allow_fallback:
            raise HybridCacheContractError("CUDA k31_kda_state_gather unavailable")
    max_slots = pool_recurrent.size(0)
    out_recurrent.zero_()
    out_conv.zero_()
    valid = (sl >= 0) & (sl < max_slots)
    if bool(valid.any().item()):
        v_slots = sl[valid]
        out_recurrent[valid] = pool_recurrent[v_slots]
        out_conv[valid] = pool_conv[v_slots]
    return out_recurrent, out_conv


def dsa_cache_scatter(
    src_kv: torch.Tensor,
    src_idx_k: torch.Tensor,
    src_idx_s: torch.Tensor,
    paged_kv: torch.Tensor,
    paged_idx_k: torch.Tensor,
    paged_idx_s: torch.Tensor,
    slots: torch.Tensor,
    *,
    allow_fallback: bool = True,
) -> None:
    """Bit-exact scatter of DSA latent KV + FP8 index keys/scales into paged cache."""
    skv = src_kv.contiguous()
    sik = src_idx_k.contiguous()
    sis = src_idx_s.contiguous()
    sl = slots.contiguous()
    if paged_kv.is_cuda:
        ext = _get_cuda_ext()
        if ext is not None:
            ext.k31_dsa_cache_scatter(skv, sik, sis, paged_kv, paged_idx_k, paged_idx_s, sl)
            return
        if not allow_fallback:
            raise HybridCacheContractError("CUDA k31_dsa_cache_scatter unavailable")
    max_slots = paged_kv.size(0) * paged_kv.size(1)
    valid = (sl >= 0) & (sl < max_slots)
    if bool(valid.any().item()):
        v_slots = sl[valid]
        paged_kv.view(max_slots, *paged_kv.shape[2:])[v_slots] = skv[valid]
        paged_idx_k.view(max_slots, *paged_idx_k.shape[2:])[v_slots] = sik[valid]
        paged_idx_s.view(max_slots, *paged_idx_s.shape[2:])[v_slots] = sis[valid]


def dsa_cache_gather(
    paged_kv: torch.Tensor,
    paged_idx_k: torch.Tensor,
    paged_idx_s: torch.Tensor,
    slots: torch.Tensor,
    out_kv: torch.Tensor | None = None,
    out_idx_k: torch.Tensor | None = None,
    out_idx_s: torch.Tensor | None = None,
    *,
    allow_fallback: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact gather of DSA latent KV + FP8 index keys/scales (slots < 0 -> zeros)."""
    sl = slots.contiguous()
    t = int(sl.size(0))
    if out_kv is None:
        out_kv = torch.empty((t, *paged_kv.shape[2:]), dtype=paged_kv.dtype, device=paged_kv.device)
    if out_idx_k is None:
        out_idx_k = torch.empty(
            (t, *paged_idx_k.shape[2:]), dtype=paged_idx_k.dtype, device=paged_idx_k.device
        )
    if out_idx_s is None:
        out_idx_s = torch.empty(
            (t, *paged_idx_s.shape[2:]), dtype=paged_idx_s.dtype, device=paged_idx_s.device
        )
    if paged_kv.is_cuda:
        ext = _get_cuda_ext()
        if ext is not None:
            ext.k31_dsa_cache_gather(
                paged_kv, paged_idx_k, paged_idx_s, sl, out_kv, out_idx_k, out_idx_s
            )
            return out_kv, out_idx_k, out_idx_s
        if not allow_fallback:
            raise HybridCacheContractError("CUDA k31_dsa_cache_gather unavailable")
    max_slots = paged_kv.size(0) * paged_kv.size(1)
    out_kv.zero_()
    out_idx_k.zero_()
    out_idx_s.zero_()
    valid = (sl >= 0) & (sl < max_slots)
    if bool(valid.any().item()):
        v_slots = sl[valid]
        out_kv[valid] = paged_kv.view(max_slots, *paged_kv.shape[2:])[v_slots]
        out_idx_k[valid] = paged_idx_k.view(max_slots, *paged_idx_k.shape[2:])[v_slots]
        out_idx_s[valid] = paged_idx_s.view(max_slots, *paged_idx_s.shape[2:])[v_slots]
    return out_kv, out_idx_k, out_idx_s


@dataclass(frozen=True)
class K31HybridCacheConfig:
    """Geometry for Kimi-K3.1-Pro 69-KDA + 24-DSA hybrid state cache."""

    layer_schedule: tuple[str, ...] = field(default_factory=default_k31_schedule)
    # KDA recurrent + conv geometry
    kda_num_heads: int = 32
    kda_head_dim_k: int = 128
    kda_head_dim_v: int = 128
    kda_conv_width: int = 4
    max_kda_slots: int = 64
    # Gated DSA paged latent KV + FP8 index geometry
    dsa_latent_dim: int = 576  # 512 compressed latent + 64 RoPE
    dsa_index_heads: int = 32
    dsa_index_head_dim: int = 128
    block_size: int = 64
    max_dsa_pages: int = 256
    # Dtypes
    kda_recurrent_dtype: torch.dtype = torch.float32
    kda_conv_dtype: torch.dtype = torch.float32
    dsa_kv_dtype: torch.dtype = torch.bfloat16
    dsa_index_k_dtype: torch.dtype = torch.uint8  # raw FP8 e4m3 payload bytes
    dsa_index_scale_dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        if not self.layer_schedule:
            raise HybridCacheContractError("layer_schedule must be non-empty")
        bad = set(self.layer_schedule) - {"kda", "dsa"}
        if bad:
            raise HybridCacheContractError(f"Unsupported layer kinds: {sorted(bad)}")
        if self.block_size <= 0 or self.max_kda_slots <= 0 or self.max_dsa_pages <= 0:
            raise HybridCacheContractError("Cache capacities and block_size must be positive")

    @property
    def num_layers(self) -> int:
        return len(self.layer_schedule)

    @property
    def num_kda_layers(self) -> int:
        return sum(1 for k in self.layer_schedule if k == "kda")

    @property
    def num_dsa_layers(self) -> int:
        return sum(1 for k in self.layer_schedule if k == "dsa")

    def estimate_bytes_for_sequence(self, seq_len: int) -> dict[str, int]:
        """Exact byte footprint for one sequence of length ``seq_len``."""
        if seq_len < 0:
            raise HybridCacheContractError("negative sequence length")
        kda_rec_per_layer = (
            self.kda_num_heads * self.kda_head_dim_k * self.kda_head_dim_v
            * self.kda_recurrent_dtype.itemsize
        )
        kda_conv_per_layer = (
            self.kda_num_heads * self.kda_conv_width * self.kda_head_dim_k
            * self.kda_conv_dtype.itemsize
        )
        kda_bytes = self.num_kda_layers * (kda_rec_per_layer + kda_conv_per_layer)

        pages = (seq_len + self.block_size - 1) // self.block_size
        slots = pages * self.block_size
        dsa_kv_per_layer = (
            slots * self.dsa_latent_dim
            * self.dsa_kv_dtype.itemsize
        )
        dsa_idx_k_per_layer = (
            slots * self.dsa_index_heads * self.dsa_index_head_dim
            * self.dsa_index_k_dtype.itemsize
        )
        dsa_idx_s_per_layer = (
            slots * self.dsa_index_heads
            * self.dsa_index_scale_dtype.itemsize
        )
        dsa_bytes = self.num_dsa_layers * (
            dsa_kv_per_layer + dsa_idx_k_per_layer + dsa_idx_s_per_layer
        )
        return {
            "kda_bytes": kda_bytes,
            "dsa_bytes": dsa_bytes,
            "total_bytes": kda_bytes + dsa_bytes,
            "pages_per_dsa_layer": pages,
        }


@dataclass
class SequenceCacheHandle:
    """Tracks one sequence's KDA slot ID and DSA physical page table."""

    seq_id: int
    kda_slot: int
    page_table: list[int] = field(default_factory=list)
    seq_len: int = 0

    def token_slots(self, start: int, length: int, block_size: int) -> list[int]:
        if start < 0 or length < 0:
            raise HybridCacheContractError("start and length must be non-negative")
        slots: list[int] = []
        for pos in range(start, start + length):
            page_idx = pos // block_size
            offset = pos % block_size
            if page_idx >= len(self.page_table):
                raise HybridCacheContractError(
                    f"Sequence {self.seq_id} needs page {page_idx}, only {len(self.page_table)} "
                    "pages allocated"
                )
            slots.append(self.page_table[page_idx] * block_size + offset)
        return slots


class K31HybridStateCache:
    """Allocated GPU/CPU hybrid state cache for Kimi-K3.1-Pro layers."""

    def __init__(
        self,
        config: K31HybridCacheConfig,
        *,
        device: torch.device | str = "cuda",
        require_cuda_kernels: bool = False,
    ) -> None:
        self.config = config
        self.device = torch.device(device)
        if require_cuda_kernels and self.device.type != "cuda":
            raise HybridCacheContractError("require_cuda_kernels needs a CUDA device")
        self.allow_fallback = not require_cuda_kernels

        self._kda_recurrent: dict[int, torch.Tensor] = {}
        self._kda_conv: dict[int, torch.Tensor] = {}
        self._dsa_kv: dict[int, torch.Tensor] = {}
        self._dsa_idx_k: dict[int, torch.Tensor] = {}
        self._dsa_idx_s: dict[int, torch.Tensor] = {}

        for layer_idx, kind in enumerate(config.layer_schedule):
            if kind == "kda":
                self._kda_recurrent[layer_idx] = torch.zeros(
                    (
                        config.max_kda_slots,
                        config.kda_num_heads,
                        config.kda_head_dim_k,
                        config.kda_head_dim_v,
                    ),
                    dtype=config.kda_recurrent_dtype,
                    device=self.device,
                )
                self._kda_conv[layer_idx] = torch.zeros(
                    (
                        config.max_kda_slots,
                        config.kda_num_heads,
                        config.kda_conv_width,
                        config.kda_head_dim_k,
                    ),
                    dtype=config.kda_conv_dtype,
                    device=self.device,
                )
            else:
                self._dsa_kv[layer_idx] = torch.zeros(
                    (config.max_dsa_pages, config.block_size, config.dsa_latent_dim),
                    dtype=config.dsa_kv_dtype,
                    device=self.device,
                )
                self._dsa_idx_k[layer_idx] = torch.zeros(
                    (
                        config.max_dsa_pages,
                        config.block_size,
                        config.dsa_index_heads,
                        config.dsa_index_head_dim,
                    ),
                    dtype=config.dsa_index_k_dtype,
                    device=self.device,
                )
                self._dsa_idx_s[layer_idx] = torch.zeros(
                    (config.max_dsa_pages, config.block_size, config.dsa_index_heads),
                    dtype=config.dsa_index_scale_dtype,
                    device=self.device,
                )

        self._free_kda_slots: list[int] = list(range(config.max_kda_slots - 1, -1, -1))
        self._free_dsa_pages: list[int] = list(range(config.max_dsa_pages - 1, -1, -1))
        self._handles: dict[int, SequenceCacheHandle] = {}
        self._next_seq_id = 0

    def _require_layer_kind(self, layer_idx: int, expected: str) -> None:
        if layer_idx < 0 or layer_idx >= self.config.num_layers:
            raise HybridCacheContractError(
                f"layer_idx={layer_idx} out of range [0, {self.config.num_layers})"
            )
        actual = self.config.layer_schedule[layer_idx]
        if actual != expected:
            raise HybridCacheContractError(
                f"Layer {layer_idx} is {actual!r}, cannot execute {expected!r} cache operation"
            )

    def allocate_sequence(
        self,
        *,
        initial_tokens: int = 0,
        explicit_kda_slot: int | None = None,
        explicit_pages: Sequence[int] | None = None,
    ) -> SequenceCacheHandle:
        """Allocate a KDA slot and required DSA physical pages for a new sequence."""
        if initial_tokens < 0:
            raise HybridCacheContractError("initial_tokens must be nonnegative")
        if not self._free_kda_slots:
            raise HybridCacheContractError("KDA slot pool exhausted")
        kda_slot = self._free_kda_slots[-1] if explicit_kda_slot is None else explicit_kda_slot
        if kda_slot not in self._free_kda_slots:
            raise HybridCacheContractError(f"Requested KDA slot {kda_slot} is unavailable")

        num_pages = (initial_tokens + self.config.block_size - 1) // self.config.block_size
        if num_pages > len(self._free_dsa_pages):
            raise HybridCacheContractError("DSA page pool exhausted")
        if explicit_pages is not None:
            pages = list(explicit_pages)
            if len(pages) != num_pages or len(set(pages)) != num_pages:
                raise HybridCacheContractError(f"Expected exactly {num_pages} distinct DSA pages")
            for page in pages:
                if page not in self._free_dsa_pages:
                    raise HybridCacheContractError(f"Requested DSA page {page} is unavailable")

        # Zero-initialize the newly claimed KDA slot across all KDA layers.
        slot_t = torch.tensor([kda_slot], dtype=torch.int64, device=self.device)
        z_rec = torch.zeros(
            (
                1,
                self.config.kda_num_heads,
                self.config.kda_head_dim_k,
                self.config.kda_head_dim_v,
            ),
            dtype=self.config.kda_recurrent_dtype,
            device=self.device,
        )
        z_conv = torch.zeros(
            (
                1,
                self.config.kda_num_heads,
                self.config.kda_conv_width,
                self.config.kda_head_dim_k,
            ),
            dtype=self.config.kda_conv_dtype,
            device=self.device,
        )
        for layer_idx in self._kda_recurrent:
            self.write_kda_state(layer_idx, z_rec, z_conv, slot_t)

        # Commit reservations only after validation and successful initialization.
        self._free_kda_slots.remove(kda_slot)
        if explicit_pages is None:
            pages = [self._free_dsa_pages.pop() for _ in range(num_pages)]
        else:
            for page in pages:
                self._free_dsa_pages.remove(page)
        handle = SequenceCacheHandle(
            seq_id=self._next_seq_id,
            kda_slot=kda_slot,
            page_table=pages,
            seq_len=0,
        )
        self._handles[handle.seq_id] = handle
        self._next_seq_id += 1
        return handle

    def ensure_capacity(self, handle: SequenceCacheHandle, total_tokens: int) -> None:
        """Grow the DSA physical page table so ``handle`` can store ``total_tokens``."""
        needed = (
            0
            if total_tokens <= 0
            else (total_tokens + self.config.block_size - 1) // self.config.block_size
        )
        if needed > len(handle.page_table) + len(self._free_dsa_pages):
            raise HybridCacheContractError("DSA page pool exhausted")
        while len(handle.page_table) < needed:
            handle.page_table.append(self._free_dsa_pages.pop())

    def fork_prefix_snapshot(
        self,
        src: SequenceCacheHandle,
        *,
        prefix_tokens: int,
        explicit_kda_slot: int | None = None,
        explicit_pages: Sequence[int] | None = None,
    ) -> SequenceCacheHandle:
        """Create an isolated cache-hit sequence initialized from ``src``'s prefix."""
        if prefix_tokens < 0 or prefix_tokens != src.seq_len:
            raise HybridCacheContractError(
                f"KDA state cannot rewind: prefix_tokens={prefix_tokens} must equal {src.seq_len}"
            )
        dst = self.allocate_sequence(
            initial_tokens=prefix_tokens,
            explicit_kda_slot=explicit_kda_slot,
            explicit_pages=explicit_pages,
        )
        src_slot = torch.tensor([src.kda_slot], dtype=torch.int64, device=self.device)
        dst_slot = torch.tensor([dst.kda_slot], dtype=torch.int64, device=self.device)
        for layer_idx in self._kda_recurrent:
            rec, conv = self.read_kda_state(layer_idx, src_slot)
            self.write_kda_state(layer_idx, rec, conv, dst_slot)

        if prefix_tokens > 0:
            src_tok_slots = torch.tensor(
                src.token_slots(0, prefix_tokens, self.config.block_size),
                dtype=torch.int64,
                device=self.device,
            )
            dst_tok_slots = torch.tensor(
                dst.token_slots(0, prefix_tokens, self.config.block_size),
                dtype=torch.int64,
                device=self.device,
            )
            for layer_idx in self._dsa_kv:
                kv, ik, isc = self.read_dsa_tokens(layer_idx, src_tok_slots)
                self.write_dsa_tokens(layer_idx, kv, ik, isc, dst_tok_slots)

        dst.seq_len = prefix_tokens
        return dst

    def free_sequence(self, handle: SequenceCacheHandle) -> None:
        if handle.seq_id not in self._handles:
            raise HybridCacheContractError(f"Sequence {handle.seq_id} is not active")
        # Both allocation and growth can reuse these pages, including unwritten lanes.
        if handle.page_table:
            pages = torch.tensor(handle.page_table, dtype=torch.int64, device=self.device)
            for pool in (self._dsa_kv, self._dsa_idx_k, self._dsa_idx_s):
                for storage in pool.values():
                    storage.index_fill_(0, pages, 0)
        del self._handles[handle.seq_id]
        self._free_kda_slots.append(handle.kda_slot)
        self._free_dsa_pages.extend(handle.page_table)
        handle.page_table.clear()

    def write_kda_state(
        self,
        layer_idx: int,
        recurrent: torch.Tensor,
        conv: torch.Tensor,
        slots: torch.Tensor,
    ) -> None:
        self._require_layer_kind(layer_idx, "kda")
        kda_state_scatter(
            recurrent,
            conv,
            self._kda_recurrent[layer_idx],
            self._kda_conv[layer_idx],
            slots,
            allow_fallback=self.allow_fallback,
        )

    def read_kda_state(
        self,
        layer_idx: int,
        slots: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._require_layer_kind(layer_idx, "kda")
        return kda_state_gather(
            self._kda_recurrent[layer_idx],
            self._kda_conv[layer_idx],
            slots,
            allow_fallback=self.allow_fallback,
        )

    def write_dsa_tokens(
        self,
        layer_idx: int,
        kv: torch.Tensor,
        idx_k: torch.Tensor,
        idx_s: torch.Tensor,
        slots: torch.Tensor,
    ) -> None:
        self._require_layer_kind(layer_idx, "dsa")
        dsa_cache_scatter(
            kv,
            idx_k,
            idx_s,
            self._dsa_kv[layer_idx],
            self._dsa_idx_k[layer_idx],
            self._dsa_idx_s[layer_idx],
            slots,
            allow_fallback=self.allow_fallback,
        )

    def read_dsa_tokens(
        self,
        layer_idx: int,
        slots: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._require_layer_kind(layer_idx, "dsa")
        return dsa_cache_gather(
            self._dsa_kv[layer_idx],
            self._dsa_idx_k[layer_idx],
            self._dsa_idx_s[layer_idx],
            slots,
            allow_fallback=self.allow_fallback,
        )


def kda_chunk_recurrence_exact(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    conv_weight: torch.Tensor,
    init_recurrent: torch.Tensor,
    init_conv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Token-serial FP32 KDA chunk update matching prefill, chunked prefill, and decode.

    Shapes:
      - ``q, k``: ``[B, T, H, Dk]`` (BF16/FP32)
      - ``v``: ``[B, T, H, Dv]`` (BF16/FP32)
      - ``decay, beta``: ``[B, T, H]`` (FP32)
      - ``conv_weight``: ``[H, W, Dk]`` (FP32)
      - ``init_recurrent``: ``[B, H, Dk, Dv]`` (FP32)
      - ``init_conv``: ``[B, H, W, Dk]`` (FP32)
    Returns ``(out_bf16 [B, T, H, Dv], final_recurrent, final_conv)``.
    """
    b, t_len, h, dk = q.shape
    dv = v.shape[-1]
    w_len = conv_weight.shape[1]

    state = init_recurrent.to(torch.float32).clone()
    conv_buf = init_conv.to(torch.float32).clone()
    out = torch.empty((b, t_len, h, dv), dtype=torch.bfloat16, device=q.device)

    cw = conv_weight.to(torch.float32).unsqueeze(0)  # [1, H, W, Dk]
    qf = q.to(torch.float32)
    kf = k.to(torch.float32)
    vf = v.to(torch.float32)
    df = decay.to(torch.float32)
    bf = beta.to(torch.float32)

    for step in range(t_len):
        k_t = kf[:, step]  # [B, H, Dk]
        # Shift short-conv sliding window left by 1 and insert current k_t.
        if w_len > 1:
            conv_buf = torch.cat([conv_buf[:, :, 1:, :], k_t.unsqueeze(2)], dim=2)
        else:
            conv_buf = k_t.unsqueeze(2)
        # Fixed ascending tap sum for bit-exact invariance across chunk splits.
        k_conv = torch.zeros_like(k_t)
        for tap in range(w_len):
            k_conv = k_conv + conv_buf[:, :, tap, :] * cw[:, :, tap, :]

        q_t = qf[:, step]  # [B, H, Dk]
        v_t = vf[:, step]  # [B, H, Dv]
        g_t = df[:, step].unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
        b_t = bf[:, step].unsqueeze(-1)  # [B, H, 1]

        # Delta-rule state update in strict FP32 token-serial order.
        state = state * g_t
        pred = (k_conv.unsqueeze(-1) * state).sum(dim=2)  # [B, H, Dv]
        delta = (v_t - pred) * b_t  # [B, H, Dv]
        state = state + k_conv.unsqueeze(-1) * delta.unsqueeze(2)
        y_t = (q_t.unsqueeze(-1) * state).sum(dim=2)  # [B, H, Dv]
        out[:, step] = y_t.to(torch.bfloat16)

    return out, state, conv_buf


def dsa_cached_sparse_step_exact(
    q_idx: torch.Tensor,
    q_latent: torch.Tensor,
    history_kv: torch.Tensor,
    history_idx_k: torch.Tensor,
    history_idx_s: torch.Tensor,
    *,
    top_k: int,
    causal_lengths: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic Gated DSA sparse retrieval over gathered paged cache entries.

    Args:
      - ``q_idx``: ``[T_q, H_idx, D_idx]`` FP32/BF16 indexer queries
      - ``q_latent``: ``[T_q, D_kv]`` BF16 latent queries
      - ``history_kv``: ``[T_hist, D_kv]`` BF16 gathered latent KV
      - ``history_idx_k``: ``[T_hist, H_idx, D_idx]`` uint8 E4M3FN payload
      - ``history_idx_s``: ``[T_hist, H_idx]`` FP32 indexer scales
      - ``top_k``: number of sparse keys selected per query token
      - ``causal_lengths``: valid prefix length ``L_i`` for each query token ``i``

    Returns ``(out_bf16 [T_q, D_kv], selected_indices [T_q, top_k] int32)``.
    """
    if top_k <= 0:
        raise HybridCacheContractError("top_k must be positive")
    tq = int(q_idx.shape[0])
    t_hist, d_kv = int(history_kv.shape[0]), int(history_kv.shape[1])
    device = q_idx.device

    # Decode raw uint8 FP8 payload deterministically into FP32 key representation.
    if history_idx_k.dtype != torch.uint8:
        raise HybridCacheContractError("expected raw uint8 E4M3FN payload")
    k_signed = history_idx_k.view(torch.float8_e4m3fn).float()
    k_scaled = k_signed * history_idx_s.to(torch.float32).unsqueeze(-1)  # [T_hist, H_idx, D_idx]
    qf = q_idx.to(torch.float32)
    ql = q_latent.to(torch.float32)
    hkv = history_kv.to(torch.float32)

    out = torch.empty((tq, d_kv), dtype=torch.bfloat16, device=device)
    sel_ids = torch.full((tq, top_k), -1, dtype=torch.int32, device=device)
    inv_sqrt_d = 1.0 / (d_kv**0.5)

    for i in range(tq):
        valid_len = int(causal_lengths[i])
        if valid_len <= 0 or valid_len > t_hist:
            raise HybridCacheContractError(
                f"Invalid causal_length={valid_len} for history length {t_hist}"
            )
        # Deterministic per-key indexer score: sum over heads of ReLU(q_idx . k_scaled).
        dots = (qf[i].unsqueeze(0) * k_scaled[:valid_len]).sum(dim=-1)  # [valid_len, H_idx]
        scores = torch.relu(dots).sum(dim=-1)  # [valid_len]

        k_eff = min(top_k, valid_len)
        # Canonical tie-breaking: score descending, then key index ascending.
        key_idx = torch.arange(valid_len, device=device, dtype=torch.int64)
        # Stable sort by index ascending first, then by score descending.
        order = torch.argsort(scores, descending=True, stable=True)
        chosen = key_idx[order[:k_eff]]
        sel_ids[i, :k_eff] = chosen.to(torch.int32)

        # Fixed-order sparse latent attention over chosen keys.
        kv_sel = hkv[chosen]  # [k_eff, D_kv]
        attn_logits = (kv_sel * ql[i].unsqueeze(0)).sum(dim=-1) * inv_sqrt_d
        m = attn_logits.max()
        w = torch.exp(attn_logits - m)
        w = w / w.sum()
        # Accumulate in canonical chosen order 0..k_eff-1.
        acc = torch.zeros((d_kv,), dtype=torch.float32, device=device)
        for j in range(k_eff):
            acc = acc + w[j] * kv_sel[j]
        out[i] = acc.to(torch.bfloat16)

    return out, sel_ids
