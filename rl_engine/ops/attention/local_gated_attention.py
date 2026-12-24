# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Muse Glimmer F3. Q and K already include the F2 local rotary transform."""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.contracts.operators.gated_attention import (
    CHUNK_KV,
    LOCAL_WINDOW,
    MAX_CONTEXT,
    PAGE_SIZE,
)
from rl_engine.ops.attention import gated_attention as core


def _check_layer(layer_kind: str) -> None:
    if layer_kind != "sliding_attention":
        raise ValueError("local gated attention serves sliding_attention layers only")


def local_gated_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gate: Tensor,
    cu_seqlens: Tensor,
    max_seqlen: int,
    *,
    backend: str,
    layer_kind: str = "sliding_attention",
    layout=None,
) -> Tensor:
    """Packed causal attention over self and up to 2047 preceding tokens."""
    if backend == core.REFERENCE:
        _check_layer(layer_kind)
        return core._reference().packed_forward(
            q, k, v, gate, cu_seqlens, max_seqlen, local=True, layout=layout
        )
    core._check_packed_tp(
        q, k, v, gate, cu_seqlens, max_seqlen, backend, layout, local=True, layer_kind=layer_kind
    )
    return core._GlobalGatedAttention.apply(
        q, k, v, gate, cu_seqlens, int(max_seqlen), backend, True, layout
    )


def local_gated_attention_paged(
    q: Tensor,
    gate: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    *,
    cu_seqlens_q: Tensor | None = None,
    block_table: Tensor | None = None,
    seq_lens: Tensor | None = None,
    max_seqlen_q: int | None = None,
    backend: str,
    layout=None,
    schedule: str = "auto",
    kv_origin: Tensor | None = None,
    layer_kind: str = "sliding_attention",
    metadata: core._PagedStep | None = None,
) -> Tensor:
    """Query paged KV with absolute, post-append ``seq_lens``.

    ``kv_origin`` is the absolute position of each row's logical page zero
    (contiguous int32 [B], default zero). Advance it in 512-token chunks
    only, retaining all keys needed by the earliest new query. When using
    ``metadata``, supply the origin to ``paged_attention_step`` instead.
    """
    _check_layer(layer_kind)
    if backend == core.REFERENCE:
        core._check_inference(q, gate, k_cache, v_cache)
        return core._reference().paged_forward(
            q,
            gate,
            k_cache,
            v_cache,
            local=True,
            metadata=metadata,
            layout=layout,
            cu_seqlens_q=cu_seqlens_q,
            block_table=block_table,
            seq_lens=seq_lens,
            max_seqlen_q=max_seqlen_q,
            kv_origin=kv_origin,
        )
    core._check_backend(backend)
    core._check_inference(q, gate, k_cache, v_cache)
    inputs = core._validate_paged(
        q,
        gate,
        k_cache,
        v_cache,
        cu_seqlens_q,
        block_table,
        seq_lens,
        max_seqlen_q,
        backend,
        kv_origin=kv_origin,
        metadata=metadata,
        local=True,
        layout=layout,
    )
    return core._dispatch_forward(
        q,
        k_cache,
        v_cache,
        gate,
        cu_seqlens_q=inputs.cu,
        seqlen_k=inputs.lengths,
        max_seqlen_q=inputs.max_q,
        kv_start=None,
        block_table=inputs.table,
        schedule=schedule,
        save_aux=False,
        backend=backend,
        max_seqlen_k=inputs.max_kv,
        local=True,
    ).y


class LocalKVCache:
    """One sequence's circular KV storage for prefill and single-token decode.

    The persistent state holds at most 2047 usable past tokens. The remaining
    slots stage the current chunk before attention. External paged allocators
    can instead call local_gated_attention_paged directly.
    """

    def __init__(self, *, device: torch.device, backend: str, max_append: int = 1, layout=None):
        self.layout = layout
        _, hk = core._heads(layout)
        core._check_backend(backend)
        if not 1 <= max_append <= MAX_CONTEXT:
            raise ValueError("invalid max_append")
        self.backend = backend
        self.max_append = max_append
        self.length = 0
        pages = (LOCAL_WINDOW - 1 + max_append + PAGE_SIZE - 1) // PAGE_SIZE
        self._shape = (pages, PAGE_SIZE, hk, 128)
        self.k = torch.zeros(self._shape, dtype=torch.bfloat16, device=device)
        core._check_device(self.k)
        self.v = torch.zeros_like(self.k)
        self._single = torch.arange(2, dtype=torch.int32, device=device)
        # A rebased view may include a masked prefix of up to CHUNK_KV - 1 keys.
        self._pages = (
            torch.arange(2 * pages + CHUNK_KV // PAGE_SIZE, dtype=torch.int32, device=device)
            % pages
        )

    @property
    def retained(self) -> int:
        return min(self.length, LOCAL_WINDOW - 1)

    def append(self, q: Tensor, k: Tensor, v: Tensor, gate: Tensor) -> Tensor:
        core._check_inference(q, k, v, gate, self.k, self.v)
        core._check_backend(self.backend)
        n = q.size(0)
        if not 1 <= n <= self.max_append or self.length + n > MAX_CONTEXT:
            raise ValueError("append exceeds cache chunk or context limit")
        device = self._single.device
        core._check_bf16("k_cache", self.k, self._shape, device)
        core._check_bf16("v_cache", self.v, self._shape, device)
        if core._overlap(self.k, self.v) or any(
            core._overlap(dst, src) for dst in (self.k, self.v) for src in (k, v)
        ):
            raise ValueError("KV cache destinations must not overlap each other or the inputs")
        core._validate_qkvg(q, k, v, gate, self.layout)
        if q.device != device:
            raise ValueError("inputs must be on the cache device")
        cu = self._single if n == 1 else self._single * n
        if self.backend == "cuda":
            if q.data_ptr() % 4 or gate.data_ptr() % 4:
                raise ValueError("q and gate must be 4-byte aligned")
            # CUDA reads the ring via 16-byte loads. Reject before either copy.
            if self.k.data_ptr() % 16 or self.v.data_ptr() % 16:
                raise ValueError("CUDA K/V cache must be 16-byte aligned")
        if any(core._overlap(dst, src) for dst in (self.k, self.v) for src in (q, gate)):
            raise ValueError("q and gate must not overlap the cache")
        pages = self.k.shape[0]
        end = self.length + n
        # Rebase at a chunk boundary to preserve the forward reduction order.
        origin = (self.length - self.retained) // CHUNK_KV * CHUNK_KV
        core._check_local_origin(origin, end, n)
        # Consecutive logical slots occupy at most two disjoint physical runs.
        # Prove bounds on the host instead of sorting and reading device slots.
        capacity = pages * PAGE_SIZE
        if self.length < 0 or n + self.retained > capacity:
            raise ValueError("invalid cache extent")
        start = self.length % capacity
        first = min(n, capacity - start)
        start_page = (origin // PAGE_SIZE) % pages
        width = (end - origin + PAGE_SIZE - 1) // PAGE_SIZE
        table = self._pages[start_page : start_page + width][None, :]
        lens = torch.full((1,), end - origin, dtype=torch.int32, device=device)
        for cache, source in ((self.k, k), (self.v, v)):
            flat = cache.flatten(0, 1)
            flat[start : start + first].copy_(source[:first])
            if first < n:
                flat[: n - first].copy_(source[first:])
        # The ring constructs its own offsets and page IDs. Their host values
        # are already known, so dispatch without copying them back from device.
        y = core._dispatch_forward(
            q,
            self.k,
            self.v,
            gate,
            cu_seqlens_q=cu,
            seqlen_k=lens,
            max_seqlen_q=n,
            kv_start=None,
            block_table=table,
            schedule="auto",
            save_aux=False,
            backend=self.backend,
            max_seqlen_k=end - origin,
            local=True,
        ).y
        self.length = end
        return y
