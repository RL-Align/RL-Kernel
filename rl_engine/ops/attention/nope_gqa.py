# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict Nemotron-3-Nano attention on projected Q/K/V, without RoPE."""

from dataclasses import replace
from functools import lru_cache
from itertools import chain

import torch

from rl_engine.backends.cuda.attention.deterministic_attn import DeterministicAttentionCoreResult
from rl_engine.backends.cuda.attention.nope_gqa import DEFAULT, NoPEGQACudaOp, validate_inputs


@lru_cache(maxsize=2)
def _operator(backend: str) -> NoPEGQACudaOp:
    return NoPEGQACudaOp(backend=backend)


def nope_gqa_attention(
    q, k, v, *, contract=DEFAULT, backend="fa4", position_ids=None, rope_theta=None
) -> DeterministicAttentionCoreResult:
    """Use [B, H, S, 128]. Queries align with the final Sq keys in each row.

    Position IDs and theta are inert model metadata. Causality is determined by
    logical cache order. Only the BF16 output is differentiable.
    """
    del position_ids, rope_theta
    if not q.is_cuda:
        raise ValueError("NoPE requires CUDA")
    return _operator(backend)(q, k, v, contract=contract)


def nope_gqa_attention_packed(q, k, v, offsets, *, contract=DEFAULT, backend="fa4"):
    """Run independent [T,H,D] sequences. Offsets are host integers."""
    if q.ndim != 3 or k.ndim != 3 or k.shape != v.shape or k.size(0) != q.size(0):
        raise ValueError("expected packed Q/K/V with matching token counts")
    offsets = tuple(offsets)
    if (
        len(offsets) < 2
        or any(type(n) is not int for n in offsets)
        or offsets[0] != 0
        or offsets[-1] != q.size(0)
        or any(a >= b for a, b in zip(offsets[:-1], offsets[1:], strict=True))
    ):
        raise ValueError("packed offsets must partition all tokens into nonempty sequences")
    results = []
    # Concatenate disjoint gradients in backward. Independent slices would
    # add a full packed zero buffer per request, changing signed zeros.
    sizes = [b - a for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
    for parts in zip(*(x.split(sizes) for x in (q, k, v)), strict=True):
        tensors = [x.transpose(0, 1).unsqueeze(0) for x in parts]
        results.append(nope_gqa_attention(*tensors, contract=contract, backend=backend))
    return DeterministicAttentionCoreResult(
        out=torch.cat([x.out[0].transpose(0, 1) for x in results]),
        lse=torch.cat([x.lse[0].transpose(0, 1) for x in results]),
        provenance={**results[0].provenance, "packed_sequences": len(results)},
    )


class NoPEKVCache:
    """Own either a dense prefix or an exclusive page map per batch row.

    Rows advance together. Split heterogeneous streams into equal-cursor
    groups. An immutable host page table is validated once on allocation.
    """

    def __init__(
        self,
        batch,
        capacity,
        *,
        device,
        contract=DEFAULT,
        backend="fa4",
        page_size=None,
        block_table=None,
    ):
        if any(type(n) is not int or n <= 0 for n in (batch, capacity)):
            raise ValueError("batch and capacity must be positive integers")
        self.batch = batch
        self.capacity = capacity
        self._contract = contract
        self._backend = backend
        self._length = 0
        self._slots = None
        self._decode_pages = None
        self._layout = "contiguous"
        h = contract.kv_heads
        if page_size is None:
            if block_table is not None:
                raise ValueError("block_table requires a page size")
            shape = (batch, capacity, h, 128)
        else:
            if type(page_size) is not int or page_size <= 0:
                raise ValueError("page_size must be a positive integer")
            width = (capacity + page_size - 1) // page_size
            pages = batch * width
            if block_table is None:
                table = torch.arange(pages).view(batch, width)
            else:
                rows = tuple(tuple(row) for row in block_table)
                if len(rows) != batch or any(len(row) != width for row in rows):
                    raise ValueError("block_table must cover capacity for every request")
                ids = list(chain.from_iterable(rows))
                if any(type(p) is not int for p in ids) or sorted(ids) != list(range(pages)):
                    raise ValueError("page IDs must be unique and in range")
                table = torch.tensor(rows, dtype=torch.long)
            slots = table[:, :, None] * page_size + torch.arange(page_size)
            self._slots = slots.view(batch, -1)[:, :capacity].to(device)
            shape = (pages, page_size, h, 128)
            self._layout = "paged_gather"
            # Direct SM90 reads are qualified for these sub-tile page sizes.
            # With a 128-token page, unwritten V lanes can enter the TMA
            # load and poison the result even when their probability is zero.
            if backend == "fa4" and page_size in (16, 32, 64):
                self._decode_pages = table.to(device=device, dtype=torch.int32)
        if torch.device(device).type != "cuda" or torch.version.hip is not None:
            raise ValueError("NoPE cache requires an NVIDIA CUDA device")
        if backend not in ("fa4", "materialized"):
            raise ValueError("NoPE backend must be 'fa4' or 'materialized'")
        self._k = torch.empty(shape, device=device, dtype=torch.bfloat16)
        self._v = torch.empty_like(self._k)

    @property
    def length(self) -> int:
        return self._length

    def reset(self) -> None:
        """Discard every prefix. A later read can only see newly written tokens."""
        self._length = 0

    def _write(self, store, x, end):
        x = x.transpose(1, 2)
        if self._slots is None:
            store[:, self._length : end].copy_(x)
            return
        flat = store.flatten(0, 1)
        write = self._slots[:, self._length : end].reshape(-1)
        flat.index_copy_(0, write, x.flatten(0, 1))

    def _read(self, store, end):
        if self._slots is None:
            return store[:, :end].transpose(1, 2)
        prefix = store.flatten(0, 1).index_select(0, self._slots[:, :end].reshape(-1))
        return prefix.unflatten(0, (self.batch, end)).transpose(1, 2)

    def append(self, q, k, v):
        """Append one or more complete time steps and score just the new queries."""
        validate_inputs(self._contract, q, k, v)
        end = self.length + q.size(2)
        if q.size(2) != k.size(2) or q.size(0) != self.batch or end > self.capacity:
            raise ValueError("cache append needs matching steps, batch and available capacity")
        if q.device != self._k.device:
            raise ValueError("cache and input device mismatch")
        if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v)):
            raise ValueError("mutable KV cache is inference-only")
        op = _operator(self._backend)
        self._write(self._k, k, end)
        self._write(self._v, v, end)
        if self._decode_pages is not None and q.size(2) == 1:
            result = op.paged_decode(
                q, self._k, self._v, self._decode_pages, end, contract=self._contract
            )
        else:
            result = op(
                q, self._read(self._k, end), self._read(self._v, end), contract=self._contract
            )
            result = replace(
                result, provenance={**result.provenance, "kv_cache_layout": self._layout}
            )
        self._length = end
        return result


def nope_gqa_attention_prefill(q, k, v, *, cache: NoPEKVCache):
    return cache.append(q, k, v)


def nope_gqa_attention_decode(q, k, v, *, cache: NoPEKVCache):
    if q.ndim != 4 or q.size(2) != 1:
        raise ValueError("decode requires exactly one new token per request")
    return cache.append(q, k, v)
