# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Operator surface shared by the CUDA and Triton D256 strict attention cores.

Tensors are token-major, as a paged-KV engine holds them:

* ``q``: ``[T, Hq, 256]`` query tokens of all requests, packed request by request.
* ``k_pages`` / ``v_pages``: ``[P, Hkv, S, 256]`` with ``Hq == 6 * Hkv``; ``S`` is the page size.
* :class:`PagedKVLayout`: which pages hold each request's keys, how many keys it has and how
  many of its trailing positions are queries in this call.

Full prefill and training use ``query_len == seq_len``, a prefill chunk or decode step uses
fewer. Each output row depends only on its own q row and its request's keys up to its
position, so the calls share one arithmetic (RFC #954 row 14).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from rl_engine.contracts.operators.attention import STRICT_ATTENTION_D256_CORE_ID

HEAD_DIM = 256
GQA_GROUP = 6
KEY_BLOCK = 64


@dataclass(frozen=True)
class PagedKVLayout:
    """Key addressing for one call. Key ``l`` of request ``r`` is slot ``l % S`` of page
    ``page_table[r, l // S]``; entries past ``ceil(seq_lens[r] / S)`` are never read.
    A call copies the table, so remapping it afterwards does not change that call's backward."""

    page_table: torch.Tensor  # int32 [R, max_pages], on the query device
    query_lens: tuple[int, ...]
    seq_lens: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "query_lens", tuple(int(n) for n in self.query_lens))
        object.__setattr__(self, "seq_lens", tuple(int(n) for n in self.seq_lens))
        if self.page_table.dtype != torch.int32 or self.page_table.dim() != 2:
            raise ValueError("page_table must be an int32 [requests, max_pages] tensor")
        requests = self.page_table.size(0)
        if len(self.query_lens) != requests or len(self.seq_lens) != requests:
            raise ValueError("query_lens and seq_lens need one entry per page_table row")
        if any(not 0 <= q <= s for q, s in zip(self.query_lens, self.seq_lens)):
            raise ValueError("each request needs 0 <= query_len <= seq_len")

    @classmethod
    def packed(
        cls,
        seq_lens: Sequence[int],
        query_lens: Sequence[int] | None = None,
        *,
        device: torch.device | str,
    ) -> PagedKVLayout:
        """Layout for keys packed request by request in ``[tokens, Hkv, 256]``.

        Pass the key tensors as ``k.unsqueeze(2)`` (every token is a page of one slot).
        """
        lengths = torch.tensor(list(seq_lens), dtype=torch.int64)
        width = max(int(lengths.max()) if lengths.numel() else 0, 1)
        starts = torch.cumsum(lengths, 0) - lengths
        table = starts[:, None] + torch.arange(width)
        table = torch.where(torch.arange(width) < lengths[:, None], table, -1)
        return cls(
            table.to(device=device, dtype=torch.int32),
            tuple(seq_lens if query_lens is None else query_lens),
            tuple(seq_lens),
        )

    def used_pages(self, page_size: int) -> torch.Tensor:
        """Referenced page ids, request by request (device tensor)."""
        pages = torch.tensor(
            [(n + page_size - 1) // page_size for n in self.seq_lens],
            device=self.page_table.device,
        )
        if pages.numel() and int(pages.max()) > self.page_table.size(1):
            raise ValueError("page_table has too few columns for seq_lens")
        columns = torch.arange(self.page_table.size(1), device=self.page_table.device)
        return self.page_table[columns < pages[:, None]]


@dataclass(frozen=True)
class LaunchMetadata:
    """Per-token and per-request int32 tensors the kernels read."""

    page_table: torch.Tensor
    token_req: torch.Tensor  # [T]
    token_pos: torch.Tensor  # [T]
    query_start: torch.Tensor  # [R + 1]
    seq_lens: torch.Tensor  # [R]
    layout: PagedKVLayout
    page_size: int

    def jobs(self, keys_per_job: int) -> torch.Tensor:
        """``[J, 2]`` = (request, first key) for the key-side backward kernel."""
        pairs = [
            (request, start)
            for request, (queries, keys) in enumerate(
                zip(self.layout.query_lens, self.layout.seq_lens)
            )
            if queries
            for start in range(0, keys, keys_per_job)
        ]
        return torch.tensor(pairs, dtype=torch.int32, device=self.token_req.device).reshape(-1, 2)


def validate_inputs(
    q: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    layout: PagedKVLayout,
) -> LaunchMetadata:
    """Fail closed on any shape, dtype or layout outside the strict profile."""
    if not isinstance(layout, PagedKVLayout):
        raise TypeError("layout must be a PagedKVLayout")
    if q.dim() != 3 or q.size(2) != HEAD_DIM:
        raise ValueError(f"q must be [tokens, Hq, {HEAD_DIM}], got {tuple(q.shape)}")
    if k_pages.dim() != 4 or k_pages.shape != v_pages.shape or k_pages.size(3) != HEAD_DIM:
        raise ValueError(
            f"k_pages and v_pages must both be [pages, Hkv, page_size, {HEAD_DIM}], "
            f"got {tuple(k_pages.shape)} and {tuple(v_pages.shape)}"
        )
    if q.size(1) != GQA_GROUP * k_pages.size(1) or k_pages.size(1) < 1:
        raise ValueError(
            f"strict D256 attention needs Hq == {GQA_GROUP} * Hkv, "
            f"got Hq={q.size(1)}, Hkv={k_pages.size(1)}"
        )
    if any(t.dtype != torch.bfloat16 for t in (q, k_pages, v_pages)):
        raise ValueError("strict D256 attention is BF16 only")
    if not q.is_cuda or any(t.device != q.device for t in (k_pages, v_pages, layout.page_table)):
        raise ValueError("q, k_pages, v_pages and page_table must be on one GPU")
    # The backward reads the table again; the caller may remap its own one before that.
    table = layout.page_table.clone(memory_format=torch.contiguous_format)
    layout = replace(layout, page_table=table)
    if sum(layout.query_lens) != q.size(0):
        raise ValueError(f"query_lens sum to {sum(layout.query_lens)}, q has {q.size(0)} tokens")

    page_size = k_pages.size(2)
    used = layout.used_pages(page_size)
    if used.numel():
        low, high = torch.aminmax(used)
        if int(low) < 0 or int(high) >= k_pages.size(0):
            raise ValueError("page_table references a page outside k_pages")

    device = q.device
    requests = len(layout.seq_lens)
    query_lens = torch.tensor(layout.query_lens, dtype=torch.int64)
    seq_lens = torch.tensor(layout.seq_lens, dtype=torch.int64)
    query_start = torch.zeros(requests + 1, dtype=torch.int64)
    torch.cumsum(query_lens, 0, out=query_start[1:])
    token_req = torch.repeat_interleave(torch.arange(requests), query_lens)
    token_pos = (
        torch.arange(q.size(0)) - query_start[token_req] + (seq_lens - query_lens)[token_req]
    )

    def on_device(t: torch.Tensor) -> torch.Tensor:
        return t.to(dtype=torch.int32).to(device)

    return LaunchMetadata(
        table,
        on_device(token_req),
        on_device(token_pos),
        on_device(query_start),
        on_device(seq_lens),
        layout,
        page_size,
    )


class _D256AttentionFn(Function):
    @staticmethod
    def forward(ctx, q, k_pages, v_pages, op, meta, output_fp32):
        q = q.contiguous()
        out, state = op._forward_impl(q, k_pages, v_pages, meta, output_fp32)
        ctx.save_for_backward(q, k_pages, v_pages, state)
        ctx.op = op
        ctx.meta = meta
        lse = state[..., 0] + torch.log(state[..., 1])
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out, _grad_lse):
        q, k_pages, v_pages, state = ctx.saved_tensors
        used = ctx.meta.layout.used_pages(ctx.meta.page_size)
        if used.unique().numel() != used.numel():
            raise ValueError("backward needs disjoint KV pages; shared pages are not supported")
        dq, dk, dv = ctx.op._backward_impl(
            grad_out.to(q.dtype).contiguous(), q, k_pages, v_pages, ctx.meta, state
        )
        return dq, dk, dv, None, None, None


class DeterministicAttentionD256Base:
    """Strict causal D256 attention over paged KV. Split-KV does not exist here."""

    core_id = STRICT_ATTENTION_D256_CORE_ID
    backend_id = ""

    def __call__(
        self,
        q: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        layout: PagedKVLayout,
    ) -> torch.Tensor:
        return self.forward(q, k_pages, v_pages, layout)

    def forward(
        self,
        q: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        layout: PagedKVLayout,
    ) -> torch.Tensor:
        """``[T, Hq, 256]`` BF16. Differentiable in q, k_pages and v_pages."""
        return self.forward_with_lse(q, k_pages, v_pages, layout)[0]

    def forward_with_lse(
        self,
        q: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        layout: PagedKVLayout,
        *,
        output_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(out, lse)``; ``lse`` is FP32 ``[T, Hq]``. ``output_fp32`` returns the
        output before its BF16 rounding (accuracy checks)."""
        meta = validate_inputs(q, k_pages, v_pages, layout)
        return _D256AttentionFn.apply(q, k_pages, v_pages, self, meta, output_fp32)

    def forward_padded(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Training view: ``q`` ``[B, Hq, S, 256]``, ``k``/``v`` ``[B, Hkv, S, 256]``.

        ``key_padding_mask`` ``[B, S]`` (True = real token) may pad on either side. Padded
        positions are left out of the layout, so they never enter a sum; their rows are zero.
        """
        if q.dim() != 4 or k.dim() != 4 or k.shape != v.shape:
            raise ValueError("forward_padded needs q [B, Hq, S, D] and k/v [B, Hkv, S, D]")
        batch, heads, length, dim = q.shape
        if (k.size(0), k.size(2), k.size(3)) != (batch, length, dim):
            raise ValueError("forward_padded needs q, k and v with the same batch and length")
        if key_padding_mask is None:
            mask = torch.ones(batch, length, dtype=torch.bool, device=q.device)
        else:
            mask = key_padding_mask
            if mask.dtype != torch.bool or mask.shape != (batch, length):
                raise ValueError(f"key_padding_mask must be bool [{batch}, {length}]")
        valid = mask.reshape(-1).nonzero().squeeze(1)
        lengths = mask.sum(1).tolist()
        width = max(max(lengths, default=0), 1)
        table = torch.full((batch, width), -1, dtype=torch.int32, device=q.device)
        table[torch.arange(width, device=q.device) < mask.sum(1, keepdim=True)] = valid.to(
            torch.int32
        )
        layout = PagedKVLayout(table, tuple(lengths), tuple(lengths))

        tokens = q.transpose(1, 2).reshape(batch * length, heads, dim)
        kv_shape = (batch * length, k.size(1), 1, dim)
        out = self.forward(
            tokens.index_select(0, valid),
            k.transpose(1, 2).reshape(kv_shape),
            v.transpose(1, 2).reshape(kv_shape),
            layout,
        )
        full = torch.zeros_like(tokens).index_copy(0, valid, out)
        return full.reshape(batch, length, heads, dim).transpose(1, 2)

    def _forward_impl(self, q, k_pages, v_pages, meta: LaunchMetadata, output_fp32: bool):
        raise NotImplementedError

    def _backward_impl(self, grad_out, q, k_pages, v_pages, meta: LaunchMetadata, state):
        raise NotImplementedError


__all__ = [
    "GQA_GROUP",
    "HEAD_DIM",
    "KEY_BLOCK",
    "DeterministicAttentionD256Base",
    "LaunchMetadata",
    "PagedKVLayout",
    "validate_inputs",
]
