# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""FP32 CPU spec of the strict D256 paged attention forward (RFC #954 row 14).

This follows the operation order of the CUDA kernel in plain PyTorch, one query token at a
time. Its bits can differ from a GPU by the exponential's last place. Backward accuracy is
checked against FP64 autograd of softmax attention, not against this file.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

_KEY_BLOCK = 64
_SCALE = 0.0625


def d256_paged_attention_reference(
    q: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    page_table: torch.Tensor,
    query_lens: Sequence[int],
    seq_lens: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 ``(out [T, Hq, 256], lse [T, Hq])`` on the CPU."""
    q = q.detach().float().cpu()
    k_pages, v_pages = k_pages.detach().float().cpu(), v_pages.detach().float().cpu()
    page_table = page_table.cpu()
    heads, kv_heads, page_size = q.size(1), k_pages.size(1), k_pages.size(2)
    group = heads // kv_heads
    out = torch.zeros_like(q)
    lse = torch.zeros(q.size(0), heads)
    token = 0
    for request, (queries, length) in enumerate(zip(query_lens, seq_lens)):
        position = torch.arange(length)
        pages = page_table[request, position // page_size].long()
        keys = k_pages[pages, :, position % page_size]  # [length, Hkv, 256]
        values = v_pages[pages, :, position % page_size]
        for pos in range(length - queries, length):
            for kv_head in range(kv_heads):
                rows = slice(kv_head * group, (kv_head + 1) * group)
                out[token, rows], lse[token, rows] = _one_row_group(
                    q[token, rows], keys[: pos + 1, kv_head], values[: pos + 1, kv_head]
                )
            token += 1
    return out, lse


def _one_row_group(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    """``q`` [heads, 256] against the ``[n, 256]`` keys of one KV head."""
    # BF16 products are exact in FP32, so add-after-multiply equals the kernel's FMA.
    scores = torch.zeros(q.size(0), k.size(0))
    for d in range(q.size(1)):
        scores += q[:, d : d + 1] * k[None, :, d]
    scores *= _SCALE

    m = torch.full((q.size(0),), float("-inf"))
    z = torch.zeros(q.size(0))
    acc = torch.zeros_like(q)
    for lo in range(0, k.size(0), _KEY_BLOCK):
        block = scores[:, lo : lo + _KEY_BLOCK]
        m_new = torch.maximum(m, block.amax(dim=1))
        alpha = torch.exp(m - m_new)
        m = m_new
        e = torch.exp(block - m[:, None])
        z = z * alpha
        acc = acc * alpha[:, None]
        for j in range(block.size(1)):
            z = z + e[:, j]
            # FP32 e times BF16 v is exact in FP64, which stands in for the FMA.
            acc = (e[:, j : j + 1].double() * v[lo + j].double() + acc.double()).float()
    return acc / z[:, None], m + torch.log(z)


__all__ = ["d256_paged_attention_reference"]
