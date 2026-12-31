# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from benchmarks.operators.attention.benchmark_qsa_sparse_attention import (
    _eager_indices,
    eager_attention,
)


@pytest.mark.unit
def test_padding_distributes_gather_indices_within_each_request():
    n = 64
    pos = torch.arange(n, dtype=torch.int32).repeat(2)
    starts = torch.arange(2, dtype=torch.int32).repeat_interleave(n) * n
    cols = torch.arange(512, dtype=torch.int32)
    blocks = torch.where(cols < ((pos + 1) // 4)[:, None], cols, -1)
    index, valid = _eager_indices(blocks, pos, starts, n)
    tokens = torch.arange(n)
    assert torch.equal(valid, tokens <= pos[:, None])
    assert torch.equal(index, starts[:, None] + tokens)
    assert torch.bincount(index.flatten()).max() == n


@pytest.mark.unit
def test_eager_gather_preserves_partial_block_and_gradients():
    gen = torch.Generator().manual_seed(24)
    inputs = [
        torch.randn(n, h, 256, generator=gen).bfloat16().requires_grad_()
        for n, h in [(1, 16), (8, 2), (8, 2), (1, 16)]
    ]
    q, k, v, gate = inputs
    blocks = torch.full((1, 512), -1, dtype=torch.int32)
    blocks[0, 0] = 0
    pos = torch.tensor([4], dtype=torch.int32)
    out, lse = eager_attention(*inputs, blocks, pos, torch.zeros_like(pos), 8)
    scores = torch.einsum("qhd,khd->qhk", q.float(), k[:5].float().repeat_interleave(8, 1)) / 16
    raw = torch.einsum("qhk,khd->qhd", scores.softmax(-1), v[:5].float().repeat_interleave(8, 1))
    expected = (raw.bfloat16().float() * gate.float().sigmoid()).bfloat16()
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(lse, scores.logsumexp(-1))
    dout = torch.randn(out.shape, generator=gen).bfloat16()
    actual = torch.autograd.grad(out, inputs, dout)
    reference = torch.autograd.grad(expected, inputs, dout)
    for a, b in zip(actual, reference, strict=True):
        torch.testing.assert_close(a, b)
    for grad in actual[1:3]:
        assert grad[5:].count_nonzero() == 0
