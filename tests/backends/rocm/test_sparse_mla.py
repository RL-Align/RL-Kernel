# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1 sparse attention on gfx950 against FP64, with a backward in two passes.

``tests/ops/attention_dsv4/test_sparse_core.py`` runs on gfx950 too: batch invariance and decode
equal to prefill.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.kernels.ops.cuda.attention.dsa_backward import sparse_attention_backward
from rl_engine.kernels.ops.cuda.attention.dsv4_attention import sparse_attention
from rl_engine.kernels.ops.cuda.attention.flashmla import flashmla_available

pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not flashmla_available(), reason="gfx950 required"
)

H, D, WIDTH = 64, 512, 640
SCALE = D**-0.5


def _error(value, exact):
    return float((value.double() - exact).norm() / exact.norm())


def test_forward_and_backward_against_fp64():
    torch.manual_seed(0)
    tokens, rows = 3000, 5000  # one backward pass takes 2048 tokens
    q = torch.randn(tokens, H, D, device="cuda").bfloat16()
    ws = torch.randn(rows, 1, D, device="cuda").bfloat16()
    sink = torch.randn(H, device="cuda")
    dout = torch.randn(q.shape, device="cuda").bfloat16()
    # Per token 1 to WIDTH random rows; what the list holds behind its length must not count.
    lens = torch.randint(1, WIDTH + 1, (tokens,), device="cuda").int()
    idx = torch.rand(tokens, rows, device="cuda").topk(WIDTH).indices.int()[:, None]
    behind = torch.arange(WIDTH, device="cuda") >= lens[:, None, None]
    out, lse = sparse_attention(q, ws, idx, lens, sink, SCALE)
    dq, dws = sparse_attention_backward(q, ws, idx, lens, sink, SCALE, out, lse, dout)

    qf, kf = q.double().requires_grad_(), ws[:, 0].double().requires_grad_()
    for part in torch.arange(tokens, device="cuda").split(256):
        k = kf[idx[part, 0]]
        s = torch.einsum("thd,twd->thw", qf[part], k) * SCALE
        s = s.masked_fill(behind[part], float("-inf"))
        norm = torch.logaddexp(s.logsumexp(-1), sink.double())
        exact = torch.einsum("thw,twd->thd", (s - norm[..., None]).exp(), k)
        assert _error(out[part], exact.detach()) < 1e-2
        (exact * dout[part]).sum().backward()
    assert _error(dq, qf.grad) < 1e-2
    assert _error(dws, kf.grad) < 1e-2
