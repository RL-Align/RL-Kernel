# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The lean expert MLP is the eager fp32 chain, bit for bit, forward and backward."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from rl_engine.reference.vidu_s3 import ops


def _eager(x, fc1, fc2, routing):
    """The original per-expert chain, with autograd saving the fp32 weight copies."""
    tokens, top_k = routing.indices.shape
    out = x.new_empty((tokens, top_k, fc2.shape[-1]))
    flat = routing.indices.reshape(-1)
    rows = x.repeat_interleave(top_k, dim=0)
    result = out.view(tokens * top_k, -1)
    for expert in torch.unique(flat).tolist():
        sel = (flat == expert).nonzero(as_tuple=True)[0]
        h = torch.matmul(rows[sel].float(), fc1[expert].float()).to(x.dtype)
        h = F.gelu(h)
        result[sel] = torch.matmul(h.float(), fc2[expert].float()).to(x.dtype)
    return out


def _case(device: str, weights_need_grad: bool):
    g = torch.Generator(device="cpu").manual_seed(5)
    tokens, hidden, inner, experts, top_k = 24, 32, 48, 6, 2
    bf = torch.bfloat16

    def r(*shape):
        return torch.randn(*shape, generator=g).to(device=device, dtype=bf)

    x = r(tokens, hidden).requires_grad_(True)
    fc1 = (r(experts, hidden, inner) * 0.2).requires_grad_(weights_need_grad)
    fc2 = (r(experts, inner, hidden) * 0.2).requires_grad_(weights_need_grad)
    idx = torch.randint(0, experts, (tokens, top_k), generator=g).to(device)
    routing = ops.Routing(
        weights=torch.rand(tokens, top_k, device=device),
        indices=idx,
        logits=torch.zeros(tokens, experts, device=device),
    )
    dy = r(tokens, top_k, hidden)
    return x, fc1, fc2, routing, dy


def _run(fn, case):
    x, fc1, fc2, routing, dy = case
    for t in (x, fc1, fc2):
        t.grad = None
    y = fn(x, fc1, fc2, routing)
    y.backward(dy)
    grads = [x.grad.clone()] + [t.grad.clone() for t in (fc1, fc2) if t.grad is not None]
    return y.detach().clone(), grads


@pytest.mark.parametrize("weights_need_grad", [False, True])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
        ),
    ],
)
def test_lean_matches_eager_bitwise(device, weights_need_grad):
    case = _case(device, weights_need_grad)
    y_e, g_e = _run(_eager, case)
    y_l, g_l = _run(ops.expert_mlp, case)
    assert torch.equal(y_e, y_l)
    assert len(g_e) == len(g_l) == (3 if weights_need_grad else 1)
    for a, b in zip(g_e, g_l):
        assert torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_lean_saves_no_fp32_weight_copy():
    x, fc1, fc2, routing, dy = _case("cuda", False)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    y = ops.expert_mlp(x, fc1, fc2, routing)
    lean = torch.cuda.memory_allocated() - base
    del y
    kept = _eager(x, fc1, fc2, routing)
    eager = torch.cuda.memory_allocated() - base
    assert kept.shape == (24, 2, 32)
    assert lean < eager
