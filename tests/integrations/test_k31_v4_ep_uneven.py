# SPDX-License-Identifier: Apache-2.0
"""The trainer's strict MoE when one EP group spans data-parallel halves of different length.

TP4 x EP8 puts two data-parallel halves in one expert group, and Miles pads each half's
micro-batch on its own. The EP collectives need equal shapes: unequal ones hang NCCL. Runs the
real ``make_moe_forward`` in four gloo processes with the CUDA kernels replaced by plain torch.
"""

from __future__ import annotations

import datetime
import os
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD, EXPERTS, TOPK, HIDDEN, LATENT = 4, 8, 2, 6, 4


def _weights():
    g = torch.Generator().manual_seed(0)

    def w(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float64)

    return {
        "gate": w(EXPERTS, HIDDEN),
        "down": w(LATENT, HIDDEN),
        "up": w(HIDDEN, LATENT),
        "experts": w(EXPERTS, LATENT, LATENT),
    }


def _route(x, gate, _bias, _scaling):
    logits = x @ gate.t()
    w, ids = torch.topk(torch.sigmoid(logits), TOPK, dim=-1)
    return w / w.sum(-1, keepdim=True), ids.int(), logits


def _hidden(rank: int, t: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(100 + rank)
    return torch.randn(t, 1, HIDDEN, generator=g, dtype=torch.float64)


def _reference(x: torch.Tensor, w: dict, experts: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(-1, HIDDEN)
    r, ids, _ = _route(flat, w["gate"], None, 1.0)
    lat = flat @ w["down"].t()
    slots = torch.einsum("tl,tsol->tso", lat, experts[ids.long()])
    comb = (slots.float() * r[..., None].float()).sum(1).to(x.dtype)
    return (comb @ w["up"].t()).reshape(x.shape)


def _worker(rank: int, port: int, lengths: tuple[int, ...]) -> None:
    from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import strict_full as sf

    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD,
        timeout=datetime.timedelta(seconds=20),
    )  # fmt: skip
    w = _weights()
    per = EXPERTS // WORLD
    local = w["experts"][rank * per : (rank + 1) * per].clone().requires_grad_()
    state = SimpleNamespace(
        k31_active=True, readback=SimpleNamespace(audit=lambda *a, **k: None)
    )  # fmt: skip
    sf._active = lambda op: True
    sf._visit = lambda *a, **k: None
    sf._binding = lambda: SimpleNamespace(state=lambda: state)
    sf._expert_weights = lambda experts, i: (experts[i], None, None)
    sf._expert_lora = lambda experts, i: None
    sf.sm.route = _route
    sf.sm.expert_mlp = lambda x, w1, *a, **k: x @ w1.t()
    sf.sm.canonical_rmsnorm = lambda x, *a: x

    x = _hidden(rank, lengths[rank]).requires_grad_()
    moe = SimpleNamespace(
        config=SimpleNamespace(moe_latent_size=LATENT, num_moe_experts=EXPERTS),
        router=SimpleNamespace(weight=w["gate"], expert_bias=None),
        route=lambda h, *a: (None, torch.zeros(h.shape[0] * h.shape[1], EXPERTS, dtype=torch.bool)),
        fc1_latent_proj=lambda h: (h @ w["down"].t(), None),
        fc2_latent_proj=lambda h: (h @ w["up"].t(), None),
        routed_expert_norm=SimpleNamespace(weight=None),
        shared_experts_compute=lambda h: torch.zeros_like(h),
        experts=local,
        ep_group=dist.group.WORLD,
    )
    out, _ = sf.make_moe_forward(lambda *a, **k: None)(moe, x)
    assert out.shape == x.shape
    out.square().sum().backward()

    # reference: every rank's batch through all the experts in one process
    full = w["experts"].clone().requires_grad_()
    xs = [_hidden(r, lengths[r]).requires_grad_() for r in range(WORLD)]
    refs = [_reference(h, w, full) for h in xs]
    sum(r.square().sum() for r in refs).backward()
    torch.testing.assert_close(out, refs[rank], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(x.grad, xs[rank].grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        local.grad, full.grad[rank * per : (rank + 1) * per], rtol=1e-5, atol=1e-5
    )
    dist.destroy_process_group()


@pytest.mark.parametrize("lengths", [(8, 8, 8, 8), (6, 6, 8, 8), (8, 8, 3, 3)])
def test_strict_moe_with_uneven_ep_ranks(lengths):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_worker, args=(port, lengths), nprocs=WORLD)


def test_padding_is_a_no_op_for_even_ranks():
    from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import strict_full as sf

    x, ids = torch.randn(5, LATENT), torch.zeros(5, TOPK, dtype=torch.int32)
    same_x, same_ids = sf._pad_ep_rows(x, ids, 5)
    assert same_x is x and same_ids is ids
    px, pids = sf._pad_ep_rows(x, ids, 7)
    assert torch.equal(px[:5], x) and not px[5:].any()
    assert (pids[5:] == -1).all() and pids.dtype == ids.dtype
    assert sf.sm.expert_plan(pids[5:], 0, EXPERTS) == []


def test_router_weights_carry_megatrons_gradient(monkeypatch):
    """The weights keep ``route``'s bits; their gradient is plain autograd through the gate GEMM,
    the sigmoid, the top-k gather and the renormalisation."""
    from rl_engine.integrations.common import kimi_k31_strict_math as sm

    g = torch.Generator().manual_seed(3)
    x0 = torch.randn(9, HIDDEN, generator=g, dtype=torch.float64)
    gate0 = torch.randn(EXPERTS, HIDDEN, generator=g, dtype=torch.float64)
    bias = torch.randn(EXPERTS, generator=g, dtype=torch.float64)
    dy = torch.randn(9, 3, generator=g, dtype=torch.float64)

    def route(x, gate, b, scaling):
        logits = x @ gate.t()
        scores = torch.sigmoid(logits)
        ids = torch.topk(scores + b, 3, dim=-1).indices
        picked = scores.gather(1, ids)
        return picked / picked.sum(-1, keepdim=True) * scaling, ids.int(), logits

    monkeypatch.setattr(sm, "route", route)
    x, gate = x0.clone().requires_grad_(), gate0.clone().requires_grad_()
    w, ids, logits = sm.route_autograd(x, gate, bias, 2.5)
    rx, rgate = x0.clone().requires_grad_(), gate0.clone().requires_grad_()
    ref = route(rx, rgate, bias, 2.5)
    assert torch.equal(w, ref[0]) and torch.equal(ids, ref[1]) and not logits.requires_grad
    (w * dy).sum().backward()
    (ref[0] * dy).sum().backward()
    torch.testing.assert_close(x.grad, rx.grad)
    torch.testing.assert_close(gate.grad, rgate.grad)
    frozen = sm.route_autograd(x0.clone().requires_grad_(), gate0, bias, 2.5)[0]
    assert frozen.requires_grad
    with torch.no_grad():
        assert not sm.route_autograd(x, gate, bias, 2.5)[0].requires_grad
