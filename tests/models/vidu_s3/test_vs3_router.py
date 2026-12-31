# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 MoE router (RFC #1015 row 18): golden semantics and the CUDA kernel.

Contract (``ops.route_from_logits``): ``s = sigmoid(logits)`` (FP32), selection by
``s + expert_bias`` descending with ties to the lower expert id (NaN first), weights
``s_sel / slot_sum(s_sel)`` with the CUDA ``torch.sum`` order and no eps. Replay (R3)
keeps given ids and recomputes the weights. ``route_backward`` is the frozen-selection
gradient. The CUDA kernel must equal the golden bit for bit; the GEMM half (proj, GELU,
gate) runs on the pinned-tile grouped GEMM and is checked for invariance and accuracy.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from rl_engine.reference.vidu_s3 import ops

E, K = 256, 8


def _cuda_ready(*symbols: str) -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        import rl_engine._C as ext
    except ImportError:
        return False
    return all(hasattr(ext, s) for s in symbols)


needs_router = pytest.mark.skipif(
    not _cuda_ready("vidu_router_topk", "vidu_router_replay", "vidu_router_backward"),
    reason="CUDA build with the Vidu S3 router kernel",
)


def _logits(t: int, seed: int, device="cpu", scale: float = 3.0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(t, E, generator=g) * scale).to(device)


def _bias(seed: int, device="cpu") -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed + 1000)
    return (torch.randn(E, generator=g) * 0.01).to(device)


# ----------------------------------------------------------------------------- golden (CPU)


def test_slot_sum_is_the_cuda_vector_tree():
    s = torch.rand(64, 8)
    expect = ((s[:, 0] + s[:, 4]) + (s[:, 2] + s[:, 6])) + (
        (s[:, 1] + s[:, 5]) + (s[:, 3] + s[:, 7])
    )
    assert torch.equal(ops.slot_sum(s)[:, 0], expect)
    s6 = torch.rand(5, 6)
    seq = s6[:, 0]
    for k in range(1, 6):
        seq = seq + s6[:, k]
    assert torch.equal(ops.slot_sum(s6)[:, 0], seq)


def test_selection_orders_ties_by_id_and_nan_first():
    keys = torch.tensor([[0.5, 0.9, 0.5, 0.9, float("nan"), 0.1]])
    assert ops.selection_order(keys)[0].tolist() == [4, 1, 3, 0, 2, 5]


def test_bias_selects_but_weights_are_unbiased():
    logits = torch.zeros(1, E)
    logits[0, :8] = 4.0
    bias = torch.zeros(E)
    bias[200] = 10.0  # selected first by the bias, weighted by its own sigmoid
    r = ops.route_from_logits(logits, bias, K)
    assert r.indices[0, 0].item() == 200
    s = logits.sigmoid().gather(-1, r.indices)
    assert torch.equal(r.weights, s / ops.slot_sum(s))
    assert r.indices[0, 1:].tolist() == list(range(7))  # tied sigmoid(4): lower ids first


def test_margin_is_kth_minus_next_key():
    logits, bias = _logits(16, 0), _bias(0)
    r = ops.route_from_logits(logits, bias, K)
    keys = (logits.sigmoid() + bias).sort(-1, descending=True).values
    assert torch.equal(r.margin, keys[:, K - 1] - keys[:, K])


def test_replay_of_own_ids_equals_recompute():
    logits, bias = _logits(32, 1), _bias(1)
    r = ops.route_from_logits(logits, bias, K)
    rp = ops.route_replay(logits, r.indices)
    assert torch.equal(rp.weights, r.weights) and torch.equal(rp.indices, r.indices)


def test_route_backward_matches_float64_autograd():
    logits, bias = _logits(8, 2).double(), _bias(2)
    ids = ops.route_from_logits(logits.float(), bias, K).indices
    lg = logits.clone().requires_grad_(True)
    s = lg.sigmoid().gather(-1, ids)
    w = s / s.sum(-1, keepdim=True)
    g = torch.randn(8, K, dtype=torch.float64)
    (w * g).sum().backward()
    got = ops.route_backward(logits.float(), ids, g.float())
    torch.testing.assert_close(got.double(), lg.grad, rtol=1e-5, atol=1e-7)
    assert (got != 0).sum(-1).max() <= K


# ----------------------------------------------------------------------------- CUDA kernel


@needs_router
@pytest.mark.parametrize("tokens", [1, 7, 333, 4096])
def test_cuda_route_equals_golden(tokens):
    from rl_engine.kernels.ops.cuda.moe.vidu_moe import route_cuda

    logits, bias = _logits(tokens, tokens, "cuda"), _bias(tokens, "cuda")
    logits[0, :3] = torch.tensor([88.0, -104.0, float("inf")])  # saturated sigmoids
    got = route_cuda(logits, bias, K)
    ref = ops.route_from_logits(logits, bias, K)
    assert torch.equal(got.indices, ref.indices)
    assert torch.equal(got.weights.view(torch.int32), ref.weights.view(torch.int32))
    assert torch.equal(got.margin.view(torch.int32), ref.margin.view(torch.int32))


@needs_router
def test_cuda_ties_resolve_to_lower_id_and_controls():
    """Exact ties (in and across the k boundary) and the negative controls."""
    from rl_engine.kernels.ops.cuda.moe.vidu_moe import route_cuda

    t = 512
    logits = _logits(t, 7, "cuda")
    bias = torch.zeros(E, device="cuda")
    g = torch.Generator(device="cpu").manual_seed(7)
    for row in range(t):
        tied = torch.randperm(E, generator=g)[:5].cuda()
        if row % 2:  # odd rows: five experts tied at the top
            logits[row, tied] = logits[row].max() + 1.0
        else:  # even rows: tied with the k-th key, straddling the boundary
            logits[row, tied] = logits[row].topk(K).values[-1]
    got = route_cuda(logits, bias, K)
    ref = ops.route_from_logits(logits, bias, K)
    assert torch.equal(got.indices, ref.indices)
    assert torch.equal(got.weights, ref.weights)
    assert (got.margin == 0).sum().item() > 0  # boundary ties are visible in the margin
    # Control 1: within every run of equal keys the ids ascend (the contract).
    keys = (logits.sigmoid() + bias).gather(-1, got.indices)
    same = keys[:, 1:] == keys[:, :-1]
    assert bool((got.indices[:, 1:] > got.indices[:, :-1])[same].all())
    # Control 2: torch.topk picks the same set but not the contract's slot order.
    tk = (logits.sigmoid() + bias).topk(K, dim=-1).indices
    assert torch.equal(tk.sort(-1).values[1::2], got.indices.sort(-1).values[1::2])
    order_differs = int((tk != got.indices).any(-1).sum())
    assert order_differs > 0, "torch.topk tie order now equals the contract: re-check the RFC note"
    # Control 3: one ulp on a tied key moves that expert ahead of the lower ids.
    row = 1
    tied_ids = got.indices[row, :5]
    key = keys[row, 0]
    bias2 = bias.clone()
    bias2[tied_ids[-1]] = torch.nextafter(key, torch.tensor(math.inf, device="cuda")) - key
    r2 = route_cuda(logits, bias2, K)
    assert r2.indices[row, 0].item() == tied_ids[-1].item()
    assert r2.indices[row, 1:5].tolist() == tied_ids[:4].tolist()


@needs_router
def test_cuda_route_is_batch_and_order_invariant():
    from rl_engine.kernels.ops.cuda.moe.vidu_moe import route_cuda

    logits, bias = _logits(1024, 11, "cuda"), _bias(11, "cuda")
    full = route_cuda(logits, bias, K)
    perm = torch.randperm(1024, device="cuda")
    p = route_cuda(logits[perm].contiguous(), bias, K)
    assert torch.equal(p.indices, full.indices[perm]) and torch.equal(p.weights, full.weights[perm])
    part = route_cuda(logits[100:117].contiguous(), bias, K)
    assert torch.equal(part.weights, full.weights[100:117])


@needs_router
def test_cuda_replay_and_backward_equal_golden():
    from rl_engine.kernels.ops.cuda.moe.vidu_moe import (
        route_backward_cuda,
        route_cuda,
        route_replay_cuda,
    )

    logits, bias = _logits(777, 12, "cuda"), _bias(12, "cuda")
    r = route_cuda(logits, bias, K)
    other = torch.stack([torch.randperm(E, device="cuda")[:K] for _ in range(777)])
    for ids in (r.indices, other):
        rp = route_replay_cuda(logits, ids)
        assert torch.equal(rp.weights, ops.route_replay(logits, ids).weights)
        gw = torch.randn(777, K, device="cuda")
        got = route_backward_cuda(logits, ids, gw)
        ref = ops.route_backward(logits, ids, gw)
        assert torch.equal(got.view(torch.int32), ref.view(torch.int32))
    assert torch.equal(route_replay_cuda(logits, r.indices).weights, r.weights)


@needs_router
def test_cuda_router_honours_the_row_stride():
    """A column slice and every other row are passed to the kernels without a copy."""
    from rl_engine.kernels.ops.cuda.moe.vidu_moe import (
        route_backward_cuda,
        route_cuda,
        route_replay_cuda,
    )

    wide = torch.full((130, E + 32), float("nan"), device="cuda")
    wide[:, :E] = _logits(130, 14, "cuda")
    bias, gw = _bias(14, "cuda"), torch.randn(130, K, device="cuda")
    rows = wide[:, :E].contiguous().clone()
    rows[1::2] = float("nan")
    for view, dw in ((wide[:, :E], gw), (rows[::2], gw[::2])):
        assert view.stride(-1) == 1 and view.stride(0) > E
        dense = view.clone(memory_format=torch.contiguous_format)
        got, ref = route_cuda(view, bias, K), route_cuda(dense, bias, K)
        assert torch.equal(got.indices, ref.indices)
        assert torch.equal(got.weights, ref.weights) and torch.equal(got.margin, ref.margin)
        assert torch.equal(got.weights, ops.route_from_logits(dense, bias, K).weights)
        assert torch.equal(route_replay_cuda(view, ref.indices).weights, ref.weights)
        assert torch.equal(
            route_backward_cuda(view, ref.indices, dw), route_backward_cuda(dense, ref.indices, dw)
        )


@needs_router
def test_cuda_replay_fails_closed_on_bad_ids():
    from rl_engine.kernels.ops.cuda.moe.vidu_moe import route_replay_cuda

    logits = _logits(4, 13, "cuda")
    ids = torch.arange(K, device="cuda").repeat(4, 1)
    route_replay_cuda(logits, ids)
    with pytest.raises(ValueError):
        route_replay_cuda(logits, torch.where(ids == 3, E, ids))
    with pytest.raises(ValueError):
        route_replay_cuda(logits, torch.where(ids == 3, 2, ids))


# ----------------------------------------------------------------------------- full router chain


def _needs_chain():
    if not _cuda_ready("vidu_router_topk", "moe_route_plan"):
        return True
    return torch.cuda.get_device_capability()[0] < 9


@pytest.mark.skipif(_needs_chain(), reason="SM90+ CUDA build with the Vidu S3 router kernel")
def test_router_chain_invariance_accuracy_and_backward():
    from rl_engine.models.vidu_s3.moe import _RouterFn

    h = 1024
    g = torch.Generator(device="cuda").manual_seed(3)
    proj = (torch.randn(h, h, generator=g, device="cuda") / h**0.5).bfloat16()
    gate = (torch.randn(E, h, generator=g, device="cuda") / h**0.5).bfloat16()
    bias = torch.randn(E, generator=g, device="cuda") * 0.01
    x = torch.randn(600, h, generator=g, device="cuda").bfloat16()

    w, ids, logits, margin = _RouterFn.apply(x, proj, gate, bias, K, None)
    perm = torch.randperm(600, device="cuda")
    w2, ids2, logits2, _ = _RouterFn.apply(x[perm].contiguous(), proj, gate, bias, K, None)
    assert torch.equal(logits2, logits[perm]) and torch.equal(ids2, ids[perm])
    w3, _, logits3, _ = _RouterFn.apply(x[:37].contiguous(), proj, gate, bias, K, None)
    assert torch.equal(logits3, logits[:37]) and torch.equal(w3, w[:37])

    ref_logits = F.linear(F.gelu(F.linear(x, proj)).float(), gate.float())
    assert (logits - ref_logits).abs().max().item() < 1e-3
    agree = (
        ids.sort(-1).values == ops.route_from_logits(ref_logits, bias, K).indices.sort(-1).values
    )
    assert agree.all(-1).float().mean().item() > 0.97

    xr = x.clone().requires_grad_(True)
    w, ids, logits, _ = _RouterFn.apply(xr, proj, gate, bias, K, None)
    gw = torch.randn_like(w)
    (w * gw).sum().backward()
    xg = x.float().clone().requires_grad_(True)
    feat = F.gelu(F.linear(xg, proj.float()))
    s = F.linear(feat, gate.float()).sigmoid().gather(-1, ids)
    ((s / s.sum(-1, keepdim=True)) * gw).sum().backward()
    rel = (xr.grad.float() - xg.grad).norm() / xg.grad.norm()
    assert rel.item() < 2e-2
    xr2 = x[perm].clone().requires_grad_(True)
    w_p, *_ = _RouterFn.apply(xr2, proj, gate, bias, K, None)
    (w_p * gw[perm]).sum().backward()
    assert torch.equal(xr2.grad, xr.grad[perm])
