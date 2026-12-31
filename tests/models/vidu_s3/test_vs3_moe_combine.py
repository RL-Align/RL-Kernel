# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 MoE dispatch / combine in fixed order (RFC #1015 row 19).

* Route plan: the (token, slot) pairs stably sorted by expert (``moe_route_plan.cu``,
  generalized from DSv4's top-6 to any top-k); empty experts have equal offsets.
* Combine: ``acc = fma(v, w, acc)`` in slot order from +0, correctly rounded, one cast.
  The golden used to form the fma in float64 and round twice; the counterexample
  below is one where that differs from ``tl.fma`` (released) after the BF16 cast.
* Backward: ``d_values = cast(dout * w)``, ``d_weights`` in a pinned 256-way tree,
  ``dispatch_backward`` = slot-order fan-in (``moe_slot_sum.cu`` top-8 instance).
"""

from __future__ import annotations

from fractions import Fraction

import pytest
import torch

from rl_engine.kernels.ops.pytorch.moe.route_plan import build_plan
from rl_engine.reference.vidu_s3 import ops

BF = torch.bfloat16
E, K, H = 256, 8, 4096


def _cuda_ready(*symbols: str) -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        import rl_engine._C as ext
    except ImportError:
        return False
    return all(hasattr(ext, s) for s in symbols)


needs_cuda = pytest.mark.skipif(
    not _cuda_ready(
        "moe_route_plan", "moe_slot_sum", "moe_fma_combine", "moe_fma_combine_backward"
    ),
    reason="CUDA build with the Vidu S3 combine kernels",
)

# One slot pair whose float64-then-FP32 rounding lands on an FP32 midpoint the exact
# fma is not on: v1 * w1 = 2^-24 + 2^-54 and acc = 1 + 2^-8.
DR_VALUES = (1.0, 205 / 128)
DR_WEIGHTS = (1 + 2**-8, 10475530 * 2.0**-48)


def _exact_fma(a: float, b: float, c: float) -> float:
    exact = Fraction(a) * Fraction(b) + Fraction(c)
    lo = torch.tensor(float(exact), dtype=torch.float64).float()  # nearest double, then FP32
    cands = [
        lo,
        torch.nextafter(lo, torch.tensor(float("inf"))),
        torch.nextafter(lo, torch.tensor(float("-inf"))),
    ]
    best = min(cands, key=lambda f: (abs(Fraction(f.item()) - exact), int(f.view(torch.int32)) & 1))
    return best.item()


def _ids(t: int, seed: int, device="cpu", skew: bool = False) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    if skew:  # most tokens on a few experts, many experts empty
        pool = torch.arange(40)
        return torch.stack([pool[torch.randperm(40, generator=g)[:K]] for _ in range(t)]).to(device)
    return torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(t)]).to(device)


# ----------------------------------------------------------------------------- golden (CPU)


def test_fma_f32_is_correctly_rounded():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(2000, generator=g).to(BF).float()
    b = torch.randn(2000, generator=g)
    c = torch.randn(2000, generator=g) * torch.exp2(
        torch.randint(-30, 30, (2000,), generator=g).float()
    )
    a[0], b[0], c[0] = DR_VALUES[1], DR_WEIGHTS[1], 1 + 2**-8
    got = ops.fma_f32(a, b, c)
    for i in range(0, 2000, 7):
        assert got[i].item() == _exact_fma(a[i].item(), b[i].item(), c[i].item()), i
    assert got[0].item() == 1 + 2**-8 + 2**-23
    assert (a[0].double() * b[0].double() + c[0].double()).float().item() == 1 + 2**-8


def test_fma_f32_backward_is_that_of_the_product_sum():
    """The rounding correction must stay off the autograd path: ``torch.nextafter`` has no
    backward in PyTorch 2.10. Entry 0 takes the corrected branch, the others do not."""
    g = torch.Generator().manual_seed(2)
    a, b, c = (torch.randn(64, generator=g) for _ in range(3))
    a[0], b[0], c[0] = DR_VALUES[1], DR_WEIGHTS[1], 1 + 2**-8
    dy = torch.randn(64, generator=g)
    leaves = [t.clone().requires_grad_() for t in (a, b, c)]
    out = ops.fma_f32(*leaves)
    assert out[0].item() == 1 + 2**-8 + 2**-23
    da, db, dc = torch.autograd.grad(out, leaves, dy)
    assert torch.equal(da, dy * b) and torch.equal(db, dy * a) and torch.equal(dc, dy)


def test_combine_double_rounding_counterexample():
    vals = torch.tensor([[[DR_VALUES[0]] * 8, [DR_VALUES[1]] * 8]], dtype=BF)
    w = torch.tensor([DR_WEIGHTS], dtype=torch.float32)
    assert ops.combine(vals, w)[0, 0].item() == 1.0078125  # released combine_routes on B200
    acc = torch.zeros(1, 8)
    for s in range(2):  # the previous golden: float64 fma, rounded twice
        acc = (vals[:, s].double() * w[:, s : s + 1].double() + acc.double()).float()
    assert acc.to(BF)[0, 0].item() == 1.0


def test_combine_backward_golden_order():
    g = torch.Generator().manual_seed(1)
    t, hid = 3, 4096
    vals = torch.randn(t, K, hid, generator=g).to(BF)
    w = torch.rand(t, K, generator=g)
    dout = torch.randn(t, hid, generator=g).to(BF)
    dv, dw = ops.combine_backward(dout, vals, w)
    assert torch.equal(dv, (dout.float()[:, None] * w[:, :, None]).to(BF))
    prod = dout.float()[:, None] * vals.float()  # [t, K, H], exact (BF16 x BF16)
    part = torch.zeros(t, K, 256)
    first = True
    for j in range(hid // 2048):
        for i in range(8):
            cols = prod[..., j * 2048 + i :: 1][..., :2048:8]
            part = cols if first else part + cols
            first = False
    width = 256
    while width > 1:
        width //= 2
        part = part[..., :width] + part[..., width : 2 * width]
    assert torch.equal(dw, part[..., 0])
    torch.testing.assert_close(dw.double(), prod.double().sum(-1), rtol=1e-5, atol=1e-4)
    with pytest.raises(ValueError):
        ops.combine_backward(dout[:, :1000], vals[..., :1000], w)


def test_build_plan_top8_stable_with_empty_experts():
    ids = _ids(50, 2, skew=True)
    plan = build_plan(ids, E, top_k=K)
    flat = ids.reshape(-1)
    assert torch.equal(flat[plan.perm], flat[plan.perm].sort(stable=True).values)
    for e in range(E):
        lo, hi = int(plan.expert_offsets[e]), int(plan.expert_offsets[e + 1])
        assert torch.equal(plan.perm[lo:hi], (flat == e).nonzero()[:, 0])
    assert (plan.expert_offsets[41:] == plan.expert_offsets[-1]).all()  # experts 40.. empty
    assert torch.equal(plan.token, plan.perm // K)
    assert torch.equal(plan.inv.reshape(-1)[plan.perm], torch.arange(50 * K))


# ----------------------------------------------------------------------------- CUDA


@needs_cuda
@pytest.mark.parametrize("tokens,skew", [(0, False), (1, False), (333, True), (4096, False)])
def test_cuda_plan_equals_golden(tokens, skew):
    from rl_engine.kernels.ops.cuda.moe.route_plan import build_plan_cuda

    ids = (
        _ids(tokens, tokens, "cuda", skew)
        if tokens
        else torch.empty(0, K, dtype=torch.int64, device="cuda")
    )
    got = build_plan_cuda(ids, E, K)
    ref = build_plan(ids, E, top_k=K)
    assert torch.equal(got.perm, ref.perm) and torch.equal(got.inv, ref.inv)
    assert torch.equal(got.expert_offsets, ref.expert_offsets)
    assert torch.equal(got.token, ref.token)


def _rows(plan, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(plan.rows, H, generator=g, device="cuda") * 3).to(BF)


def _weights(t, seed):
    g = torch.Generator(device="cuda").manual_seed(seed + 5)
    w = torch.rand(t, K, generator=g, device="cuda")
    return w / ops.slot_sum(w)


@needs_cuda
@pytest.mark.parametrize("tokens", [1, 77, 2048])
def test_cuda_combine_equals_golden(tokens):
    from rl_engine.kernels.ops.cuda.moe.route_plan import build_plan_cuda
    from rl_engine.kernels.ops.cuda.moe.vidu_moe import fma_combine_cuda

    plan = build_plan_cuda(_ids(tokens, tokens, "cuda"), E, K)
    vals, w = _rows(plan, tokens), _weights(tokens, tokens)
    per_slot = vals[plan.inv]  # [T, K, H]
    ref = ops.combine(per_slot, w)
    assert torch.equal(fma_combine_cuda(vals, plan, w).view(torch.int16), ref.view(torch.int16))
    acc32 = torch.zeros(tokens, H, device="cuda")
    for s in range(K):
        acc32 = ops.fma_f32(per_slot[:, s].float(), w[:, s : s + 1], acc32)
    assert torch.equal(fma_combine_cuda(vals, plan, w, torch.float32), acc32)


@needs_cuda
def test_cuda_combine_counterexample():
    from rl_engine.kernels.ops.cuda.moe.route_plan import build_plan_cuda
    from rl_engine.kernels.ops.cuda.moe.vidu_moe import fma_combine_cuda

    ids = torch.tensor([[3, 9] + list(range(20, 26))], device="cuda")
    plan = build_plan_cuda(ids, E, K)
    vals = torch.zeros(plan.rows, H, dtype=BF, device="cuda")
    vals[plan.inv[0, 0]] = DR_VALUES[0]
    vals[plan.inv[0, 1]] = DR_VALUES[1]
    w = torch.zeros(1, K, device="cuda")
    w[0, :2] = torch.tensor(DR_WEIGHTS)
    assert fma_combine_cuda(vals, plan, w)[0, 0].item() == 1.0078125


@needs_cuda
def test_cuda_combine_invariance():
    """Batch size, token order and other tokens' expert load do not change a token's bytes."""
    from rl_engine.kernels.ops.cuda.moe.route_plan import build_plan_cuda
    from rl_engine.kernels.ops.cuda.moe.vidu_moe import fma_combine_cuda

    t = 1024
    ids = _ids(t, 3, "cuda")
    g = torch.Generator(device="cuda").manual_seed(3)
    tok_vals = (torch.randn(t, K, H, generator=g, device="cuda") * 2).to(BF)
    w = _weights(t, 3)

    def run(sel_ids, sel_vals, sel_w):
        plan = build_plan_cuda(sel_ids, E, K)
        rows = torch.empty(plan.rows, H, dtype=BF, device="cuda")
        rows[plan.inv.reshape(-1)] = sel_vals.reshape(-1, H)
        return fma_combine_cuda(rows, plan, sel_w)

    full = run(ids, tok_vals, w)
    perm = torch.randperm(t, device="cuda")
    assert torch.equal(run(ids[perm], tok_vals[perm], w[perm]), full[perm])
    assert torch.equal(run(ids[:5], tok_vals[:5], w[:5]), full[:5])
    skew = ids.clone()
    skew[5:] = _ids(t - 5, 9, "cuda", skew=True)  # reload the other experts
    assert torch.equal(run(skew, tok_vals, w)[:5], full[:5])


@needs_cuda
@pytest.mark.parametrize(
    "grad_dtype,dval_dtype", [(BF, BF), (torch.float32, BF), (BF, torch.float32)]
)
def test_cuda_combine_backward_equals_golden(grad_dtype, dval_dtype):
    from rl_engine.kernels.ops.cuda.moe.route_plan import build_plan_cuda
    from rl_engine.kernels.ops.cuda.moe.vidu_moe import (
        dispatch_backward_rows_cuda,
        fma_combine_backward_cuda,
    )

    t = 300
    plan = build_plan_cuda(_ids(t, 4, "cuda"), E, K)
    vals, w = _rows(plan, 4), _weights(t, 4)
    dout = torch.randn(t, H, device="cuda").to(grad_dtype)
    dv, dw = fma_combine_backward_cuda(dout, vals, plan, w, dval_dtype)
    ref_dv, ref_dw = ops.combine_backward(dout, vals[plan.inv], w, d_values_dtype=dval_dtype)
    assert torch.equal(dv[plan.inv], ref_dv)
    assert torch.equal(dw.view(torch.int32), ref_dw.view(torch.int32))
    fan = dispatch_backward_rows_cuda(dv, plan, torch.float32)
    assert torch.equal(fan, ops.dispatch_backward(ref_dv))


@needs_cuda
def test_combine_autograd_matches_golden():
    from rl_engine.kernels.ops.cuda.moe.route_plan import build_plan_cuda
    from rl_engine.models.vidu_s3.moe import _CombineFn

    t = 64
    plan = build_plan_cuda(_ids(t, 6, "cuda"), E, K)
    vals = _rows(plan, 6).requires_grad_(True)
    w = _weights(t, 6).requires_grad_(True)
    out = _CombineFn.apply(vals, w, plan)
    dout = torch.randn_like(out)
    out.backward(dout)
    ref_dv, ref_dw = ops.combine_backward(dout, vals.detach()[plan.inv], w.detach())
    assert torch.equal(vals.grad[plan.inv], ref_dv) and torch.equal(w.grad, ref_dw)


@needs_cuda
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_tensors_on_another_gpu_are_refused():
    import rl_engine._C as ext

    t, k, e, h = 4, 8, 32, 2048
    logits, bias = torch.randn(t, e, device="cuda"), torch.zeros(e, device="cuda")
    weights = torch.empty(t, k, device="cuda")
    ids = torch.empty(t, k, dtype=torch.int64, device="cuda")
    ext.vidu_router_topk(logits, bias, k, weights, ids, None)
    for args in (
        (logits, bias.to("cuda:1"), k, weights, ids),
        (logits, bias, k, weights, ids.to(1)),
    ):
        with pytest.raises(RuntimeError, match="like the logits"):
            ext.vidu_router_topk(*args, None)
    with pytest.raises(RuntimeError, match="like the logits"):
        ext.vidu_router_replay(logits, ids.to("cuda:1"), weights)
    values = torch.zeros(t * k, h, dtype=BF, device="cuda")
    inv = torch.arange(t * k, device="cuda").view(t, k)
    out = torch.empty(t, h, dtype=BF, device="cuda")
    ext.moe_fma_combine(values, inv, weights, out)
    with pytest.raises(RuntimeError, match="all tensors must be on"):
        ext.moe_fma_combine(values.to("cuda:1"), inv, weights, out)
