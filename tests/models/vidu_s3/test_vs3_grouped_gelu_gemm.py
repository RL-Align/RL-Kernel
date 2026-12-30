# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 BF16 grouped GELU expert GEMM (RFC #1015 row 20).

* The GELU and ``gelu_backward`` are ATen's kernels on the BF16 GEMM output (exhaustive check).
* A routed row's output (and dX row) depends only on that row and its expert:
  batch size, token order and the load of other experts leave its bytes unchanged.
* ``dW[e]`` depends only on expert e's rows (plan order), is run-to-run identical and
  zero for an empty expert.
* Per-expert LoRA: zero ``B`` adds nothing; forward / backward match an FP32 reference.
* Accuracy against the golden (``torch.matmul`` FP32) is reported, not bitwise.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from rl_engine.reference.vidu_s3 import ops

BF = torch.bfloat16
E, K, H, FF, RANK = 32, 8, 1024, 480, 16  # FF = 1.875 N-tiles: partial tiles on both GEMMs


def _ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    if torch.cuda.get_device_capability()[0] < 9:
        return False
    try:
        import triton  # noqa: F401

        import rl_engine._C as ext
    except ImportError:
        return False
    return all(hasattr(ext, s) for s in ("moe_route_plan", "moe_slot_sum"))


pytestmark = pytest.mark.skipif(not _ready(), reason="SM90+ CUDA build with Triton")


def _weights(seed: int, lora: bool = False, zero_b: bool = False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    fc1 = (torch.randn(E, H, FF, generator=g, device="cuda") / H**0.5).to(BF)
    fc2 = (torch.randn(E, FF, H, generator=g, device="cuda") / FF**0.5).to(BF)
    lo = None
    if lora:

        def mk(*shape, scale):
            return (torch.randn(*shape, generator=g, device="cuda") * scale).to(BF)

        b_scale = 0.0 if zero_b else 0.05
        lo = ops.ExpertLoRA(
            mk(E, H, RANK, scale=H**-0.5), mk(E, RANK, FF, scale=b_scale),
            mk(E, FF, RANK, scale=FF**-0.5), mk(E, RANK, H, scale=b_scale), 2.0,
        )  # fmt: skip
    return fc1, fc2, lo


def _ids(t: int, seed: int, experts: int = E) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.stack([torch.randperm(experts, generator=g)[:K] for _ in range(t)]).cuda()


def _x(t: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed + 99)
    return torch.randn(t, H, generator=g, device="cuda").to(BF)


def _experts(x, ids, fc1, fc2, lora=None):
    from rl_engine.kernels.ops.cuda.moe.route_plan import build_plan_cuda
    from rl_engine.models.vidu_s3.moe import MoEWeights, experts_strict

    plan = build_plan_cuda(ids, E, K)
    w = MoEWeights(None, None, None, fc1, fc2, K, lora)  # type: ignore[arg-type]
    return experts_strict(x, w, plan), plan


# ----------------------------------------------------------------------------- elementwise


def test_gelu_and_backward_equal_aten_exhaustive():
    from rl_engine.backends.shared.triton.moe import grouped_gelu_gemm as gg

    xb = torch.arange(0, 65536, device="cuda", dtype=torch.int32).to(torch.int16).view(BF)

    def same(got, ref):  # bits equal; NaN in the same places (payloads may differ)
        nan = ref.isnan()
        return torch.equal(got.isnan(), nan) and torch.equal(
            got.view(torch.int16)[~nan], ref.view(torch.int16)[~nan]
        )

    assert same(gg.gelu(xb), F.gelu(xb))
    for dy in (1.0, -0.3125, 3.0e-3, 17.5, -2.0e4):
        d = torch.full_like(xb, dy)
        assert same(gg.gelu_backward(d, xb), torch.ops.aten.gelu_backward(d, xb)), dy
    d = torch.randn(65536, device="cuda").to(BF)
    assert same(gg.gelu_backward(d, xb), torch.ops.aten.gelu_backward(d, xb))


def test_gelu_activation_is_aten_gelu_of_the_rounded_gemm():
    from rl_engine.backends.shared.triton.moe import grouped_gelu_gemm as gg
    from rl_engine.kernels.ops.cuda.moe.route_plan import build_plan_cuda

    fc1, _, _ = _weights(0)
    x, ids = _x(200, 0), _ids(200, 0)
    plan = build_plan_cuda(ids, E, K)
    sched = gg.block_schedule(plan.expert_offsets, plan.rows)
    plain = gg.grouped_gemm(x, fc1, sched, plan.rows, row_index=plan.token)
    h, pre = gg.grouped_gemm(
        x, fc1, sched, plan.rows, row_index=plan.token, activation="gelu", save_pre=True
    )
    assert torch.equal(pre.view(torch.int16), plain.view(torch.int16))
    assert torch.equal(h.view(torch.int16), F.gelu(plain).view(torch.int16))
    h_only = gg.grouped_gemm(x, fc1, sched, plan.rows, row_index=plan.token, activation="gelu")
    assert torch.equal(h_only, h)


# ----------------------------------------------------------------------------- forward


def test_forward_accuracy_vs_golden():
    fc1, fc2, _ = _weights(1)
    x, ids = _x(300, 1), _ids(300, 1)
    y, plan = _experts(x, ids, fc1, fc2)
    ref = ops.expert_mlp(
        x, fc1, fc2, ops.Routing(torch.ones_like(ids, dtype=torch.float32), ids, ids)
    )
    got = y[plan.inv]
    rel = ((got.float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel < 5e-3
    assert (got.float() - ref.float()).abs().max().item() < 0.1


def test_forward_invariance_batch_order_and_load():
    fc1, fc2, _ = _weights(2)
    t = 700
    x, ids = _x(t, 2), _ids(t, 2)
    full, plan = _experts(x, ids, fc1, fc2)
    full = full[plan.inv]  # [T, K, H]
    perm = torch.randperm(t, device="cuda")
    y, p = _experts(x[perm].contiguous(), ids[perm].contiguous(), fc1, fc2)
    assert torch.equal(y[p.inv], full[perm])
    y, p = _experts(x[:3].contiguous(), ids[:3].contiguous(), fc1, fc2)
    assert torch.equal(y[p.inv], full[:3])
    skew = ids.clone()
    skew[3:] = _ids(t - 3, 7, experts=K + 1)  # pile the other tokens onto experts 0..8
    y, p = _experts(x, skew, fc1, fc2)
    assert torch.equal(y[p.inv][:3], full[:3])


def test_empty_experts_and_tiny_batches():
    fc1, fc2, _ = _weights(3)
    ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], device="cuda")
    x = _x(1, 3)
    y, plan = _experts(x, ids, fc1, fc2)
    ref = ops.expert_mlp(x, fc1, fc2, ops.Routing(torch.ones(1, K, device="cuda"), ids, ids))
    torch.testing.assert_close(y[plan.inv].float(), ref.float(), rtol=2e-2, atol=2e-2)
    y0, _ = _experts(x[:0], ids[:0], fc1, fc2)
    assert y0.shape == (0, H)


# ----------------------------------------------------------------------------- LoRA


def test_lora_zero_b_is_the_base_and_accuracy():
    fc1, fc2, lo0 = _weights(4, lora=True, zero_b=True)
    x, ids = _x(250, 4), _ids(250, 4)
    base, plan = _experts(x, ids, fc1, fc2)
    zero, _ = _experts(x, ids, fc1, fc2, lo0)
    assert torch.equal(zero, base)
    _, _, lo = _weights(4, lora=True)
    y, plan = _experts(x, ids, fc1, fc2, lo)
    ref = ops.expert_mlp(x, fc1, fc2, ops.Routing(torch.ones(250, K, device="cuda"), ids, ids), lo)
    rel = ((y[plan.inv].float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel < 5e-3
    assert not torch.equal(y, base)


# ----------------------------------------------------------------------------- backward


def _fp32_reference(x, ids, fc1, fc2, lo, dy_tok):
    """FP32 autograd of the same graph (BF16 rounding points kept), per (token, slot)."""
    xs = x.float().clone().requires_grad_(True)
    ws = [t.float().clone().requires_grad_(True) for t in (fc1, fc2)]
    ls = [t.float().clone().requires_grad_(True) for t in lo[:4]] if lo else []
    out = torch.zeros(ids.shape[0], K, H, device="cuda")
    for e in torch.unique(ids).tolist():
        tok, slot = (ids == e).nonzero(as_tuple=True)
        xe = xs[tok]
        a = xe @ ws[0][e]
        if lo:
            a = a + ((xe @ ls[0][e]) * lo.scale) @ ls[1][e]
        h = F.gelu(a)
        y = h @ ws[1][e]
        if lo:
            y = y + ((h @ ls[2][e]) * lo.scale) @ ls[3][e]
        out = out.index_put((tok, slot), y)
    (out * dy_tok.float()).sum().backward()
    return xs.grad, [w.grad for w in ws], [t.grad for t in ls]


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()


@pytest.mark.parametrize("use_lora", [False, True])
def test_backward_accuracy_determinism_and_invariance(use_lora):
    fc1, fc2, lo = _weights(5, lora=use_lora)
    t = 400
    x, ids = _x(t, 5), _ids(t, 5)
    g = torch.Generator(device="cuda").manual_seed(55)
    dy_tok = (torch.randn(t, K, H, generator=g, device="cuda") * 0.1).to(BF)

    def run(xin, idsin, dyin):
        from rl_engine.kernels.ops.cuda.moe.route_plan import build_plan_cuda
        from rl_engine.models.vidu_s3.moe import MoEWeights, experts_strict

        params = [
            fc1.clone().requires_grad_(not use_lora),
            fc2.clone().requires_grad_(not use_lora),
        ]
        lp = None
        if use_lora:
            lp = ops.ExpertLoRA(*[t_.clone().requires_grad_(True) for t_ in lo[:4]], lo.scale)
        xr = xin.clone().requires_grad_(True)
        plan = build_plan_cuda(idsin, E, K)
        mw = MoEWeights(None, None, None, *params, K, lp)  # type: ignore[arg-type]
        y = experts_strict(xr, mw, plan)
        dy_rows = torch.empty_like(y)
        dy_rows[plan.inv.reshape(-1)] = dyin.reshape(-1, H)
        y.backward(dy_rows)
        owners = lp[:4] if use_lora else params  # type: ignore[index]
        grads = [p.grad for p in owners]
        return xr.grad, grads

    dx, gw = run(x, ids, dy_tok)
    dx2, gw2 = run(x, ids, dy_tok)
    assert torch.equal(dx, dx2) and all(torch.equal(a, b) for a, b in zip(gw, gw2))
    rx, rw, rl = _fp32_reference(x, ids, fc1, fc2, lo, dy_tok)
    assert _rel(dx, rx) < 2e-2
    for got, ref in zip(gw, rl if use_lora else rw):
        assert _rel(got, ref) < 2e-2
    # dX rows: batch subset and token order
    perm = torch.randperm(t, device="cuda")
    dxp, _ = run(x[perm].contiguous(), ids[perm].contiguous(), dy_tok[perm].contiguous())
    assert torch.equal(dxp, dx[perm])
    # dW[e] depends only on expert e's rows: move tokens off experts 0..15 only.
    keep = (ids < 16).all(-1)
    other = ids.clone()
    other[~keep] = _ids(int((~keep).sum()), 9, experts=16) + 16
    _, gw_a = run(x[keep].contiguous(), ids[keep].contiguous(), dy_tok[keep].contiguous())
    _, gw_b = run(x, other, dy_tok)
    for a, b in zip(gw_a, gw_b):
        assert torch.equal(a[:16], b[:16])
    if not use_lora:
        empty = torch.ones(E, dtype=torch.bool, device="cuda")
        empty[ids.unique()] = False
        if empty.any():
            assert (gw[0][empty] == 0).all() and (gw[1][empty] == 0).all()


def _expert_grads(x, ids, fc1, fc2, lo, dy_tok):
    """dX and the trained weights' gradients (fc1/fc2, or the four LoRA factors)."""
    from rl_engine.kernels.ops.cuda.moe.route_plan import build_plan_cuda
    from rl_engine.models.vidu_s3.moe import MoEWeights, experts_strict

    params = [fc1.clone().requires_grad_(lo is None), fc2.clone().requires_grad_(lo is None)]
    lp = None
    if lo is not None:
        lp = ops.ExpertLoRA(*[t.clone().requires_grad_(True) for t in lo[:4]], lo.scale)
    xr = x.clone().requires_grad_(True)
    plan = build_plan_cuda(ids, E, K)
    mw = MoEWeights(None, None, None, *params, K, lp)  # type: ignore[arg-type]
    y = experts_strict(xr, mw, plan)
    dy_rows = torch.empty_like(y)
    dy_rows[plan.inv.reshape(-1)] = dy_tok.reshape(-1, H)
    y.backward(dy_rows)
    owners = params if lp is None else lp[:4]
    return xr.grad, [p.grad for p in owners]


def _poison_allocator(shapes) -> None:
    # Leave NaN-filled blocks of the gradients' sizes in the caching allocator, so a
    # gradient buffer whose empty-expert slices were never written would read NaN.
    for shape in shapes:
        torch.full(shape, float("nan"), dtype=BF, device="cuda")


def _positive_zero(t: torch.Tensor) -> bool:
    return bool((t.contiguous().view(torch.int16) == 0).all())  # +0.0 in BF16, not -0.0 or NaN


@pytest.mark.parametrize("use_lora", [False, True])
def test_empty_experts_get_exact_zero_weight_grads(use_lora):
    """An expert with no routed rows gets dW == +0 (fc1, fc2 or every LoRA factor).

    Two routings: empty experts at the start, in the middle (adjacent) and at the end
    of the expert range, and all tokens on the last K experts. The other experts' dW
    and dX match the FP32 reference, are run-to-run identical, and do not change when
    the empty experts' weights change.
    """
    fc1, fc2, lo = _weights(6, lora=use_lora)
    lo = lo if use_lora else None
    t = 300
    x = _x(t, 6)
    g = torch.Generator(device="cuda").manual_seed(66)
    dy_tok = (torch.randn(t, K, H, generator=g, device="cuda") * 0.1).to(BF)
    gc = torch.Generator(device="cpu").manual_seed(6)
    spread_empty = [0, 1, 13, 14, 15, E - 1]
    live = torch.tensor([e for e in range(E) if e not in spread_empty])
    spread = torch.stack([live[torch.randperm(live.numel(), generator=gc)[:K]] for _ in range(t)])
    last_k = torch.arange(E - K, E).repeat(t, 1)
    for ids in (spread.cuda(), last_k.cuda()):
        empty = torch.ones(E, dtype=torch.bool, device="cuda")
        empty[ids.unique()] = False
        assert int(empty.sum()) in (len(spread_empty), E - K)
        # a full routing first, so the allocator has held non-zero gradients of these sizes
        _expert_grads(x, _ids(t, 7), fc1, fc2, lo, dy_tok)
        shapes = [p.shape for p in (lo[:4] if lo is not None else (fc1, fc2))]
        _poison_allocator(shapes)
        dx, gw = _expert_grads(x, ids, fc1, fc2, lo, dy_tok)
        for gr in gw:
            assert _positive_zero(gr[empty]), "empty expert weight gradient is not +0"
            assert torch.isfinite(gr[~empty].float()).all()
            assert gr[~empty].abs().amax() > 0
        _poison_allocator(shapes)
        dx2, gw2 = _expert_grads(x, ids, fc1, fc2, lo, dy_tok)
        assert torch.equal(dx, dx2) and all(torch.equal(a, b) for a, b in zip(gw, gw2))
        rx, rw, rl = _fp32_reference(x, ids, fc1, fc2, lo, dy_tok)
        assert _rel(dx, rx) < 2e-2
        for got, ref in zip(gw, rl if lo is not None else rw):
            assert _rel(got, ref) < 2e-2
        # the empty experts' weights do not reach any output or gradient
        other1, other2 = fc1.clone(), fc2.clone()
        other1[empty] = (torch.randn_like(other1[empty].float()) * 3).to(BF)
        other2[empty] = (torch.randn_like(other2[empty].float()) * 3).to(BF)
        lo_other = None
        if lo is not None:
            facs = [f.clone() for f in lo[:4]]
            for f in facs:
                f[empty] = (torch.randn_like(f[empty].float()) * 3).to(BF)
            lo_other = ops.ExpertLoRA(*facs, lo.scale)
        dx3, gw3 = _expert_grads(x, ids, other1, other2, lo_other, dy_tok)
        assert torch.equal(dx3, dx) and all(torch.equal(a, b) for a, b in zip(gw3, gw))


def test_dense_router_gemms_backward_split():
    """Dense (E = 1) FP32 output and the hi/mid/lo FP32 left operand used by the router."""
    from rl_engine.backends.shared.triton.moe import grouped_gelu_gemm as gg

    g = torch.Generator(device="cuda").manual_seed(8)
    feat = torch.randn(300, H, generator=g, device="cuda").to(BF)
    gate = (torch.randn(256, H, generator=g, device="cuda") / H**0.5).to(BF)
    logits = gg.grouped_gemm(
        feat, gate[None], None, 300, weight_layout="nk", out_dtype=torch.float32
    )
    ref = feat.double() @ gate.double().T
    assert (logits.double() - ref).abs().max().item() < 1e-4
    assert torch.equal(
        gg.grouped_gemm(feat[:17].contiguous(), gate[None], None, 17, weight_layout="nk",
                        out_dtype=torch.float32),
        logits[:17],
    )  # fmt: skip
    dl = torch.randn(300, 256, generator=g, device="cuda")
    dfeat = gg.grouped_gemm(dl, gate[None], None, 300, weight_layout="kn")
    assert _rel(dfeat, dl.double() @ gate.double()) < 5e-3
    dgate = gg.grouped_wgrad(dl, feat, None)[0]
    assert _rel(dgate, dl.double().T @ feat.double()) < 1e-5


@pytest.mark.parametrize("rows", [1, 65, 300])
def test_split_weight_gradient_gathers_rows_first(rows):
    """FP32 ``dy`` with ``row_index`` gives the bytes of the gathered operand."""
    from rl_engine.backends.shared.triton.moe import grouped_gelu_gemm as gg

    g = torch.Generator(device="cuda").manual_seed(9)
    x = torch.randn(40, H, generator=g, device="cuda").to(BF)
    dy = torch.randn(rows, 256, generator=g, device="cuda")
    index = torch.randint(40, (rows,), generator=g, device="cuda", dtype=torch.int32)
    got = gg.grouped_wgrad(dy, x, None, row_index=index)
    assert torch.equal(got, gg.grouped_wgrad(dy, x.index_select(0, index), None))
    assert _rel(got[0], dy.double().T @ x[index].double()) < 1e-5
