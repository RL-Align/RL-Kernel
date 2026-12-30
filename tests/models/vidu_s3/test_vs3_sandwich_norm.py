# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row 16 (+ row 15 fused forms): strict sandwich RMSNorm vs the golden, on CUDA."""

from __future__ import annotations

import pytest
import torch

from rl_engine.reference.vidu_s3 import ops

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
BF = torch.bfloat16
H = 4096
ORDERS = ("pro", "mini")


def _sn():
    from rl_engine.backends.cuda.vidu_s3 import sandwich_norm

    return sandwich_norm


def _rand(*shape, seed=0, scale=3.0, dtype=BF):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).to(dtype).cuda()


def _table(rows, seed=1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = torch.empty(rows, 4, H)
    t[:, 0::2] = 1 + 0.1 * torch.randn(rows, 2, H, generator=g)
    t[:, 1::2] = torch.tanh(0.5 * torch.randn(rows, 2, H, generator=g))
    return t.to(BF).cuda()


def test_order_for_matches_numerics():
    from rl_engine.models.vidu_s3.config import NUMERICS

    sn = _sn()
    assert sn.order_for(NUMERICS["avatar-pro"].rmsnorm_weight_in_fp32) == "pro"
    assert sn.order_for(NUMERICS["avatar-mini"].rmsnorm_weight_in_fp32) == "mini"
    assert sn.order_for(NUMERICS["editing-mini"].rmsnorm_weight_in_fp32) == "mini"


@cuda
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("tokens", [16, 25, 77, 1024])
def test_forward_bitwise_vs_golden(order, tokens):
    sn = _sn()
    x, y = _rand(tokens, H, seed=tokens), _rand(tokens, H, seed=tokens + 1)
    table = _table(3)
    fp32_w = order == "mini"
    assert torch.equal(sn.rms_norm(x, order=order), ops.rms_norm(x, None, weight_in_fp32=fp32_w))
    for row, comp in ((0, 0), (2, 2)):
        assert torch.equal(
            sn.modulate(x, table, row, comp, order=order),
            ops.modulate(x, table[row, comp], weight_in_fp32=fp32_w),
        )
    for row, comp in ((1, 1), (2, 3)):
        assert torch.equal(
            sn.gated_residual(x, y, table, row, comp, order=order),
            ops.gated_residual(x, y, table[row, comp], weight_in_fp32=fp32_w),
        )


@cuda
@pytest.mark.parametrize("order", ORDERS)
def test_fp32_table_is_the_same_forward(order):
    sn = _sn()
    x = _rand(64, H)
    table = _table(2)
    assert torch.equal(
        sn.modulate(x, table, 1, 2, order=order),
        sn.modulate(x, table.float(), 1, 2, order=order),
    )


@cuda
@pytest.mark.parametrize("order", ORDERS)
def test_backward_sub_batch_invariance(order):
    """Eager ``pro`` dx depends on the row count; ours must not."""
    sn = _sn()
    x, y = _rand(1024, H, seed=18), _rand(1024, H, seed=19)
    table = _table(3)
    cot = _rand(1024, H, seed=20, scale=1.0)

    def dy(lo, hi):
        _, g, _ = _grads_with(
            lambda y_: sn.gated_residual(x[lo:hi], y_, table, 2, 1, order=order),
            cot[lo:hi],
            y[lo:hi],
        )
        return g[0]

    full = dy(0, 1024)
    for lo, hi in ((5, 9), (0, 10), (5, 16), (100, 164), (1000, 1024)):
        assert torch.equal(dy(lo, hi), full[lo:hi])


@cuda
@pytest.mark.parametrize("order", ORDERS)
def test_batch_position_and_packing_invariance(order):
    sn = _sn()
    x, y = _rand(300, H, seed=3), _rand(300, H, seed=4)
    table = _table(4)
    full = sn.rms_norm(x, order=order)
    for i in (0, 7, 299):
        assert torch.equal(sn.rms_norm(x[i : i + 1], order=order), full[i : i + 1])
    # Fewer than 16 rows (PyTorch's reduce launches differently there) give the same rows.
    assert torch.equal(sn.rms_norm(x[:7], order=order), full[:7])
    # Packing: video (row 2), audio (row 3), caption (row 0) in one launch.
    sizes = (200, 25, 75)
    rows = (2, 3, 0)
    index = torch.cat([torch.full((n,), r, dtype=torch.int64) for n, r in zip(sizes, rows)]).cuda()
    packed = sn.gated_residual(x, y, table, index, 1, order=order)
    start = 0
    for n, r in zip(sizes, rows):
        alone = sn.gated_residual(
            x[start : start + n], y[start : start + n], table, r, 1, order=order
        )
        assert torch.equal(packed[start : start + n], alone)
        start += n


def _grads(fn, *tensors):
    leaves = [t.detach().clone().requires_grad_(True) for t in tensors]
    out = fn(*leaves)
    g = torch.Generator(device="cpu").manual_seed(11)
    cot = torch.randn(out.shape, generator=g).to(out.dtype).to(out.device)
    out.backward(cot)
    return out, [leaf.grad for leaf in leaves], cot


@cuda
@pytest.mark.parametrize("order", ORDERS)
def test_backward_deterministic_and_row_invariant(order):
    sn = _sn()
    x, y = _rand(257, H, seed=5), _rand(257, H, seed=6)
    table = _table(3).float()
    index = (torch.arange(257) % 3).cuda()

    def f(x, y, t):
        return sn.gated_residual(x, y, t, index, 3, order=order)

    _, g1, _ = _grads(f, x, y, table)
    _, g2, _ = _grads(f, x, y, table)
    for a, b in zip(g1, g2):
        assert torch.equal(a, b)
    # dy of a row does not depend on the other rows.
    cot = _grads(f, x, y, table)[2]
    _, g_one, _ = _grads_with(
        lambda x, y, t: sn.gated_residual(x, y, t, index[5:6], 3, order=order),
        cot[5:6],
        x[5:6],
        y[5:6],
        table,
    )
    assert torch.equal(g_one[1], g1[1][5:6])
    assert torch.equal(g_one[0], g1[0][5:6])


def _grads_with(fn, cot, *tensors):
    leaves = [t.detach().clone().requires_grad_(True) for t in tensors]
    out = fn(*leaves)
    out.backward(cot)
    return out, [leaf.grad for leaf in leaves], cot


@cuda
def test_mini_dx_dy_are_eager_autograd():
    """Reuse contract (mini): only the table gradient differs from eager autograd."""
    sn = _sn()
    order = "mini"
    x, y = _rand(96, H, seed=15), _rand(96, H, seed=16)
    table = _table(3)
    index = (torch.arange(96) % 3).cuda()
    cot = _rand(96, H, seed=17, scale=1.0)
    _, ours, _ = _grads_with(
        lambda x, y, t: sn.gated_residual(x, y, t, index, 1, order=order), cot, x, y, table
    )
    _, eager, _ = _grads_with(
        lambda x, y, t: ops.gated_residual(x, y, t[index, 1], weight_in_fp32=order == "mini"),
        cot,
        x,
        y,
        table,
    )
    assert torch.equal(ours[0], eager[0]) and torch.equal(ours[1], eager[1])
    _, ours, _ = _grads_with(lambda x, t: sn.modulate(x, t, 2, 0, order=order), cot, x, table)
    _, eager, _ = _grads_with(
        lambda x, t: ops.modulate(x, t[2, 0], weight_in_fp32=order == "mini"), cot, x, table
    )
    assert torch.equal(ours[0], eager[0])


@cuda
@pytest.mark.parametrize("order", ORDERS)
def test_table_grad_packing_invariant(order):
    sn = _sn()
    x = _rand(300, H, seed=7)
    table = _table(3).float()
    index = torch.cat([torch.full((200,), 2), torch.full((100,), 0)]).cuda()
    cot = _rand(300, H, seed=8, scale=1.0)
    _, (_, gt_packed), _ = _grads_with(
        lambda x, t: sn.modulate(x, t, index, 0, order=order), cot, x, table
    )
    _, (_, gt_video), _ = _grads_with(
        lambda x, t: sn.modulate(x, t, 2, 0, order=order), cot[:200], x[:200], table
    )
    assert torch.equal(gt_packed[2], gt_video[2])
    assert torch.count_nonzero(gt_packed[:, 1:]) == 0


@cuda
@pytest.mark.parametrize("order", ORDERS)
def test_backward_accuracy_vs_fp64(order):
    sn = _sn()
    x, y = _rand(64, H, seed=12), _rand(64, H, seed=13)
    table = _table(2).float()
    index = (torch.arange(64) % 2).cuda()
    cot = _rand(64, H, seed=14, scale=1.0)

    def ref(x, y, t):
        y64 = y
        n = y64 * torch.rsqrt(y64.square().mean(-1, keepdim=True) + 1e-6)
        return x + n * t[index, 1]

    _, ours, _ = _grads_with(
        lambda x, y, t: sn.gated_residual(x, y, t, index, 1, order=order), cot, x, y, table
    )
    _, exact, _ = _grads_with(ref, cot.double(), x.double(), y.double(), table.double())
    _, eager, _ = _grads_with(
        lambda x, y, t: ops.gated_residual(x, y, t[index, 1], weight_in_fp32=order == "mini"),
        cot,
        x,
        y,
        table.to(BF),
    )
    for name, o, e, b in zip(("x", "y", "table"), ours, exact, eager):
        err = (o.double() - e).abs().max().item()
        err_eager = (b.double() - e).abs().max().item()
        scale = e.abs().max().item()
        assert err <= max(err_eager, 1e-6 * scale) * 1.01 + 1e-12, (name, err, err_eager)


@cuda
def test_rejects_bad_inputs():
    sn = _sn()
    with pytest.raises(TypeError):
        sn.rms_norm(_rand(4, H).float(), order="pro")
    with pytest.raises(ValueError):
        sn.modulate(_rand(4, H), _table(2)[:, :, :-1], 0, 0, order="pro")
    with pytest.raises(ValueError):
        sn.rms_norm(_rand(4, H), order="other")
    with pytest.raises(IndexError):
        sn.modulate(_rand(4, H), _table(2), torch.tensor([0, 1, 2, 0]).cuda(), 0, order="pro")
    with pytest.raises(ValueError):
        sn.modulate(_rand(4, H), _table(2), 0, 4, order="pro")


@cuda
@pytest.mark.parametrize("hidden", [128, 256, 2048, 4096])
def test_pro_statistics_do_not_depend_on_the_row_count(hidden):
    """Compare the fp32 statistic: bf16 rounding hides most one-ulp changes of it."""
    sn = _sn()
    x = _rand(300, hidden, seed=1)
    out, rstd = sn.pro_norm(x)
    for rows in (1, 2, 3, 5, 8, 15, 16, 17, 25, 77):
        for start in (0, 7, 300 - rows):
            part, part_rstd = sn.pro_norm(x[start : start + rows])
            assert torch.equal(part_rstd, rstd[start : start + rows])
            assert torch.equal(part, out[start : start + rows])
    # The order is the one eager uses for 16 rows or more.
    x32 = x.float()
    eager = torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + 1e-6)
    assert torch.equal(rstd, eager)
    assert torch.equal(out, (x32 * eager).to(x.dtype))


@cuda
def test_pro_norm_refuses_other_widths():
    sn = _sn()
    for hidden in (64, 384):
        with pytest.raises(ValueError, match="power-of-two"):
            sn.pro_norm(_rand(4, hidden))


@pytest.mark.parametrize("hidden", [0, 64])
def test_pro_norm_refuses_a_width_below_one_strip(hidden):
    with pytest.raises(ValueError, match="power-of-two width"):
        _sn().pro_norm(torch.zeros(2, hidden, dtype=BF))


def test_pro_norm_trains_on_the_cpu():
    x = torch.randn(5, 256, generator=torch.Generator().manual_seed(1)).to(BF)
    g = torch.randn(5, 256, generator=torch.Generator().manual_seed(2)).to(BF)
    leaf = x.clone().requires_grad_(True)
    _sn().rms_norm(leaf, order="pro").backward(g)
    ref = x.double().requires_grad_(True)
    (ref * torch.rsqrt(ref.square().mean(-1, keepdim=True) + 1e-6)).backward(g.double())
    assert (leaf.grad.double() - ref.grad).norm() / ref.grad.norm() < 1e-2
    one = x[2:3].clone().requires_grad_(True)
    _sn().rms_norm(one, order="pro").backward(g[2:3])
    assert leaf.grad.dtype == BF and torch.equal(one.grad, leaf.grad[2:3])


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_pro_norm_runs_on_a_gpu_that_is_not_the_current_one():
    x, table = _rand(9, H, seed=3), _table(3)
    index = torch.arange(9, device="cuda") % 3
    want = _grads(lambda a, t: _sn().modulate(a, t, index, 0, order="pro"), x, table)
    far = _grads(
        lambda a, t: _sn().modulate(a, t, index.to("cuda:1"), 0, order="pro"),
        x.to("cuda:1"),
        table.to("cuda:1"),
    )
    assert torch.cuda.current_device() == 0
    pairs = zip([want[0], *want[1]], [far[0], *far[1]], strict=True)
    assert all(torch.equal(a, b.to("cuda:0")) for a, b in pairs)
