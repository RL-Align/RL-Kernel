# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The same-bytes rework of the H3 grid projections: ``gemm_f32``, one ``z`` for all ``A``, no
frozen ``dW``, gathers once. Every output and every gradient that is computed equals the
implementation before the change (kept below, verbatim, as the reference) byte for byte."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import fixed_fp32_gemm as fx
from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel_lora as pl
from rl_engine.backends.shared.triton.gemm import h3_projection as g
from rl_engine.distributed.algorithms.hierarchical import tree_add

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

F32 = torch.float32
_rows_of = pl._rows_of

# --- The LoRA projections before the change (h3-parallel-lora-v2 as merged), the reference ------


def _f32(t: torch.Tensor) -> torch.Tensor:
    return t.float().contiguous()


# --- Column-parallel --------------------------------------------------------------------------


class _BeforeColumn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x, collective, tp, rank, gather, cp_shard, cp_group, scale, layout, kernel, *tensors
    ):
        """``tensors`` = the weight shards, then per group its ``A`` and its ``B`` shards."""
        n_w = layout[0]
        weights, rest = tensors[:n_w], tensors[n_w:]
        groups, i = [], 0
        for count in layout[1:]:
            groups.append((rest[i], rest[i + 1 : i + 1 + count]))
            i += 1 + count
        full_x = collective.all_gather(x) if gather else x
        x32 = _f32(full_x)
        zs = [g.gemm(x32, _f32(a), b_t=True) for a, _ in groups]  # (T, r), one per A
        outs, w_index = [], 0
        for z, (_, bs) in zip(zs, groups):
            for b in bs:
                base = kernel(full_x, weights[w_index], b_t=True, out_dtype=F32)
                low = g.gemm(z, _f32(b), b_t=True)
                outs.append((base + scale * low).to(x.dtype))
                w_index += 1
        ctx.save_for_backward(x, full_x if gather else x, *tensors, *zs)
        ctx.meta = (collective, tp, rank, gather, cp_shard, cp_group, scale, layout)
        ctx.kernel = kernel
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grads):
        collective, tp, rank, gather, cp_shard, cp_group, scale, layout = ctx.meta
        saved = ctx.saved_tensors
        x, full_x = saved[0], saved[1]
        n_w = layout[0]
        weights = saved[2 : 2 + n_w]
        rest = saved[2 + n_w : len(saved) - (len(layout) - 1)]
        zs = saved[len(saved) - (len(layout) - 1) :]
        groups, i = [], 0
        for count in layout[1:]:
            groups.append((rest[i], rest[i + 1 : i + 1 + count]))
            i += 1 + count
        grads = [t.contiguous() for t in grads]
        g32 = [t.float() for t in grads]
        local = par.UNITS // tp

        # base dX: the h3-parallel-v2 units (output block j of every weight, in order)
        units = []
        for j in range(local):
            acc = None
            for grad, w in zip(grads, weights):
                width = grad.shape[1] // local
                piece = ctx.kernel(
                    grad[:, j * width : (j + 1) * width],
                    w[j * width : (j + 1) * width],
                    out_dtype=F32,
                )
                acc = piece if acc is None else acc + piece
            units.append(acc)
        base_partial = tree_add(units)

        # dz per A: the same units over the weights that A serves, then one all-reduce for all
        dz_parts, w_index = [], 0
        for _, bs in groups:
            units = []
            for j in range(local):
                acc = None
                for k, b in enumerate(bs):
                    grad = g32[w_index + k]
                    width = grad.shape[1] // local
                    piece = g.gemm(
                        grad[:, j * width : (j + 1) * width],
                        _f32(b)[j * width : (j + 1) * width],
                    )
                    acc = piece if acc is None else acc + piece
                units.append(acc)
            dz_parts.append(tree_add(units))
            w_index += len(bs)
        dz_all = torch.cat(dz_parts, dim=1)
        if tp > 1:
            base_partial = (
                collective.reduce_scatter(base_partial)
                if gather
                else collective.all_reduce(base_partial)
            )
            dz_all = collective.all_reduce(dz_all)
        dz_all = dz_all * scale
        dzs = dz_all.split([a.shape[0] for a, _ in groups], dim=1)

        # dX = base + sum over A of dz A (in group order), one rounding
        low = None
        for dz, (a, _) in zip(dzs, groups):
            term = g.gemm(dz.contiguous(), _f32(a))
            low = term if low is None else low + term
        if gather:
            low = _rows_of(low, tp, rank)
        dx = (base_partial + low).to(x.dtype)

        rows_x = par._cp_rows(full_x, cp_shard, cp_group)
        rows_x32 = _f32(rows_x)
        dws = [
            ctx.kernel(par._cp_rows(grad, cp_shard, cp_group), rows_x, a_t=True) for grad in grads
        ]
        lora_grads, w_index = [], 0
        for dz, z, (a, bs) in zip(dzs, zs, groups):
            rows_dz = par._cp_rows(dz.contiguous(), cp_shard, cp_group)
            lora_grads.append(g.gemm(rows_dz, rows_x32, a_t=True).to(a.dtype))  # dA (r, K)
            rows_z = par._cp_rows(z, cp_shard, cp_group)
            for b in bs:
                rows_g = par._cp_rows(g32[w_index], cp_shard, cp_group)
                lora_grads.append((g.gemm(rows_g, rows_z, a_t=True) * scale).to(b.dtype))
                w_index += 1
        return (dx, None, None, None, None, None, None, None, None, None, *dws, *lora_grads)


def before_column(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    groups: Sequence[tuple[torch.Tensor, Sequence[torch.Tensor]]],
    scale: float,
    collective=None,
    tp: int = 1,
    rank: int = 0,
    gather: bool = False,
    cp_shard=None,
    cp_group=None,
    kernel: str = "projection",
):
    """``column_parallel_linear`` with LoRA: ``groups`` = ``[(A, [B shard per weight]), ...]``.

    ``kernel`` picks the base GEMM as in ``parallel.column_parallel_linear`` (``"fixed"`` for
    gate/up).

    The ``B`` shards of all groups, in order, line up with ``weights``; an ``A`` serves the
    weights of its group (Q, K and V one each; the hidden and gate halves of the FFN-in share
    one). Returns one output per weight.
    """

    if tp > 1 and collective is None:
        raise ValueError("tp > 1 needs a collective")
    n_b = sum(len(bs) for _, bs in groups)
    if n_b != len(weights):
        raise ValueError(f"{len(weights)} weights but {n_b} B shards")
    for w, b in zip(weights, (b for _, bs in groups for b in bs)):
        if b.shape[0] != w.shape[0]:
            raise ValueError(f"B shard rows {b.shape[0]} differ from the weight's {w.shape[0]}")
    par.check_column_widths(weights, tp)
    gather = gather and tp > 1  # one rank holds every row already
    layout = (len(weights),) + tuple(len(bs) for _, bs in groups)
    flat = [t for a, bs in groups for t in (a, *bs)]
    return _BeforeColumn.apply(
        x.contiguous(),
        collective,
        tp,
        rank,
        gather,
        cp_shard,
        cp_group,
        scale,
        layout,
        par.kernel_of(kernel),
        *weights,
        *flat,
    )


# --- Row-parallel -----------------------------------------------------------------------------


class _BeforeRow(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, a, b, collective, tp, rank, scatter, cp_shard, cp_group, scale):
        base = par._units_partial(x, w, tp)  # the rows' kernel (O / down)
        z = par._units_partial(_f32(x), _f32(a), tp, kernel=g.gemm)  # (T, r), FP32 operands
        if tp > 1:
            base = collective.reduce_scatter(base) if scatter else collective.all_reduce(base)
            z = collective.all_reduce(z)
        z_rows = _rows_of(z, tp, rank) if scatter else z
        y = (base + scale * g.gemm(z_rows.contiguous(), _f32(b), b_t=True)).to(x.dtype)
        ctx.save_for_backward(x, w, a, b, z)
        ctx.meta = (collective, tp, scatter, cp_shard, cp_group, scale)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, w, a, b, z = ctx.saved_tensors
        collective, tp, scatter, cp_shard, cp_group, scale = ctx.meta
        if scatter:
            grad = collective.all_gather(grad.contiguous())
        grad = grad.contiguous()
        g32 = grad.float()
        dz = g.gemm(g32, _f32(b)) * scale  # (T, r): reduction over N, not sharded
        dx = (fx.gemm(grad, w, out_dtype=F32) + g.gemm(dz, _f32(a))).to(x.dtype)
        rows_g = par._cp_rows(grad, cp_shard, cp_group)
        rows_x = par._cp_rows(x, cp_shard, cp_group)
        dw = fx.gemm(rows_g, rows_x, a_t=True)
        rows_g32 = par._cp_rows(g32, cp_shard, cp_group)
        da = g.gemm(par._cp_rows(dz, cp_shard, cp_group), _f32(rows_x), a_t=True).to(a.dtype)
        db = (g.gemm(rows_g32, par._cp_rows(z, cp_shard, cp_group), a_t=True) * scale).to(b.dtype)
        return dx, dw, da, db, None, None, None, None, None, None, None


def before_row(
    x: torch.Tensor,
    w_shard: torch.Tensor,
    a_shard: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    collective=None,
    tp: int = 1,
    rank: int = 0,
    scatter: bool = False,
    cp_shard=None,
    cp_group=None,
):
    """``row_parallel_linear`` with LoRA: ``a_shard (r, K/tp)`` cut like ``w_shard``; ``b (N, r)``
    held whole."""

    if x.dim() != 2 or x.shape[1] != w_shard.shape[1] or a_shard.shape[1] != w_shard.shape[1]:
        raise ValueError("row_parallel_lora_linear needs x, w_shard and a_shard with K/tp columns")
    if b.shape[0] != w_shard.shape[0] or b.shape[1] != a_shard.shape[0]:
        raise ValueError("B must be (N, r) for w_shard (N, K/tp) and a_shard (r, K/tp)")
    if tp > 1 and collective is None:
        raise ValueError("tp > 1 needs a collective")
    scatter = scatter and tp > 1  # one rank holds every row already
    return _BeforeRow.apply(
        x.contiguous(),
        w_shard,
        a_shard,
        b,
        collective,
        tp,
        rank,
        scatter,
        cp_shard,
        cp_group,
        scale,
    )


# --- gemm_f32 -------------------------------------------------------------------------------------


def _t(shape, dtype, seed, transpose=False):
    gen = torch.Generator().manual_seed(seed)
    t = torch.randn(*shape, generator=gen).to(dtype).cuda()
    return t.t() if transpose else t


@pytest.mark.parametrize("dt_a", [torch.bfloat16, torch.float32], ids=["a16", "a32"])
@pytest.mark.parametrize("dt_b", [torch.bfloat16, torch.float32], ids=["b16", "b32"])
@pytest.mark.parametrize("a_t", [False, True], ids=["a", "aT"])
@pytest.mark.parametrize("b_t", [False, True], ids=["b", "bT"])
@pytest.mark.parametrize(("m", "n", "k"), [(2148, 64, 5376), (37, 19, 101), (130, 192, 896)])
def test_gemm_f32_is_gemm_on_fp32_copies(dt_a, dt_b, a_t, b_t, m, n, k):
    pytest.importorskip("triton")
    a = _t((k, m) if a_t else (m, k), dt_a, 1)
    b = _t((n, k) if b_t else (k, n), dt_b, 2)
    got = g.gemm_f32(a, b, a_t=a_t, b_t=b_t)
    want = g.gemm(a.float().contiguous(), b.float().contiguous(), a_t=a_t, b_t=b_t)
    assert got.dtype == F32 and torch.equal(got.view(torch.int32), want.view(torch.int32))


def test_gemm_f32_reads_strided_views_and_rounds_once():
    pytest.importorskip("triton")
    wide = _t((300, 3 * 64), torch.bfloat16, 3)
    a = wide[:, 64:128]  # a column block: row stride 192
    b = _t((64, 70), torch.float32, 4)
    got = g.gemm_f32(a, b, out_dtype=torch.bfloat16)
    want = g.gemm(a.float().contiguous(), b, out_dtype=torch.bfloat16)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize(
    ("dt_a", "dt_b"),
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
    ],
    ids=["b16-b16", "b16-f32", "f32-b16"],
)
def test_gemm_f32_is_fp32_arithmetic(dt_a, dt_b):
    """Within FP32's error of the FP64 product, which a TF32 dot of an FP32 operand is not (about
    1e-4), for values whose low mantissa bits matter."""

    pytest.importorskip("triton")
    a, b = _t((130, 896), dt_a, 6), _t((896, 70), dt_b, 7)
    want = a.double() @ b.double()
    error = float((g.gemm_f32(a, b).double() - want).norm() / want.norm())
    assert error < 5e-6, error


@pytest.mark.parametrize(
    ("version", "capability", "copies"),
    [
        ("3.7.1", (10, 0), True),
        ("3.8.0", (10, 0), False),
        ("3.8.0+cu130", (10, 0), False),
        ("3.7.1", (9, 0), False),
        ("4.0.0", (10, 0), False),
    ],
)
def test_only_the_affected_triton_and_gpu_copy(monkeypatch, version, capability, copies):
    pytest.importorskip("triton")
    monkeypatch.setattr(g.triton, "__version__", version)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: capability)
    g._ieee_dot_needs_fp32_loads.cache_clear()
    try:
        assert g._ieee_dot_needs_fp32_loads(0) is copies
    finally:
        g._ieee_dot_needs_fp32_loads.cache_clear()


def test_gemm_f32_refuses_other_dtypes():
    a = torch.zeros(4, 4, dtype=torch.float16, device="cuda")
    with pytest.raises(TypeError):
        g.gemm_f32(a, a)


@pytest.mark.parametrize("ranks", [(64, 64, 64), (16, 48, 64), (8,)])
@pytest.mark.parametrize("t", [2148, 37])
def test_one_z_for_all_a_is_each_a_call(ranks, t):
    """``x [A_q; A_k; A_v]^T``: each output column's program walks K exactly as the call per A."""

    pytest.importorskip("triton")
    x = _t((t, 640), torch.bfloat16, 5)
    a_s = [_t((r, 640), torch.bfloat16, 10 + i) for i, r in enumerate(ranks)]
    z_all = g.gemm_f32(x, torch.cat(a_s), b_t=True)
    for z, a in zip(z_all.split(list(ranks), dim=1), a_s, strict=True):
        want = g.gemm(x.float().contiguous(), a.float().contiguous(), b_t=True)
        assert torch.equal(z.view(torch.int32), want.view(torch.int32))


# --- The LoRA projections: after == before, bitwise -------------------------------------------


def _leaves(tensors, frozen=()):
    return [t.detach().clone().requires_grad_(i not in frozen) for i, t in enumerate(tensors)]


def _grads(leaves):
    return [None if t.grad is None else t.grad for t in leaves]


def _same(a, b, name):
    assert (a is None) == (b is None), name
    if a is not None:
        assert a.dtype == b.dtype and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        ), name


def _qkv_case(adapter_dtype, seed, t=72, k=512, n=256, r=16):
    gen = torch.Generator().manual_seed(seed)

    def rnd(*shape, s=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=gen) * s).to(dtype).cuda()

    x = rnd(t, k)
    ws = [rnd(n, k, s=k**-0.5) for _ in range(3)]
    abs_ = [(rnd(r, k, s=1 / r, dtype=adapter_dtype), rnd(n, r, s=0.02, dtype=adapter_dtype))]
    abs_ += [
        (rnd(r, k, s=1 / r, dtype=adapter_dtype), rnd(n, r, s=0.02, dtype=adapter_dtype))
        for _ in range(2)
    ]
    dys = [rnd(t, n) for _ in range(3)]
    return x, ws, abs_, dys


def _run_col(fn, x, ws, abs_, dys, frozen_w, layout, kernel):
    xs = x.detach().clone().requires_grad_(True)
    wl = _leaves(ws, frozen=range(len(ws)) if frozen_w else ())
    lora = [_leaves(ab) for ab in abs_]
    if layout == "qkv":
        groups = [(a, [b]) for a, b in lora]
    else:  # ff: one A serves two weights (hidden, gate)
        groups = [(lora[0][0], [lora[0][1], lora[1][1]])]
        wl = wl[:2]
    outs = fn(xs, wl, groups, 2.0, kernel=kernel)
    torch.autograd.backward(list(outs), dys[: len(outs)])
    flat = [t for a, bs in groups for t in (a, *bs)]
    return [o.detach() for o in outs], [xs.grad, *_grads(wl), *_grads(flat)]


@pytest.mark.parametrize("adapter_dtype", [torch.bfloat16, torch.float32], ids=["a16", "a32"])
@pytest.mark.parametrize(("layout", "kernel"), [("qkv", "projection"), ("ff", "fixed")])
@pytest.mark.parametrize("frozen_w", [False, True], ids=["trainable_w", "frozen_w"])
def test_column_lora_equals_before(adapter_dtype, layout, kernel, frozen_w):
    pytest.importorskip("triton")
    case = _qkv_case(adapter_dtype, seed=11)
    outs, grads = _run_col(pl.column_parallel_lora_linear, *case, frozen_w, layout, kernel)
    ref_outs, ref_grads = _run_col(before_column, *case, False, layout, kernel)
    for i, (o, ro) in enumerate(zip(outs, ref_outs, strict=True)):
        _same(o, ro, f"out{i}")
    n_w = 3 if layout == "qkv" else 2
    for i, (got, want) in enumerate(zip(grads, ref_grads, strict=True)):
        if frozen_w and 1 <= i <= n_w:
            assert got is None, f"frozen weight {i} got a gradient"
        else:
            _same(got, want, f"grad{i}")


def _run_row(fn, x, w, a, b, dy, frozen):
    leaves = _leaves([x, w, a, b], frozen=frozen)
    y = fn(*leaves, 2.0)
    y.backward(dy)
    return y.detach(), _grads(leaves)


@pytest.mark.parametrize("adapter_dtype", [torch.bfloat16, torch.float32], ids=["a16", "a32"])
@pytest.mark.parametrize("frozen", [(), (1,), (0, 1)], ids=["all", "frozen_w", "frozen_x_w"])
def test_row_lora_equals_before(adapter_dtype, frozen):
    pytest.importorskip("triton")
    gen = torch.Generator().manual_seed(12)
    t, k, n, r = 72, 896, 320, 16
    x = torch.randn(t, k, generator=gen).bfloat16().cuda()
    w = (torch.randn(n, k, generator=gen) * k**-0.5).bfloat16().cuda()
    a = (torch.randn(r, k, generator=gen) / r).to(adapter_dtype).cuda()
    b = (torch.randn(n, r, generator=gen) * 0.02).to(adapter_dtype).cuda()
    dy = torch.randn(t, n, generator=gen).bfloat16().cuda()
    y, grads = _run_row(pl.row_parallel_lora_linear, x, w, a, b, dy, frozen)
    ref_y, ref_grads = _run_row(before_row, x, w, a, b, dy, ())
    _same(y, ref_y, "y")
    for i, (got, want) in enumerate(zip(grads, ref_grads, strict=True)):
        if i in frozen:
            assert got is None, i
        else:
            _same(got, want, f"grad{i}")


@pytest.mark.parametrize("kind", ["col", "row"])
def test_base_projection_skips_only_the_frozen_weight_gradient(kind):
    pytest.importorskip("triton")
    gen = torch.Generator().manual_seed(13)
    x = torch.randn(40, 512, generator=gen).bfloat16().cuda()
    w = (torch.randn(256, 512, generator=gen) * 0.05).bfloat16().cuda()
    dy = torch.randn(40, 256, generator=gen).bfloat16().cuda()

    def run(trainable):
        xs = x.clone().requires_grad_(True)
        ws = w.clone().requires_grad_(trainable)
        y = (
            par.column_parallel_linear(xs, [ws])[0]
            if kind == "col"
            else par.row_parallel_linear(xs, ws)
        )
        y.backward(dy)
        return y.detach(), xs.grad, ws.grad

    y1, dx1, dw1 = run(True)
    y0, dx0, dw0 = run(False)
    _same(y0, y1, "y")
    _same(dx0, dx1, "dx")
    assert dw1 is not None and dw0 is None
