# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The same-bytes rework of the H3 grid projections: ``gemm_f32``, one ``z`` for all ``A``, no
frozen ``dW``, gathers once. Every output and every gradient that is computed equals the plain
``h3-parallel-lora-v2`` program (one GEMM on FP32 copies per product) byte for byte."""

from __future__ import annotations

import functools

import pytest
import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import fixed_fp32_gemm as fx
from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel_lora as pl
from rl_engine.backends.shared.triton.gemm import h3_projection as g
from rl_engine.distributed.algorithms.hierarchical import tree_add

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

F32 = torch.float32

# --- The h3-parallel-lora-v2 program at tp=1 written out, the reference --------------------------


def _f32(t):
    return t.float().contiguous()


def _dx_units(pairs, gemm):
    """FP32 tree over the 8 output units of ``sum dy W``: unit ``j`` of every weight, in order."""

    parts = []
    for j in range(par.UNITS):
        acc = None
        for dy, w in pairs:
            u = dy.shape[1] // par.UNITS
            piece = gemm(dy[:, j * u : (j + 1) * u], w[j * u : (j + 1) * u])
            acc = piece if acc is None else acc + piece
        parts.append(acc)
    return tree_add(parts)


def _column_reference(x, ws, groups, scale, kernel, dys):
    """h3-parallel-lora-v2 at tp=1 written out: one GEMM on FP32 copies per LoRA product."""

    base, x32 = par.kernel_of(kernel), _f32(x)
    outs, lora, low, i = [], [], None, 0
    for a, bs in groups:
        own = list(zip(ws[i:], dys[i:], bs))  # the weights that this A serves
        i += len(bs)
        z = g.gemm(x32, _f32(a), b_t=True)
        for w, _, b in own:
            y = base(x, w, b_t=True, out_dtype=F32) + scale * g.gemm(z, _f32(b), b_t=True)
            outs.append(y.to(x.dtype))
        dz = _dx_units([(dy.float(), _f32(b)) for _, dy, b in own], g.gemm) * scale
        term = g.gemm(dz, _f32(a))
        low = term if low is None else low + term
        lora.append(g.gemm(dz, x32, a_t=True).to(a.dtype))
        lora += [(g.gemm(dy.float(), z, a_t=True) * scale).to(b.dtype) for _, dy, b in own]
    dx = _dx_units(list(zip(dys, ws)), functools.partial(base, out_dtype=F32)) + low
    return outs, [dx.to(x.dtype), *(base(dy, x, a_t=True) for dy in dys), *lora]


def _row_reference(x, w, a, b, scale, dy):
    x32, a32, b32, dy32 = (_f32(t) for t in (x, a, b, dy))
    z = par._units_partial(x32, a32, 1, kernel=g.gemm)
    y = par._units_partial(x, w, 1) + scale * g.gemm(z, b32, b_t=True)
    dz = g.gemm(dy32, b32) * scale
    dx = fx.gemm(dy, w, out_dtype=F32) + g.gemm(dz, a32)
    da, db = g.gemm(dz, x32, a_t=True), g.gemm(dy32, z, a_t=True) * scale
    return y.to(x.dtype), [dx.to(x.dtype), fx.gemm(dy, x, a_t=True), da.to(a.dtype), db.to(b.dtype)]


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


# --- The LoRA projections against the written-out program, bitwise ----------------------------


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


def _run_col(x, ws, groups, dys, frozen_w, kernel):
    xs = x.detach().clone().requires_grad_(True)
    wl = _leaves(ws, frozen=range(len(ws)) if frozen_w else ())
    groups = [(_leaves([a])[0], _leaves(bs)) for a, bs in groups]
    outs = pl.column_parallel_lora_linear(xs, wl, groups, 2.0, kernel=kernel)
    torch.autograd.backward(list(outs), dys)
    flat = [t for a, bs in groups for t in (a, *bs)]
    return [o.detach() for o in outs], [xs.grad, *_grads(wl), *_grads(flat)]


@pytest.mark.parametrize("adapter_dtype", [torch.bfloat16, torch.float32], ids=["a16", "a32"])
@pytest.mark.parametrize(("layout", "kernel"), [("qkv", "projection"), ("ff", "fixed")])
@pytest.mark.parametrize("frozen_w", [False, True], ids=["trainable_w", "frozen_w"])
def test_column_lora_equals_the_written_out_program(adapter_dtype, layout, kernel, frozen_w):
    pytest.importorskip("triton")
    x, ws, abs_, dys = _qkv_case(adapter_dtype, seed=11)
    if layout == "qkv":
        groups = [(a, [b]) for a, b in abs_]
    else:  # ff: one A serves two weights (hidden, gate)
        groups, ws, dys = [(abs_[0][0], [abs_[0][1], abs_[1][1]])], ws[:2], dys[:2]
    outs, grads = _run_col(x, ws, groups, dys, frozen_w, kernel)
    ref_outs, ref_grads = _column_reference(x, ws, groups, 2.0, kernel, dys)
    for i, (o, ro) in enumerate(zip(outs, ref_outs, strict=True)):
        _same(o, ro, f"out{i}")
    n_w = 3 if layout == "qkv" else 2
    for i, (got, want) in enumerate(zip(grads, ref_grads, strict=True)):
        if frozen_w and 1 <= i <= n_w:
            assert got is None, f"frozen weight {i} got a gradient"
        else:
            _same(got, want, f"grad{i}")


@pytest.mark.parametrize("adapter_dtype", [torch.bfloat16, torch.float32], ids=["a16", "a32"])
@pytest.mark.parametrize("frozen", [(), (1,), (0, 1)], ids=["all", "frozen_w", "frozen_x_w"])
def test_row_lora_equals_the_written_out_program(adapter_dtype, frozen):
    pytest.importorskip("triton")
    gen = torch.Generator().manual_seed(12)
    t, k, n, r = 72, 896, 320, 16
    x = torch.randn(t, k, generator=gen).bfloat16().cuda()
    w = (torch.randn(n, k, generator=gen) * k**-0.5).bfloat16().cuda()
    a = (torch.randn(r, k, generator=gen) / r).to(adapter_dtype).cuda()
    b = (torch.randn(n, r, generator=gen) * 0.02).to(adapter_dtype).cuda()
    dy = torch.randn(t, n, generator=gen).bfloat16().cuda()
    leaves = _leaves([x, w, a, b], frozen=frozen)
    y = pl.row_parallel_lora_linear(*leaves, 2.0)
    y.backward(dy)
    grads = _grads(leaves)
    ref_y, ref_grads = _row_reference(x, w, a, b, 2.0, dy)
    _same(y.detach(), ref_y, "y")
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
