# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 INT8 linear (RFC #1015 row 22): reference arithmetic and the CUDA kernel."""

from __future__ import annotations

import math
import random
from fractions import Fraction

import pytest
import torch

from rl_engine.backends.cuda.vidu_s3 import int8_linear as K
from rl_engine.reference.vidu_s3 import int8_linear as R


def _kernel_available() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0):
        return False
    try:
        K._extension()
    except RuntimeError:
        return False
    return True


cuda = pytest.mark.skipif(not _kernel_available(), reason="needs SM90+ and the CUDA extension")


def _layer(n: int, k: int, group: int, *, seed: int = 0, device: str = "cpu"):
    g = torch.Generator().manual_seed(seed)
    weight = torch.randint(-127, 128, (n, k), generator=g, dtype=torch.int8)
    scale = torch.rand(n, k // group, generator=g) * 2e-3 + 1e-6
    return weight.to(device), scale.to(device)


def _acts(m: int, k: int, dtype=torch.bfloat16, *, seed: int = 1, device: str = "cpu"):
    g = torch.Generator().manual_seed(seed)
    # a different magnitude per row, as after the released norms and modulations
    x = torch.randn(m, k, generator=g) * torch.logspace(-3, 2, m)[:, None]
    return x.to(dtype).to(device)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view({1: torch.int8, 2: torch.int16, 4: torch.int32}[t.element_size()])


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Equal bytes; a NaN matches any NaN (PyTorch and the kernel write different payloads)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if not a.is_floating_point():
        return torch.equal(a, b)
    nan = torch.isnan(a) & torch.isnan(b)
    return bool((nan | (_bits(a) == _bits(b))).all())


# ----------------------------------------------------------------------------- reference


def _round_f32(v: Fraction) -> float:
    """Round an exact rational to FP32, half to even (normal range)."""
    if v == 0:
        return 0.0
    e = math.floor(math.log2(abs(v)))
    while abs(v) >= Fraction(2) ** (e + 1):
        e += 1
    while abs(v) < Fraction(2) ** e:
        e -= 1
    ulp = Fraction(2) ** (e - 23)
    return float(round(v / ulp) * ulp)  # Fraction.__round__ is half to even


def test_fma32_is_correctly_rounded():
    rng = random.Random(0)
    f32 = lambda v: torch.tensor(v, dtype=torch.float32).item()  # noqa: E731
    cases = []
    for _ in range(400):
        a = float(rng.randint(-(2**21), 2**21))
        b = f32(rng.uniform(1e-9, 1e-3))
        c = f32(rng.uniform(-1, 1) * 10.0 ** rng.randint(-8, 3))
        cases.append((a, b, c))
    # c sits half an ulp from a tie that only the bits below FP64 can break
    cases += [(1.0, f32(2.0**-24), 1.0), (1.0, f32(2.0**-24 + 2.0**-47), 1.0)]
    cases += [(3.0, f32(2.0**-24), 1.0), (-1.0, f32(2.0**-25 + 2.0**-48), 1.0)]
    cases += [(2.0**23 + 1, f32(2.0**-47 + 2.0**-70), 1.0 + 2.0**-23)]
    a, b, c = (torch.tensor(v, dtype=torch.float32) for v in zip(*cases))
    want = [
        _round_f32(Fraction(x) * Fraction(y) + Fraction(z))
        for x, y, z in zip(a.tolist(), b.tolist(), c.tolist())
    ]
    assert R.fma32(a, b, c).tolist() == want


def test_quantize_contract():
    x = torch.zeros(3, 128)
    x[0, :4] = torch.tensor([127.0, 0.5, 1.5, -2.5])  # scale is close to 1
    x[1, 0] = 1e-9  # below the floor
    q, s = R.quantize(x, 64)
    inv = torch.tensor(1.0 / 127.0, dtype=torch.float32)
    assert s.shape == (3, 2) and s.dtype == torch.float32 and q.dtype == torch.int8
    assert s[0, 0] == torch.tensor(127.0) * inv
    assert torch.equal(s[1:], (torch.tensor(1e-6) * inv).expand(2, 2))
    assert q[0, 0] == 127 and q[1].abs().max() == 0 and q[2].abs().max() == 0
    ties = torch.tensor([254.0, 1.0, 3.0, 5.0, -1.0, -3.0]).repeat(11)[:64][None]
    scale = R.quantize(ties, 64)[1].item()
    assert scale == 2.0 and R.quantize(ties, 64)[0][0, :6].tolist() == [127, 0, 2, 2, 0, -2]


def test_scale_is_a_product_not_a_division_by_127():
    amax = torch.rand(4096, generator=torch.Generator().manual_seed(0)) + 1e-3
    x = torch.zeros(4096, 64)
    x[:, 0] = amax
    s = R.quantize(x, 64)[1][:, 0]
    assert torch.equal(s, amax * torch.tensor(1.0 / 127.0, dtype=torch.float32))
    assert not torch.equal(s, amax / 127.0)


def test_non_finite_activations_reach_the_output():
    w, ws = _layer(5, 128, 64)
    x = _acts(3, 128, torch.float32)
    x[1, 3] = math.inf
    x[2, 70] = math.nan
    q, s = R.quantize(x, 64)
    assert math.isinf(s[1, 0]) and math.isnan(s[2, 1])
    assert q[1, 3] == -127 and q[2, 64:128].eq(-127).all()
    y = R.linear(x, w, ws)
    assert torch.isfinite(y[0]).all() and not torch.isfinite(y[1]).any()
    assert torch.isnan(y[2]).all()


def test_matmul_matches_scalar_python():
    m, n, k, g = 3, 5, 256, 64
    w, ws = _layer(n, k, g)
    q, s = R.quantize(_acts(m, k), g)
    y = R.matmul(q, s, w, ws, torch.float32)
    f32 = lambda v: torch.tensor(v, dtype=torch.float32).item()  # noqa: E731
    for i in range(m):
        for j in range(n):
            acc = 0.0
            for b in range(k // g):
                span = slice(b * g, (b + 1) * g)
                dot = sum(int(p) * int(r) for p, r in zip(q[i, span], w[j, span]))
                scale = f32(s[i, b].item() * ws[j, b].item())
                acc = _round_f32(Fraction(dot) * Fraction(scale) + Fraction(acc))
            assert y[i, j].item() == acc


def test_reference_tracks_the_dequantized_product():
    w, ws = _layer(64, 4096, 64)
    x = _acts(8, 4096, torch.float32)
    y = R.linear(x, w, ws).double()
    exact = x.double() @ R.dequantize(w, ws).double().t()
    rel = (y - exact).norm(dim=1) / exact.norm(dim=1)
    assert rel.max() < 0.02  # activation rounding only: about 1 / (2 * 127) per element


def test_released_layers_split_into_whole_groups():
    for spec in R.RELEASED_LAYERS.values():
        assert spec.group in R.GROUP_SIZES and spec.width % spec.group == 0


@pytest.mark.parametrize(
    "shape,groups",
    [((4, 128), 4), ((4, 96), 1), ((4, 256), 1), ((4, 128), 3), ((4, 128), 0)],
)
def test_reference_refuses_other_group_sizes(shape, groups):
    w = torch.zeros(shape, dtype=torch.int8)
    with pytest.raises(ValueError):
        R.check_weight(w, torch.zeros(shape[0], groups))


def test_forward_only_and_fail_closed():
    w, ws = _layer(4, 128, 64)
    x = torch.zeros(1, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA"):
        K.linear(x, w, ws)
    with pytest.raises(RuntimeError, match="forward-only"):
        K.linear(x.requires_grad_(), w, ws)
    with pytest.raises(ValueError, match="does not match"):
        K.linear(torch.zeros(1, 64, dtype=torch.bfloat16), w, ws)


# ----------------------------------------------------------------------------- CUDA kernel


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("group", [64, 128])
@pytest.mark.parametrize("groups", [1, 2, 3, 5])
def test_kernel_matches_reference(dtype, group, groups):
    k = group * groups
    for m, n in ((1, 1), (3, 70), (16, 256), (17, 257), (33, 511), (65, 130), (200, 300)):
        w, ws = _layer(n, k, group, seed=m, device="cuda")
        x = _acts(m, k, dtype, device="cuda")
        q, s = K.quantize(x, group)
        rq, rs = R.quantize(x, group)
        assert _same(q, rq) and _same(s, rs), (m, n)
        assert _same(K.linear(x, w, ws), R.linear(x, w, ws)), (m, n)


@cuda
@pytest.mark.parametrize("layer", sorted(R.RELEASED_LAYERS))
def test_released_shapes(layer):
    n, k, group = R.RELEASED_LAYERS[layer]
    w, ws = _layer(n, k, group, device="cuda")
    x = _acts(130, k, device="cuda")
    want = R.linear(x, w, ws)
    assert _same(K.linear(x, w, ws), want)
    # context-parallel column shard and the pre-quantized path
    q, s = K.quantize(x, group)
    lo, hi = n // 4, n // 2
    shard = K.linear_prequantized(q, s, w[lo:hi], ws[lo:hi], dtype=x.dtype)
    assert _same(shard, want[:, lo:hi])


@cuda
def test_rows_do_not_see_the_batch():
    w, ws = _layer(700, 1088, 64, device="cuda")
    x = _acts(300, 1088, device="cuda")
    full = K.linear(x, w, ws)
    for tile in (32, 64):
        q, s = K.quantize(x, 64)
        assert _same(K.linear_prequantized(q, s, w, ws, dtype=x.dtype, tile_rows=tile), full)
    for i in (0, 15, 16, 127, 128, 299):
        assert _same(K.linear(x[i : i + 1], w, ws), full[i : i + 1])
    perm = torch.randperm(300, generator=torch.Generator().manual_seed(3)).cuda()
    assert _same(K.linear(x[perm], w, ws), full[perm])
    assert _same(K.linear(x.view(3, 100, -1), w, ws), full.view(3, 100, -1))
    cols = torch.randperm(700, generator=torch.Generator().manual_seed(4)).cuda()
    assert _same(K.linear(x, w[cols], ws[cols]), full[:, cols])


@cuda
def test_rows_quantized_in_parts_then_gathered():
    """The refiner's context-parallel order: quantize local rows, gather INT8 + scales, project."""
    w, ws = _layer(320, 4096, 64, device="cuda")
    x = _acts(101, 4096, device="cuda")
    parts = [K.quantize(p, 64) for p in x.split((26, 25, 25, 25))]
    q, s = (torch.cat(t) for t in zip(*parts))
    assert _same(K.linear_prequantized(q, s, w, ws, dtype=x.dtype), K.linear(x, w, ws))


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_extreme_activations(dtype):
    k = 256
    w, ws = _layer(300, k, 64, device="cuda")
    w[0], w[1], w[2] = 127, -127, -128  # largest dots; -128 never ships but must not overflow
    ws[3] = 0.0
    big = torch.finfo(dtype).max
    rows = [
        torch.zeros(k),
        -torch.zeros(k),
        torch.full((k,), 1e-6),
        torch.full((k,), 9.9e-7),
        torch.full((k,), 1e-40),
        torch.full((k,), big),
        torch.full((k,), -big),
        torch.full((k,), 3.0),
        torch.arange(k).float() - 128,
        torch.nn.functional.pad(torch.tensor([math.inf]), (5, k - 6)),
        torch.nn.functional.pad(torch.tensor([-math.inf, 1.0]), (70, k - 72)),
        torch.nn.functional.pad(torch.tensor([math.nan]), (200, k - 201)),
    ]
    x = torch.stack(rows).to(dtype).cuda()
    q, s = K.quantize(x, 64)
    rq, rs = R.quantize(x, 64)
    assert _same(q, rq) and _same(s, rs)
    y = K.linear(x, w, ws)
    assert _same(y, R.linear(x, w, ws))
    assert not y[0].any() and not torch.signbit(y[0]).any()  # +0 for a zero row


@cuda
def test_repeats_and_graph_replay():
    w, ws = _layer(512, 1024, 128, device="cuda")
    x = _acts(140, 1024, device="cuda")
    want = K.linear(x, w, ws)
    assert all(_same(K.linear(x, w, ws), want) for _ in range(5))
    # the released refiner replays its forward from a CUDA graph
    slot = torch.zeros_like(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = K.linear(slot, w, ws)
    slot.copy_(x)
    graph.replay()
    torch.cuda.synchronize()
    assert _same(out, want)


@cuda
def test_layouts():
    w, ws = _layer(100, 128, 64, device="cuda")
    x = _acts(40, 256, device="cuda")
    assert _same(K.linear(x[:, ::2], w, ws), K.linear(x[:, ::2].contiguous(), w, ws))
    flat = torch.zeros(1 + 40 * 128, dtype=x.dtype, device="cuda")
    flat[1:] = x[:, :128].reshape(-1)
    unaligned = flat[1:].view(40, 128)  # starts 2 bytes into an allocation
    assert _same(K.linear(unaligned, w, ws), K.linear(x[:, :128], w, ws))
    assert K.linear(x[:0, :128], w, ws).shape == (0, 100)


@cuda
def test_kernel_refuses_what_it_does_not_support():
    w, ws = _layer(8, 256, 64, device="cuda")
    x = _acts(4, 256, device="cuda")
    q, s = K.quantize(x, 64)
    bf = torch.bfloat16
    for group in (0, 32, 96, 256):
        with pytest.raises(RuntimeError, match="group size"):
            K.quantize(x, group)
    with pytest.raises(RuntimeError, match="multiple of the group"):
        K.quantize(_acts(4, 192, device="cuda"), 128)
    with pytest.raises(ValueError):
        K.quantize(x.double(), 64)
    with pytest.raises(ValueError):
        K.linear_prequantized(q, s, w, ws, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="activation scales"):
        K.linear_prequantized(q, s[:, :2].contiguous(), w, ws, dtype=bf)
    with pytest.raises(RuntimeError, match="contiguous"):
        K.linear_prequantized(q, s, torch.cat((w, w), 1)[:, ::2], ws, dtype=bf)
    with pytest.raises(RuntimeError, match="activation rows"):
        K.linear_prequantized(q.float(), s, w, ws, dtype=bf)
    with pytest.raises(RuntimeError, match="tile_rows"):
        K.linear_prequantized(q, s, w, ws, dtype=bf, tile_rows=48)
    with pytest.raises(RuntimeError, match="16-byte"):
        flat = torch.zeros(8 * 256 + 1, dtype=torch.int8, device="cuda")
        K.linear_prequantized(q, s, flat[1:].view(8, 256), ws, dtype=bf)


@pytest.mark.parametrize("which", ["scales", "weight_scale"])
def test_trainable_scales_are_refused(which):
    w, ws = _layer(4, 128, 64)
    q, scales = torch.zeros(2, 128, dtype=torch.int8), torch.ones(2, 2)
    (scales if which == "scales" else ws).requires_grad_()
    with pytest.raises(RuntimeError, match="forward-only"):
        K.linear_prequantized(q, scales, w, ws, dtype=torch.bfloat16)


@cuda
@pytest.mark.parametrize("skew", [1, 2, 3])
def test_scales_may_start_on_any_float(skew):
    m, n, k, group = 40, 48, 512, 64  # 8 groups: the kernel reads whole quads when it can
    w, ws = _layer(n, k, group, device="cuda")
    q, s = K.quantize(_acts(m, k, device="cuda"), group)

    def shifted(t):
        flat = torch.empty(t.numel() + skew, device=t.device)
        flat[skew:] = t.flatten()
        return flat[skew:].view(t.shape)

    want = K.linear_prequantized(q, s, w, ws, dtype=torch.bfloat16)
    got = K.linear_prequantized(q, shifted(s), w, shifted(ws), dtype=torch.bfloat16)
    assert _same(got, want)


@cuda
def test_more_rows_than_the_grid_holds_are_refused():
    k, rows = 64, 65535 * 32 + 1
    w, ws = _layer(8, k, 64, device="cuda")
    q = torch.zeros(rows, k, dtype=torch.int8, device="cuda")
    s = torch.ones(rows, 1, device="cuda")
    with pytest.raises(RuntimeError, match="project them in parts"):
        K.linear_prequantized(q, s, w, ws, dtype=torch.bfloat16, tile_rows=32)
    whole = K.linear_prequantized(q, s, w, ws, dtype=torch.bfloat16)  # automatic: 64-row tiles
    assert whole.shape == (rows, 8)
