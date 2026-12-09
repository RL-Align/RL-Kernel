# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""``h3-base-gemm-v1``: the grid's base GEMMs on quack give the same bytes as the Triton launches.

CPU: the backend choice (``RL_KERNEL_H3_BASE_GEMM``) and quack's layout predicate. GPU (SM100 with
quack): ``base_gemm.gemm`` / ``projection`` equal ``fixed_fp32_gemm.gemm`` / ``h3_projection.gemm``
bit for bit at the grid's shapes and at odd ones, for every transpose, a strided unit view and both
output dtypes; layouts quack cannot take, and a bias, run the Triton launch.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import base_gemm as bg
from rl_engine.backends.cuda.model_specific.minimax_h3 import fixed_fp32_gemm as fx
from rl_engine.backends.shared.triton.gemm import h3_projection as g


@pytest.fixture(autouse=True)
def _fresh_choice():
    bg._resolve.cache_clear()
    bg._capability.cache_clear()
    yield
    bg._resolve.cache_clear()
    bg._capability.cache_clear()


class TestBackendChoice:
    def test_settings(self, monkeypatch):
        monkeypatch.setattr(bg, "_quack_gemm", lambda: object())
        assert bg._resolve("auto", (10, 0)) == "quack"
        assert bg._resolve("auto", (9, 0)) == "triton"  # not checked on Hopper yet
        assert bg._resolve("quack", (9, 0)) == "quack"
        assert bg._resolve("triton", (10, 0)) == "triton"
        with pytest.raises(ValueError, match="expected one of"):
            bg._resolve("fast", (10, 0))

    def test_without_quack(self, monkeypatch):
        def missing():
            raise ImportError("no quack")

        monkeypatch.setattr(bg, "_quack_gemm", missing)
        assert bg._resolve("auto", (10, 0)) == "triton"
        with pytest.raises(RuntimeError, match="quack is not importable"):
            bg._resolve("quack", (10, 0))

    def test_the_capability_is_queried_once_per_device(self, monkeypatch):
        queried = []

        def capability(index):
            queried.append(index)
            return (10, 0) if index == 0 else (9, 0)

        monkeypatch.setattr(bg.torch.cuda, "get_device_capability", capability)
        monkeypatch.setattr(bg.torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(bg, "_quack_gemm", lambda: object())
        monkeypatch.setenv(bg.ENV, "auto")
        for device in (None, 0, "cuda", "cuda:0", torch.device("cuda", 0)) * 3:
            assert bg.backend(device) == "quack"
        assert bg.backend(1) == bg.backend("cuda:1") == "triton"  # auto: not checked on SM90
        assert queried == [0, 1]
        monkeypatch.setenv(bg.ENV, "triton")  # the setting is still read on every call
        assert bg.backend(0) == "triton"
        assert queried == [0, 1]

    def test_unit_gemms_declines_what_it_cannot_batch(self, monkeypatch):
        x = torch.zeros(16, 64, dtype=torch.bfloat16)
        w = torch.zeros(32, 64, dtype=torch.bfloat16)
        assert bg.unit_gemms(x, w, 4) is None  # CPU operands: quack does not apply
        cuda_like = []
        monkeypatch.setattr(bg, "_quack_applies", lambda *a: cuda_like.append(a) or True)
        monkeypatch.setattr(bg.torch.cuda, "current_device", lambda: None)
        monkeypatch.setattr(bg, "_quack_gemm", lambda: lambda a, b, **k: ("batched", a, b))
        assert bg.unit_gemms(x, w, 1) is None  # one unit: nothing to batch
        assert bg.unit_gemms(x, w, 16) is None  # width 4: unit starts not 16-byte aligned
        assert bg.unit_gemms(x[:, :60], w[:, :60], 4) is None  # width 15
        assert bg.unit_gemms(x.float(), w.float(), 4) is None
        assert bg.unit_gemms(x.t().contiguous().t(), w, 4) is None  # x not unit-strided in K
        assert not cuda_like
        tag, a, b = bg.unit_gemms(x, w, 4)
        assert tag == "batched" and a.shape == (4, 16, 16) and b.shape == (4, 16, 32)
        assert a.stride() == (16, 64, 1) and b.stride() == (16, 1, 64)  # views, no copy
        assert a.data_ptr() == x.data_ptr() and b.data_ptr() == w.data_ptr()
        for i in range(4):
            assert torch.equal(a[i], x[:, i * 16 : (i + 1) * 16])
            assert torch.equal(b[i], w[:, i * 16 : (i + 1) * 16].t())
        wk = w.t().contiguous()  # (K, N): a column-parallel dX's weight
        assert bg.unit_gemms(x, wk, 4) is None and bg.unit_gemms(x, w, 4, b_t=False) is None
        tag, a, b = bg.unit_gemms(x, wk, 4, b_t=False)
        assert b.shape == (4, 16, 32) and b.stride() == (16 * 32, 32, 1)
        assert b.data_ptr() == wk.data_ptr()
        for i in range(4):
            assert torch.equal(b[i], wk[i * 16 : (i + 1) * 16])
        monkeypatch.setattr(bg, "BATCHED_UNITS", False)
        assert bg.unit_gemms(x, w, 4) is None

    def test_tma_layout(self):
        x = torch.zeros(16, 32, dtype=torch.bfloat16)
        assert bg._tma_layout(x) and bg._tma_layout(x.t())
        assert bg._tma_layout(x[:, 8:])  # a unit view: row stride 32
        assert not bg._tma_layout(torch.zeros(7, 7, dtype=torch.bfloat16))  # stride 7
        assert not bg._tma_layout(x[:, 1:])  # start not 16-byte aligned
        assert not bg._tma_layout(x[::2, ::2])  # no unit stride


def _quack_or_skip():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    try:
        bg._quack_gemm()
    except ImportError:
        pytest.skip("needs quack")
    if torch.cuda.get_device_capability() not in bg.AUTO_CAPABILITIES:
        pytest.skip("the same-bytes check is pinned on SM100")


def _bits(t):
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _operands(m, n, k, layout, gen):
    def draw(*shape):
        return torch.randn(*shape, generator=gen, device="cuda").bfloat16()

    if layout == "unit":  # a K-unit of a wider activation and weight, as the row-parallel units
        return draw(m, 2 * k)[:, k:], draw(n, 2 * k)[:, k:], dict(b_t=True)
    if layout == "b_t":
        return draw(m, k), draw(n, k), dict(b_t=True)
    if layout == "a_t":
        return draw(k, m), draw(k, n), dict(a_t=True)
    return draw(m, k), draw(k, n), {}


SHAPES = [
    (2148, 3584, 5376),
    (4296, 192, 5376),
    (2148, 5376, 1792),
    (333, 64, 1792),
    (65, 896, 896),
]


@pytest.mark.parametrize("layout", ["nn", "b_t", "a_t", "unit"])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_quack_gives_the_triton_bytes(monkeypatch, layout, out_dtype):
    _quack_or_skip()
    monkeypatch.setenv(bg.ENV, "quack")
    assert bg.backend() == "quack"
    calls = []
    real = bg._quack_gemm()
    monkeypatch.setattr(bg, "_quack_gemm", lambda: lambda *a, **k: calls.append(1) or real(*a, **k))
    gen = torch.Generator(device="cuda").manual_seed(0)
    for m, n, k in SHAPES:
        a, b, kw = _operands(m, n, k, layout, gen)
        for ours, theirs in ((bg.gemm, fx.gemm), (bg.projection, g.gemm)):
            before = len(calls)
            got = ours(a, b, out_dtype=out_dtype, **kw)
            want = theirs(a, b, out_dtype=out_dtype, **kw)
            assert torch.equal(_bits(got), _bits(want)), (m, n, k, layout, ours.__name__)
            ran_quack = len(calls) > before
            # a transposed A with an M that is not a multiple of 8 is not a TMA layout
            assert ran_quack == (layout != "a_t" or m % 8 == 0), (m, layout)


@pytest.mark.parametrize("b_t", [True, False])
@pytest.mark.parametrize("units", [2, 4, 8])
@pytest.mark.parametrize(("t", "n", "k"), [(269, 5376, 5376), (2148, 5376, 14336), (333, 64, 1792)])
def test_unit_gemms_give_each_unit_gemm_bytes(monkeypatch, units, t, n, k, b_t):
    _quack_or_skip()
    monkeypatch.setenv(bg.ENV, "quack")
    gen = torch.Generator(device="cuda").manual_seed(units)
    x = torch.randn(t, k + 64, generator=gen, device="cuda").bfloat16()[:, 64:]  # a strided view
    w = torch.randn(n, k, generator=gen, device="cuda").bfloat16()
    if not b_t:  # (K, N), strided: a column-parallel dX's weight block
        w = torch.randn(k, n + 64, generator=gen, device="cuda").bfloat16()[:, :n]
    got = bg.unit_gemms(x, w, units, b_t=b_t)
    assert got is not None and got.shape == (units, t, n) and got.is_contiguous()
    width = k // units
    for i in range(units):
        cols = slice(i * width, (i + 1) * width)
        if b_t:
            want = bg.gemm(x[:, cols], w[:, cols], b_t=True, out_dtype=torch.float32)
        else:
            want = bg.gemm(x[:, cols], w[cols], out_dtype=torch.float32)
        assert torch.equal(_bits(got[i]), _bits(want)), (i, t, n, k, units)


def test_what_quack_cannot_take_runs_triton(monkeypatch):
    _quack_or_skip()
    monkeypatch.setenv(bg.ENV, "quack")
    assert bg.backend() == "quack"  # resolved (and cached) before quack's GEMM is replaced
    monkeypatch.setattr(bg, "_quack_gemm", lambda: pytest.fail("quack must not run"))
    gen = torch.Generator(device="cuda").manual_seed(1)
    a = torch.randn(7, 96, generator=gen, device="cuda").bfloat16()
    w = torch.randn(64, 96, generator=gen, device="cuda").bfloat16()
    at = torch.randn(96, 7, generator=gen, device="cuda").bfloat16()  # A given as (K, M), M = 7
    assert torch.equal(bg.gemm(at, w, a_t=True, b_t=True), fx.gemm(at, w, a_t=True, b_t=True))
    bias = torch.randn(64, generator=gen, device="cuda").bfloat16()
    assert torch.equal(bg.projection(a, w, b_t=True, bias=bias), g.gemm(a, w, b_t=True, bias=bias))
    x32 = a.float()
    assert torch.equal(bg.projection(x32, w.float(), b_t=True), g.gemm(x32, w.float(), b_t=True))


def test_quack_on_a_device_that_is_not_current_gives_its_bytes(monkeypatch):
    _quack_or_skip()
    if torch.cuda.device_count() < 2:
        pytest.skip("needs 2 GPUs")
    if torch.cuda.get_device_capability(1) not in bg.AUTO_CAPABILITIES:
        pytest.skip("the same-bytes check is pinned on SM100")
    monkeypatch.setenv(bg.ENV, "quack")
    gen = torch.Generator(device="cuda:1").manual_seed(2)
    a = torch.randn(333, 1792, generator=gen, device="cuda:1").bfloat16()
    w = torch.randn(64, 1792, generator=gen, device="cuda:1").bfloat16()
    with torch.cuda.device(0):  # the current device is another one
        got = bg.gemm(a, w, b_t=True, out_dtype=torch.float32)
        assert torch.cuda.current_device() == 0
    with torch.cuda.device(1):
        want = fx.gemm(a, w, b_t=True, out_dtype=torch.float32)
    assert got.device == a.device and torch.equal(_bits(got), _bits(want))


def test_triton_setting_never_runs_quack(monkeypatch):
    _quack_or_skip()
    monkeypatch.setenv(bg.ENV, "triton")
    monkeypatch.setattr(bg, "_quack_gemm", lambda: pytest.fail("quack must not run"))
    a = torch.randn(64, 128, device="cuda").bfloat16()
    b = torch.randn(128, 64, device="cuda").bfloat16()
    assert torch.equal(bg.gemm(a, b), fx.gemm(a, b))
    assert bg.readback()["backend"] == "triton"


def test_empty_shard_is_exact_zeros(monkeypatch):
    _quack_or_skip()
    monkeypatch.setenv(bg.ENV, "quack")
    a = torch.empty(0, 64, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(64, 32, device="cuda").bfloat16()
    out = bg.gemm(a, b, out_dtype=torch.float32)
    assert out.shape == (0, 32) and out.dtype == torch.float32
