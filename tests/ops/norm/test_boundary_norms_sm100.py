# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The norms outside F1 as single SM100 kernels: the bytes of the PyTorch ones they replace."""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.extension import sm100_build
from rl_engine.ops.norm import fused_add_norm as norms

H, EPS, POST_EPS = 6656, 1e-5, 1e-8

needs_sm100 = pytest.mark.skipif(
    not (
        sm100_build() and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10
    ),
    reason="needs an SM100 device and a KERNEL_ALIGN_SM100=1 build",
)


def _rows(n, width=H, seed=0):
    g = torch.Generator("cuda").manual_seed(seed)
    x = torch.randn((n, width), device="cuda", generator=g)
    return (x * torch.rand((n, 1), device="cuda", generator=g).mul(12).sub(6).exp()).bfloat16()


def _weights(width=H):
    return (_rows(2, width, seed=99) * 1e-2).unbind()


def _same(a, b):
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.view(torch.int16), b.view(torch.int16))
    )


def _torch_embed(table, ids, w):
    res = norms.weightless_norm(torch.nn.functional.embedding(ids, table), eps=EPS)
    return res, norms.centered_norm(res, w, eps=EPS)


def _torch_last(hidden, residual, w1, w2):
    res = norms.post_norm_residual(hidden, residual, w1, eps=POST_EPS)
    return norms.final_norm(res, w2, eps=EPS)


@needs_sm100
@pytest.mark.parametrize("n", [1, 2, 3, 16, 17, 64, 300, 593, 2048])
def test_kernels_are_the_torch_norms(n):
    w1, w2 = _weights()
    for seed in range(3):
        x, r = _rows(n, seed=seed), _rows(n, seed=seed + 50)
        x[0, ::7] = 0
        r[-1] = 0
        got = norms.last_norms(x, r, w1, w2, post_eps=POST_EPS, eps=EPS)
        assert _same(got, _torch_last(x, r, w1, w2))
        ids = torch.randint(0, n, (n,), device="cuda")
        for cast in (ids, ids.int()):
            pair = zip(norms.embed_norms(x, cast, w1, eps=EPS), _torch_embed(x, ids, w1))
            assert all(_same(a, b) for a, b in pair)


@needs_sm100
def test_zero_and_large_rows():
    w1, w2 = _weights()
    x, r = _rows(8), _rows(8, seed=1)
    x[1], r[1], x[2], x[3] = 0, 0, 1e-30, 1e15
    r[4] = 3e18  # the mean of squares overflows, as in PyTorch
    got = norms.last_norms(x, r, w1, w2, post_eps=POST_EPS, eps=EPS)
    assert _same(got, _torch_last(x, r, w1, w2))


@needs_sm100
@pytest.mark.parametrize("width", [4096, 6656, 8064])
def test_check_accepts_the_installed_torch(width):
    assert norms.boundary_kernel_matches(torch.device("cuda", 0), width, EPS, POST_EPS)


@needs_sm100
def test_unknown_id_gives_nan_and_other_rows_stay():
    w1, _ = _weights()
    table = _rows(10)
    ids = torch.tensor([3, 10, -1, 9], device="cuda")
    res, normed = norms.embed_norms(table, ids, w1, eps=EPS)
    want = _torch_embed(table, ids.clamp(0, 9), w1)
    for got, ref in ((res, want[0]), (normed, want[1])):
        assert got[1:3].isnan().all() and _same(got[[0, 3]], ref[[0, 3]])


@needs_sm100
def test_other_widths_are_refused(caplog):
    for width in (2048, 6656 + 32, 8192):
        assert not norms.boundary_kernel_matches(torch.device("cuda", 0), width, EPS, POST_EPS)
        w = torch.zeros(width, dtype=torch.bfloat16, device="cuda")
        with pytest.raises(RuntimeError, match="width must be"):
            norms.last_norms(_rows(1, width), _rows(1, width), w, w, post_eps=POST_EPS, eps=EPS)


@needs_sm100
def test_a_torch_with_another_reduction_order_is_not_used(monkeypatch):
    norms.boundary_kernel_matches.cache_clear()
    monkeypatch.setattr(
        norms, "shape_invariant_meansq", lambda x: x.double().pow(2).mean(-1).float()
    )
    try:
        assert not norms.boundary_kernel_matches(torch.device("cuda", 0), H, EPS, POST_EPS)
    finally:
        norms.boundary_kernel_matches.cache_clear()


def test_no_kernel_on_cpu():
    assert not norms.boundary_kernel_matches(torch.device("cpu"), H, EPS, POST_EPS)
