# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1's dense kernels on gfx950: batch-invariant and accurate."""

from __future__ import annotations

import pytest
import torch

from rl_engine.kernels.ops.cuda.matmul.deepgemm import deepgemm_available, require_deepgemm

pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not deepgemm_available(), reason="gfx950 required"
)

BF16 = torch.bfloat16
ROWS = (1, 7, 33, 64, 129, 1000, 4096)  # every row tile of the kernels


def _randn(*shape):
    return torch.randn(shape, device="cuda")


def _same(a, b):
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _error(value, exact):
    return float((value.double() - exact).norm() / exact.norm())


@pytest.mark.parametrize("layout, n, k", [("nt", 1792, 5120), ("nt", 257, 300), ("nn", 5120, 384)])
def test_bf16_gemm(layout, n, k):
    dg, _ = require_deepgemm()
    torch.manual_seed(0)
    x, w = _randn(4096, k).to(BF16), _randn(n, k).to(BF16)

    def gemm(rows, dtype=torch.float32):
        out = torch.empty(len(rows), n, dtype=dtype, device="cuda")
        if layout == "nt":
            dg.bf16_gemm_nt(rows, w, out)
        else:
            dg.bf16_gemm_nn(rows, w.t().contiguous(), out)
        return out

    full = gemm(x)
    assert _same(gemm(x, BF16), full.to(BF16))
    for m in ROWS:
        for lo in (0, 4096 - m):
            assert _same(gemm(x[lo : lo + m]), full[lo : lo + m]), (m, lo)
    assert _error(full[:64], x[:64].double() @ w.double().t()) < 2e-6


@pytest.mark.parametrize("hidden, n", [(5120, 24), (1152, 8)])
def test_hc_prenorm_partials(hidden, n):
    dg, _ = require_deepgemm()
    torch.manual_seed(0)
    x, fn = _randn(4096, 4 * hidden).to(BF16), _randn(n, 4 * hidden)

    def partials(rows):
        products = torch.empty(16, len(rows), n, device="cuda")
        squares = torch.empty(16, len(rows), device="cuda")
        dg.tf32_hc_prenorm_gemm(rows, fn, products, squares, 16)
        return products, squares

    products, squares = partials(x)
    for m in ROWS:
        some_products, some_squares = partials(x[-m:])
        assert _same(some_products, products[:, -m:]) and _same(some_squares, squares[:, -m:]), m
    xs, fs = x[:64].double().view(64, 16, -1), fn.double().view(n, 16, -1)
    assert _error(products[:, :64], torch.einsum("tsk,nsk->stn", xs, fs)) < 1e-6
    assert _error(squares[:, :64], xs.pow(2).sum(-1).t()) < 1e-6
