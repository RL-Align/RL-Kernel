# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Gated CUDA RMSNorm ``y = x * rstd * (offset + weight) * act(gate)``."""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.norm import rmsnorm
from rl_engine.backends.cuda.norm.rmsnorm import rmsnorm_gated_cuda
from rl_engine.backends.extension import _C
from rl_engine.ops.autograd.vjp_fp32 import (
    reduce_rows_fp32,
    reduce_rows_fp32_tile_tree_reference,
    rmsnorm_dweight_rows_fp32,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or not hasattr(_C, "rmsnorm_gated_forward"),
    reason="needs rl_engine._C with the gated RMSNorm kernels",
)
EPS = 1e-5


def _act(gate, activation):
    z = gate.float()
    return torch.sigmoid(z) if activation == "sigmoid" else torch.nn.functional.silu(z)


def _reference(x, weight, gate, activation, offset=0.0):
    x32 = x.float()
    rstd = torch.rsqrt(x32.square().mean(-1, keepdim=True) + EPS)
    return x32 * rstd * (weight.float() + offset) * _act(gate, activation)


def _inputs(rows, hidden=128, dtype=torch.bfloat16, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x, gate, dy = (
        torch.randn(rows, hidden, device="cuda", generator=g).to(dtype) for _ in range(3)
    )
    weight = (1 + 0.1 * torch.randn(hidden, device="cuda", generator=g)).to(dtype)
    return x, weight, gate, dy


def _run(x, weight, gate, dy, **kwargs):
    x, weight, gate = (t.clone().requires_grad_() for t in (x, weight, gate))
    y = rmsnorm_gated_cuda(x, weight, gate, eps=EPS, **kwargs)
    y.backward(dy)
    return y.detach(), x.grad, weight.grad, gate.grad


@requires_cuda
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("offset", [0.0, 1.0])
def test_matches_the_fp32_reference(activation, offset):
    x, weight, gate, dy = _inputs(513, dtype=torch.float32)
    got = _run(x, weight, gate, dy, activation=activation, weight_offset=offset)
    leaves = [t.clone().requires_grad_() for t in (x, weight, gate)]
    want = _reference(*leaves, activation, offset)
    want.backward(dy)
    for a, b in zip(got, (want.detach(), *(t.grad for t in leaves))):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-5)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
def test_a_row_does_not_depend_on_its_batch(dtype, activation):
    x, weight, gate, dy = _inputs(4096, dtype=dtype)
    y, dx, _, dgate = _run(x, weight, gate, dy, activation=activation)
    for rows in (slice(0, 1), slice(777, 2901)):
        part = _run(x[rows], weight, gate[rows], dy[rows], activation=activation)
        assert torch.equal(part[0], y[rows])
        assert torch.equal(part[1], dx[rows]) and torch.equal(part[3], dgate[rows])


@requires_cuda
@pytest.mark.parametrize("rows", [1, 4096, 4096 * 12 + 77])
def test_weight_gradient_has_the_stated_reduction_order(rows):
    x, weight, gate, dy = _inputs(rows, seed=rows)
    fold = _run(x, weight, gate, dy, activation="sigmoid")
    tree = _run(x, weight, gate, dy, activation="sigmoid", dweight_tile_rows=256)
    for i in (0, 1, 3):  # only the weight reduction differs
        assert torch.equal(fold[i], tree[i])
    _, rstd = _C.rmsnorm_gated_forward(x, weight, gate, EPS, 0.0, 1)
    contributions = rmsnorm_dweight_rows_fp32(x, dy.float() * _act(gate, "sigmoid"), rstd=rstd)
    assert torch.equal(fold[2], reduce_rows_fp32(contributions).to(weight.dtype))
    want = reduce_rows_fp32_tile_tree_reference(contributions, 256)
    assert torch.equal(tree[2], want.to(weight.dtype))


@requires_cuda
def test_empty_batch_and_invalid_inputs():
    x, weight, gate, dy = _inputs(4)
    y, dx, dweight, dgate = _run(x[:0], weight, gate[:0], dy[:0], dweight_tile_rows=256)
    assert y.shape == dx.shape == dgate.shape == (0, 128) and not dweight.any()
    with pytest.raises(RuntimeError, match="gate must have the same dtype"):
        _C.rmsnorm_gated_forward(x, weight, gate.float(), EPS)
    with pytest.raises(RuntimeError, match="activation must be 0"):
        _C.rmsnorm_gated_forward(x, weight, gate, EPS, 0.0, 2)
    with pytest.raises(RuntimeError, match="weight must be"):
        _C.rmsnorm_gated_forward(x, weight[:64].clone(), gate, EPS)


def test_arguments_fail_closed(monkeypatch):
    x = torch.zeros(2, 8)
    with pytest.raises(ValueError, match="activation must be one of"):
        rmsnorm_gated_cuda(x, x[0], x, activation="relu")
    with pytest.raises(ValueError, match="dweight_tile_rows"):
        rmsnorm_gated_cuda(x, x[0], x, dweight_tile_rows=-1)
    monkeypatch.setattr(rmsnorm, "_EXT_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="rebuild with rmsnorm.cu"):
        rmsnorm_gated_cuda(x, x[0], x)
