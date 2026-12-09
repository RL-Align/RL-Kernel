# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row-invariant FP32 router projection (#872 task 25, candidate fix for D13a)."""

import pytest
import torch

from rl_engine.backends.cuda.moe import router_projection as rp

gpu = pytest.mark.skipif(
    rp.router_projection_unsupported_reason() is not None, reason="needs CUDA and Triton"
)


def _inputs(hidden, experts, rows, seed):
    gen = torch.Generator().manual_seed(seed)
    w = (torch.randn(experts, hidden, generator=gen) * hidden**-0.5).bfloat16().cuda()
    x = torch.randn(rows, hidden, generator=gen).bfloat16().cuda()
    return x, w


@gpu
@pytest.mark.parametrize("hidden, experts", [(64, 8), (2048, 128), (2048, 512), (7168, 256)])
def test_rows_do_not_depend_on_the_batch(hidden, experts):
    x, w = _inputs(hidden, experts, 4096 + 16, seed=hidden + experts)
    probe = x[-16:].contiguous()
    alone = rp.row_invariant_router_logits(probe, w)
    for batch in (1, 2, 7, 16, 100, 1000, 1016, 4096):
        inside = rp.row_invariant_router_logits(x[-(batch + 16) :].contiguous(), w)[-16:]
        assert torch.equal(inside.view(torch.int32), alone.view(torch.int32)), batch
    for row in range(16):  # one row at a time
        single = rp.row_invariant_router_logits(probe[row : row + 1], w)
        assert torch.equal(single.view(torch.int32), alone[row : row + 1].view(torch.int32))


@gpu
@pytest.mark.parametrize("hidden, experts", [(64, 8), (2048, 128), (7168, 256)])
def test_fixed_shape_cublaslt_rows_do_not_depend_on_the_batch(hidden, experts):
    torch.backends.cuda.matmul.allow_tf32 = False
    x, w = _inputs(hidden, experts, 4096 + 16, seed=hidden)
    probe = x[-16:].contiguous()
    alone = rp.fixed_shape_cublaslt_router_logits(probe, w, 256)
    for batch in (1, 7, 100, 255, 1000, 4096):  # the probe at many offsets inside a chunk
        inside = rp.fixed_shape_cublaslt_router_logits(x[-(batch + 16) :].contiguous(), w, 256)
        assert torch.equal(inside[-16:].view(torch.int32), alone.view(torch.int32)), batch
    exact = probe.double() @ w.double().t()
    assert torch.allclose(alone.double(), exact, rtol=1e-5, atol=1e-5)


@gpu
@pytest.mark.parametrize("hidden, experts", [(64, 8), (2048, 128), (7168, 256)])
def test_close_to_fp64(hidden, experts):
    x, w = _inputs(hidden, experts, 256, seed=7)
    got = rp.row_invariant_router_logits(x, w).double().cpu()
    exact = x.double().cpu() @ w.double().cpu().t()
    rms = (got - exact).pow(2).mean().sqrt() / exact.pow(2).mean().sqrt()
    assert rms < 2e-7  # about one FP32 rounding (Kahan across K chunks)


@gpu
def test_strided_inputs_and_run_to_run():
    x, w = _inputs(2048, 128, 300, seed=8)
    wide = torch.cat([x, x], dim=1)[:, :2048]  # non-contiguous rows
    a = rp.row_invariant_router_logits(wide, w)
    b = rp.row_invariant_router_logits(x, w)
    assert torch.equal(a, b) and torch.equal(rp.row_invariant_router_logits(x, w), b)
    assert rp.row_invariant_router_logits(x[:0], w).shape == (0, 128)


def test_shape_errors():
    if rp.router_projection_unsupported_reason() is not None:
        pytest.skip("needs CUDA and Triton")
    x, w = _inputs(64, 8, 4, seed=9)
    with pytest.raises(ValueError, match="router projection"):
        rp.row_invariant_router_logits(x, w[:, :32])
