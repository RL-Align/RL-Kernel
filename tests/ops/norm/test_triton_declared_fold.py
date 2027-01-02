# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #954 rows 09 / 12 and 22, §4 item 13: the Triton norms reduce in the declared order.

The declared order is the one of ``csrc/cuda/norm/rmsnorm.cu``: with ``N`` lanes (64, 128, 256 or
512, by hidden size), lane ``j`` left-folds columns ``j, j + N, ...`` with fused multiply-adds, then
``s[i] += s[i + stride]`` for stride ``N / 2 .. 1``. ``_declared_fold`` below is an independent
reference on the CPU. Lines starting with ``[`` are report-only (run with ``-s``).
"""

import pytest
import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE

pytest.importorskip("triton")
from rl_engine.backends.shared.triton.norm.gated_rmsnorm import gated_rmsnorm_triton  # noqa: E402
from rl_engine.backends.shared.triton.norm.rmsnorm import (  # noqa: E402
    rmsnorm_triton_backward_rows,
    rmsnorm_triton_forward_with_rstd,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

EPS = 1e-6
# less than, exactly and more than one element per lane; 100, 200 and 768 leave idle lanes
HIDDEN = (64, 100, 128, 200, 256, 768, 4096, 5120)
# dx divides by H after the reduction: for these sizes the division is exact in every compiler
HIDDEN_EXACT_DIVISION = (64, 128, 256, 1024, 4096)
needs_cuda_kernel = pytest.mark.skipif(
    not (_EXT_AVAILABLE and hasattr(_C, "rmsnorm_gated_forward")),
    reason="extension built without the RMSNorm kernels",
)


def _fma(a, b, c):
    """Correctly rounded FP32 ``a * b + c``: the FP64 sum is rounded to odd before the cast."""
    p, c = a.double() * b.double(), c.double()  # the product of two FP32 values is exact
    s = p + c
    t = s - p
    err = (p - (s - t)) + (c - t)
    bits = s.view(torch.int64)
    step = torch.where((err > 0) == (s > 0), 1, -1)
    return torch.where((err != 0) & (bits & 1 == 0), bits + step, bits).view(torch.float64).float()


def _declared_fold(a, b):
    """The declared reduction of ``a * b`` over the last axis, FP32, on the CPU."""
    a, b = a.detach().float().cpu(), b.detach().float().cpu()
    hidden = a.shape[-1]
    lanes = 64 if hidden <= 64 else 128 if hidden <= 128 else 256 if hidden <= 256 else 512
    acc = torch.zeros(a.shape[0], lanes)
    for lo in range(0, hidden, lanes):
        n = min(lanes, hidden - lo)
        acc[:, :n] = _fma(a[:, lo : lo + n], b[:, lo : lo + n], acc[:, :n])
    while lanes > 1:
        lanes //= 2
        acc = acc[:, :lanes] + acc[:, lanes:]
    return acc[:, 0].cuda()


def _left_fold(a, b):
    """Another valid order, to show that the inputs can tell two orders apart."""
    a, b = a.detach().float().cpu(), b.detach().float().cpu()
    acc = torch.zeros(a.shape[0])
    for col in range(a.shape[-1]):
        acc = _fma(a[:, col], b[:, col], acc)
    return acc.cuda()


def _rstd(ss, hidden):
    # a tensor divisor: torch turns a scalar one into a multiplication by the reciprocal
    return torch.rsqrt(ss / torch.full_like(ss, hidden) + EPS)


def _equal(a, b):
    """Fraction of equal bit patterns."""
    dtype = torch.int16 if a.element_size() == 2 else torch.int32
    return (a.contiguous().view(dtype) == b.contiguous().view(dtype)).float().mean().item()


def _inputs(hidden, dtype=torch.float32, rows=512, seed=0):
    """``x, dy, gate [rows, hidden]`` over several magnitudes and ``w [hidden]``."""
    g = torch.Generator().manual_seed(seed)

    def wide(*shape):
        return torch.randn(*shape, generator=g) * torch.randn(*shape, generator=g).exp()

    x, dy, gate = (wide(rows, hidden).to(dtype).cuda() for _ in range(3))
    return x, dy, gate, (torch.randn(hidden, generator=g) * 0.5 + 1).to(dtype).cuda()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("hidden", HIDDEN)
def test_rmsnorm_forward_reduces_in_the_declared_order(hidden, dtype):
    x, _, _, w = _inputs(hidden, dtype)
    _, rstd = rmsnorm_triton_forward_with_rstd(x, w, EPS)
    assert _equal(rstd, _rstd(_declared_fold(x, x), hidden)) == 1.0
    assert _equal(rstd, _rstd(_left_fold(x, x), hidden)) < 1.0


@pytest.mark.parametrize("zero_centered", [False, True])
@pytest.mark.parametrize("hidden", HIDDEN_EXACT_DIVISION)
def test_rmsnorm_dx_reduces_in_the_declared_order(hidden, zero_centered):
    """With rstd = 1, a column with dy = 0 and x = 1 stores ``-dot / H`` as its dx."""
    x, dy, _, w = _inputs(hidden)
    x[:, 3], dy[:, 3] = 1.0, 0.0
    one = torch.ones(len(x), device="cuda")
    dx, _ = rmsnorm_triton_backward_rows(dy, x, w, one, zero_centered=zero_centered)
    gw = dy * (w + 1.0 if zero_centered else w)
    assert _equal(-dx[:, 3], _declared_fold(gw, x) / hidden) == 1.0
    assert _equal(-dx[:, 3], _left_fold(gw, x) / hidden) < 1.0


@pytest.mark.parametrize("hidden", HIDDEN_EXACT_DIVISION)
def test_gated_rmsnorm_reduces_in_the_declared_order(hidden):
    """gate = 64 makes silu(gate) exactly 64, so y and the probe column show both reductions."""
    x, dy, gate, w = _inputs(hidden)
    gate.fill_(64.0)
    x[:, 3], w[3], dy[:, 3] = 1.0, 1.0, 0.0
    x.requires_grad_(True)
    y = gated_rmsnorm_triton(x, w, gate, EPS)
    r = _rstd(_declared_fold(x, x), hidden)
    assert _equal(y[:, 3].detach(), r * 64.0) == 1.0
    (dx,) = torch.autograd.grad(y, x, dy)
    dyg = dy * 64.0 * w
    assert _equal(-dx[:, 3], _declared_fold(dyg, x) * r * r * r / hidden) == 1.0
    assert _equal(-dx[:, 3], _left_fold(dyg, x) * r * r * r / hidden) < 1.0


@needs_cuda_kernel
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("hidden", (128, 256, 5120))
def test_triton_and_cuda_share_rstd_and_report_the_other_outputs(hidden, dtype):
    """rstd depends on the reduction only; dx also depends on the product association."""
    x, dy, _, w = _inputs(hidden, dtype)
    for offset in (0.0, 1.0):
        y, rstd = rmsnorm_triton_forward_with_rstd(x, w, EPS, zero_centered=bool(offset))
        dx, _ = rmsnorm_triton_backward_rows(dy, x, w, rstd, zero_centered=bool(offset))
        cuda_y, cuda_rstd = _C.rmsnorm_forward(x, w, EPS, offset)
        cuda_dx = _C.rmsnorm_backward_dx(dy, x, w, cuda_rstd, offset)
        print(
            f"[rmsnorm-triton-vs-cuda] H={hidden} {dtype} 1+w={bool(offset)} bits_equal "
            f"y={_equal(y, cuda_y):.5f} dx={_equal(dx, cuda_dx):.5f}"
        )
        assert _equal(rstd, cuda_rstd) == 1.0
        assert _equal(y, cuda_y) == 1.0
        torch.testing.assert_close(dx, cuda_dx)


@needs_cuda_kernel
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gated_triton_and_cuda_differ_only_by_the_gate_arithmetic(dtype):
    """With silu(gate) exact, y is bitwise equal; with a random gate the gap is reported."""
    x, dy, gate, w = _inputs(128, dtype)
    for name, g in (("gate=64", torch.full_like(gate, 64.0)), ("random gate", gate)):
        y = gated_rmsnorm_triton(x, w, g, EPS)
        cuda_y, _ = _C.rmsnorm_gated_forward(x, w, g, EPS)
        print(f"[gated-triton-vs-cuda] {name} {dtype} bits_equal y={_equal(y, cuda_y):.5f}")
        if name == "gate=64":
            assert _equal(y, cuda_y) == 1.0
        torch.testing.assert_close(y, cuda_y)
