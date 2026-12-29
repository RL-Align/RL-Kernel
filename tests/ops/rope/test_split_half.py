# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Rotation with three roundings against the eager expression of Diffusers and FP64."""

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.cosmos3.mrope_3d import mrope_positions, mrope_table
from rl_engine.validation.common.batch_invariance import bits_equal

pytest.importorskip("triton")
from rl_engine.backends.shared.triton.rope import split_half  # noqa: E402
from rl_engine.backends.shared.triton.rope.split_half import SplitHalfOp  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def make_inputs(tokens, heads=16, head_dim=128):
    """BF16 queries and an FP32 table."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(tokens, heads, head_dim, generator=generator).bfloat16().cuda()
    freqs = 100 * torch.randn(tokens, head_dim // 2, generator=generator).cuda()
    return x, freqs.cos(), freqs.sin()


def rotation(x, cos, sin):
    """``x * cos + _rotate_half(x) * sin`` as in the attention of Diffusers."""
    cos, sin = (torch.cat((value, value), dim=-1).unsqueeze(1) for value in (cos, sin))
    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-second, first), dim=-1) * sin


def run_backward(x, cos, sin, grad):
    x = x.detach().requires_grad_()
    output = SplitHalfOp()(x, cos, sin)
    return output.detach(), torch.autograd.grad(output, x, grad)[0]


# Queries and keys of Edge, then of Nano.
@pytest.mark.parametrize("heads, theta", [(16, 1e8), (8, 1e8), (32, 5e6), (8, 5e6)])
def test_output(heads, theta):
    """Equal bits to Diffusers. With one rounding of the same products, the bits differ."""
    cos, sin = mrope_table(mrope_positions(37, (2, 9, 20)).cuda(), theta)
    x = torch.randn(len(cos), heads, 128, generator=torch.Generator().manual_seed(0))
    x = x.bfloat16().cuda()
    output = SplitHalfOp()(x, cos, sin)
    cos, sin = cos.bfloat16(), sin.bfloat16()
    assert bits_equal(output, rotation(x, cos, sin))
    once = rotation(x.float(), cos.float(), sin.float()).bfloat16()
    assert (output != once).double().mean() > 0.1


def test_accuracy():
    """FP64 with the same roundings in the output, and one at the end of the input gradient."""
    x, cos, sin = make_inputs(293)
    grad = x.flip(0)
    output, dx = run_backward(x, cos, sin, grad)
    # Every input can be a view with other strides.
    views = [value.transpose(0, 1).contiguous().transpose(0, 1) for value in (x, cos, sin, grad)]
    assert not any(view.is_contiguous() for view in views)
    assert all(map(bits_equal, run_backward(*views), (output, dx)))

    x = x.double().requires_grad_()
    cos, sin = cos.bfloat16().double()[:, None], sin.bfloat16().double()[:, None]
    first, second = x.chunk(2, dim=-1)
    products = (first * cos, -second * sin), (second * cos, first * sin)
    exact = torch.cat([a.bfloat16().double() + b.bfloat16().double() for a, b in products], dim=-1)
    assert (output != exact.bfloat16()).double().mean() <= 0.01

    # The gradient is in BF16 already, so the casts above do not round it.
    exact.backward(grad.double())
    tier = resolve_tolerance(
        load_contract(), judgment="gradient_accuracy", op_class="elementwise", dtype=torch.bfloat16
    )
    torch.testing.assert_close(dx.double(), x.grad, atol=tier.atol, rtol=tier.rtol)
    assert (dx != x.grad.bfloat16()).double().mean() <= 0.01


def test_rejected_calls():
    """Duplicated halves as in Diffusers, other tokens, an odd width and a second derivative."""
    x, cos, sin = make_inputs(4)
    with pytest.raises(
        ValueError, match=r"^SplitHalfOp: table \(4, 128\) does not fit \(4, 16, 128\)$"
    ):
        SplitHalfOp()(x, cos.repeat(1, 2), sin.repeat(1, 2))
    with pytest.raises(
        ValueError, match=r"^SplitHalfOp: table \(4, 64\) does not fit \(3, 16, 128\)$"
    ):
        SplitHalfOp()(x[1:], cos, sin)
    with pytest.raises(
        ValueError, match=r"^SplitHalfOp: table \(3, 64\) does not fit \(4, 16, 128\)$"
    ):
        SplitHalfOp()(x, cos, sin[1:])
    with pytest.raises(
        ValueError, match=r"^SplitHalfOp: table \(4, 63\) does not fit \(4, 16, 127\)$"
    ):
        SplitHalfOp()(x[..., 1:], cos[:, 1:], sin[:, 1:])
    x.requires_grad_()
    grad = torch.ones_like(x, requires_grad=True)
    (dx,) = torch.autograd.grad(SplitHalfOp()(x, cos, sin), x, grad, create_graph=True)
    with pytest.raises(RuntimeError, match="once_differentiable"):
        dx.sum().backward()


def test_token_counts():
    """1, 7 and 1,000 tokens have the output and gradient bits that they have among 4,096."""
    x, cos, sin = make_inputs(4096)
    inputs = x, cos, sin, x.flip(1)
    full = run_backward(*inputs)
    for tokens in (slice(0, 1), slice(5, 12), slice(100, 1100)):
        part = run_backward(*(value[tokens] for value in inputs))
        assert all(bits_equal(value, whole[tokens]) for value, whole in zip(part, full))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_other_device(monkeypatch):
    """The tensors decide on which GPU the kernel starts, and not the current device."""
    devices, kernel = [], split_half._split_half_kernel

    class Recorder:
        def __getitem__(self, grid):
            devices.append(torch.cuda.current_device())
            return kernel[grid]

    monkeypatch.setattr(split_half, "_split_half_kernel", Recorder())
    with torch.cuda.device(1):
        x, cos, sin = make_inputs(293)
    with torch.cuda.device(0):
        run_backward(x, cos, sin, x)
    assert devices == [1, 1]
