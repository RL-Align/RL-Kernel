# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen-Image 2.1 FFN, RFC #1475 row 10."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.qwen_image21 import swiglu_ffn as ffn
from rl_engine.reference.activation.swiglu_two_roundings import SwiGLUTwoRoundingsReference
from rl_engine.reference.gemm.token_linear import token_linear_reference_fp32
from tests.ops.gemm import test_token_linear
from tests.ops.gemm.test_token_linear import _check, _same_bits

pytestmark = pytest.mark.ws1
backend = test_token_linear.backend


def _inputs(rows, hidden, intermediate, device):
    gen = torch.Generator(device=device).manual_seed(1475)

    def draw(shape, scale):
        return (torch.randn(shape, device=device, generator=gen) * scale).bfloat16()

    # For gate/up RMS b, the product RMS is about b**2 / 2. Choose x and dy RMS a
    # so sqrt(rows) * a * b**2 / 2 and sqrt(rows * hidden / intermediate) * a**2 / b
    # (the output and input weight gradient RMS estimates) are both one.
    a = (2 * intermediate / hidden) ** 0.2 * rows**-0.3
    b = (2 / (rows**0.5 * a)) ** 0.5
    x = draw((2, rows // 2, hidden), a)
    gate, proj = (draw((intermediate, hidden), b / (a * hidden**0.5)) for _ in range(2))
    out = draw((hidden, intermediate), 2 / (b**2 * intermediate**0.5))
    inputs = (x, gate, proj, out)
    return tuple(t.requires_grad_() for t in inputs), draw(x.shape, a)


def _reference(x, gate, proj, out):
    # Each BF16 projection rounds its own dX before addition. Keep the sum and dW in FP64.
    g = F.linear(x.bfloat16().double(), gate).bfloat16()
    u = F.linear(x.bfloat16().double(), proj).bfloat16()
    act = F.silu(g.double()).bfloat16()
    product = (act.double() * u.double()).bfloat16()
    return F.linear(product.double(), out)


def _check_ffn(inputs, dy, backend):
    with (
        patch.object(ffn, "token_linear", wraps=ffn.token_linear) as linear,
        patch.object(ffn, "swiglu_two_roundings", wraps=ffn.swiglu_two_roundings) as activation,
    ):
        y = ffn.swiglu_ffn(*inputs, backend=backend)
    # Row 03 counts three token_linear calls and one swiglu. Check the actual
    # input to the last projection before its reduction can hide a missing cast.
    assert linear.call_count == 3 and activation.call_count == 1
    for call, weight in zip(linear.call_args_list, inputs[1:], strict=True):
        assert call.args[1] is weight and call.kwargs["backend"] == backend
    gate, up = activation.call_args.args
    assert activation.call_args.kwargs["width"] == inputs[1].size(0)
    product = linear.call_args.args[0]
    with torch.no_grad():
        gold_product = (F.silu(gate.double()).bfloat16().double() * up.double()).bfloat16()
        assert product.dtype == torch.bfloat16 and product.shape == gold_product.shape
        assert product.numel() >= 10_000
        changed = (product != gold_product).sum().item() / product.numel()
        assert changed <= 0.01, f"FFN activation mismatch rate {changed:.3%}"
    assert y.shape == dy.shape and y.dtype == torch.bfloat16
    grads = torch.autograd.grad(y, inputs, dy)
    ref_inputs = tuple(t.detach().double().requires_grad_() for t in inputs)
    ref = _reference(*ref_inputs)
    _check(y, ref, "forward_accuracy")
    expected = torch.autograd.grad(ref, ref_inputs, dy.double())
    for actual, gold in zip(grads, expected, strict=True):
        assert actual.dtype == torch.bfloat16
        # Bound the comparison workspace for the 50M-element weight gradients.
        for a, b in zip(actual.split(512), gold.split(512), strict=True):
            _check(a, b, "gradient_accuracy")
    return y, grads


def test_cpu_wiring(monkeypatch):
    """Use small CPU references to check assembly and all four gradient connections."""
    monkeypatch.setattr(ffn, "HIDDEN", 64)
    monkeypatch.setattr(ffn, "INTERMEDIATE", 192)

    def linear(x, weight, *, backend):
        assert backend == "triton"
        return token_linear_reference_fp32(x, weight).bfloat16()

    def activation(gate, up, *, width):
        assert width == 192
        return SwiGLUTwoRoundingsReference()(gate, up)

    monkeypatch.setattr(ffn, "token_linear", linear)
    monkeypatch.setattr(ffn, "swiglu_two_roundings", activation)
    inputs, dy = _inputs(64, 64, 192, "cpu")
    _check_ffn(inputs, dy, "triton")

    def single_round(gate, up, *, width):
        return (F.silu(gate.float()) * up.float()).bfloat16()

    monkeypatch.setattr(ffn, "swiglu_two_roundings", single_round)
    with pytest.raises(AssertionError, match="FFN activation mismatch"):
        _check_ffn(inputs, dy, "triton")


def test_full_width_and_gradients(backend):
    inputs, dy = _inputs(1024, 4096, 12288, "cuda")
    y, grads = _check_ffn(inputs, dy, backend)
    again = ffn.swiglu_ffn(*inputs, backend=backend)
    _same_bits(again, y)
    for first, second in zip(grads, torch.autograd.grad(again, inputs, dy), strict=True):
        _same_bits(first, second)

    x, *weights = inputs
    # Frozen weights, strided token selection and a single-token request.
    for rows in (slice(-1, None), slice(3, None, 17)):
        selected = x[1, rows]
        result = ffn.swiglu_ffn(selected, *(w.detach() for w in weights), backend=backend)
        _same_bits(result, y[1, rows])
        (dx,) = torch.autograd.grad(result, selected, dy[1, rows])
        _same_bits(dx, grads[0][1, rows])
    with torch.no_grad():
        _same_bits(ffn.swiglu_ffn(*inputs, backend=backend), y)


def test_validate_before_first_projection():
    x = torch.empty(1, 4096, dtype=torch.bfloat16, device="meta")
    w = x.expand(12288, -1)
    with pytest.raises(ValueError, match="swiglu_ffn.*x"):
        ffn.swiglu_ffn(x[:, :64], w, w, w.t())
    with pytest.raises(ValueError, match="gate"):
        ffn.swiglu_ffn(x, w.t(), w, w.t())
    with pytest.raises(ValueError, match="proj"):
        ffn.swiglu_ffn(x, w, w[:4096], w.t())
    with pytest.raises(ValueError, match="out"):
        ffn.swiglu_ffn(x, w, w, w)
    with pytest.raises(TypeError, match="bfloat16"):
        ffn.swiglu_ffn(x, w, w, w.t().float())
    with pytest.raises(TypeError, match="bfloat16 x"):
        ffn.swiglu_ffn(x.float(), w, w, w.t())
    with pytest.raises(ValueError, match="out"):
        ffn.swiglu_ffn(x, w, w, torch.empty(1, 1).expand(4096, 12288))
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        ffn.swiglu_ffn(x, w, w, w.t())
