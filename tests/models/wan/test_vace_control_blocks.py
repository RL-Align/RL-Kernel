# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from rl_engine.models.wan.vace_control_blocks import VaceControlBlocks, add_hint


def example():
    torch.manual_seed(1353)
    controls = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
    for i, block in enumerate(controls):
        block.proj_in = nn.Linear(8, 8) if i == 0 else None
        block.proj_out = nn.Linear(8, 8)
    model = nn.Module()
    model.config = SimpleNamespace(vace_layers=[0, 2])
    model.vace_blocks = controls
    model.blocks = nn.ModuleList(nn.Linear(8, 8) for _ in range(4))

    ops = SimpleNamespace(linear=nn.functional.linear, bind=lambda b: lambda x, *_: b(x))
    return model.bfloat16(), ops


@pytest.mark.parametrize("scale", [0.7, 0.75])
def test_control_chain_and_gradients(scale):
    model, ops = example()
    x, c = [torch.randn(2, 11, 8, dtype=torch.bfloat16, requires_grad=True) for _ in range(2)]
    scales = x.new_tensor([scale, 0.5])
    y, hints = VaceControlBlocks(model, ops)(x, c, x, x, (), scales)
    a, b = model.vace_blocks
    state = a(a.proj_in(c) + x)
    h0, h1 = a.proj_out(state), b.proj_out(b(state))
    m0, m1, m2, m3 = model.blocks
    ref = m3(m2(m1(m0(x) + h0 * scales[0])) + h1 * scales[1])
    leaves = (x, c, *model.parameters())
    dy = torch.randn_like(y)
    for actual, expected in zip(
        (y, *hints, *torch.autograd.grad(y, leaves, dy)),
        (ref, h0, h1, *torch.autograd.grad(ref, leaves, dy)),
        strict=True,
    ):
        assert torch.equal(actual, expected)
    late = m3(m2(m1(m0(x)) + h0 * scales[0]) + h1 * scales[1])
    assert not torch.equal(y, late)
    other = m3(m2(m1(m0(x) + (h0.float() * scale).bfloat16())) + h1 * scales[1])
    assert torch.equal(y, other) == (scale == 0.75)


@pytest.mark.parametrize("layers", [[1, 2], [0, 0], [0, 4], [0]])
def test_invalid_layout(layers):
    model, ops = example()
    model.config.vace_layers = layers
    with pytest.raises(ValueError, match="ordered"):
        VaceControlBlocks(model, ops)


def test_zero_scale_matches_main_and_rejects_ambiguous_scales():
    model, ops = example()
    chain = VaceControlBlocks(model, ops)
    x = torch.randn(1, 9, 8, dtype=torch.bfloat16)
    y, _ = chain(x, x, x, x, (), x.new_zeros(2))
    expected = x
    for block in model.blocks:
        expected = block(expected)
    assert torch.equal(y.view(torch.uint8), expected.view(torch.uint8))
    with pytest.raises(ValueError, match="one scale"):
        chain(x, x, x, x, (), x.new_ones(1))
    with pytest.raises(TypeError, match="BF16"):
        chain(x, x, x, x, (), torch.ones(2))


@pytest.mark.parametrize("scale", [0.7, 0.75, 1.0])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.cuda_only,
                pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
            ],
        ),
    ],
)
def test_hint_rounding_at_first_addition(scale, device):
    torch.manual_seed(1353)
    hidden, hint = torch.randn(2, 4096, device=device, dtype=torch.bfloat16).unbind()
    stored = hidden.new_tensor(scale)
    if scale == 0.7:
        assert stored.item() == 0.69921875
    result = add_hint(hidden, hint, stored)
    product = (hint.float() * stored.float()).bfloat16()
    expected = (hidden.float() + product.float()).bfloat16()
    assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))
    # Python scale and fused accumulation are distinct failure modes.
    python_scale = hidden + hint * scale
    once = (hidden.float() + hint.float() * stored.float()).bfloat16()
    assert torch.equal(result, python_scale) == (scale != 0.7)
    assert torch.equal(result, once) == (scale == 1.0)
    with pytest.raises(TypeError, match="BF16"):
        add_hint(hidden, hint, stored.float())

    with pytest.raises(TypeError, match="BF16"):
        add_hint(hidden, hint, scale)


@pytest.mark.parametrize("index,projection", [(0, "proj_in"), (1, "proj_in"), (1, "proj_out")])
def test_bad_projections_are_rejected_before_binding(index, projection):
    model, ops = example()
    setattr(
        model.vace_blocks[index],
        projection,
        nn.Linear(8, 8) if (index, projection) == (1, "proj_in") else None,
    )
    with pytest.raises(ValueError, match=f"projections at index {index}"):
        VaceControlBlocks(model, ops)


@pytest.mark.parametrize("index,projection", [(0, "proj_in"), (0, "proj_out"), (1, "proj_out")])
def test_projection_wrapper_after_binding_is_rejected(index, projection):
    class WrappedLinear(nn.Linear):
        def forward(self, x):
            return super().forward(x) + 1

    model, ops = example()
    chain = VaceControlBlocks(model, ops)
    block = model.vace_blocks[index]
    original = getattr(block, projection)
    wrapper = WrappedLinear(8, 8).bfloat16()
    wrapper.load_state_dict(original.state_dict())
    setattr(block, projection, wrapper)
    x = torch.randn(1, 9, 8, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="rebind"):
        chain(x, x, x, x, (), x.new_ones(2))
