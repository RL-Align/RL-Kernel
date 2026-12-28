# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Check the real Diffusers control interface against the Wan reference operators."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch

from rl_engine.models.wan.vace_control_blocks import bind_control, bind_main
from rl_engine.validation.operators.wan_attention_fa4 import assert_bits_equal


def _native_ops():
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock

    def bind(block):
        return partial(WanTransformerBlock.forward, block)

    return SimpleNamespace(bind=bind, linear=torch.nn.functional.linear)


@pytest.mark.parametrize("first", [True, False])
def test_control_bind(first):
    pytest.importorskip("diffusers")
    from diffusers.models.transformers.transformer_wan_vace import WanVACETransformerBlock

    torch.manual_seed(1353)
    block = WanVACETransformerBlock(
        32, 64, 2, cross_attn_norm=True, apply_input_projection=first, apply_output_projection=True
    ).bfloat16()
    ops = _native_ops()
    with pytest.raises(ValueError, match="bind_control"):
        bind_main(block, ops)
    x, c, text, t = (
        torch.randn(2, n, 32, dtype=torch.bfloat16, requires_grad=True) for n in (7, 7, 5, 6)
    )
    phase = torch.randn(7, 8)
    rope = (phase.cos(), phase.sin())
    native_rope = tuple(v.repeat_interleave(2, -1)[None, :, None, :] for v in rope)
    expected = block(x, text, c, t, native_rope)
    actual = bind_control(block, ops)(x, text, c, t, native_rope)
    leaves = (*([x] if first else []), c, text, t, *block.parameters())
    dy = tuple(torch.randn_like(out) for out in expected)
    for a, b in zip(
        (*actual, *torch.autograd.grad(actual, leaves, dy)),
        (*expected, *torch.autograd.grad(expected, leaves, dy)),
        strict=True,
    ):
        assert_bits_equal(a, b)


@pytest.mark.parametrize("scale", [0.7, 0.75, 1.0, 0.0])
def test_control_sequence_matches_diffusers(scale):

    pytest.importorskip("diffusers")
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock
    from diffusers.models.transformers.transformer_wan_vace import WanVACETransformerBlock

    from rl_engine.models.wan.vace_control_blocks import VaceControlBlocks

    torch.manual_seed(1353)
    model = torch.nn.Module()
    model.config = SimpleNamespace(vace_layers=[0, 2])
    model.blocks = torch.nn.ModuleList(
        WanTransformerBlock(32, 64, 2, cross_attn_norm=True).bfloat16() for _ in range(4)
    )
    model.vace_blocks = torch.nn.ModuleList(
        WanVACETransformerBlock(
            32,
            64,
            2,
            cross_attn_norm=True,
            apply_input_projection=i == 0,
            apply_output_projection=True,
        ).bfloat16()
        for i in range(2)
    )
    x, c, text, t = (
        torch.randn(2, n, 32, dtype=torch.bfloat16, requires_grad=True) for n in (7, 7, 5, 6)
    )
    phase = torch.randn(7, 8)
    rope = (phase.cos(), phase.sin())
    expanded = tuple(v.repeat_interleave(2, -1)[None, :, None, :] for v in rope)
    scales = x.new_tensor([scale, 0.5 if scale else 0.0])
    state = c
    hints = []
    for block in model.vace_blocks:
        hint, state = block(x, text, state, t, expanded)
        hints.append(hint)
    expected = x
    for i, block in enumerate(model.blocks):
        expected = block(expected, text, t, expanded)
        if i in (0, 2):
            expected = expected + hints[i // 2] * scales[i // 2]
    actual, observed = VaceControlBlocks(model, _native_ops())(x, c, text, t, expanded, scales)
    dy = torch.randn_like(actual)
    leaves = (x, c, text, t, *model.parameters())
    for a, b in zip(
        (actual, *observed, *torch.autograd.grad(actual, leaves, dy)),
        (expected, *hints, *torch.autograd.grad(expected, leaves, dy)),
        strict=True,
    ):
        assert_bits_equal(a, b)


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("scale", [0.7, 0.75, 1.0, 0.0])
def test_cuda_control_chain_backward(scale):
    pytest.importorskip("diffusers")
    from diffusers.models.transformers.transformer_wan_vace import WanVACETransformerBlock

    WanBlockOps = pytest.importorskip(
        "rl_engine.models.wan.block", reason="requires #1558"
    ).WanBlockOps
    from rl_engine.models.wan.vace_control_blocks import VaceControlBlocks, add_hint

    from diffusers.models.transformers.transformer_wan import WanTransformerBlock

    def rotate(x, cos, sin):
        pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
        phase = torch.complex(cos, sin).unsqueeze(-2)
        return torch.view_as_real(pairs * phase).flatten(-2).to(x.dtype)

    torch.manual_seed(1353)
    model = torch.nn.Module()
    model.config = SimpleNamespace(vace_layers=[0, 2])
    model.blocks = torch.nn.ModuleList(
        WanTransformerBlock(1536, 8960, 12, cross_attn_norm=True).to(
            device="cuda", dtype=torch.bfloat16
        )
        for _ in range(3)
    )
    model.vace_blocks = torch.nn.ModuleList(
        WanVACETransformerBlock(
            1536,
            8960,
            12,
            cross_attn_norm=True,
            apply_input_projection=i == 0,
            apply_output_projection=True,
        ).to(device="cuda", dtype=torch.bfloat16)
        for i in range(2)
    )
    chain = VaceControlBlocks(model, WanBlockOps.cuda(rotate=rotate))
    x, c, text, t = (
        torch.randn(1, n, 1536, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for n in (129, 129, 512, 6)
    )
    phase = torch.randn(129, 64, device="cuda")
    rope = phase.cos(), phase.sin()
    if scale == 0:
        with torch.no_grad():
            expected = x
            for block in chain.main:
                expected = block(expected, text, t, rope)
            actual, _ = chain(x, c, text, t, rope, x.new_zeros(2))
            assert_bits_equal(actual, expected, name="zero scale versus main only")
        return

    scales = x.new_tensor([scale, 0.5])
    # Observe the actual input of main block 1. A later block can hide a one-bit
    # scale error, and the saved control hints are all before scaling.
    first, second, last = chain.main
    boundary = {}

    def record_first(*args):
        result = first(*args)
        boundary["before"] = result.detach()
        return result

    def record_second(state, *args):
        boundary["after"] = state.detach()
        return second(state, *args)

    def record_last(*args):
        result = last(*args)
        boundary["last"] = result.detach()
        return result

    chain.main = record_first, record_second, record_last
    y, hints = chain(x, c, text, t, rope, scales)
    last_product = (hints[1].detach().float() * scales[1].float()).bfloat16()
    assert_bits_equal(y.detach(), boundary["last"] + last_product, name="second hint")
    before, after = boundary["before"], boundary["after"]
    h0 = hints[0].detach()
    product = h0.float() * scales[0].float()
    rounded = (before.float() + product.bfloat16().float()).bfloat16()
    assert_bits_equal(after, rounded, name="main block 1 input")
    assert not torch.equal(after, before)
    assert torch.equal(after, before + h0 * scale) == (scale != 0.7)
    assert torch.equal(after, (before.float() + product).bfloat16()) == (scale == 1.0)
    dy = torch.randn_like(y)
    leaves = x, c, text, t, *model.parameters()
    grads = torch.autograd.grad(y, leaves, dy)
    assert all(g.isfinite().all() for g in grads)
    assert grads[0].count_nonzero() and grads[1].count_nonzero()
    for hint, scale in zip(hints, scales, strict=True):
        h = hint.detach().requires_grad_()
        z = add_hint(x, h, scale)
        gx, gh = torch.autograd.grad(z, (x, h), dy)
        # Compare the public values and VJP to the WS1 BF16 elementwise tier.
        for actual, ref in (
            (z, x.float() + h.float() * scale.float()),
            (gx, dy.float()),
            (gh, dy.float() * scale.float()),
        ):
            torch.testing.assert_close(actual.float(), ref, atol=2e-2, rtol=1.6e-2)


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("tokens", [3510, 4290, 34320], ids=["noref", "recipe", "long"])
def test_control_projection_reduction_tier(tokens):
    """Both control projections are biased 1536 by 1536 token linears in Phase A."""
    from rl_engine.backends.cuda.gemm.wan_token_linear import wan_token_linear

    torch.manual_seed(1353)
    width = 1536
    layer = torch.nn.Linear(width, width, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1, tokens, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = wan_token_linear(x, layer.weight, layer.bias)
    dy = torch.randn_like(y)
    # Keep dX and parameter gradients on comparable scales despite token reduction.
    (dx,) = torch.autograd.grad(y, (x,), dy, retain_graph=True)
    reduced = dy * (tokens**-0.5)
    dw, db = torch.autograd.grad(y, (layer.weight, layer.bias), reduced)
    xf, wf, bf = [v.detach().double() for v in (x, layer.weight, layer.bias)]
    ref = torch.nn.functional.linear(xf, wf, bf)
    for result, expected in (
        (y, ref),
        (dx, dy.double() @ wf),
        (dw, reduced[0].double().T @ xf[0]),
        (db, reduced.double().sum((0, 1))),
    ):
        torch.testing.assert_close(result.double(), expected, atol=5e-2, rtol=2e-2)
