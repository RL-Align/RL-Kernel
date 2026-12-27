# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan block wiring and batch invariance. Install with pip install -e '.[wan-test]'."""

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.wan.block import WanBlockOps
from rl_engine.reference.norm.wan_adaln_gate import (
    wan_adaln_modulate_reference_fp32,
    wan_gated_residual_reference_fp32,
)
from rl_engine.validation.operators.wan_attention_fa4 import assert_bits_equal

pytestmark = pytest.mark.ws1


def _block(heads, width, ffn, device, *, cross_attn_norm=True):
    pytest.importorskip("diffusers", reason="install the wan-test extra for Diffusers 0.43.0")
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock

    return WanTransformerBlock(width, ffn, heads, cross_attn_norm=cross_attn_norm).to(
        device=device, dtype=torch.bfloat16
    )


def _rotate(x, cos, sin):
    # Test-only adjacent-pair rotation using the compact Row 05 tables.
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    c, s = cos.unsqueeze(-2), sin.unsqueeze(-2)
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2).to(x.dtype)


def _rotate_fp32(x, cos, sin):
    # Row 05 accumulates both terms of the transposed rotation before casting dX.
    return _rotate(x.float(), cos, sin).to(x.dtype)


def _native_ops():
    def modulate(x, time, table, **kwargs):
        y, gate = wan_adaln_modulate_reference_fp32(x, time, table, **kwargs)
        return y.to(x.dtype), gate

    def attention(q, k, v):
        out = F.scaled_dot_product_attention(*(t.transpose(1, 2) for t in (q, k, v)))
        return out.transpose(1, 2)

    def layernorm(x, w, b, eps):
        return F.layer_norm(x.float(), w.shape, w.float(), b.float(), eps).to(x.dtype)

    return WanBlockOps(
        linear=F.linear,
        rmsnorm=lambda x, w, eps: F.rms_norm(x, w.shape, w, eps),
        rotate=_rotate,
        attention=attention,
        layernorm=layernorm,
        modulate=modulate,
        residual=lambda x, y, gate: wan_gated_residual_reference_fp32(x, y, gate).to(x.dtype),
        ffn_up=lambda x, w, b: F.gelu(F.linear(x, w, b), approximate="tanh"),
    )


def test_block_wiring_matches_diffusers():
    torch.manual_seed(1352)
    block = _block(2, 32, 64, "cpu")
    x, text, time = (
        torch.randn(2, n, 32, dtype=torch.bfloat16, requires_grad=True) for n in (7, 5, 6)
    )
    phase = torch.randn(7, 8)
    rope = (phase.cos(), phase.sin())
    native_rope = tuple(t.repeat_interleave(2, -1)[None, :, None, :] for t in rope)
    expected = block(x, text, time, native_rope)
    ops = _native_ops()
    forward = ops.bind(block)
    actual = forward(x, text, time, rope)
    assert_bits_equal(actual, expected)

    leaves = (x, text, time, *block.parameters())
    dy = torch.randn_like(x)
    grads = torch.autograd.grad(actual, leaves, dy)
    native = torch.autograd.grad(expected, leaves, dy)
    for grad, ref in zip(grads, native, strict=True):
        assert_bits_equal(grad, ref)

    with pytest.raises(ValueError, match="FP32 RoPE"):
        forward(x, text, time, tuple(t.bfloat16() for t in rope))
    with pytest.raises(TypeError, match="time_proj"):
        forward(x, text, time.float(), rope)
    with pytest.raises(ValueError, match="cross_attn_norm=True"):
        ops.bind(_block(2, 32, 64, "cpu", cross_attn_norm=False))

    for attn in (block.attn1, block.attn2):
        attn.fuse_projections()
        with pytest.raises(ValueError, match="separate Q/K/V"):
            forward(x, text, time, rope)
        attn.unfuse_projections()

    # PEFT wrappers expose the original weight and bias even when LoRA is active.
    proj = block.attn1.to_q
    wrapper = torch.nn.Module()
    wrapper.weight, wrapper.bias = proj.weight, proj.bias
    wrapper.lora_A = torch.nn.Identity()
    block.attn1.to_q = wrapper
    with pytest.raises(ValueError, match="attn1.to_q.*LoRA wrapper"):
        ops.bind(block)
    with pytest.raises(TypeError, match="LoRA"):
        forward(x, text, time, rope)
    block.attn1.to_q = proj

    block.scale_shift_table = torch.nn.Parameter(block.scale_shift_table.float())
    with pytest.raises(TypeError, match="scale_shift_table"):
        ops.bind(block)


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_block_cuda_cfg_batch_invariance():
    torch.manual_seed(1352)
    block = _block(12, 1536, 8960, "cuda")
    ops = WanBlockOps.cuda(rotate=_rotate_fp32)
    forward = ops.bind(block)
    phase = torch.randn(129, 64, device="cuda")
    rope = (phase.cos(), phase.sin())
    # The two CFG branches share the latent and timestep, but have different text.
    x, time = (
        torch.randn(1, n, 1536, device="cuda", dtype=torch.bfloat16).repeat(2, 1, 1)
        for n in (129, 6)
    )
    text = torch.randn(2, 512, 1536, device="cuda", dtype=torch.bfloat16)
    inputs = tuple(t.requires_grad_() for t in (x, text, time))
    dy = torch.randn_like(x)
    leaves = (*inputs, *block.parameters())

    q, dout = (t.unflatten(-1, (12, 128)) for t in (x, dy))
    dq = torch.autograd.grad(ops.rotate(q, *rope), q, dout)[0]
    assert_bits_equal(dq, _rotate(dout.float(), rope[0], -rope[1]).bfloat16(), name="RoPE dQ")

    def run():
        out = forward(*inputs, rope)
        return out, *torch.autograd.grad(out, leaves, dy)

    batch = run()
    names = ("out", "hidden", "text", "time", *dict(block.named_parameters()))
    for name, value, repeat in zip(names, batch, run(), strict=True):
        assert value.dtype == torch.bfloat16, name
        assert_bits_equal(value, repeat, name=name)
        assert torch.count_nonzero(value), name

    for i in range(2):
        row = slice(i, i + 1)
        single = tuple(t[row] for t in inputs)
        y = forward(*single, rope)
        dx = torch.autograd.grad(y, single, dy[row])
        for merged, alone in zip(batch[:4], (y, *dx), strict=True):
            assert_bits_equal(merged[row], alone)
