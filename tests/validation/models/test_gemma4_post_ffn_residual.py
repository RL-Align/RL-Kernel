# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""WS1 Gemma 4 FFN ordering, skip gradient and exact logical row checks."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.gemma.gemma4_operator_trace import Gemma4Spec
from rl_engine.models.gemma.post_ffn_residual import post_ffn_residual

pytestmark = pytest.mark.ws1
SPEC = Gemma4Spec.from_manifest()
H = SPEC.hidden_size
DTYPE = torch.bfloat16
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        id="rocm" if torch.version.hip else "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm"),
    ),
]


def _inputs(device):
    # Values and independent scales chosen so that omitting either norm is observable.
    gen = torch.Generator().manual_seed(415)
    hidden = (torch.randn(2, 5, H, generator=gen) * 3).to(device=device, dtype=DTYPE)
    pre = torch.linspace(0.5, 1.5, H, device=device).to(DTYPE)
    post = torch.linspace(-1, 0.5, H, device=device).to(DTYPE)

    def norm(x, weight):
        y = x.float()
        return (y * torch.rsqrt((y * y).mean(-1, keepdim=True) + SPEC.rms_norm_eps) * weight).to(
            DTYPE
        )

    def mlp(x):
        # Structured test weights exercise the full intermediate width without three
        # dense weight matrices. The production MLP belongs to its own WS1 gate.
        gate = torch.cat((x, -x, x * 2, -x * 2), dim=-1)
        assert gate.shape[-1] == SPEC.intermediate_size
        up = x.roll(1, dims=-1).repeat_interleave(4, dim=-1)
        a, b, c, d = (F.gelu(gate.float(), approximate="tanh") * up).chunk(4, dim=-1)
        return ((a + b) + (c + d)).to(DTYPE)

    return hidden, dict(
        pre_feedforward_layernorm=lambda x: norm(x, pre),
        mlp=mlp,
        post_feedforward_layernorm=lambda x: norm(x, post),
    )


def _same_bits(expected, actual, name):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == DTYPE
    mismatch = actual.contiguous().view(torch.int16) != expected.contiguous().view(torch.int16)
    if mismatch.any():
        index = tuple(mismatch.nonzero()[0].tolist())
        pytest.fail(f"first drift at {name} {index}: {actual[index]} != {expected[index]}")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layer", [0, 5], ids=["sliding", "full"])
def test_order_and_layout_invariance(device, layer):
    x, ops = _inputs(device)
    original = x.clone()
    pre = ops["pre_feedforward_layernorm"](x)
    down = ops["mlp"](pre)
    post = ops["post_feedforward_layernorm"](down)
    expected = x + post
    assert not torch.equal(expected, pre + post)
    assert not torch.equal(expected, x + down)
    assert not torch.equal(expected, ops["post_feedforward_layernorm"](x + down))

    def run(value, **kwargs):
        return post_ffn_residual(value, spec=SPEC, layer=layer, **ops, **kwargs)

    trace = {}
    actual = run(x, record=trace.__setitem__)
    names = SPEC.node_names()
    start = names.index(f"layers.{layer}.residual_attn")
    assert list(trace) == [names[start + i] for i in (1, 5, 6, 7)]
    for name, reference in zip(trace, (pre, down, post, expected), strict=True):
        _same_bits(reference, trace[name], name)
    _same_bits(original, x, "input")
    _same_bits(expected, actual, "return")
    with torch.inference_mode():
        _same_bits(expected, run(x.flatten(0, 1)).view_as(x), "packed")
        _same_bits(expected, run(x.flip(0)).flip(0), "permuted")
        _same_bits(expected, torch.cat([run(t) for t in x.split(1)]), "singleton")
        _same_bits(expected, torch.cat([run(t) for t in x.split(2, dim=1)], dim=1), "chunked")
        _same_bits(expected, run(F.pad(x, (0, 0, 1, 2), value=23))[:, 1:-2], "padded")
        changed = x.clone()
        changed[1].fill_(7)
        _same_bits(expected[0], run(changed)[0], "unrelated sequence")


@pytest.mark.parametrize("device", DEVICES)
def test_backward_includes_unscaled_identity_skip(device):
    x, ops = _inputs(device)
    x.requires_grad_()
    grad = torch.ones_like(x)
    out = post_ffn_residual(x, spec=SPEC, layer=59, **ops)
    branch = ops["post_feedforward_layernorm"](ops["mlp"](ops["pre_feedforward_layernorm"](x)))
    (branch_grad,) = torch.autograd.grad(branch, x, grad)
    (actual,) = torch.autograd.grad(out, x, grad)
    _same_bits(grad + branch_grad, actual, "residual_mlp.backward")


def test_strict_inputs_and_boundaries():
    x, ops = _inputs("cpu")

    def run(value, layer=0, **override):
        return post_ffn_residual(value, spec=SPEC, layer=layer, **(ops | override))

    for layer in (-1, SPEC.num_hidden_layers):
        with pytest.raises(ValueError, match="layer"):
            run(x, layer)
    for invalid in (x[0, 0], x.unsqueeze(0), x[..., :-1]):
        with pytest.raises(ValueError, match="width"):
            run(invalid)
    with pytest.raises(TypeError, match="residual_attn"):
        run(x.float())
    for op in ops:
        node = "down_proj" if op == "mlp" else op
        with pytest.raises(TypeError, match=node):
            run(x, **{op: lambda v: v.float()})
        with pytest.raises(ValueError, match=node):
            run(x, **{op: lambda v: v[:1]})
