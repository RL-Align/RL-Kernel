# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Compare Megatron BDA and vLLM deferred residuals across two Qwen3 layers."""

from types import SimpleNamespace as NS

import pytest
import torch

from rl_engine.integrations.common import ascend_block_norm as block

H = 4096


def reference(x, weight, *, eps):
    return torch.nn.functional.rms_norm(x.float(), (H,), weight.float(), eps).to(x.dtype)


def prepare(device, monkeypatch):
    if device == "cpu":
        opaque = torch.compiler.disable(reference)
        monkeypatch.setattr(block, "_op", lambda: opaque)
    else:
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("requires Ascend")
    torch.manual_seed(1429)


def model(device):
    def norm():
        return torch.nn.RMSNorm(H, eps=1e-6, dtype=torch.bfloat16, device=device)

    layers = []
    for _ in range(2):
        a, b = norm(), norm()
        layers.append(
            NS(
                input_layernorm=a,
                pre_mlp_layernorm=b,
                post_attention_layernorm=b,
                self_attention=NS(linear_qkv=NS()),
                mlp=NS(linear_fc1=NS()),
                self_attn_bda=lambda: None,
                mlp_bda=lambda: None,
            )
        )
    final = norm()
    config = NS(qk_layernorm=True, normalization="RMSNorm", layernorm_epsilon=1e-6)
    return NS(layers=layers, norm=final, final_layernorm=final, config=config)


def rollout(m, x):
    residual = None
    trace = []
    for layer in m.layers:
        if residual is None:
            residual = x
            x = layer.input_layernorm(x)
        else:
            x, residual = layer.input_layernorm(x, residual)
        trace.extend((residual, x))
        x, residual = layer.post_attention_layernorm(x * 0.25, residual)
        trace.extend((residual, x))
        x = x * -0.125
    y, residual = m.norm(x, residual)
    return (*trace, residual, y)


def train(m, x):
    trace = []
    for layer in m.layers:
        y = layer.input_layernorm(x)
        trace.extend((x, y))
        x = layer.self_attn_bda(True, True)((y * 0.25, None), x, 0.0)
        y = layer.pre_mlp_layernorm(x)
        trace.extend((x, y))
        x = layer.mlp_bda(True, False)((y * -0.125, None), x, 0.0)
    return (*trace, x, m.final_layernorm(x))


@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_block_parity_and_gradients(device, monkeypatch):
    prepare(device, monkeypatch)
    m, v = model(device), model(device)
    block.bind_training(m)
    block.bind_rollout(v)
    x = torch.randn(5, 1, H, dtype=torch.bfloat16, device=device, requires_grad=True)
    saved = x.detach().clone()
    actual = train(m, x)
    with torch.no_grad():
        other = rollout(v, x[:, 0])
        for a, b in zip(actual, other, strict=True):
            assert torch.equal(a[:, 0], b)
        assert torch.equal(x, saved)
        for i, value in enumerate(actual[1::2]):
            expected = reference(actual[2 * i], m.norm.weight, eps=1e-6)
            torch.testing.assert_close(value, expected, atol=0.02, rtol=0.02)
            if i < 4:
                delta = value * (0.25 if i % 2 == 0 else -0.125)
                assert torch.equal(actual[2 * i + 2], actual[2 * i] + delta)
    actual[-1].float().sum().backward()
    params = [m.norm.weight, x]
    for layer in m.layers:
        params.extend((layer.input_layernorm.weight, layer.pre_mlp_layernorm.weight))
    for p in params:
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.count_nonzero().item() > 0


@pytest.mark.parametrize("device", ["cpu", "npu"])
@torch.inference_mode()
def test_block_fullgraph(device, monkeypatch):
    prepare(device, monkeypatch)
    v = model(device)
    block.bind_rollout(v)
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    compiled = torch.compile(rollout, fullgraph=True, dynamic=True, backend=backend)
    for size in (4, 7, 1, 0):
        x = torch.randn(size, H, dtype=torch.bfloat16, device=device)
        for _ in range(2):
            for a, b in zip(compiled(v, x), rollout(v, x), strict=True):
                assert torch.equal(a, b)
            v.norm.weight.mul_(-1)
    assert graphs
    for gm in graphs:
        targets = [str(n.target) for n in gm.graph.nodes]
        assert sum("ascend_block_rms" in t for t in targets) == 1
        assert sum("ascend_block_add_rms" in t for t in targets) == 4


@torch.inference_mode()
def test_block_acl_replay(monkeypatch):
    prepare("npu", monkeypatch)
    v = model("npu")
    block.bind_rollout(v)
    x = torch.randn(4, H, dtype=torch.bfloat16, device="npu")
    run = torch.compile(rollout, backend="eager", fullgraph=True)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            run(v, x)
    torch.npu.current_stream().wait_stream(stream)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        actual = run(v, x)
    for _ in range(2):
        x.add_(0.25)
        v.norm.weight.mul_(-1)
        expected = rollout(v, x)
        graph.replay()
        for a, b in zip(actual, expected, strict=True):
            assert torch.equal(a, b)


def test_install_restore_and_guards(monkeypatch):
    prepare("cpu", monkeypatch)

    class Model:
        def __init__(self):
            vars(self).update(vars(model("cpu")))

    original = Model.__init__
    restore = block.install(Model, block.bind_rollout)
    try:
        v = Model()
        x = torch.ones(2, H, dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="BF16"):
            v.norm(x, x.float())
        with pytest.raises(RuntimeError, match="already installed"):
            block.install(Model, block.bind_rollout)
    finally:
        restore()
    assert Model.__init__ is original
    partial = model("cpu")
    partial.start_layer = 1
    with pytest.raises(RuntimeError, match="PP=1"):
        block.bind_rollout(partial)
    m = model("cpu")
    m.config.fp32_residual_connection = True
    with pytest.raises(RuntimeError, match="BF16"):
        block.bind_training(m)
    with pytest.raises(RuntimeError, match="dropout"):
        block._residual_factory(True, True)((x, None), x, 0.1)


def test_fused_norm_ownership(monkeypatch):
    prepare("cpu", monkeypatch)
    m = model("cpu")
    layer = m.layers[0]
    for norm, linear in [
        (layer.input_layernorm, layer.self_attention.linear_qkv),
        (layer.pre_mlp_layernorm, layer.mlp.linear_fc1),
    ]:
        linear.layer_norm_weight = norm.weight
    with pytest.raises(RuntimeError, match="ambiguous"):
        block.bind_training(m)
    layer.input_layernorm = layer.pre_mlp_layernorm = torch.nn.Identity()
    block.bind_training(m)
    assert layer.self_attention.linear_qkv._rlk_ascend_block_rms
    assert layer.mlp.linear_fc1._rlk_ascend_block_rms


@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_fused_linear_norm_dispatch(device, monkeypatch):
    prepare(device, monkeypatch)
    from rl_engine.integrations.engines.train.megatron.operators import _fused_rms_norm_input

    linear = NS(
        normalization="RMSNorm",
        eps=1e-6,
        layer_norm_weight=torch.nn.Parameter(torch.ones(H, device=device, dtype=torch.bfloat16)),
    )
    block._train_input(torch.nn.Identity(), linear, 1e-6)
    x = torch.randn(4, 1, H, dtype=torch.bfloat16, device=device, requires_grad=True)
    y = _fused_rms_norm_input(linear, x, "linear_qkv")
    assert torch.equal(y, block.rms(x, linear.layer_norm_weight, linear.eps))
    y.float().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert linear.layer_norm_weight.grad is not None
    assert torch.isfinite(linear.layer_norm_weight.grad).all()
