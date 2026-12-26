# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Exercise the same Qwen3 Q/K boundary on both engines."""

from types import SimpleNamespace as NS

import pytest
import torch

from rl_engine.integrations.common import ascend_qk as qk


def norm(x, weight, *, eps):
    return torch.nn.functional.rms_norm(x.float(), (128,), weight.float(), eps).to(x.dtype)


def rope(x, positions, *, theta):
    assert theta == 1_000_000
    freq = positions.float()[:, None] / theta ** (torch.arange(64, device=x.device) / 64)
    a, b = x.float().chunk(2, -1)
    c, s = freq.cos(), freq.sin()
    return torch.cat((a * c - b * s, a * s + b * c), -1).to(x.dtype)


def layer(device="cpu"):
    def rms():
        return torch.nn.RMSNorm(128, eps=1e-6, device=device, dtype=torch.bfloat16)

    return NS(
        q_norm=rms(),
        k_norm=rms(),
        rotary_emb=NS(head_size=128, rotary_dim=128, base=1e6, is_neox_style=True),
    )


def rollout(model, positions, q, k):
    return model.rotary_emb.forward(
        positions, model.q_norm(q).flatten(1), model.k_norm(k).flatten(1)
    )


def train_layer(module, device):
    model = layer(device)
    model.config = NS(layernorm_epsilon=1e-6)
    model.q_layernorm = model.q_norm
    model.k_layernorm = model.k_norm

    def forward(q, k, freqs, cu=None, bypass=False):
        if bypass:
            return q, k
        return tuple(
            module.apply_rotary_pos_emb(fn(x), freqs, config=model.config, cu_seqlens=cu)
            for fn, x in ((model.q_norm, q), (model.k_norm, k))
        )

    model.forward = forward
    qk.bind_training_qk(model, module)
    return model


@pytest.mark.parametrize("device", ["cpu", "npu"])
@pytest.mark.parametrize("layout", ["packed", "exact", "sbhd"])
def test_train_rollout(monkeypatch, device, layout):
    if device == "cpu":
        monkeypatch.setattr(qk, "_ops", lambda: (norm, rope))
    else:
        require_npu()
    module = NS(apply_rotary_pos_emb=lambda: "native")
    torch.manual_seed(1429)
    model = train_layer(module, device)
    v = layer(device)
    cached = v.rotary_emb
    qk.bind_rollout_qk(v)
    assert not hasattr(cached, "forward")
    packed = layout != "sbhd"
    shape = (5,) if packed else (5, 2)
    cu = torch.tensor([0, 2, 5], device=device, dtype=torch.int32) if packed else None
    values = {
        "packed": [0, 1, 2],
        "exact": [0, 1, 0, 1, 2],
        "sbhd": [127, 128, 129, 255, 256],
    }[layout]
    freq = torch.tensor(values, device=device, dtype=torch.float32)[:, None, None, None]
    angles = freq / 1e6 ** (torch.arange(64, device=device).float() / 64)
    freq = torch.cat([angles, angles], dim=-1)
    positions = torch.tensor(
        [0, 1, 0, 1, 2] if packed else [p for p in values for _ in range(2)], device=device
    )
    inputs = [
        torch.randn(*shape, h, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
        for h in (32, 8)
    ]
    train = model.forward(*inputs, freq, cu)
    flat = [x.detach().reshape(-1, x.shape[-2], 128) for x in inputs]
    with torch.no_grad():
        outputs = rollout(v, positions, *flat)
    for x, y, z in zip(flat, train, outputs, strict=True):
        assert torch.equal(y.reshape_as(z), z)
        reference = norm(x, torch.ones_like(x[0, 0]), eps=1e-6)
        expected = rope(reference.transpose(0, 1), positions, theta=1e6).transpose(0, 1)
        torch.testing.assert_close(z, expected.flatten(1), atol=0.035, rtol=0.02)
    sum(y.float().sum() for y in train).backward()
    for x in (*inputs, model.q_norm.weight, model.k_norm.weight):
        assert x.grad is not None and torch.isfinite(x.grad).all()
    with pytest.raises(RuntimeError, match="bypassed"):
        model.forward(*inputs, freq, bypass=True)
    assert module.apply_rotary_pos_emb() == "native"


def test_unsupported_and_reload(monkeypatch):
    monkeypatch.setattr(qk, "_ops", lambda: (norm, rope))
    model = layer()
    model.rotary_emb.is_neox_style = False
    with pytest.raises(RuntimeError, match="NeoX"):
        qk.bind_rollout_qk(model)
    model.rotary_emb.is_neox_style = True
    qk.bind_rollout_qk(model)
    x = torch.ones(2, 8, 128, dtype=torch.bfloat16)
    with torch.no_grad():
        model.k_norm.weight.zero_()
    assert not model.k_norm(x).count_nonzero()
    with pytest.raises(RuntimeError, match="BF16"):
        model.q_norm(x.float())
    with pytest.raises(RuntimeError, match="position"):
        rollout(model, torch.arange(1), x, x)
    empty = rollout(model, torch.arange(0), x[:0], x[:0])
    assert empty[0].shape == (0, 1024)


def require_npu():
    pytest.importorskip("torch_npu")
    from rl_engine.platforms.device import _npu_available

    if not _npu_available():
        pytest.skip("requires Ascend NPU")


@torch.inference_mode()
@pytest.mark.parametrize("compiled", [False, True])
def test_real_npu_qk_replay(compiled):
    require_npu()
    model = layer("npu")
    qk.bind_rollout_qk(model)
    positions = torch.arange(2, device="npu")
    q, k = [torch.randn(2, h, 128, dtype=torch.bfloat16, device="npu") for h in (32, 8)]
    run = torch.compile(rollout, backend="eager", fullgraph=True) if compiled else rollout
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            run(model, positions, q, k)
    torch.npu.current_stream().wait_stream(stream)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        actual = run(model, positions, q, k)
    for ids in ([127, 128], [257, 3]):
        positions.copy_(torch.tensor(ids))
        q.add_(0.125)
        model.k_norm.weight.mul_(-1)
        expected = rollout(model, positions, q, k)
        graph.replay()
        for a, b in zip(actual, expected, strict=True):
            assert torch.equal(a, b)


def test_unrelated_call_and_offsets(monkeypatch):
    monkeypatch.setattr(qk, "_ops", lambda: (norm, rope))
    module = NS(apply_rotary_pos_emb=lambda **kwargs: kwargs)
    train_layer(module, "cpu")
    wrapped = module.apply_rotary_pos_emb
    train_layer(module, "cpu")
    assert module.apply_rotary_pos_emb is wrapped
    assert wrapped(unrelated=123) == {"unrelated": 123}
    x = torch.empty(5, 2, 128)
    freq = torch.arange(12, 15).float()[:, None, None, None].expand(-1, 1, 1, 128)
    assert qk._positions(x, freq, torch.tensor([0, 2, 5])).tolist() == [12, 13, 12, 13, 14]
    with pytest.raises(RuntimeError, match="cu_seqlens"):
        qk._positions(x, freq, None)
    with pytest.raises(RuntimeError, match="FP32"):
        qk._positions(x, freq.bfloat16(), torch.tensor([0, 2, 5]))


@pytest.mark.parametrize("device", ["cpu", "npu"])
@torch.inference_mode()
def test_fullgraph_live_positions(monkeypatch, device):
    if device == "cpu":
        # Tracing through either simulated pybind entry must break fullgraph.
        opaque = torch.compiler.disable(norm), torch.compiler.disable(rope)
        monkeypatch.setattr(qk, "_ops", lambda: opaque)
    else:
        require_npu()
    v = layer(device)
    qk.bind_rollout_qk(v)
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    compiled = torch.compile(rollout, backend=backend, fullgraph=True, dynamic=True)
    for size in (4, 7, 1, 0):
        # Q and K are non-contiguous views of a single projection.
        packed = torch.randn(size, 48, 128, device=device, dtype=torch.bfloat16)
        q, k, _ = packed.split([32, 8, 8], dim=1)
        positions = torch.arange(size, device=device)
        before = compiled(v, positions, q, k)
        positions.add_(256)
        v.k_norm.weight.mul_(-1)
        after = compiled(v, positions, q, k)
        for a, b, expected in zip(before, after, rollout(v, positions, q, k), strict=True):
            if size:
                assert not torch.equal(a, b)
            assert torch.equal(b, expected)
    assert graphs
    for gm in graphs:
        for name in ("ascend_qk_norm_inference", "ascend_qk_rope_inference"):
            assert sum(name in str(node.target) for node in gm.graph.nodes) == 2


@pytest.mark.parametrize("device", ["cpu", "npu"])
@torch.inference_mode()
def test_bound_projection_norm_rope_graph(monkeypatch, device):
    from rl_engine.integrations.engines.rollout.vllm import ascend_attention as hooks

    if device == "cpu":

        class Gemm:
            @torch.compiler.disable
            def linear(self, x, weight):
                return torch.nn.functional.linear(x, weight)

        monkeypatch.setattr(hooks, "DetGemmAscendOp", Gemm)
        opaque = torch.compiler.disable(norm), torch.compiler.disable(rope)
        monkeypatch.setattr(qk, "_ops", lambda: opaque)
    else:
        require_npu()

    def projection(i, o):
        module = torch.nn.Linear(i, o, bias=False, device=device, dtype=torch.bfloat16)
        module.tp_size = 1
        module.quant_method = object()
        return module

    model = layer(device)
    rotary = torch.nn.Module()
    vars(rotary).update(vars(model.rotary_emb))
    model.rotary_emb = rotary
    model.qkv_proj = projection(128, 512)
    model.o_proj = projection(256, 128)
    config = NS(
        model_config=NS(enforce_eager=False),
        parallel_config=NS(),
        compilation_config=NS(cudagraph_mode="FULL_DECODE_ONLY"),
    )
    model.attn = NS(
        impl=NS(
            vllm_config=config,
            head_size=128,
            kv_cache_dtype=torch.bfloat16,
            forward_impl=lambda: None,
        )
    )
    hooks._bind_layer(model, NS, (object,), hooks.DetGemmAscendOp(), None)

    def forward(x, positions):
        q, k, v = model.qkv_proj(x)[0].split([256, 128, 128], dim=-1)
        q = model.q_norm(q.unflatten(-1, (2, 128))).flatten(1)
        k = model.k_norm(k.unflatten(-1, (1, 128))).flatten(1)
        q, k = model.rotary_emb(positions, q, k)
        # Test the projection boundary without needing a paged KV context.
        return model.o_proj(q)[0], k, v

    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    compiled = torch.compile(forward, backend=backend, fullgraph=True)
    x = torch.randn(4, 128, device=device, dtype=torch.bfloat16)
    p = torch.tensor([0, 127, 128, 257], device=device)
    for a, b in zip(compiled(x, p), forward(x, p), strict=True):
        assert torch.equal(a, b)
    assert len(graphs) == 1
    for name in ("ascend_attention_linear", "ascend_qk_norm_inference", "ascend_qk_rope_inference"):
        assert sum(name in str(node.target) for node in graphs[0].graph.nodes) == 2
