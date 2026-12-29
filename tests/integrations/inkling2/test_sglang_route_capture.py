# SPDX-License-Identifier: Apache-2.0
"""INK-60: SGLang's routed-experts capturer, sized and filled per logical visit (SGLang stubbed)."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

NAME = "rl_engine.integrations.engines.rollout.sglang.inkling2_strict.route_capture"


@pytest.fixture
def sglang(monkeypatch):
    """(route_capture, the stub of SGLang's routed_experts module)."""
    stub = ModuleType("sglang.srt.state_capturer.routed_experts")
    stub.active = None
    stub.get_global_experts_capturer = lambda: stub.active

    class RoutedExpertsCapturer:
        def __init__(self, layers, topk, rows=16):
            self.device_cache = SimpleNamespace(
                buffer=torch.zeros(rows, layers, topk, dtype=torch.int32)
            )

        @staticmethod
        def create(*, model, model_config, num_tokens):
            text = model_config.hf_text_config
            return RoutedExpertsCapturer(text.num_hidden_layers, text.num_experts_per_tok)

        def capture(self, layer_id, topk_indices):
            self.device_cache.buffer[: topk_indices.shape[0], layer_id] = topk_indices

    stub.RoutedExpertsCapturer = RoutedExpertsCapturer
    parent = ModuleType("sglang.srt.state_capturer")
    parent.routed_experts = stub
    for name in ("sglang", "sglang.srt"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, parent.__name__, parent)
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    monkeypatch.delitem(sys.modules, NAME, raising=False)
    yield importlib.import_module(NAME), stub
    sys.modules.pop(NAME, None)  # it is bound to the stub


def _config():
    return SimpleNamespace(
        num_experts_per_tok=8,
        num_hidden_layers=24,
        num_layer_visits=48,
        loop_core_layers=range(6, 18),
        loop_config={"num_passes": 3},
    )


def test_capturer_is_sized_by_visits_for_our_model_only(sglang):
    capture, stub = sglang

    class Ours:
        pass

    capture.size_by_visits(Ours)
    capture.size_by_visits(Ours)  # a second engine in the process does not wrap twice
    config = SimpleNamespace(hf_text_config=_config())
    create = stub.RoutedExpertsCapturer.create
    ours = create(model=Ours(), model_config=config, num_tokens=4)
    assert ours.device_cache.buffer.shape[1:] == (48, 8)
    other = create(model=object(), model_config=config, num_tokens=4)
    assert other.device_cache.buffer.shape[1:] == (24, 8)
    assert config.hf_text_config.num_hidden_layers == 24  # SGLang's own config is untouched


def test_strict_routes_fill_the_rows_of_the_forward(sglang):
    capture, stub = sglang
    routes = torch.randint(0, 128, (5, 48, 8))
    capture.store_routes(routes)  # feature off: nothing to write to
    stub.active = SimpleNamespace(device_cache=None)
    capture.store_routes(routes)  # a rank that keeps no rows
    stub.active = stub.RoutedExpertsCapturer(48, 8)
    capture.store_routes(routes)
    buffer = stub.active.device_cache.buffer
    assert torch.equal(buffer[:5], routes.int()) and not buffer[5:].any()
    stub.active = stub.RoutedExpertsCapturer(24, 8)
    with pytest.raises(RuntimeError, match="do not fit"):
        capture.store_routes(routes)


class _Gate(nn.Module):
    calls = 0

    def forward(self, x):
        _Gate.calls += 1
        ids = (torch.arange(8) + _Gate.calls).expand(x.shape[0], 8)
        return torch.ones(x.shape[0], 8), ids


class _MoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = _Gate()

    def forward(self, x, forward_batch=None, combine=True, total_tokens=None):
        weights, ids = self.gate(x)
        return x + weights.sum(1, keepdim=True) + ids.sum(1, keepdim=True)


class _Layer(nn.Module):
    def __init__(self, layer_id):
        super().__init__()
        self.layer_id, self.mlp = layer_id, _MoE()

    def forward(self, x, positions, forward_batch, pass_idx=0, messages=None, total_tokens=None):
        return self.mlp(x, combine=False, total_tokens=total_tokens)


def _run(layers, x, **kwargs):  # Inkling2CausalLLM._run_loop
    _Gate.calls = 0
    for layer in layers[:6]:
        x = layer(x, None, None, **kwargs)
    for pass_idx in range(3):
        for layer in layers[6:18]:
            x = layer(x, None, None, pass_idx=pass_idx, messages=None, **kwargs)
    for layer in layers[18:]:
        x = layer(x, None, None, **kwargs)
    return x


def test_native_hooks_store_each_visit_and_change_nothing(sglang):
    capture, stub = sglang
    layers = nn.ModuleList(_Layer(i) for i in range(24))
    x = torch.randn(3, 4)
    want = _run(layers, x)
    capture.capture_native(layers, _config())
    assert torch.equal(_run(layers, x), want)  # no capturer
    stub.active = stub.RoutedExpertsCapturer(48, 8)
    assert torch.equal(_run(layers, x), want)
    # the gate's call number is the execution order
    visits = torch.arange(1, 49).view(48, 1) + torch.arange(8)
    assert torch.equal(stub.active.device_cache.buffer[:3], visits.int().expand(3, 48, 8))
    with pytest.raises(RuntimeError, match="expert-parallel"):
        _run(layers, x, total_tokens=6)
