# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Eager strict ops skip torch.library dispatch only when that is equivalent."""

from __future__ import annotations

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

import rl_engine.backends.cuda.ffn.ffn as cuda_ffn
import rl_engine.distributed.algorithms.collectives as collectives
from rl_engine.reference.norm import rms_norm
from rl_engine.utils.eager_dispatch import direct_call_allowed


class _PassThroughMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


def test_direct_call_allowed_only_outside_tracing_modes_and_autograd():
    value = torch.ones(2)
    assert direct_call_allowed(value)
    with torch.inference_mode():
        assert direct_call_allowed(value)
    with FakeTensorMode():
        assert not direct_call_allowed()
    with _PassThroughMode():
        assert not direct_call_allowed(value)
    leaf = torch.ones(2, requires_grad=True)
    assert not direct_call_allowed(value, leaf)
    with torch.no_grad():
        assert direct_call_allowed(leaf)

    seen = []

    @torch.compile(backend="eager", fullgraph=True)
    def traced(x):
        seen.append(direct_call_allowed(x))
        return x + 1

    traced(value)
    assert seen == [False]


def test_strict_rms_norm_eager_path_matches_custom_op_bitwise():
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(5, 64, generator=generator).to(torch.bfloat16)
    residual = torch.randn(5, 64, generator=generator).to(torch.bfloat16)
    weight = torch.randn(64, generator=generator).to(torch.bfloat16)
    with torch.inference_mode():
        assert torch.equal(
            rms_norm.strict_rms_norm(x, weight, eps=1e-6),
            torch.ops.rl_kernel.strict_rms_norm(x, weight, 1e-6),
        )
        fast = rms_norm.strict_add_rms_norm(x, residual, weight, eps=1e-6)
        dispatched = torch.ops.rl_kernel.strict_add_rms_norm(x, residual, weight, 1e-6)
    assert all(torch.equal(a, b) for a, b in zip(fast, dispatched, strict=True))


def test_strict_rms_norm_routes_eager_calls_to_the_body(monkeypatch):
    calls = []
    body = rms_norm._strict_rms_norm_impl

    def counting(*args):
        calls.append("body")
        return body(*args)

    monkeypatch.setattr(rms_norm, "_strict_rms_norm_impl", counting)
    x = torch.randn(3, 8)
    weight = torch.ones(8)
    with torch.inference_mode():
        rms_norm.strict_rms_norm(x, weight, eps=1e-6)
    assert calls == ["body"]
    # Autograd inputs keep the registered op (and its autograd contract).
    rms_norm.strict_rms_norm(x, torch.ones(8, requires_grad=True), eps=1e-6)
    assert calls == ["body"]


def test_strict_rms_norm_stays_one_custom_op_under_torch_compile():
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm

    @torch.compile(backend=backend, fullgraph=True)
    def norm(x, weight):
        return rms_norm.strict_rms_norm(x, weight, eps=1e-6)

    x = torch.randn(3, 8)
    weight = torch.ones(8)
    assert torch.equal(norm(x, weight), torch.ops.rl_kernel.strict_rms_norm(x, weight, 1e-6))
    targets = [str(node.target) for node in graphs[0].graph.nodes if node.op == "call_function"]
    assert any("rl_kernel.strict_rms_norm" in target for target in targets)


def test_deterministic_all_reduce_routes_eager_calls_to_the_body(monkeypatch):
    calls = []
    monkeypatch.setattr(
        collectives,
        "_deterministic_all_reduce_impl",
        lambda tensor, handle: calls.append(("body", handle)),
    )
    monkeypatch.setattr(
        collectives,
        "_deterministic_all_reduce_",
        lambda tensor, handle: calls.append(("op", handle)),
    )
    value = torch.ones(4)
    assert collectives.deterministic_all_reduce_inplace(value, collective_handle=3) is value
    with FakeTensorMode():
        collectives.deterministic_all_reduce_inplace(torch.empty(4), collective_handle=4)
    assert calls == [("body", 3), ("op", 4)]


@pytest.mark.parametrize(
    "name,args",
    [
        ("_qwen3_ffn_packed_inference", 3),
        ("_qwen3_ffn_packed_inference_to_staging", 4),
    ],
)
def test_packed_ffn_routes_eager_calls_to_the_body(monkeypatch, name, args):
    calls = []
    monkeypatch.setattr(cuda_ffn, f"{name}_impl", lambda *a: calls.append("body"))
    monkeypatch.setattr(cuda_ffn, f"{name}_op", lambda *a: calls.append("op"))
    tensors = [torch.ones(2, 2) for _ in range(args)]
    getattr(cuda_ffn, name)(*tensors)
    tensors[0] = torch.ones(2, 2, requires_grad=True)
    getattr(cuda_ffn, name)(*tensors)
    assert calls == ["body", "op"]
