# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA Graph capture of Vidu S3 blocks and streaming steps equals eager (RFC #1015 row 39)."""

from __future__ import annotations

import gc
import weakref
from dataclasses import replace

import pytest
import torch

from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.joint_attention import JointAttention
from rl_engine.models.vidu_s3.strict_kernels import strict_kernels
from rl_engine.reference.vidu_s3 import ops
from rl_engine.reference.vidu_s3.block import GOLDEN, Kernels
from rl_engine.validation.models.vidu_s3_trajectory import gate_report

from .conftest import fa4_available

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graphs need a GPU")

if torch.cuda.is_available():
    from rl_engine.models.vidu_s3.cuda_graph import GraphCache, capture, probe_capture, trees_equal


def _rand(*shape, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(*shape, generator=g).to(torch.bfloat16).cuda()


def test_replay_equals_eager_and_clones_outputs():
    w = _rand(64, 64, seed=1)

    def fn(a):
        (x,) = a
        return torch.nn.functional.linear(torch.nn.functional.gelu(x), w), [x + 1]

    cache = GraphCache()
    xs = [(_rand(8, 64, seed=s),) for s in range(3)]
    first = cache.run("k", fn, xs[0])
    again = cache.run("k", fn, xs[1])
    # the first output survives the second replay (outputs are cloned out of the pool)
    assert trees_equal(first, fn(xs[0]))
    assert trees_equal(again, fn(xs[1]))
    for _ in range(4):
        assert trees_equal(cache.run("k", fn, xs[2]), fn(xs[2]))
    assert cache.captures == 1 and cache.replays == 6


def test_trees_equal_compares_strided_slices():
    table = _rand(3, 4, seed=4).float()
    for part in (table[:1, 1], table[1:2, 2:3], table[:, 1], table[:, ::2], table.t()):
        copy = part.clone(memory_format=torch.contiguous_format)
        assert trees_equal([part], [copy]) and trees_equal([copy], [part])
        assert not trees_equal([part], [copy + 1])


def test_replay_rejects_a_changed_shape_or_structure():
    call = capture(lambda a: a[0] * 2, (_rand(4, 8, seed=1),))
    with pytest.raises(ValueError, match="shape"):
        call.replay((_rand(5, 8, seed=2),))
    with pytest.raises(ValueError, match="structure"):
        call.replay((_rand(4, 8, seed=2), None))
    with pytest.raises(ValueError, match="dtype"):
        call.replay((_rand(4, 8, seed=2).float(),))


def test_probe_reports_a_host_readback_as_not_capturable():
    r = probe_capture(lambda a: a[0] + float(a[0].sum().item()), (_rand(4, seed=3),))
    assert r["capturable"] is False and r["error"]
    torch.cuda.synchronize()
    ok = probe_capture(lambda a: a[0] * 3, (_rand(4, seed=3),))
    assert ok == {"capturable": True, "bitwise": True, "error": None}


def _kernels(cfg, backend):
    return Kernels(joint_attention=JointAttention.for_numerics(cfg.numerics, backend=backend))


def _rollouts(variant, backend, layers=2):
    cfg = S.tiny_config(variant, layers)
    fx = S.random_fixture(cfg, seed=layers, device="cuda")
    inputs = S.random_inputs(
        cfg, chunks=7, seed=5, prompt_changes=(4,), reference_changes=(6,), device="cuda"
    )
    kernels = _kernels(cfg, backend)
    eager = S.rollout(fx, inputs, kernels=kernels, label="eager")
    cache = GraphCache()
    first = S.rollout(fx, inputs, kernels=kernels, label="first", graphs=cache)
    captured = cache.captures
    second = S.rollout(fx, inputs, kernels=kernels, label="second", graphs=cache)
    assert cache.captures == captured  # the second pass is pure replay
    return eager, first, second, cache


@pytest.mark.parametrize("variant,layers", [("avatar-mini", 2), ("avatar-pro", 1)])
def test_graph_rollout_equals_eager_across_eviction(variant, layers):
    # Pro with one layer is the dense FFN only; the golden MoE is eager and data dependent.
    eager, first, second, cache = _rollouts(variant, "golden", layers)
    assert eager.evicted == [2]  # 22 frames > 19: the window boundary changes the lengths
    for g in (first, second):
        report = gate_report(eager.ledger, g.ledger)
        assert report["pass"], report["first_drift"]
        assert torch.equal(eager.latents[-1], g.latents[-1])
        assert g.evicted == eager.evicted
    assert cache.captures > 1  # one graph per distinct stored length / step / condition state


@pytest.mark.parametrize("variant,layers", [("avatar-mini", 2), ("avatar-pro", 1)])
@pytest.mark.parametrize("cached", [True, False])
def test_shared_cache_tells_equal_size_reference_grids_apart(variant, layers, cached):
    cfg = S.tiny_config(variant, layers)
    fx = S.random_fixture(cfg, seed=layers, device="cuda")
    base = S.random_inputs(
        cfg, chunks=2, seed=5, num_references=1, cache_references=cached, device="cuda"
    )
    latents = base.references[0].latents
    kernels, cache = _kernels(cfg, "golden"), GraphCache()
    eager = []
    for grid in ((1, 2, 3), (1, 3, 2)):  # same tokens, same latents, other positions
        refs = S.References(latents, (grid,))
        inputs = replace(base, references=(refs,) * len(base.references))
        eager.append(S.rollout(fx, inputs, kernels=kernels))
        graph = S.rollout(fx, inputs, kernels=kernels, graphs=cache)
        report = gate_report(eager[-1].ledger, graph.ledger)
        assert report["pass"], (grid, report["first_drift"])
    assert not torch.equal(eager[0].latents[1], eager[1].latents[1])


def test_shared_cache_tells_weights_and_kernels_apart():
    cfg = S.tiny_config("avatar-mini", 1)
    inputs = S.random_inputs(cfg, chunks=1, seed=5, device="cuda")
    fixtures = [S.random_fixture(cfg, seed=s, device="cuda") for s in (1, 2)]
    scaled = Kernels(attention=lambda q, k, v: ops.attention(q, k, v) * (1 + 2**-4))
    cache = GraphCache()
    for fx, kernels in ((fixtures[0], GOLDEN), (fixtures[1], GOLDEN), (fixtures[0], scaled)):
        eager = S.rollout(fx, inputs, kernels=kernels)
        graph = S.rollout(fx, inputs, kernels=kernels, graphs=cache)
        report = gate_report(eager.ledger, graph.ledger)
        assert report["pass"], report["first_drift"]


@pytest.mark.skipif(not fa4_available(), reason="strict FA4 core unavailable")
@pytest.mark.parametrize("variant,layers", [("avatar-mini", 2), ("avatar-pro", 1)])
def test_graph_rollout_equals_eager_strict_fa4(variant, layers):
    eager, first, second, _ = _rollouts(variant, "fa4", layers)
    for g in (first, second):
        report = gate_report(eager.ledger, g.ledger)
        assert report["pass"], report["first_drift"]
        assert torch.equal(eager.latents[-1], g.latents[-1])


@pytest.mark.skipif(not fa4_available(), reason="strict FA4 core unavailable")
@pytest.mark.parametrize("variant", ["avatar-mini", "avatar-pro"])
@pytest.mark.parametrize("cache_history", [True, False])
def test_graph_rollout_equals_eager_with_every_strict_kernel(variant, cache_history):
    cfg = S.tiny_config(variant, 2)
    if cfg.is_moe:
        cfg = replace(cfg, num_experts=32, top_k=8)  # the strict router's geometry
    fx = S.random_fixture(cfg, seed=2, device="cuda")
    inputs = S.random_inputs(
        cfg, chunks=7, seed=5, prompt_changes=(4,), reference_changes=(6,), device="cuda"
    )
    kernels, cache = strict_kernels(cfg), GraphCache()
    eager = S.rollout(fx, inputs, kernels=kernels, cache_history=cache_history)
    for _ in range(2):  # captures, then replays only
        graph = S.rollout(fx, inputs, kernels=kernels, cache_history=cache_history, graphs=cache)
        report = gate_report(eager.ledger, graph.ledger)
        assert report["pass"], report["first_drift"]
        assert torch.equal(eager.latents[-1], graph.latents[-1])


def test_one_cache_serves_sessions_with_and_without_the_history_cache():
    cfg = S.tiny_config("avatar-mini", 1)
    fx = S.random_fixture(cfg, seed=1, device="cuda")
    inputs = S.random_inputs(cfg, chunks=2, seed=5, device="cuda")
    kernels, cache = _kernels(cfg, "golden"), GraphCache()
    eager = S.rollout(fx, inputs, kernels=kernels)
    for cached, layers in ((True, True), (False, True), (True, False)):
        graph = S.rollout(
            fx, inputs, kernels=kernels, cache_history=cached, record_layers=layers, graphs=cache
        )
        assert torch.equal(eager.latents[-1], graph.latents[-1])
        if layers:
            report = gate_report(eager.ledger, graph.ledger)
            assert report["pass"], report["first_drift"]


def test_a_graph_does_not_keep_its_session():
    cfg = S.tiny_config("avatar-mini", 1)
    fx = S.random_fixture(cfg, seed=1, device="cuda")
    inputs = S.random_inputs(cfg, chunks=1, seed=5, device="cuda")
    cache = GraphCache()
    with torch.no_grad():
        session = S._Session(fx, inputs, GOLDEN, S.Ledger("graph"), graphs=cache)
        session.run_head()
    assert cache.captures == 1
    gone = weakref.ref(session)
    del session
    gc.collect()
    assert gone() is None


def test_a_tp_session_refuses_graphs():
    from rl_engine.models.vidu_s3.tp_streaming import TPSession

    with pytest.raises(ValueError, match="one device"):
        TPSession(None, None, GOLDEN, S.Ledger("graph"), graphs=GraphCache())


def test_a_graph_session_refuses_blocks_on_another_device():
    cfg = S.tiny_config("avatar-pro", 2)
    fx = S.random_fixture(cfg, seed=2, device="cuda")
    inputs = S.random_inputs(cfg, chunks=2, grid=(2, 2), seed=2, device="cuda")
    there = replace(fx, layer_devices=(fx.device, torch.device("cpu")))
    with pytest.raises(ValueError, match="one device"):
        S._Session(there, inputs, GOLDEN, S.Ledger("graph"), graphs=GraphCache())
    here = replace(fx, layer_devices=(fx.device, fx.device))
    S._Session(here, inputs, GOLDEN, S.Ledger("graph"), graphs=GraphCache())


def test_golden_moe_cannot_be_captured():
    # the eager golden MoE loops over experts on the host (unique().tolist(), nonzero)
    cfg = S.tiny_config("avatar-pro", 2)
    fx = S.random_fixture(cfg, seed=2, device="cuda")
    inputs = S.random_inputs(cfg, chunks=2, seed=5, device="cuda")
    with pytest.raises(Exception):  # noqa: B017 - CUDA capture error type varies by torch
        S.rollout(fx, inputs, graphs=GraphCache())
    torch.cuda.synchronize()
