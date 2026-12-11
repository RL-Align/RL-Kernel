# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="Needs NVIDIA CUDA"
)
def test_benchmark_replays_on_supplied_stream(monkeypatch):
    from benchmarks.operators.mhc.benchmark_qwen4_hc import _median_us

    current = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    replay_graph = torch.cuda.CUDAGraph.replay

    def run():
        assert torch.cuda.current_stream() == stream
        torch.ones(1, device=stream.device)

    def replay(graph):
        assert torch.cuda.current_stream() == stream
        replay_graph(graph)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", replay)
    assert _median_us({"probe": run}, stream)["probe"] > 0
    assert torch.cuda.current_stream() == current


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="Needs NVIDIA CUDA"
)
def test_benchmark_normalizes_per_call_and_associates_events(monkeypatch):
    from benchmarks.operators.mhc import benchmark_qwen4_hc as bench

    stream = torch.cuda.Stream()
    variant_ms = {"fast": 0.8, "slow": 2.4}
    graph_owner = {}
    replay_log = []
    clock = [0.0]

    orig_graph = torch.cuda.graph
    orig_replay = torch.cuda.CUDAGraph.replay

    def make_run(name):
        def run():
            replay_log.append(("capture", name))
            torch.ones(1, device=stream.device)

        return run

    class _RecordingGraphContext:
        def __init__(self, graph, *, stream):
            self._graph = graph
            self._ctx = orig_graph(graph, stream=stream)

        def __enter__(self):
            replay_log.clear()
            return self._ctx.__enter__()

        def __exit__(self, *exc):
            res = self._ctx.__exit__(*exc)
            graph_owner[id(self._graph)] = replay_log[-1][1]
            return res

    class _FakeEvent:
        def __init__(self, enable_timing=False):
            assert enable_timing
            self.ts = None

        def record(self):
            self.ts = clock[0]

        def elapsed_time(self, end):
            assert self.ts is not None and end.ts is not None
            return end.ts - self.ts

    def replay(graph):
        name = graph_owner[id(graph)]
        clock[0] += variant_ms[name]
        orig_replay(graph)

    monkeypatch.setattr(torch.cuda, "graph", _RecordingGraphContext)
    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", replay)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)

    result = bench._median_us({name: make_run(name) for name in variant_ms}, stream)
    assert result == {
        name: round(ms * 1000 / bench.CALLS_PER_REPLAY, 3) for name, ms in variant_ms.items()
    }


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="Needs NVIDIA CUDA"
)
def test_backward_builds_graph_on_supplied_stream():
    from benchmarks.operators.mhc.benchmark_qwen4_hc import _backward

    current = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    x = torch.ones((2, 4), device=stream.device, requires_grad=True)
    observed = []

    def forward():
        observed.append(torch.cuda.current_stream())
        return (x * 2,)

    run_backward = _backward(forward, (x,), stream)
    assert observed == [stream]
    assert torch.cuda.current_stream() == current
    with torch.cuda.stream(stream):
        (grad,) = run_backward()
        stream.synchronize()
    assert torch.equal(grad, torch.full_like(x, 2))
