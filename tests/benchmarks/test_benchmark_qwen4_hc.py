# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="Needs NVIDIA CUDA"
)
def test_benchmark_replays_on_supplied_stream(monkeypatch):
    from benchmarks.operators.mhc.benchmark_qwen4_hc import TRIALS, WARMUP_REPLAYS, _median_us

    current = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    replay_graph = torch.cuda.CUDAGraph.replay
    replays = 0

    def run():
        assert torch.cuda.current_stream() == stream
        torch.ones(1, device=stream.device)

    def replay(graph):
        nonlocal replays
        replays += 1
        assert torch.cuda.current_stream() == stream
        replay_graph(graph)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", replay)
    assert _median_us({"probe": run}, stream)["probe"] > 0
    assert replays == WARMUP_REPLAYS + TRIALS
    assert torch.cuda.current_stream() == current


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="Needs NVIDIA CUDA"
)
@pytest.mark.parametrize("rotation", [("AB", "BA"), ("ABC", "BCA", "CAB")])
def test_benchmark_normalizes_per_call_and_associates_events(monkeypatch, rotation):
    from benchmarks.operators.mhc import benchmark_qwen4_hc as bench

    stream = torch.cuda.Stream()
    variant_ms = {name: 0.8 * i for i, name in enumerate(rotation[0], 1)}
    graph_owner = {}
    replay_log = []
    replays = []
    clock = [0.0]
    last_sync = None
    event_points = []

    orig_graph = torch.cuda.graph
    orig_replay = torch.cuda.CUDAGraph.replay
    orig_sync = stream.synchronize

    def synchronize():
        nonlocal last_sync
        orig_sync()
        last_sync = len(replays)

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
            name = replay_log[-1][1]
            assert replay_log == [("capture", name)] * bench.CALLS_PER_REPLAY
            graph_owner[id(self._graph)] = name
            return res

    class _FakeEvent:
        def __init__(self, enable_timing=False):
            assert enable_timing
            self.ts = None

        def record(self):
            event_points.append((last_sync, len(replays)))
            self.ts = clock[0]

        def elapsed_time(self, end):
            assert self.ts is not None and end.ts is not None
            return end.ts - self.ts

    def replay(graph):
        name = graph_owner[id(graph)]
        replays.append(name)
        clock[0] += variant_ms[name]
        orig_replay(graph)

    monkeypatch.setattr(torch.cuda, "graph", _RecordingGraphContext)
    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", replay)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(stream, "synchronize", synchronize)

    result = bench._median_us({name: make_run(name) for name in variant_ms}, stream)
    assert bench.WARMUP_REPLAYS > 0
    warmup = list(variant_ms) * bench.WARMUP_REPLAYS
    assert event_points[0] == (len(warmup), len(warmup))
    assert bench.TRIALS % len(rotation) == 0
    cycle = list("".join(rotation))
    assert replays == warmup + cycle * (bench.TRIALS // len(rotation))
    assert result == {
        name: round(ms * 1000 / bench.CALLS_PER_REPLAY, 3) for name, ms in variant_ms.items()
    }


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="Needs NVIDIA CUDA"
)
@pytest.mark.parametrize("inject", [False, True])
def test_backward_builds_graph_on_supplied_stream(inject):
    from benchmarks.operators.mhc.benchmark_qwen4_hc import _backward, _median_us

    current = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    x = torch.ones((2, 4), device=stream.device, requires_grad=True)
    stream.wait_stream(current)
    observed = []

    def forward():
        observed.append(torch.cuda.current_stream())
        return x * 2, x * 3 if inject else None

    run_backward = _backward(forward, (x,), stream)
    assert observed == [stream]
    assert torch.cuda.current_stream() == current
    with torch.cuda.stream(stream):
        (grad,) = run_backward()
        stream.synchronize()
    assert torch.equal(grad, torch.full_like(x, 5 if inject else 2))
    assert _median_us({"backward": run_backward}, stream)["backward"] > 0
