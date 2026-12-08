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
