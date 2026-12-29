# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for the row-55 node sampler's per-process memory (fake NVML)."""

from __future__ import annotations

import json
import os
import types

import pytest

from tools.validation import kimi_k31_node_sampler as sampler
from tools.validation import kimi_k31_perf_steps as steps

pytestmark = pytest.mark.unit


_READER = sampler.GpuReader


def _reader(memory: int | None = 7):
    reader = _READER.__new__(_READER)
    reader.method = "nvml"
    proc = types.SimpleNamespace(pid=os.getpid(), usedGpuMemory=memory)
    reader._nvml = types.SimpleNamespace(
        nvmlDeviceGetMemoryInfo=lambda h: types.SimpleNamespace(used=9),
        nvmlDeviceGetComputeRunningProcesses=lambda h: [proc] if h == 0 else [],
    )
    reader._handles = [0, 1]
    return reader


def test_per_process_samples_and_titles(tmp_path, monkeypatch):
    monkeypatch.setattr(sampler, "GpuReader", _reader)
    monkeypatch.setattr(sampler, "host_used_bytes", lambda: 1)
    titles = iter(["ray::IDLE", "sglang::scheduler_TP0"])
    last = {"title": None}

    def title(pid):
        last["title"] = next(titles, last["title"])
        return last["title"]

    monkeypatch.setattr(sampler, "process_title", title)
    path = sampler.run(tmp_path, 0.01, 0.2, per_process=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    samples = [r for r in rows if r["kind"] == "sample"]
    assert samples[0]["gpu_processes"] == [[[os.getpid(), 7]], []]
    assert [r["title"] for r in rows if r["kind"] == "process"] == [
        "ray::IDLE", "sglang::scheduler_TP0",
    ]  # fmt: skip
    # the step builder keeps the latest title and ignores the process lines as samples
    assert list(steps.load_titles(tmp_path).values()) == ["sglang::scheduler_TP0"]
    assert len(next(iter(steps.load_mem(tmp_path)[1].values()))) == len(samples)


def test_default_run_has_no_process_data(tmp_path, monkeypatch):
    monkeypatch.setattr(sampler, "GpuReader", _reader)
    monkeypatch.setattr(sampler, "host_used_bytes", lambda: 1)
    text = sampler.run(tmp_path, 0.01, 0.05).read_text()
    assert "gpu_processes" not in text and '"kind": "process"' not in text


def test_missing_per_process_memory_is_noted_and_the_samples_go_on(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="per process"):
        _reader(memory=None).processes()
    monkeypatch.setattr(sampler, "GpuReader", lambda: _reader(memory=None))
    monkeypatch.setattr(sampler, "host_used_bytes", lambda: 1)
    path = sampler.run(tmp_path, 0.01, 0.1, per_process=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["kind"] for r in rows].count("note") == 1
    samples = [r for r in rows if r["kind"] == "sample"]
    assert len(samples) > 1 and not any("gpu_processes" in r for r in samples)


def test_process_title_drops_directories(tmp_path):
    (tmp_path / "12").mkdir()
    (tmp_path / "12" / "cmdline").write_bytes(b"/opt/x/bin/python3\0-m\0secret\0")
    assert sampler.process_title(12, str(tmp_path)) == "python3"
    assert sampler.process_title(13, str(tmp_path)) is None
