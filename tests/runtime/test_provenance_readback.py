# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import atexit
import json
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from rl_engine.runtime.provenance import readback as module
from rl_engine.runtime.provenance.environment import read_platform, versions
from rl_engine.runtime.provenance.readback import Readback, load


def test_last_line(tmp_path, monkeypatch) -> None:
    """Counters are cumulative, each flush appends, and the last line of a process counts."""
    monkeypatch.setenv("RANK", "3")
    readback = Readback(
        "rollout", requested={"norm": "a", "gemm": "b"}, header={"id": 1}, out_dir=tmp_path
    )
    readback.visit("norm", "a", entry="layers.0")
    readback.visit("norm", "a", entry="layers.0")
    readback.visit("norm", "c", entry="layers.1")
    readback.flush()
    (path,) = tmp_path.iterdir()
    assert path.name.startswith("rollout-r3-p")
    assert len(path.read_text().splitlines()) == 2  # the first visit flushes too
    (record,) = load(tmp_path)
    assert record["id"] == 1 and record["side"] == "rollout" and record["rank"] == 3
    assert record["ops"] == {
        "norm": {"requested": "a", "entries": {"layers.0": {"a": 2}, "layers.1": {"c": 1}}},
        "gemm": {"requested": "b", "entries": {}},
    }
    assert json.loads(path.read_text().splitlines()[0])["ops"]["norm"]["entries"] == {
        "layers.0": {"a": 1}
    }


def test_no_directory() -> None:
    readback = Readback("trainer", requested={"norm": "a"}, header={})
    readback.visit("norm", "a", entry="layers.0")
    readback.flush()
    assert readback.snapshot()["ops"]["norm"]["entries"] == {"layers.0": {"a": 1}}


def test_flush_times(tmp_path, monkeypatch) -> None:
    """The first visit flushes, then one after 30 seconds, then the exit of the process."""
    clock = [8.0]
    callbacks: list[Any] = []
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(atexit, "register", callbacks.append)
    readback = Readback("trainer", requested={"norm": "a"}, header={}, out_dir=tmp_path)
    counts = []
    for seconds in (0, 29, 2, 1):
        clock[0] += seconds
        readback.visit("norm", "a", entry="layers.0")
        counts.append(load(tmp_path)[0]["ops"]["norm"]["entries"]["layers.0"]["a"])
    assert counts == [1, 1, 3, 3]
    callbacks[0]()
    (record,) = load(tmp_path)
    assert record["ops"]["norm"]["entries"]["layers.0"]["a"] == 4
    assert record["schema"] == "rlkernel.readback.v1" and record["t"] > 0


def test_kept_snapshot() -> None:
    readback = Readback("trainer", requested={"norm": "a"}, header={})
    readback.visit("norm", "a", entry="layers.0")
    first = readback.snapshot()
    readback.visit("norm", "a", entry="layers.0")
    assert first["ops"]["norm"]["entries"] == {"layers.0": {"a": 1}}


def test_distributed_rank(monkeypatch) -> None:
    for name in ("RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID"):
        monkeypatch.delenv(name, raising=False)
    readback = Readback("trainer", requested={}, header={})
    assert readback.snapshot()["rank"] == 0
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 3)
    assert readback.snapshot()["rank"] == 3


def test_versions(monkeypatch) -> None:
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.version, "hip", None)
    found = versions(["pytest", "no-such-package"])
    assert found == {
        "cuda": "12.8",
        "hip": None,
        "pytest": pytest.__version__,
        "no-such-package": None,
    }


@pytest.mark.parametrize(
    "hip, properties, name",
    [
        (None, {"major": 8, "minor": 9}, "cuda-8.9"),
        ("7.0", {"gcnArchName": "gfx942:sramecc+:xnack-"}, "rocm-gfx942"),
        (None, None, "cpu"),
    ],
)
def test_platform(monkeypatch, hip, properties, name) -> None:
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: properties is not None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(**properties)
    )
    assert read_platform() == name
