# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import atexit
import hashlib
import json
import os
import sys
import threading
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import rl_engine
from rl_engine.runtime.provenance import readback as module
from rl_engine.runtime.provenance.environment import extension, read_platform, versions
from rl_engine.runtime.provenance.readback import Readback, load


def test_last_line(tmp_path, monkeypatch) -> None:
    """Counters are cumulative, each flush appends, and the last line of a process counts."""
    monkeypatch.setenv("RANK", "3")
    folder = tmp_path / "run" / "readback"
    readback = Readback(
        "rollout", requested={"norm": "a", "gemm": "b"}, header={"id": 1}, out_dir=str(folder)
    )
    readback.visit("norm", "a", entry="layers.0")
    readback.visit("norm", "a", entry="layers.0")
    readback.visit("norm", "c", entry="layers.1")
    readback.flush()
    (path,) = folder.iterdir()
    assert path.name == f"rollout-r3-p{os.getpid()}.jsonl"
    assert len(path.read_text().splitlines()) == 2  # the first visit flushes too
    (record,) = load(folder)
    assert record["id"] == 1 and record["side"] == "rollout" and record["rank"] == 3
    assert record["ops"] == {
        "norm": {"requested": "a", "entries": {"layers.0": {"a": 2}, "layers.1": {"c": 1}}},
        "gemm": {"requested": "b", "entries": {}},
    }
    assert json.loads(path.read_text().splitlines()[0])["ops"]["norm"]["entries"] == {
        "layers.0": {"a": 1}
    }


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
    """Without a directory nothing is written, and later calls leave a snapshot as it is."""
    readback = Readback("trainer", requested={"norm": "a"}, header={})
    readback.visit("norm", "a", entry="layers.0")
    first = readback.snapshot()
    readback.visit("norm", "a", entry="layers.0")
    assert first["ops"]["norm"]["entries"] == {"layers.0": {"a": 1}}


def test_parallel_flush(tmp_path, monkeypatch) -> None:
    """A thread that flushes meanwhile writes after this flush, so the last line has all calls."""
    readback = Readback("trainer", requested={"norm": "a"}, header={}, out_dir=tmp_path)
    readback.visit("norm", "a", entry="layers.0")

    def interrupt() -> None:
        readback.visit("norm", "a", entry="layers.0")
        readback.flush()

    thread = threading.Thread(target=interrupt)
    snapshot = readback.snapshot

    def take_slowly() -> dict[str, Any]:
        record = snapshot()
        if thread.ident is None:
            thread.start()
            thread.join(0.2)
        return record

    monkeypatch.setattr(readback, "snapshot", take_slowly)
    readback.flush()
    thread.join()
    assert load(tmp_path)[0]["ops"]["norm"]["entries"]["layers.0"]["a"] == 2


LAUNCHERS = ("RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID")


@pytest.mark.parametrize("var", LAUNCHERS)
def test_launcher_rank(monkeypatch, var: str) -> None:
    for name in LAUNCHERS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(var, "5")
    assert Readback("trainer", requested={}, header={}).rank == 5


def test_distributed_rank(monkeypatch) -> None:
    """Rank 0 until the process group exists, then its rank, also after it is destroyed."""
    for name in LAUNCHERS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 3, raising=False)
    readback = Readback("trainer", requested={}, header={})
    for initialized, rank in ((False, 0), (True, 3), (False, 3)):
        monkeypatch.setattr(
            torch.distributed, "is_initialized", lambda found=initialized: found, raising=False
        )
        assert readback.snapshot()["rank"] == rank


def test_missing_distributed(monkeypatch) -> None:
    """A PyTorch build without distributed support has no ``is_initialized``."""
    for name in LAUNCHERS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: False)
    monkeypatch.delattr(torch.distributed, "is_initialized", raising=False)
    assert Readback("trainer", requested={}, header={}).rank == 0


def test_versions(monkeypatch) -> None:
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.version, "hip", "7.0")
    found = versions(["pytest", "no-such-package"])
    assert found == {
        "cuda": "12.8",
        "hip": "7.0",
        "pytest": pytest.__version__,
        "no-such-package": None,
    }


def test_extension(tmp_path, monkeypatch) -> None:
    (tmp_path / "kernels.so").write_bytes(b"kernels")
    library = tmp_path / "_C.so"
    library.symlink_to("kernels.so")
    for loaded, expected in (
        (
            SimpleNamespace(__file__=str(library)),
            {
                "loaded": True,
                "path": str(library.resolve()),
                "sha256": hashlib.sha256(b"kernels").hexdigest(),
            },
        ),
        (None, {"loaded": False}),
    ):
        monkeypatch.delattr(rl_engine, "_C", raising=False)
        monkeypatch.setitem(sys.modules, "rl_engine._C", loaded)
        extension.cache_clear()
        found = extension()
        assert loaded is not None or "_C" in found.pop("error")
        assert found == expected
    extension.cache_clear()


@pytest.mark.parametrize(
    "hip, properties, platform",
    [
        (None, {"major": 8, "minor": 9}, "cuda-8.9"),
        ("7.0", {"gcnArchName": "gfx942:sramecc+:xnack-"}, "rocm-gfx942"),
        (None, None, "cpu"),
    ],
)
def test_platform(monkeypatch, hip, properties, platform) -> None:
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: properties is not None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", {1: SimpleNamespace(**(properties or {}))}.get
    )
    assert read_platform() == platform
