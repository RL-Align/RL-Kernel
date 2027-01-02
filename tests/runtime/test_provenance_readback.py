# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json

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
