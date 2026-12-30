# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the supervised child-probe wrapper used by hardware probes."""

from __future__ import annotations

import json
import os
import sys
import time

import pytest

from rl_engine.validation.distributed.ulysses_sp import run_supervised_probe

pytestmark = pytest.mark.unit


def _write_marker(path: str, payload: dict) -> str:
    text = json.dumps(payload)
    return f"import pathlib; pathlib.Path({path!r}).write_text({text!r})"


def test_supervised_probe_passed_failed_missing_marker_and_timeout(tmp_path):
    marker = tmp_path / "marker.json"
    sidecar = tmp_path / "sidecar.json"
    passed = run_supervised_probe(
        [sys.executable, "-c", _write_marker(str(marker), {"ok": True, "ranks": [0, 1]})],
        timeout=5,
        marker_path=str(marker),
        sidecar_path=str(sidecar),
    )
    assert passed["status"] == "passed"
    assert json.loads(sidecar.read_text())["status"] == "passed"
    # Simulate a child writing a rank marker (including zero ranks) only on success.
    marker.write_text("{bad-json")
    failed_marker = run_supervised_probe(
        [sys.executable, "-c", "import sys; sys.exit(1)"],
        timeout=5,
        marker_path=str(marker),
    )
    assert failed_marker["status"] == "failed"
    # Exit 0 without the explicit success marker must not pass.
    missing = run_supervised_probe(
        [sys.executable, "-c", "pass"],
        timeout=5,
        marker_path=str(marker),
    )
    assert missing["status"] == "failed"
    # Timeout kills the process group promptly and records timeout.
    start = time.monotonic()
    timed = run_supervised_probe(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        timeout=0.3,
        marker_path=str(marker),
        sidecar_path=str(sidecar),
    )
    elapsed = time.monotonic() - start
    assert timed["status"] == "timeout"
    assert elapsed < 5.0
    assert json.loads(sidecar.read_text())["status"] == "timeout"
    with pytest.raises(Exception):
        run_supervised_probe([sys.executable, "-c", "pass"], timeout=0, marker_path=str(marker))


def test_supervised_probe_timeout_kills_descendant_process_group(tmp_path):
    marker = tmp_path / "marker.json"
    pid_file = tmp_path / "grandchild.pid"
    child_code = (
        "import os, pathlib, signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        "time.sleep(60)"
    )
    parent_code = (
        "import subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        "time.sleep(60)"
    )
    start = time.monotonic()
    result = run_supervised_probe(
        [sys.executable, "-c", parent_code],
        timeout=0.5,
        marker_path=str(marker),
    )
    elapsed = time.monotonic() - start
    assert result["status"] == "timeout"
    # Bounded cleanup: TERM grace + KILL escalation, never an unbounded communicate().
    assert elapsed < 3.0
    deadline = time.monotonic() + 2.0
    pid = int(pid_file.read_text())
    gone = False
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            gone = True
            break
        except PermissionError:
            break
        time.sleep(0.02)
    assert gone
