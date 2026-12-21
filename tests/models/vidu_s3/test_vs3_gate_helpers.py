# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared gate helper (RFC #1015): a missing output fails, a report is always written."""

from __future__ import annotations

import json
import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from benchmarks.vidu_s3._gate import Gate  # noqa: E402


@pytest.mark.parametrize(
    "outputs", [[None, None], [torch.ones(2), None], [], [[torch.ones(2)], [None]]]
)
def test_deterministic_refuses_missing_outputs(outputs):
    gate = Gate("t")
    assert not gate.deterministic("missing", lambda: outputs)
    assert gate.checks[-1]["pass"] is False


def test_deterministic_accepts_equal_outputs():
    gate = Gate("t")
    assert gate.deterministic("one", lambda: torch.ones(2))
    assert gate.deterministic("nested", lambda: [torch.ones(2), [torch.zeros(3)]])
    draws = iter([torch.zeros(2), torch.ones(2)])
    assert not gate.deterministic("drift", lambda: next(draws))


def test_finish_creates_the_output_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "none")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (0, 0))
    gate = Gate("t")
    gate.flag("ok", True)
    out = tmp_path / "new" / "row.json"
    assert gate.finish(str(out)) == 0
    assert json.loads(out.read_text())["pass"] is True
