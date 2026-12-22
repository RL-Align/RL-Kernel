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


@pytest.mark.parametrize("shape", [(4, 1), (4,), (3, 8)])
def test_accuracy_refuses_another_shape(shape):
    gate = Gate("t")
    exact = torch.ones(4, 8, dtype=torch.float64)
    assert not gate.accuracy("bad", torch.ones(shape), exact, rel_tol=1.0)
    assert gate.checks[-1]["kind"] == "accuracy" and "layout" in gate.checks[-1]
    assert gate.accuracy("good", torch.ones(4, 8), exact, rel_tol=0.0)


def test_a_gate_without_gated_checks_does_not_pass(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "none")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (0, 0))
    gate = Gate("t")
    gate.flag("reported", True, gated=False)
    assert gate.finish(None) == 1
