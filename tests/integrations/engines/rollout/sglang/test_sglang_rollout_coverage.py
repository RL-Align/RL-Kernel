# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Family coverage read from a run report (RFC #642 Task 46 evidence chart)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from rl_engine.integrations.engines.rollout.sglang.qwen3_5_moe import FAMILIES
from tools.validation.models import plot_qwen3_5_moe_sglang_rollout as plot
from tools.validation.models import qwen3_5_moe_sglang_rollout as tool


def _refused(text: str, tp: int = 1) -> dict:
    return {"tp": tp, "ranks": {"rank0": {"refused": text}}}


def test_a_family_refusal_marks_only_the_listed_families():
    text = (
        "strict mode: no RL-Kernel operator for rope (Task 11; SGLang runs RotaryEmbedding); "
        "lm_head (Task 17; SGLang runs ParallelLMHead)"
    )
    grid = plot.coverage(_refused(text))
    assert {name for name, cell in grid.items() if cell == plot.REFUSED} == {"rope", "lm_head"}
    assert grid["tp_reduction"] == plot.ABSENT


def test_a_refusal_before_any_family_marks_every_family_refused():
    grid = plot.coverage(_refused("SGLang source digest 0123 is not a validated revision", tp=2))
    assert set(grid.values()) == {plot.REFUSED}
    assert set(grid) == set(FAMILIES)


def test_a_refusal_naming_an_unknown_family_is_an_error():
    with pytest.raises(ValueError, match="unknown operator family"):
        plot.coverage(_refused("needs: warp_drive (Task 99)"))


@pytest.mark.parametrize(("error", "passes"), [(None, True), ("OSError: disk full", False)])
def test_a_run_whose_capture_stopped_does_not_pass(error, passes):
    """An observed engine outlives a capture error, so the run has to report it."""

    rows = [{"rid": "x", "position": 1, "token": 2, "logprob": -1.0, "logprob_bits": 7}]
    rank = {"readback": [], "forwards": 3, "sites": [], "capture_error": error}
    args = SimpleNamespace(tp=1, mode="observe", expect_refusal=None)
    checks = tool._checks({"ranks": {"rank0": rank}}, {"rank0": rows}, args)
    assert checks["pass"] is passes
