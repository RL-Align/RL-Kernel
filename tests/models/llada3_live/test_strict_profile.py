# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from dataclasses import replace
from typing import Any

import pytest
import torch

from rl_engine.models.llada3_live.strict_profile import (
    KERNELS,
    OPERATORS,
    PACKAGES,
    StrictProfile,
    StrictReadback,
    check_runs,
)
from rl_engine.runtime.provenance.environment import platform, versions

PROFILE = StrictProfile(
    profile_id="llada3-live-eager",
    platform=platform(),
    versions=versions(PACKAGES),
    layouts={"rollout": "tp1", "trainer": "dp4-ep4"},
    kernels=KERNELS,
)
ROUTER = "model.layers.5.mlp.gate"
DRAFT = {"right_conv", "backward_kda_scan"}


def _record_all(readback: StrictReadback, operators: set[str]) -> None:
    for name in operators:
        dtype, shapes = OPERATORS[name]
        for shape in shapes:
            readback.record_call(f"module.{name}", name, KERNELS[name], dtype, shape)


def test_approved_runs(tmp_path) -> None:
    both = {"rollout": set(OPERATORS), "trainer": OPERATORS.keys() - DRAFT}
    for side, operators in both.items():
        readback = StrictReadback(PROFILE, side, PROFILE.layouts[side], tmp_path)
        _record_all(readback, operators)
        readback.flush()
    assert check_runs(tmp_path, both)["profile_id"] == PROFILE.profile_id
    with pytest.raises(ValueError, match=r"trainer rank 0 did not run \['right_conv'\]"):
        check_runs(tmp_path, {**both, "trainer": {"right_conv", "linear"}})
    with pytest.raises(ValueError, match="an unexpected one, of .'trainer'"):
        check_runs(tmp_path, {"rollout": OPERATORS})
    with pytest.raises(ValueError, match="an unexpected one, of .'draft'"):
        check_runs(tmp_path, {**both, "draft": DRAFT})


@pytest.mark.parametrize(
    "call, message",
    [
        ({"operator": "softmax"}, "'softmax' is not an approved operator"),
        ({"kernel": "sglang-grouped-topk"}, "grouped_router ran 'sglang-grouped-topk'"),
        ({"dtype": torch.float32}, "got torch.float32"),
        ({"shape": (1536, 512, 8, 8)}, r"got shape \(1536, 512, 8, 8\)"),
    ],
)
def test_rejected_call(call: dict[str, Any], message: str) -> None:
    """Another kernel, a fallback included, and an unlisted case name the module."""
    readback = StrictReadback(PROFILE, "rollout", "tp1")
    approved: dict[str, Any] = {
        "operator": "grouped_router",
        "kernel": "pytorch-eager",
        "dtype": torch.bfloat16,
        "shape": (1536, 128, 8, 8),
    }
    readback.record_call(ROUTER, **approved)
    with pytest.raises(ValueError, match=f"^{ROUTER}: .*{message}"):
        readback.record_call(ROUTER, **{**approved, **call})
    entries = readback.snapshot()["ops"]["grouped_router"]["entries"]
    assert entries == {ROUTER: {"pytorch-eager": 1}}


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"platform": "rocm-gfx942"}, "platform is"),
        ({"versions": {**PROFILE.versions, "triton": "0.0"}}, "versions is"),
        ({"layouts": {"rollout": "tp2"}}, "layout is tp1"),
        ({"layouts": {"trainer": "tp1"}}, "layout is tp1"),
        ({"kernels": {"linear": "pytorch-eager"}}, "must name a kernel of each operator"),
        ({"kernels": {**KERNELS, "softmax": "pytorch-eager"}}, "'softmax'"),
    ],
)
def test_other_environment(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        StrictReadback(replace(PROFILE, **changes), "rollout", "tp1")


def test_different_profiles(tmp_path) -> None:
    other = replace(PROFILE, kernels={**KERNELS, "rope": "strict-rope"})
    for side, profile in (("rollout", PROFILE), ("trainer", other)):
        readback = StrictReadback(profile, side, profile.layouts[side], tmp_path)
        readback.record_call("lm_head", "linear", "pytorch-eager", torch.bfloat16, (1536, 157248))
        readback.flush()
    with pytest.raises(ValueError, match="trainer rank 0 ran another profile than rollout"):
        check_runs(tmp_path, {"rollout": {"linear"}, "trainer": {"linear"}})
