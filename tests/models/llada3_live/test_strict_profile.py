# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import os
from dataclasses import asdict, replace
from typing import Any

import pytest
import torch

from rl_engine.models.llada3_live import strict_profile
from rl_engine.models.llada3_live.strict_profile import (
    KERNELS,
    OPERATORS,
    PACKAGES,
    StrictProfile,
    StrictReadback,
    check_runs,
)
from rl_engine.runtime.provenance.environment import extension, read_platform, versions

PROFILE = StrictProfile(
    profile_id="llada3-live-eager",
    platform=read_platform(),
    versions=versions(PACKAGES),
    layouts={"rollout": "tp1", "trainer": "dp4-ep4"},
    kernels=KERNELS,
)
STRICT = replace(PROFILE, kernels={**KERNELS, "grouped_router": "strict-router"})
ROUTER = "model.layers.5.mlp.gate"
DRAFT = {"right_conv", "backward_kda_scan"}


HIDDEN, VOCABULARY, HEADS, EXPERTS = 1536, 157248, 16, 128
PROJECTION_WIDTH = HEADS * 128
AUDIO, CHANNELS = 1280, 480
SHAPES = {
    "embedding": {(VOCABULARY, HIDDEN)},
    "rms_norm": {(HIDDEN,), (256,), (512,)},
    "linear": {
        *((HIDDEN, size) for size in (PROJECTION_WIDTH, HEADS, 5 * PROJECTION_WIDTH + HEADS)),
        *((HIDDEN, size) for size in (256, 576, 256 + 576, 4608, 2 * 4608, 512, 2 * 512)),
        *((size, HIDDEN) for size in (PROJECTION_WIDTH, 4608, 512, AUDIO)),
        *((256, HEADS * 192), (HIDDEN, VOCABULARY)),
        *((CHANNELS * 16, AUDIO), (AUDIO, AUDIO), (AUDIO, 4 * AUDIO), (4 * AUDIO, AUDIO)),
    },
    "short_conv": {(PROJECTION_WIDTH, 4), (3 * PROJECTION_WIDTH, 4)},
    "kda_scan": {(HEADS, 128)},
    "gated_rms_norm": {(128,)},
    "right_conv": {(PROJECTION_WIDTH, 3), (3 * PROJECTION_WIDTH, 3)},
    "backward_kda_scan": {(HEADS, 128)},
    "rope": {(64,)},
    "head_linear": {(HEADS, 128, 512), (HEADS, 512, 128)},
    "mla_attention": {(HEADS, 512 + 64, 512)},
    "head_gate": {(HEADS,)},
    "grouped_router": {(HIDDEN, EXPERTS, 8, 8)},
    "routed_experts": {(EXPERTS, HIDDEN, 512), (EXPERTS // 4, HIDDEN, 512)},
    "swiglu": {(512,), (4608,)},
    "expert_sum": {(8, HIDDEN)},
    "log_softmax": {(VOCABULARY,)},
    "token_draw": {(VOCABULARY,)},
    "rejection_accept": {(VOCABULARY,)},
    "greedy_accept": {(VOCABULARY,)},
    "whisper_features": {(6400,)},
    "conv2d": {(1, CHANNELS), (CHANNELS, CHANNELS)},
    "gelu": {(CHANNELS,), (4 * AUDIO,), (AUDIO,)},
    "layer_norm": {(AUDIO,)},
    "audio_attention": {(20, AUDIO // 20)},
}


def test_packages() -> None:
    assert {"torch", "triton", "pytorch-triton-rocm", "transformers"} < PROFILE.versions.keys()


def test_operators() -> None:
    """The widths of the released configuration, in the forms that section 3 of the RFC allows."""
    assert {name: shapes for name, (_, shapes) in OPERATORS.items()} == SHAPES
    sampling = ("log_softmax", "token_draw", "rejection_accept", "greedy_accept")
    other = {**dict.fromkeys(sampling, torch.float32), "whisper_features": torch.int16}
    for name, (dtype, _) in OPERATORS.items():
        assert dtype == other.get(name, torch.bfloat16), name


def test_approved_runs(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(os, "getpid", lambda: 1)
    both = {"rollout": set(OPERATORS), "trainer": OPERATORS.keys() - DRAFT}
    for side, operators in both.items():
        readback = StrictReadback(PROFILE, side, PROFILE.layouts[side], tmp_path)
        for name in operators:
            dtype, shapes = OPERATORS[name]
            for shape in shapes:
                readback.record_call(f"module.{name}", name, KERNELS[name], dtype, shape)
        readback.flush()
    assert check_runs(tmp_path, both) == asdict(PROFILE)
    with pytest.raises(ValueError, match=r"trainer rank 0 did not run \['right_conv'\]"):
        check_runs(tmp_path, {**both, "trainer": {"right_conv", "linear"}})
    with pytest.raises(ValueError, match="an unexpected one, of .'trainer'"):
        check_runs(tmp_path, {"rollout": OPERATORS})
    with pytest.raises(ValueError, match="an unexpected one, of .'draft'"):
        check_runs(tmp_path, {**both, "draft": DRAFT})
    # A second engine with the same rank.
    monkeypatch.setattr(os, "getpid", lambda: 2)
    StrictReadback(PROFILE, "rollout", "tp1", tmp_path).flush()
    with pytest.raises(ValueError, match="rollout rank 0 did not run"):
        check_runs(tmp_path, both)


@pytest.mark.parametrize(
    "call, message",
    [
        ({"operator": "softmax"}, "'softmax' is not an approved operator"),
        ({"kernel": KERNELS["grouped_router"]}, "grouped_router ran 'pytorch-eager'"),
        ({"dtype": torch.float32}, "got torch.float32"),
        ({"shape": (1536, 512, 8, 8)}, r"got shape \(1536, 512, 8, 8\)"),
    ],
)
def test_rejected_call(call: dict[str, Any], message: str) -> None:
    """Another kernel, a fallback included, and an unlisted case name the module."""
    readback = StrictReadback(STRICT, "rollout", "tp1")
    approved: dict[str, Any] = {
        "operator": "grouped_router",
        "kernel": "strict-router",
        "dtype": torch.bfloat16,
        "shape": (1536, 128, 8, 8),
    }
    readback.record_call(ROUTER, **approved)
    with pytest.raises(ValueError, match=f"^{ROUTER}: .*{message}"):
        readback.record_call(ROUTER, **{**approved, **call})
    record = readback.snapshot()
    assert record["extension"] == extension()
    assert record["ops"]["grouped_router"]["entries"] == {ROUTER: {"strict-router": 1}}


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"platform": "another"}, "platform is"),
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


@pytest.mark.parametrize(
    "changes", [{"kernels": {**KERNELS, "rope": "strict-rope"}}, {"platform": "rocm-gfx942"}]
)
def test_profile_mismatch(tmp_path, monkeypatch, changes: dict[str, Any]) -> None:
    monkeypatch.setenv("RANK", "0")
    other = replace(PROFILE, **changes)
    for side, profile in (("rollout", PROFILE), ("trainer", other)):
        monkeypatch.setattr(strict_profile, "read_platform", lambda found=profile.platform: found)
        readback = StrictReadback(profile, side, profile.layouts[side], tmp_path)
        readback.record_call("rotary", "rope", profile.kernels["rope"], torch.bfloat16, (64,))
    with pytest.raises(ValueError, match="trainer rank 0 ran another profile than rollout"):
        check_runs(tmp_path, {"rollout": {"rope"}, "trainer": {"rope"}})


@pytest.mark.parametrize("kernels", [("pytorch-eager",), ("strict-router", "pytorch-eager")])
def test_recorded_fallback(tmp_path, monkeypatch, kernels: tuple[str, ...]) -> None:
    """A file that holds another kernel is rejected, also beside the approved one."""
    monkeypatch.setenv("RANK", "0")
    readback = StrictReadback(STRICT, "rollout", "tp1", tmp_path)
    for kernel in kernels:
        readback.visit("grouped_router", kernel, entry=ROUTER)
    readback.flush()
    with pytest.raises(
        ValueError, match=f"rollout rank 0: {ROUTER} ran grouped_router on .*'pytorch-eager'"
    ):
        check_runs(tmp_path, {"rollout": {"grouped_router"}})
