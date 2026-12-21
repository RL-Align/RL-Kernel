# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 Preview opt-in reference capture harness (RFC #1114 row 02)."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from torch import nn

from rl_engine.models.magi2.reference_capture import (
    TAP_AUDIO_SCHEDULER_STEP,
    TAP_INITIAL_NOISE,
    TAP_TEXT_NEGATIVE,
    TAP_TEXT_POSITIVE,
    TAP_VIDEO_SCHEDULER_STEP,
    CaptureConfig,
    MissingTapError,
    ReferenceCaptureHarness,
    block_boundary_tap_name,
)


@dataclass
class _MockSamplerInput:
    video_t_list: torch.Tensor
    audio_t_list: torch.Tensor
    latent: torch.Tensor
    audio_latent: torch.Tensor
    txt_feat: torch.Tensor
    null_txt_feat: torch.Tensor


@dataclass
class _MockSchedulerOutput:
    prev_sample: torch.Tensor


class _MockDiTBlock(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x) + 0.5


class _MockBlockStack(nn.Module):
    def __init__(self, num_layers: int = 2, hidden: int = 8) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_MockDiTBlock(hidden) for _ in range(num_layers)])


class _MockDiTModel(nn.Module):
    def __init__(self, num_layers: int = 2, hidden: int = 8) -> None:
        super().__init__()
        self.block = _MockBlockStack(num_layers=num_layers, hidden=hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.block.layers:
            h = layer(h)
        return h


class _MockScheduler:
    def step(
        self, model_output: torch.Tensor, timestep: int, sample: torch.Tensor
    ) -> _MockSchedulerOutput:
        return _MockSchedulerOutput(prev_sample=sample - 0.1 * model_output)


class _MockSampler:
    def __init__(
        self,
        model: _MockDiTModel,
        video_scheduler: _MockScheduler,
        audio_scheduler: _MockScheduler,
        *,
        mutate_input_in_place: bool = False,
    ) -> None:
        self.model = model
        self.video_scheduler = video_scheduler
        self.audio_scheduler = audio_scheduler
        self.mutate_input_in_place = mutate_input_in_place
        self.last_return: tuple[torch.Tensor, torch.Tensor] | None = None

    def sample(self, sampler_input: _MockSamplerInput) -> tuple[torch.Tensor, torch.Tensor]:
        vid = sampler_input.latent
        aud = sampler_input.audio_latent
        if self.mutate_input_in_place:
            # Mutate the input buffer in place after entry to prove pre-call snapshot isolation.
            vid.add_(99.0)
            aud.add_(-99.0)
        pred_vid = self.model(vid)
        pred_aud = aud * 0.5
        next_vid = self.video_scheduler.step(pred_vid, 999, vid).prev_sample
        next_aud = self.audio_scheduler.step(pred_aud, 999, aud).prev_sample
        out = (next_vid, next_aud)
        self.last_return = out
        return out


class _MockSandAIRuntime:
    """Minimal mock mimicking SandAI ``Magi2InferenceEngine`` layout without SandAI installed."""

    def __init__(
        self, *, device: torch.device | None = None, mutate_in_place: bool = False
    ) -> None:
        self.device = device if device is not None else torch.device("cpu")
        self.model = _MockDiTModel(num_layers=2, hidden=8).to(device)
        self.video_scheduler = _MockScheduler()
        self.audio_scheduler = _MockScheduler()
        self.sampler = _MockSampler(
            self.model,
            self.video_scheduler,
            self.audio_scheduler,
            mutate_input_in_place=mutate_in_place,
        )
        self.last_pos_text: torch.Tensor | None = None
        self.last_neg_text: torch.Tensor | None = None
        self.last_init_vid: torch.Tensor | None = None
        self.last_init_aud: torch.Tensor | None = None

    def get_text_embedding(self, prompt: str) -> torch.Tensor:
        gen = torch.Generator(device="cpu").manual_seed(len(prompt) + 1)
        out = torch.randn((1, 4, 8), generator=gen, dtype=torch.float32).to(self.device)
        self.last_pos_text = out
        return out

    def get_null_feature(self) -> torch.Tensor:
        gen = torch.Generator(device="cpu").manual_seed(999)
        out = torch.randn((1, 4, 8), generator=gen, dtype=torch.float32).to(self.device)
        self.last_neg_text = out
        return out

    def evaluate(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        pos = self.get_text_embedding(prompt)
        neg = self.get_null_feature()
        gen = torch.Generator(device="cpu").manual_seed(42)
        vid_noise = torch.randn((1, 2, 8), generator=gen, dtype=torch.float32).to(self.device)
        aud_noise = torch.randn((1, 3, 8), generator=gen, dtype=torch.float32).to(self.device)
        self.last_init_vid = vid_noise.clone()
        self.last_init_aud = aud_noise.clone()
        sampler_input = _MockSamplerInput(
            video_t_list=torch.tensor([999, 989], dtype=torch.int64, device=self.device),
            audio_t_list=torch.tensor([999, 989], dtype=torch.int64, device=self.device),
            latent=vid_noise,
            audio_latent=aud_noise,
            txt_feat=pos,
            null_txt_feat=neg,
        )
        return self.sampler.sample(sampler_input)


def test_imports_without_sandai_and_opt_in_disabled_is_noop(tmp_path: Path) -> None:
    assert "inference" not in sys.modules
    runtime = _MockSandAIRuntime()

    cfg = CaptureConfig(output_dir=tmp_path / "disabled", enabled=False)
    with ReferenceCaptureHarness(cfg) as harness:
        harness.attach_sandai_runtime(runtime, block_indices=(0,))
        out = runtime.evaluate("a cat running")

    assert harness.report is not None
    assert harness.report.enabled is False
    assert harness.report.status == "disabled"
    assert harness.report.requested_taps == ()
    assert harness.report.captured_taps == {}
    assert not (tmp_path / "disabled").exists()
    assert out is runtime.sampler.last_return


def test_mock_runtime_captures_text_noise_block_and_scheduler_preserving_returns(
    tmp_path: Path,
) -> None:
    # Run baseline without harness to verify bitwise-identical outputs.
    baseline_rt = _MockSandAIRuntime()
    base_vid, base_aud = baseline_rt.evaluate("a lighthouse at dawn")

    # Run with harness enabled + in-place mutation in sampler to verify pre-call snapshot isolation.
    rt = _MockSandAIRuntime(mutate_in_place=False)
    out_dir = tmp_path / "raw_artifacts"
    cfg = CaptureConfig(output_dir=out_dir, enabled=True, strict=True)
    with ReferenceCaptureHarness(cfg) as harness:
        harness.attach_sandai_runtime(rt, block_indices=(0,))
        out = rt.evaluate("a lighthouse at dawn")

    # Exact return value object identity & bitwise value preservation.
    assert out is rt.sampler.last_return
    assert torch.equal(out[0], base_vid)
    assert torch.equal(out[1], base_aud)

    report = harness.report
    assert report is not None
    assert report.status == "complete"
    assert report.has_missing_taps is False
    expected_taps = (
        TAP_TEXT_POSITIVE,
        TAP_TEXT_NEGATIVE,
        TAP_INITIAL_NOISE,
        block_boundary_tap_name(0),
        TAP_VIDEO_SCHEDULER_STEP,
        TAP_AUDIO_SCHEDULER_STEP,
    )
    assert report.requested_taps == expected_taps

    # Verify capture_index.json and raw .pt artifact files exist and match exact tensor values.
    index_data = json.loads((out_dir / "capture_index.json").read_text(encoding="utf-8"))
    assert index_data["status"] == "complete"
    assert index_data["missing_taps"] == {}

    text_art = out_dir / index_data["captured_taps"][TAP_TEXT_POSITIVE][0]["artifact_path"]
    text_payload = torch.load(text_art, weights_only=True)
    assert torch.equal(text_payload["tensors"]["return"], rt.last_pos_text)

    noise_art = out_dir / index_data["captured_taps"][TAP_INITIAL_NOISE][0]["artifact_path"]
    noise_payload = torch.load(noise_art, weights_only=True)
    assert torch.equal(noise_payload["tensors"]["arg0.latent"], rt.last_init_vid)
    assert torch.equal(noise_payload["tensors"]["arg0.audio_latent"], rt.last_init_aud)

    blk_art = out_dir / index_data["captured_taps"][block_boundary_tap_name(0)][0]["artifact_path"]
    blk_payload = torch.load(blk_art, weights_only=True)
    assert "input.0" in blk_payload["tensors"]
    assert "output" in blk_payload["tensors"]

    sched_art = out_dir / index_data["captured_taps"][TAP_VIDEO_SCHEDULER_STEP][0]["artifact_path"]
    sched_payload = torch.load(sched_art, weights_only=True)
    assert torch.equal(sched_payload["tensors"]["return.prev_sample"], out[0])

    # After exiting context manager, hooks are cleanly detached (subsequent calls capture nothing).
    rt.evaluate("after detach")
    assert len(report.captured_taps[TAP_TEXT_POSITIVE]) == 1
    # Disk-backed capture defaults retain_in_memory=False to avoid hoarding RAM on 100-step runs.
    assert harness.get_captured_payloads(TAP_TEXT_POSITIVE) == []


def test_pre_call_snapshot_isolated_from_in_place_mutation(tmp_path: Path) -> None:
    rt = _MockSandAIRuntime(mutate_in_place=True)
    cfg = CaptureConfig(output_dir=tmp_path / "mut", enabled=True, save_artifacts=False)
    with ReferenceCaptureHarness(cfg) as harness:
        harness.attach_sandai_runtime(rt, block_indices=(0,))
        rt.evaluate("mutate test")

    noise_payload = harness.get_captured_payloads(TAP_INITIAL_NOISE)[0]
    # Captured initial noise must match pre-mutation values, NOT the +99.0 mutated values.
    assert torch.equal(noise_payload["tensors"]["arg0.latent"], rt.last_init_vid)
    assert torch.equal(noise_payload["tensors"]["arg0.audio_latent"], rt.last_init_aud)

    # In-place mutating nn.Module must also capture pre-mutation input via forward pre-hook.
    class _InPlaceBlock(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x.add_(7.0)
            return x * 2.0

    blk = _InPlaceBlock()
    x_in = torch.ones((1, 4), dtype=torch.float32)
    x_orig = x_in.clone()
    with ReferenceCaptureHarness(CaptureConfig(enabled=True, save_artifacts=False)) as h2:
        h2.register_module_tap("inplace.block", blk)
        y = blk(x_in)
    p = h2.get_captured_payloads("inplace.block")[0]
    assert torch.equal(p["tensors"]["input.0"], x_orig)
    assert torch.equal(p["tensors"]["output"], y)


def test_requested_but_missing_taps_are_reported_and_raise_in_strict_mode(tmp_path: Path) -> None:
    rt = _MockSandAIRuntime()
    unused_module = nn.Linear(4, 4)

    # Non-strict mode reports both unresolved target (layer 99) and never-triggered hook.
    out_dir = tmp_path / "missing_non_strict"
    cfg = CaptureConfig(output_dir=out_dir, enabled=True, strict=False)
    with ReferenceCaptureHarness(cfg) as harness:
        harness.attach_sandai_runtime(rt, block_indices=(0, 99))
        harness.register_module_tap("unused.submodule", unused_module)
        harness.register_method_tap("nonexistent.method", rt, "does_not_exist")
        rt.evaluate("missing tap check")

    report = harness.report
    assert report is not None
    assert report.status == "incomplete_missing_taps"
    assert report.has_missing_taps is True
    assert block_boundary_tap_name(99) in report.missing_taps
    assert "not found" in report.missing_taps[block_boundary_tap_name(99)]
    assert "unused.submodule" in report.missing_taps
    assert "never triggered" in report.missing_taps["unused.submodule"]
    assert "nonexistent.method" in report.missing_taps

    # Strict mode raises MissingTapError with exact missing tap mapping.
    cfg_strict = CaptureConfig(output_dir=tmp_path / "missing_strict", enabled=True, strict=True)
    with pytest.raises(MissingTapError) as exc_info:
        with ReferenceCaptureHarness(cfg_strict) as harness:
            harness.attach_sandai_runtime(rt, block_indices=(0, 99))
            rt.evaluate("strict missing")
    assert block_boundary_tap_name(99) in exc_info.value.missing_taps


def test_max_calls_cap_and_duplicate_tap_rejection(tmp_path: Path) -> None:
    rt = _MockSandAIRuntime()
    cfg = CaptureConfig(output_dir=tmp_path / "cap", enabled=True, save_artifacts=False)
    with ReferenceCaptureHarness(cfg) as harness:
        harness.register_method_tap("sched.step", rt.video_scheduler, "step", max_calls=1)
        with pytest.raises(ValueError, match="duplicate capture tap"):
            harness.register_method_tap("sched.step", rt.video_scheduler, "step")
        rt.evaluate("first")
        rt.evaluate("second")

    assert len(harness.get_captured_payloads("sched.step")) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_runtime_captures_detached_cpu_artifacts_and_preserves_cuda_return(
    tmp_path: Path,
) -> None:
    rt = _MockSandAIRuntime(device=torch.device("cuda"))
    out_dir = tmp_path / "cuda_capture"
    cfg = CaptureConfig(output_dir=out_dir, enabled=True, strict=True, retain_in_memory=True)
    with ReferenceCaptureHarness(cfg) as harness:
        harness.attach_sandai_runtime(rt, block_indices=(0,))
        out = rt.evaluate("cuda capture check")

    assert out is rt.sampler.last_return
    assert out[0].is_cuda and out[1].is_cuda
    assert harness.report is not None and harness.report.status == "complete"
    # Captured artifacts are detached CPU tensors with source_device recorded.
    sched_payload = harness.get_captured_payloads(TAP_VIDEO_SCHEDULER_STEP)[0]
    captured_prev = sched_payload["tensors"]["return.prev_sample"]
    assert captured_prev.device.type == "cpu"
    assert torch.equal(captured_prev, out[0].cpu())
    meta = harness.report.captured_taps[TAP_VIDEO_SCHEDULER_STEP][0].tensors["return.prev_sample"]
    assert meta["source_device"].startswith("cuda")
