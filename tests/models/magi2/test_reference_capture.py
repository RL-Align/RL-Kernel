# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 Preview opt-in reference capture harness (RFC #1114 row 02)."""

from __future__ import annotations

import ast
import inspect
import json
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from torch import nn

import rl_engine.models.magi2.reference_capture as capture_mod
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


class _MockModalityDispatcher:
    """Plain non-dataclass helper mimicking SandAI's ``ModalityDispatcher`` argument."""

    def __init__(self, device: torch.device) -> None:
        self.video_indices = torch.tensor([0, 1], dtype=torch.int64, device=device)
        self.audio_indices = torch.tensor([2, 3, 4], dtype=torch.int64, device=device)
        self.modality_order = "video_then_audio"


class _MockDiTBlock(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(hidden))

    def forward(
        self, x: torch.Tensor, dispatcher: _MockModalityDispatcher | None = None
    ) -> torch.Tensor:
        del dispatcher
        return self.proj(x) + 0.5


class _MockBlockStack(nn.Module):
    def __init__(self, num_layers: int = 2, hidden: int = 8) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_MockDiTBlock(hidden) for _ in range(num_layers)])


class _MockDiTModel(nn.Module):
    def __init__(self, num_layers: int = 2, hidden: int = 8) -> None:
        super().__init__()
        self.block = _MockBlockStack(num_layers=num_layers, hidden=hidden)

    def forward(
        self, x: torch.Tensor, dispatcher: _MockModalityDispatcher | None = None
    ) -> torch.Tensor:
        h = x
        for layer in self.block.layers:
            h = layer(h, dispatcher)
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
        pass_dispatcher: bool = False,
    ) -> None:
        self.model = model
        self.video_scheduler = video_scheduler
        self.audio_scheduler = audio_scheduler
        self.mutate_input_in_place = mutate_input_in_place
        self.pass_dispatcher = pass_dispatcher
        self.last_return: tuple[torch.Tensor, torch.Tensor] | None = None

    def sample(self, sampler_input: _MockSamplerInput) -> tuple[torch.Tensor, torch.Tensor]:
        vid = sampler_input.latent
        aud = sampler_input.audio_latent
        if self.mutate_input_in_place:
            # Mutate the input buffer in place after entry to prove pre-call snapshot isolation.
            vid.add_(99.0)
            aud.add_(-99.0)
        dispatcher = _MockModalityDispatcher(vid.device) if self.pass_dispatcher else None
        pred_vid = self.model(vid, dispatcher)
        pred_aud = aud * 0.5
        next_vid = self.video_scheduler.step(pred_vid, 999, vid).prev_sample
        next_aud = self.audio_scheduler.step(pred_aud, 999, aud).prev_sample
        out = (next_vid, next_aud)
        self.last_return = out
        return out


class _MockSandAIRuntime:
    """Mock mimicking SandAI ``Magi2InferenceEngine`` call structure without SandAI installed."""

    def __init__(
        self,
        *,
        device: torch.device | None = None,
        mutate_in_place: bool = False,
        use_negative_prompt: bool = True,
        negative_prompt: str = "low quality, blurry",
        pass_dispatcher: bool = False,
    ) -> None:
        self.device = device if device is not None else torch.device("cpu")
        self.use_negative_prompt = use_negative_prompt
        self.negative_prompt = negative_prompt
        self.model = _MockDiTModel(num_layers=2, hidden=8).to(self.device)
        self.video_scheduler = _MockScheduler()
        self.audio_scheduler = _MockScheduler()
        self.sampler = _MockSampler(
            self.model,
            self.video_scheduler,
            self.audio_scheduler,
            mutate_input_in_place=mutate_in_place,
            pass_dispatcher=pass_dispatcher,
        )
        self.last_pos_text: torch.Tensor | None = None
        self.last_neg_text: torch.Tensor | None = None
        self.last_init_vid: torch.Tensor | None = None
        self.last_init_aud: torch.Tensor | None = None

    def get_text_embedding(self, prompt: str) -> torch.Tensor:
        seed = sum((idx + 1) * ord(ch) for idx, ch in enumerate(prompt)) + 1
        gen = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn((1, 4, 8), generator=gen, dtype=torch.float32).to(self.device)

    def get_null_feature(self) -> torch.Tensor:
        # Match upstream Magi2InferenceEngine: when use_negative_prompt=True, get_null_feature
        # delegates to self.get_text_embedding(self.negative_prompt).
        if self.use_negative_prompt:
            out = self.get_text_embedding(self.negative_prompt)
        else:
            gen = torch.Generator(device="cpu").manual_seed(999)
            out = torch.randn((1, 4, 8), generator=gen, dtype=torch.float32).to(self.device)
        self.last_neg_text = out
        return out

    def evaluate(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        pos = self.get_text_embedding(prompt)
        self.last_pos_text = pos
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
    tree = ast.parse(inspect.getsource(capture_mod))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    forbidden_prefixes = ("inference", "sandai", "rl_engine.models.magi2")
    assert not any(
        name == p or name.startswith(p + ".") for name in imported for p in forbidden_prefixes
    )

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


def test_mock_runtime_isolates_nested_negative_prompt_and_preserves_returns(
    tmp_path: Path,
) -> None:
    baseline_rt = _MockSandAIRuntime(use_negative_prompt=True)
    base_vid, base_aud = baseline_rt.evaluate("a lighthouse at dawn")

    rt = _MockSandAIRuntime(use_negative_prompt=True)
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
    assert report.rank == 0
    assert report.has_missing_taps is False
    assert report.has_truncated_taps is False
    expected_taps = (
        TAP_TEXT_POSITIVE,
        TAP_TEXT_NEGATIVE,
        TAP_INITIAL_NOISE,
        block_boundary_tap_name(0),
        TAP_VIDEO_SCHEDULER_STEP,
        TAP_AUDIO_SCHEDULER_STEP,
    )
    assert report.requested_taps == expected_taps

    # Nested get_text_embedding(negative_prompt) inside get_null_feature MUST NOT leak into
    # text_conditioning.positive: exactly 1 positive call and 1 distinct negative call.
    rank_dir = out_dir / "rank_0000"
    index_data = json.loads((rank_dir / "capture_index.json").read_text(encoding="utf-8"))
    assert index_data["status"] == "complete"
    assert index_data["rank"] == 0
    assert index_data["missing_taps"] == {}
    assert len(index_data["captured_taps"][TAP_TEXT_POSITIVE]) == 1
    assert len(index_data["captured_taps"][TAP_TEXT_NEGATIVE]) == 1

    pos_art = rank_dir / index_data["captured_taps"][TAP_TEXT_POSITIVE][0]["artifact_path"]
    neg_art = rank_dir / index_data["captured_taps"][TAP_TEXT_NEGATIVE][0]["artifact_path"]
    pos_payload = torch.load(pos_art, weights_only=True)
    neg_payload = torch.load(neg_art, weights_only=True)
    assert pos_payload["scalars"]["args.0"] == "a lighthouse at dawn"
    assert torch.equal(pos_payload["tensors"]["return"], rt.last_pos_text)
    assert torch.equal(neg_payload["tensors"]["return"], rt.last_neg_text)
    assert not torch.equal(pos_payload["tensors"]["return"], neg_payload["tensors"]["return"])

    noise_art = rank_dir / index_data["captured_taps"][TAP_INITIAL_NOISE][0]["artifact_path"]
    noise_payload = torch.load(noise_art, weights_only=True)
    assert torch.equal(noise_payload["tensors"]["arg0.latent"], rt.last_init_vid)
    assert torch.equal(noise_payload["tensors"]["arg0.audio_latent"], rt.last_init_aud)

    blk_art = rank_dir / index_data["captured_taps"][block_boundary_tap_name(0)][0]["artifact_path"]
    blk_payload = torch.load(blk_art, weights_only=True)
    assert "input.0" in blk_payload["tensors"]
    assert "output" in blk_payload["tensors"]

    sched_art = rank_dir / index_data["captured_taps"][TAP_VIDEO_SCHEDULER_STEP][0]["artifact_path"]
    sched_payload = torch.load(sched_art, weights_only=True)
    assert torch.equal(sched_payload["tensors"]["return.prev_sample"], out[0])

    # Hooks cleanly detach after context exit.
    pt_files_before = sorted(out_dir.rglob("*.pt"))
    rt.evaluate("after detach")
    pt_files_after = sorted(out_dir.rglob("*.pt"))
    assert pt_files_after == pt_files_before
    for tap_name in expected_taps:
        assert len(harness._captured_calls[tap_name]) == 1
    assert harness.get_captured_payloads(TAP_TEXT_POSITIVE) == []


def test_crashed_run_after_all_taps_fired_records_aborted_status(tmp_path: Path) -> None:
    rt = _MockSandAIRuntime()
    out_dir = tmp_path / "aborted_run"
    cfg = CaptureConfig(output_dir=out_dir, enabled=True, strict=True)
    with pytest.raises(RuntimeError, match="step 37 crash"):
        with ReferenceCaptureHarness(cfg) as harness:
            harness.attach_sandai_runtime(rt, block_indices=(0,))
            # All 6 taps fire before the exception is raised.
            rt.evaluate("before crash")
            raise RuntimeError("step 37 crash")

    report = harness.report
    assert report is not None
    assert report.status == "aborted"
    assert report.aborted_exception_type == "RuntimeError"
    assert report.aborted_exception_message == "step 37 crash"

    index_data = json.loads(
        (out_dir / "rank_0000" / "capture_index.json").read_text(encoding="utf-8")
    )
    assert index_data["status"] == "aborted"
    assert index_data["aborted_exception_type"] == "RuntimeError"
    assert index_data["aborted_exception_message"] == "step 37 crash"


def test_rank_isolation_and_refuse_overwrite_existing_index(tmp_path: Path) -> None:
    shared_dir = tmp_path / "cp8_ep8_shared"
    rt0 = _MockSandAIRuntime()
    rt1 = _MockSandAIRuntime()

    with ReferenceCaptureHarness(CaptureConfig(output_dir=shared_dir, rank=0, strict=True)) as h0:
        h0.attach_sandai_runtime(rt0, block_indices=(0,))
        rt0.evaluate("rank zero prompt")

    with ReferenceCaptureHarness(CaptureConfig(output_dir=shared_dir, rank=1, strict=True)) as h1:
        h1.attach_sandai_runtime(rt1, block_indices=(0,))
        rt1.evaluate("rank one prompt")

    idx0 = json.loads((shared_dir / "rank_0000" / "capture_index.json").read_text(encoding="utf-8"))
    idx1 = json.loads((shared_dir / "rank_0001" / "capture_index.json").read_text(encoding="utf-8"))
    assert idx0["rank"] == 0 and idx1["rank"] == 1
    p0 = torch.load(
        shared_dir / "rank_0000" / idx0["captured_taps"][TAP_TEXT_POSITIVE][0]["artifact_path"],
        weights_only=True,
    )
    p1 = torch.load(
        shared_dir / "rank_0001" / idx1["captured_taps"][TAP_TEXT_POSITIVE][0]["artifact_path"],
        weights_only=True,
    )
    assert p0["scalars"]["args.0"] == "rank zero prompt"
    assert p1["scalars"]["args.0"] == "rank one prompt"

    # Re-entering with the same output_dir + rank must refuse to overwrite capture_index.json.
    with pytest.raises(FileExistsError, match="capture_index.json"):
        with ReferenceCaptureHarness(CaptureConfig(output_dir=shared_dir, rank=0)):
            pass


def test_skipped_unsupported_args_logged_and_custom_object_fields_extracted(tmp_path: Path) -> None:
    # Without object_fields, plain _MockModalityDispatcher is explicitly listed in skipped_args.
    rt_skip = _MockSandAIRuntime(pass_dispatcher=True)
    out_skip = tmp_path / "with_skipped"
    with ReferenceCaptureHarness(CaptureConfig(output_dir=out_skip, strict=True)) as h_skip:
        h_skip.attach_sandai_runtime(rt_skip, block_indices=(0,))
        rt_skip.evaluate("dispatcher test")

    idx_skip = json.loads(
        (out_skip / "rank_0000" / "capture_index.json").read_text(encoding="utf-8")
    )
    blk_call = idx_skip["captured_taps"][block_boundary_tap_name(0)][0]
    assert any(
        item["name"] == "input.1" and item["type"].endswith("_MockModalityDispatcher")
        for item in blk_call["skipped_args"]
    )

    # With caller-configured object_fields, _MockModalityDispatcher fields are captured cleanly.
    rt_cap = _MockSandAIRuntime(pass_dispatcher=True)
    out_cap = tmp_path / "with_object_fields"
    cfg_cap = CaptureConfig(
        output_dir=out_cap,
        strict=True,
        object_fields={
            "_MockModalityDispatcher": ("video_indices", "audio_indices", "modality_order")
        },
    )
    with ReferenceCaptureHarness(cfg_cap) as h_cap:
        h_cap.attach_sandai_runtime(rt_cap, block_indices=(0,))
        rt_cap.evaluate("dispatcher test")

    idx_cap = json.loads((out_cap / "rank_0000" / "capture_index.json").read_text(encoding="utf-8"))
    blk_cap_call = idx_cap["captured_taps"][block_boundary_tap_name(0)][0]
    assert blk_cap_call["skipped_args"] == []
    assert "input.1.video_indices" in blk_cap_call["tensors"]
    assert "input.1.audio_indices" in blk_cap_call["tensors"]
    assert blk_cap_call["scalars"]["input.1.modality_order"] == "video_then_audio"
    blk_pt = torch.load(
        out_cap / "rank_0000" / blk_cap_call["artifact_path"],
        weights_only=True,
    )
    assert torch.equal(blk_pt["tensors"]["input.1.video_indices"], torch.tensor([0, 1]))
    assert torch.equal(blk_pt["tensors"]["input.1.audio_indices"], torch.tensor([2, 3, 4]))


def test_pre_call_snapshot_isolated_from_in_place_mutation(tmp_path: Path) -> None:
    rt = _MockSandAIRuntime(mutate_in_place=True)
    cfg = CaptureConfig(output_dir=tmp_path / "mut", enabled=True, save_artifacts=False)
    with ReferenceCaptureHarness(cfg) as harness:
        harness.attach_sandai_runtime(rt, block_indices=(0,))
        rt.evaluate("mutate test")

    noise_payload = harness.get_captured_payloads(TAP_INITIAL_NOISE)[0]
    assert torch.equal(noise_payload["tensors"]["arg0.latent"], rt.last_init_vid)
    assert torch.equal(noise_payload["tensors"]["arg0.audio_latent"], rt.last_init_aud)

    class _InPlaceKwargsBlock(nn.Module):
        def forward(self, x: torch.Tensor, *, mask: torch.Tensor) -> torch.Tensor:
            x.add_(7.0)
            return x * mask

    blk = _InPlaceKwargsBlock()
    x_in = torch.ones((1, 4), dtype=torch.float32)
    mask_in = torch.full((1, 4), 2.0, dtype=torch.float32)
    x_orig = x_in.clone()
    with ReferenceCaptureHarness(CaptureConfig(enabled=True, save_artifacts=False)) as h2:
        h2.register_module_tap("inplace.block", blk)
        y = blk(x_in, mask=mask_in)
    p = h2.get_captured_payloads("inplace.block")[0]
    assert torch.equal(p["tensors"]["input.0"], x_orig)
    assert torch.equal(p["tensors"]["kwargs.mask"], mask_in)
    assert torch.equal(p["tensors"]["output"], y)


def test_requested_but_missing_taps_are_reported_and_raise_in_strict_mode(tmp_path: Path) -> None:
    rt = _MockSandAIRuntime()
    unused_module = nn.Linear(4, 4)

    out_dir = tmp_path / "missing_non_strict"
    cfg = CaptureConfig(output_dir=out_dir, enabled=True, strict=False)
    with ReferenceCaptureHarness(cfg) as harness:
        harness.attach_sandai_runtime(rt, block_indices=(0, 99, -1))
        harness.register_module_tap("unused.submodule", unused_module)
        harness.register_method_tap("nonexistent.method", rt, "does_not_exist")
        rt.evaluate("missing tap check")

    report = harness.report
    assert report is not None
    assert report.status == "incomplete_missing_taps"
    assert report.has_missing_taps is True
    assert block_boundary_tap_name(99) in report.missing_taps
    assert block_boundary_tap_name(-1) in report.missing_taps
    assert "unused.submodule" in report.missing_taps
    assert "nonexistent.method" in report.missing_taps

    # Standalone finalize() without entering context manager creates rank_dir cleanly.
    standalone_dir = tmp_path / "standalone_no_enter"
    standalone = ReferenceCaptureHarness(CaptureConfig(output_dir=standalone_dir, enabled=True))
    standalone.record_missing_tap("missing.standalone", "target absent")
    standalone_report = standalone.finalize()
    assert standalone_report.status == "incomplete_missing_taps"
    assert (standalone_dir / "rank_0000" / "capture_index.json").is_file()

    # Strict mode raises MissingTapError with exact missing tap mapping.
    cfg_strict = CaptureConfig(output_dir=tmp_path / "missing_strict", enabled=True, strict=True)
    with pytest.raises(MissingTapError) as exc_info:
        with ReferenceCaptureHarness(cfg_strict) as harness:
            harness.attach_sandai_runtime(rt, block_indices=(0, 99))
            rt.evaluate("strict missing")
    assert block_boundary_tap_name(99) in exc_info.value.missing_taps


def test_max_calls_truncation_recorded_and_duplicate_tap_rejected(tmp_path: Path) -> None:
    rt = _MockSandAIRuntime()
    out_dir = tmp_path / "cap"
    cfg = CaptureConfig(
        output_dir=out_dir, enabled=True, save_artifacts=True, retain_in_memory=True
    )
    with ReferenceCaptureHarness(cfg) as harness:
        with pytest.raises(ValueError, match="max_calls"):
            harness.register_method_tap("bad.cap", rt.video_scheduler, "step", max_calls=0)
        with pytest.raises(ValueError, match="max_calls"):
            harness.register_module_tap("bad.mod.cap", rt.model.block.layers[0], max_calls=-1)
        harness.register_method_tap("sched.step", rt.video_scheduler, "step", max_calls=1)
        with pytest.raises(ValueError, match="duplicate capture tap"):
            harness.register_method_tap("sched.step", rt.video_scheduler, "step")
        for idx in range(5):
            rt.evaluate(f"run {idx}")

    assert len(harness.get_captured_payloads("sched.step")) == 1
    assert harness.report is not None
    assert harness.report.has_truncated_taps is True
    assert harness.report.truncated_taps == ("sched.step",)
    stats = harness.report.tap_call_stats["sched.step"]
    assert stats == {
        "observed_calls": 5,
        "captured_calls": 1,
        "max_calls": 1,
        "truncated": True,
    }
    idx = json.loads((out_dir / "rank_0000" / "capture_index.json").read_text(encoding="utf-8"))
    assert idx["truncated_taps"] == ["sched.step"]
    assert idx["tap_call_stats"]["sched.step"]["observed_calls"] == 5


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
    sched_payload = harness.get_captured_payloads(TAP_VIDEO_SCHEDULER_STEP)[0]
    captured_prev = sched_payload["tensors"]["return.prev_sample"]
    assert captured_prev.device.type == "cpu"
    assert torch.equal(captured_prev, out[0].cpu())
    meta = harness.report.captured_taps[TAP_VIDEO_SCHEDULER_STEP][0].tensors["return.prev_sample"]
    assert meta["source_device"].startswith("cuda")
