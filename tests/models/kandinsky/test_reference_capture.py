# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU synthetic-fixture tests for Kandinsky reference capture hooks."""

from __future__ import annotations

import hashlib
import json
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, NamedTuple

import numpy as np
import pytest
import torch

from rl_engine.models.kandinsky import reference_capture
from rl_engine.models.kandinsky.evidence import TensorRecord
from rl_engine.models.kandinsky.reference_capture import (
    REFERENCE_CAPTURE_SCHEMA_VERSION,
    CapturedPass,
    ReferenceCaptureError,
    ReferenceCaptureHooks,
    ReferenceCaptureTrace,
    verify_reference_capture,
)

_EXPECTED_INPUT_LAYOUTS = {
    "latents": "BCTHW",
    "audio_latents": "BCL",
    "clean_tail": "BCTHW",
    "prompt_embeds": "BLD",
    "negative_prompt_embeds": "BLD",
    "pooled_projections": "BD",
    "negative_pooled_projections": "BD",
}


def _independent_digest(tensor: torch.Tensor, *, layout: str = "captured") -> str:
    cpu = tensor.detach().to(device="cpu").contiguous()
    dtype = str(cpu.dtype).replace("torch.", "")
    shape = tuple(int(dim) for dim in cpu.shape)
    raw = cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
    header = f"{dtype}|{shape}|{layout}|".encode("utf-8")
    return hashlib.sha256(header + raw).hexdigest()


class _SyntheticTransformer(torch.nn.Module):
    def __init__(self, *, fail_forward: bool = False) -> None:
        super().__init__()
        self.context_stack: list[str] = []
        self.fail_forward = fail_forward
        self.expected_inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.expected_outputs: list[tuple[torch.Tensor, torch.Tensor]] = []

    @contextmanager
    def cache_context(self, name: str, **kwargs: Any) -> Iterator[None]:
        self.context_stack.append(name)
        try:
            yield
        finally:
            self.context_stack.pop()

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        pooled_projections: torch.Tensor,
        timestep: torch.Tensor,
        return_dict: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | dict[str, torch.Tensor]:
        if self.fail_forward:
            raise RuntimeError("synthetic transformer failure")
        self.expected_inputs.append((hidden_states.clone(), audio_hidden_states.clone()))
        text_bias = encoder_hidden_states.mean() * 0.01
        pooled_bias = pooled_projections.mean()
        video_out = hidden_states * 0.5 + timestep * 0.1 + text_bias + pooled_bias
        audio_out = audio_hidden_states * 0.25 + text_bias + pooled_bias
        self.expected_outputs.append((video_out.clone(), audio_out.clone()))
        if return_dict:
            return {"sample": video_out, "audio_sample": audio_out}
        return video_out, audio_out


@dataclass(frozen=True)
class _SyntheticOutput:
    frames: torch.Tensor
    audio: torch.Tensor
    steps: int


class _SyntheticNamedTuple(NamedTuple):
    frames: torch.Tensor
    audio: torch.Tensor
    steps: int


@dataclass
class _SyntheticPipeline:
    transformer: _SyntheticTransformer
    steps: int = 2
    output_kind: str = "dict"
    nan_metadata: bool = False
    reseed_global_rng: bool = False

    def __call__(
        self,
        *,
        prompt_embeds: torch.Tensor,
        negative_prompt_embeds: torch.Tensor,
        pooled_projections: torch.Tensor,
        negative_pooled_projections: torch.Tensor,
        latents: torch.Tensor,
        audio_latents: torch.Tensor,
        clean_tail: torch.Tensor,
        generator: torch.Generator | None = None,
        expand_prompts: bool = False,
    ) -> dict[str, Any]:
        if expand_prompts:
            if self.reseed_global_rng and generator is not None:
                torch.manual_seed(generator.initial_seed())
            _ = torch.rand(4)
        for step in range(self.steps):
            timestep = torch.tensor(
                1.0 - 0.2 * step,
                dtype=latents.dtype,
                device=latents.device,
            )
            latents[:, -1] = clean_tail
            with self.transformer.cache_context("cond", timestep=timestep):
                cond = self.transformer(
                    hidden_states=latents,
                    audio_hidden_states=audio_latents,
                    encoder_hidden_states=prompt_embeds,
                    pooled_projections=pooled_projections,
                    timestep=timestep,
                    return_dict=False,
                )
            with self.transformer.cache_context("uncond", timestep=timestep):
                uncond = self.transformer(
                    hidden_states=latents,
                    audio_hidden_states=audio_latents,
                    encoder_hidden_states=negative_prompt_embeds,
                    pooled_projections=negative_pooled_projections,
                    timestep=timestep,
                    return_dict=False,
                )
            video_pred = uncond[0] + 2.0 * (cond[0] - uncond[0])
            audio_pred = uncond[1] + 2.0 * (cond[1] - uncond[1])
            latents.mul_(0.5).add_(video_pred * 0.1)
            audio_latents.mul_(0.5).add_(audio_pred * 0.1)
        if self.output_kind == "numpy":
            return {
                "frames": latents.detach().cpu().numpy(),
                "audio": audio_latents.detach().cpu().numpy(),
                "steps": self.steps,
            }
        if self.output_kind == "dataclass":
            return _SyntheticOutput(latents, audio_latents, self.steps)
        if self.output_kind == "namedtuple":
            return _SyntheticNamedTuple(latents, audio_latents, self.steps)
        result: dict[str, Any] = {
            "frames": latents,
            "audio": audio_latents,
            "steps": self.steps,
        }
        if self.nan_metadata:
            result["metadata_score"] = float("nan")
        return result


@dataclass
class _TransformerOnlyPipeline:
    transformer: Any


class _IdentityTransformer(torch.nn.Module):
    @contextmanager
    def cache_context(self, name: str, **kwargs: Any) -> Iterator[None]:
        yield

    def forward(self, hidden_states: torch.Tensor | None = None) -> torch.Tensor:
        assert hidden_states is not None
        return hidden_states * 2.0


class _MetadataTransformer(torch.nn.Module):
    @contextmanager
    def cache_context(self, name: str, **kwargs: Any) -> Iterator[None]:
        yield

    def forward(self, metadata: Any = None) -> dict[str, Any]:
        return {"metadata": metadata}


def _initial_latents(
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    latents = (
        torch.arange(1 * 2 * 2 * 2 * 3, dtype=torch.float32, device=device).reshape(1, 2, 2, 2, 3)
        / 10.0
    )
    audio = torch.arange(1 * 2 * 4, dtype=torch.float32, device=device).reshape(1, 2, 4) / 20.0
    clean_tail = torch.full((1, 2, 2, 3), 7.0, dtype=torch.float32, device=device)
    return latents, audio, clean_tail


def _prompt_inputs(
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    prompt = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], device=device)
    negative = torch.tensor([[[-1.0, -2.0, -3.0], [-4.0, -5.0, -6.0]]], device=device)
    pooled = torch.tensor([[0.5, -0.5, 0.25]], device=device)
    negative_pooled = torch.tensor([[-0.5, 0.5, -0.25]], device=device)
    return prompt, negative, pooled, negative_pooled


def _make_run(
    pipeline: _SyntheticPipeline,
    *,
    generator: torch.Generator,
    expand_prompts: bool = False,
    device: str | torch.device = "cpu",
) -> Any:
    prompt, negative, pooled, negative_pooled = _prompt_inputs(device=device)

    def run() -> dict[str, Any]:
        latents, audio, clean_tail = _initial_latents(device=device)
        latents = latents + torch.randn(latents.shape, device=device, generator=generator) * 0.01
        audio = audio + torch.randn(audio.shape, device=device, generator=generator) * 0.01
        return pipeline(
            prompt_embeds=prompt,
            negative_prompt_embeds=negative,
            pooled_projections=pooled,
            negative_pooled_projections=negative_pooled,
            latents=latents,
            audio_latents=audio,
            clean_tail=clean_tail,
            generator=generator,
            expand_prompts=expand_prompts,
        )

    return run


def _trace_inputs(device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    latents, audio, clean_tail = _initial_latents(device=device)
    prompt, negative, pooled, negative_pooled = _prompt_inputs(device=device)
    return {
        "latents": latents,
        "audio_latents": audio,
        "clean_tail": clean_tail,
        "prompt_embeds": prompt,
        "negative_prompt_embeds": negative,
        "pooled_projections": pooled,
        "negative_pooled_projections": negative_pooled,
    }


def test_capture_records_ordered_passes_and_copies_tensors():
    transformer = _SyntheticTransformer()
    pipeline = _SyntheticPipeline(transformer)
    generator = torch.Generator().manual_seed(17)
    inputs = _trace_inputs()
    expected_input_digests = {
        key: _independent_digest(value, layout=_EXPECTED_INPUT_LAYOUTS[key])
        for key, value in inputs.items()
    }
    expected_input_shapes = {key: tuple(value.shape) for key, value in inputs.items()}
    hooks = ReferenceCaptureHooks(
        pipeline,
        revision="ef7ba9b21e62e9d6febe970c1c2f59be0c8f3098",
        inputs=inputs,
    )
    for value in inputs.values():
        value.add_(100.0)

    run = _make_run(pipeline, generator=generator, expand_prompts=True)
    with hooks:
        output = run()

    trace = hooks.trace()
    assert trace.schema_version == REFERENCE_CAPTURE_SCHEMA_VERSION
    assert trace.revision == "ef7ba9b21e62e9d6febe970c1c2f59be0c8f3098"
    assert list(trace.inputs) == sorted(expected_input_digests)
    for key, expected_digest in expected_input_digests.items():
        record = trace.inputs[key]
        assert record.name == f"capture.input.{key}"
        assert record.digest == expected_digest
        assert record.role == "pipeline_input"
        assert record.device == "cpu"
        assert record.layout == _EXPECTED_INPUT_LAYOUTS[key]
        assert record.shape == expected_input_shapes[key]

    assert [captured.index for captured in trace.passes] == [0, 1, 2, 3]
    assert [captured.context for captured in trace.passes] == [
        "cond",
        "uncond",
        "cond",
        "uncond",
    ]
    expected_events = [
        ("context_enter", "cond", None),
        ("pre_forward", "cond", 0),
        ("post_forward", "cond", 0),
        ("context_exit", "cond", None),
        ("context_enter", "uncond", None),
        ("pre_forward", "uncond", 1),
        ("post_forward", "uncond", 1),
        ("context_exit", "uncond", None),
        ("context_enter", "cond", None),
        ("pre_forward", "cond", 2),
        ("post_forward", "cond", 2),
        ("context_exit", "cond", None),
        ("context_enter", "uncond", None),
        ("pre_forward", "uncond", 3),
        ("post_forward", "uncond", 3),
        ("context_exit", "uncond", None),
    ]
    assert [
        (event.kind, event.context, event.pass_index) for event in trace.events
    ] == expected_events
    assert trace.passes[0].inputs.keys() >= {
        "hidden_states",
        "audio_hidden_states",
        "encoder_hidden_states",
        "pooled_projections",
        "timestep",
    }
    assert set(trace.passes[0].outputs) == {"output[0]", "output[1]"}

    for captured, (expected_video_in, expected_audio_in) in zip(
        trace.passes,
        transformer.expected_inputs,
        strict=True,
    ):
        prefix = f"pass.{captured.index}.{captured.context}"
        for key, expected_tensor, role, layout in (
            ("hidden_states", expected_video_in, "video_latent", "BTHWC"),
            ("audio_hidden_states", expected_audio_in, "audio_latent", "BLC"),
        ):
            record = captured.inputs[key]
            assert record.name == f"{prefix}.{key}"
            assert record.role == role
            assert record.device == "cpu"
            assert record.layout == layout
            assert record.shape == tuple(expected_tensor.shape)
            assert record.digest == _independent_digest(expected_tensor, layout=layout)
    for captured, (expected_video_out, expected_audio_out) in zip(
        trace.passes,
        transformer.expected_outputs,
        strict=True,
    ):
        prefix = f"pass.{captured.index}.{captured.context}"
        for key, expected_tensor, role, layout in (
            ("output[0]", expected_video_out, "video_velocity", "BTHWC"),
            ("output[1]", expected_audio_out, "audio_velocity", "BLC"),
        ):
            record = captured.outputs[key]
            assert record.name == f"{prefix}.{key}"
            assert record.role == role
            assert record.device == "cpu"
            assert record.layout == layout
            assert record.shape == tuple(expected_tensor.shape)
            assert record.digest == _independent_digest(expected_tensor, layout=layout)
    assert output["steps"] == 2
    assert torch.isfinite(output["frames"]).all()
    assert json.loads(trace.to_json()) == trace.to_dict()

    with pytest.raises(TypeError):
        trace.inputs["latents"] = trace.inputs["audio_latents"]


def test_hooks_are_removed_after_normal_exit_and_exception():
    transformer = _SyntheticTransformer()
    pipeline = _SyntheticPipeline(transformer)
    generator = torch.Generator().manual_seed(3)
    inputs = _trace_inputs()

    hooks = ReferenceCaptureHooks(pipeline, revision="rev", inputs=inputs)
    assert hooks.installed is False
    with hooks:
        assert hooks.installed is True
        assert len(transformer._forward_pre_hooks) == 1
        assert len(transformer._forward_hooks) == 1
        assert "cache_context" in transformer.__dict__
        run = _make_run(pipeline, generator=generator)
        run()
    assert hooks.installed is False
    assert len(transformer._forward_pre_hooks) == 0
    assert len(transformer._forward_hooks) == 0
    assert "cache_context" not in transformer.__dict__
    assert callable(transformer.cache_context)
    hooks.detach()

    failing_transformer = _SyntheticTransformer(fail_forward=True)
    failing_pipeline = _SyntheticPipeline(failing_transformer)
    failing_hooks = ReferenceCaptureHooks(failing_pipeline, revision="rev", inputs=inputs)
    with pytest.raises(RuntimeError, match="synthetic transformer failure"):
        with failing_hooks:
            _make_run(failing_pipeline, generator=generator)()
    assert failing_hooks.installed is False
    assert len(failing_transformer._forward_pre_hooks) == 0
    assert len(failing_transformer._forward_hooks) == 0
    assert "cache_context" not in failing_transformer.__dict__
    failing_hooks.detach()

    exception_hooks = ReferenceCaptureHooks(pipeline, revision="rev", inputs=inputs)
    with pytest.raises(ValueError, match="boom"):
        with exception_hooks:
            raise ValueError("boom")
    assert exception_hooks.installed is False
    assert len(transformer._forward_pre_hooks) == 0
    assert len(transformer._forward_hooks) == 0


def test_verify_reference_capture_matches_baseline_and_both_rng_states():
    transformer = _SyntheticTransformer()
    pipeline = _SyntheticPipeline(transformer)
    generator = torch.Generator().manual_seed(42)
    torch.manual_seed(1234)
    inputs = _trace_inputs()
    verification = verify_reference_capture(
        pipeline,
        _make_run(pipeline, generator=generator, expand_prompts=True),
        revision="pinned-revision",
        inputs=inputs,
        generators=generator,
    )
    assert verification.passed is True
    assert verification.output_unchanged is True
    assert verification.rng_unchanged is True
    assert verification.output_mismatch is None
    assert verification.rng_mismatch is None
    assert verification.trace.revision == "pinned-revision"
    assert len(verification.trace.passes) == 4
    assert torch.isfinite(verification.output["frames"]).all()


def test_output_changing_hook_fails_unchanged_check(monkeypatch):
    class _MutatingOutputHooks(ReferenceCaptureHooks):
        def _post_forward(self, module: Any, args: tuple[Any, ...], output: Any) -> Any:
            super()._post_forward(module, args, output)
            if isinstance(output, tuple):
                return (output[0] + 1.0, output[1])
            return output

    transformer = _SyntheticTransformer()
    pipeline = _SyntheticPipeline(transformer)
    generator = torch.Generator().manual_seed(7)
    monkeypatch.setattr(reference_capture, "ReferenceCaptureHooks", _MutatingOutputHooks)
    verification = verify_reference_capture(
        pipeline,
        _make_run(pipeline, generator=generator, expand_prompts=True),
        revision="pinned-revision",
        inputs=_trace_inputs(),
        generators=(generator,),
    )
    assert verification.output_unchanged is False
    assert verification.rng_unchanged is True
    assert verification.passed is False
    assert verification.output_mismatch is not None


def test_global_rng_consuming_hook_fails_unchanged_check(monkeypatch):
    class _ConsumingGlobalHooks(ReferenceCaptureHooks):
        def _pre_forward(
            self,
            module: Any,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> None:
            _ = torch.rand(1)
            return super()._pre_forward(module, args, kwargs)

    transformer = _SyntheticTransformer()
    pipeline = _SyntheticPipeline(transformer)
    generator = torch.Generator().manual_seed(9)
    monkeypatch.setattr(reference_capture, "ReferenceCaptureHooks", _ConsumingGlobalHooks)
    verification = verify_reference_capture(
        pipeline,
        _make_run(pipeline, generator=generator, expand_prompts=True),
        revision="pinned-revision",
        inputs=_trace_inputs(),
        generators=(generator,),
    )
    assert verification.output_unchanged is True
    assert verification.rng_unchanged is False
    assert verification.rng_mismatch is not None
    assert "global CPU RNG" in verification.rng_mismatch
    assert verification.passed is False


def test_generator_consuming_hook_fails_unchanged_check(monkeypatch):
    class _ConsumingGeneratorHooks(ReferenceCaptureHooks):
        generator: torch.Generator | None = None

        def _pre_forward(
            self,
            module: Any,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> None:
            assert self.generator is not None
            _ = torch.randn(1, generator=self.generator)
            return super()._pre_forward(module, args, kwargs)

    transformer = _SyntheticTransformer()
    pipeline = _SyntheticPipeline(transformer)
    generator = torch.Generator().manual_seed(11)
    _ConsumingGeneratorHooks.generator = generator
    monkeypatch.setattr(reference_capture, "ReferenceCaptureHooks", _ConsumingGeneratorHooks)
    verification = verify_reference_capture(
        pipeline,
        _make_run(pipeline, generator=generator, expand_prompts=True),
        revision="pinned-revision",
        inputs=_trace_inputs(),
        generators=(generator,),
    )
    assert verification.output_unchanged is True
    assert verification.rng_unchanged is False
    assert verification.rng_mismatch is not None
    assert "generator RNG state" in verification.rng_mismatch
    assert verification.passed is False


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for GPU capture evidence"
)
def test_cuda_capture_records_device_and_checks_cuda_rng(monkeypatch):
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(21)
    pipeline = _SyntheticPipeline(_SyntheticTransformer())
    inputs = _trace_inputs(device=device)
    verification = verify_reference_capture(
        pipeline,
        _make_run(pipeline, generator=generator, expand_prompts=True, device=device),
        revision="cuda-revision",
        inputs=inputs,
        generators=generator,
    )
    assert verification.passed is True
    assert verification.trace.passes[0].inputs["hidden_states"].device.startswith("cuda")

    class _ConsumingCudaHooks(ReferenceCaptureHooks):
        def _pre_forward(
            self,
            module: Any,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> None:
            _ = torch.rand(1, device=device)
            return super()._pre_forward(module, args, kwargs)

    monkeypatch.setattr(reference_capture, "ReferenceCaptureHooks", _ConsumingCudaHooks)
    cuda_generator = torch.Generator(device=device).manual_seed(22)
    failed = verify_reference_capture(
        pipeline,
        _make_run(pipeline, generator=cuda_generator, expand_prompts=True, device=device),
        revision="cuda-revision",
        inputs=_trace_inputs(device=device),
        generators=cuda_generator,
    )
    assert failed.output_unchanged is True
    assert failed.rng_unchanged is False
    assert failed.rng_mismatch is not None
    assert "global CUDA RNG" in failed.rng_mismatch
    assert failed.passed is False


def test_numpy_outputs_compare_without_truth_value_error(monkeypatch):
    pipeline = _SyntheticPipeline(_SyntheticTransformer(), output_kind="numpy")
    generator = torch.Generator().manual_seed(33)
    verification = verify_reference_capture(
        pipeline,
        _make_run(pipeline, generator=generator, expand_prompts=True),
        revision="pinned-revision",
        inputs=_trace_inputs(),
        generators=generator,
    )
    assert verification.passed is True
    assert isinstance(verification.output["frames"], np.ndarray)
    assert isinstance(verification.output["audio"], np.ndarray)

    class _MutatingOutputHooks(ReferenceCaptureHooks):
        def _post_forward(self, module: Any, args: tuple[Any, ...], output: Any) -> Any:
            super()._post_forward(module, args, output)
            if isinstance(output, tuple):
                return (output[0] + 1.0, output[1])
            return output

    monkeypatch.setattr(reference_capture, "ReferenceCaptureHooks", _MutatingOutputHooks)
    mismatched_generator = torch.Generator().manual_seed(34)
    mismatched = verify_reference_capture(
        pipeline,
        _make_run(pipeline, generator=mismatched_generator, expand_prompts=True),
        revision="pinned-revision",
        inputs=_trace_inputs(),
        generators=mismatched_generator,
    )
    assert mismatched.output_unchanged is False
    assert mismatched.output_mismatch is not None
    assert mismatched.passed is False


def test_overlapping_capture_sessions_are_rejected():
    transformer = _SyntheticTransformer()
    pipeline = _SyntheticPipeline(transformer)
    inputs = _trace_inputs()
    first = ReferenceCaptureHooks(pipeline, revision="rev", inputs=inputs)
    second = ReferenceCaptureHooks(pipeline, revision="rev", inputs=inputs)
    first.install()
    try:
        with pytest.raises(ReferenceCaptureError, match="already installed on this transformer"):
            second.install()
    finally:
        first.detach()
    assert second.installed is False
    assert len(transformer._forward_pre_hooks) == 0
    assert len(transformer._forward_hooks) == 0
    assert "cache_context" not in transformer.__dict__

    generator = torch.Generator().manual_seed(35)
    with second:
        _make_run(pipeline, generator=generator)()
    assert len(second.trace().passes) == 4
    assert len(transformer._forward_pre_hooks) == 0
    assert len(transformer._forward_hooks) == 0
    assert "cache_context" not in transformer.__dict__


def test_failed_forward_clears_pending_for_later_passes():
    transformer = _SyntheticTransformer(fail_forward=True)
    pipeline = _SyntheticPipeline(transformer)
    hooks = ReferenceCaptureHooks(pipeline, revision="rev", inputs=_trace_inputs())
    with hooks:
        with pytest.raises(RuntimeError, match="synthetic transformer failure"):
            _make_run(
                pipeline,
                generator=torch.Generator().manual_seed(36),
            )()
        transformer.fail_forward = False
        output = _make_run(
            pipeline,
            generator=torch.Generator().manual_seed(37),
        )()
        trace = hooks.trace()
    assert output["steps"] == 2
    assert len(trace.passes) == 4
    assert any(event.kind == "forward_failed" for event in trace.events)
    assert hooks.installed is False
    assert len(transformer._forward_pre_hooks) == 0
    assert len(transformer._forward_hooks) == 0


@pytest.mark.parametrize("output_kind", ["dataclass", "namedtuple"])
def test_structured_outputs_compare_without_tensor_truth_value_error(output_kind):
    pipeline = _SyntheticPipeline(_SyntheticTransformer(), output_kind=output_kind)
    generator = torch.Generator().manual_seed(41)
    verification = verify_reference_capture(
        pipeline,
        _make_run(pipeline, generator=generator, expand_prompts=True),
        revision="pinned-revision",
        inputs=_trace_inputs(),
        generators=generator,
    )
    assert verification.passed is True
    assert type(verification.output).__name__ in {"_SyntheticOutput", "_SyntheticNamedTuple"}


@pytest.mark.parametrize("output_kind", ["dataclass", "namedtuple"])
def test_structured_output_change_is_detected(monkeypatch, output_kind):
    class _MutatingOutputHooks(ReferenceCaptureHooks):
        def _post_forward(self, module: Any, args: tuple[Any, ...], output: Any) -> Any:
            super()._post_forward(module, args, output)
            if isinstance(output, tuple):
                return (output[0] + 1.0, output[1])
            return output

    pipeline = _SyntheticPipeline(_SyntheticTransformer(), output_kind=output_kind)
    generator = torch.Generator().manual_seed(42)
    monkeypatch.setattr(reference_capture, "ReferenceCaptureHooks", _MutatingOutputHooks)
    verification = verify_reference_capture(
        pipeline,
        _make_run(pipeline, generator=generator, expand_prompts=True),
        revision="pinned-revision",
        inputs=_trace_inputs(),
        generators=generator,
    )
    assert verification.output_unchanged is False
    assert verification.output_mismatch is not None
    assert verification.passed is False


def test_nonfinite_tensor_capture_is_passive_and_records_errors():
    transformer = _IdentityTransformer()
    pipeline = _TransformerOnlyPipeline(transformer)
    hooks = ReferenceCaptureHooks(
        pipeline,
        revision="rev",
        inputs={"x": torch.tensor([1.0])},
    )
    with hooks:
        finite_output = pipeline.transformer(hidden_states=torch.tensor([1.0]))
        nonfinite_output = pipeline.transformer(hidden_states=torch.tensor([float("nan")]))
    trace = hooks.trace()
    assert torch.equal(finite_output, torch.tensor([2.0]))
    assert torch.isnan(nonfinite_output).all()
    assert len(trace.passes) == 2
    assert "hidden_states" in trace.passes[0].inputs
    assert trace.passes[1].inputs == {}
    assert trace.passes[1].outputs == {}
    assert sum(event.kind == "capture_error" for event in trace.events) >= 2


def test_metadata_only_forward_records_empty_pass_without_crashing():
    transformer = _MetadataTransformer()
    pipeline = _TransformerOnlyPipeline(transformer)
    hooks = ReferenceCaptureHooks(
        pipeline,
        revision="rev",
        inputs={"x": torch.tensor([1.0])},
    )
    with hooks:
        output = pipeline.transformer(metadata="no tensors")
    trace = hooks.trace()
    assert output == {"metadata": "no tensors"}
    assert len(trace.passes) == 1
    assert trace.passes[0].inputs == {}
    assert trace.passes[0].outputs == {}
    assert [event.kind for event in trace.events] == ["pre_forward", "post_forward"]


def test_cleanup_error_does_not_mask_original_exception():
    transformer = _SyntheticTransformer()
    pipeline = _SyntheticPipeline(transformer)
    hooks = ReferenceCaptureHooks(pipeline, revision="rev", inputs=_trace_inputs())
    original_restore = hooks._restore_cache_context

    def fail_restore() -> None:
        raise RuntimeError("restore failed")

    hooks._restore_cache_context = fail_restore
    with pytest.raises(ValueError, match="pipeline failed") as exc_info:
        with hooks:
            raise ValueError("pipeline failed")
    if hasattr(exc_info.value, "add_note"):
        assert any(
            "ReferenceCaptureHooks cleanup failed" in note for note in exc_info.value.__notes__
        )
    assert hooks.installed is False
    assert len(transformer._forward_pre_hooks) == 0
    assert len(transformer._forward_hooks) == 0
    hooks._restore_cache_context = original_restore
    hooks.detach()
    assert len(transformer._forward_pre_hooks) == 0
    assert len(transformer._forward_hooks) == 0
    assert "cache_context" not in transformer.__dict__


def test_scalar_nan_metadata_matches_without_false_mismatch():
    pipeline = _SyntheticPipeline(_SyntheticTransformer(), nan_metadata=True)
    generator = torch.Generator().manual_seed(43)
    verification = verify_reference_capture(
        pipeline,
        _make_run(pipeline, generator=generator, expand_prompts=True),
        revision="pinned-revision",
        inputs=_trace_inputs(),
        generators=generator,
    )
    assert verification.passed is True
    assert verification.output_unchanged is True
    assert verification.output_mismatch is None


def test_owner_registry_stores_weak_reference_and_clears_on_detach():
    transformer = _SyntheticTransformer()
    pipeline = _SyntheticPipeline(transformer)
    hooks = ReferenceCaptureHooks(pipeline, revision="rev", inputs=_trace_inputs())
    hooks.install()
    try:
        owner_ref = reference_capture._ACTIVE_CAPTURE_OWNERS[transformer]
        assert isinstance(owner_ref, weakref.ReferenceType)
        assert owner_ref() is hooks
    finally:
        hooks.detach()
    assert transformer not in reference_capture._ACTIVE_CAPTURE_OWNERS


def test_cache_context_wrapper_preserves_yielded_value():
    class _YieldingTransformer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.token = object()

        @contextmanager
        def cache_context(self, name: str, **kwargs: Any) -> Iterator[Any]:
            yield self.token

        def forward(self, hidden_states: torch.Tensor | None = None) -> torch.Tensor | None:
            return hidden_states

    transformer = _YieldingTransformer()
    pipeline = _TransformerOnlyPipeline(transformer)
    hooks = ReferenceCaptureHooks(
        pipeline,
        revision="rev",
        inputs={"x": torch.tensor([1.0])},
    )
    with hooks:
        with transformer.cache_context("scope") as value:
            assert value is transformer.token


def test_verify_reference_capture_restores_global_rng_without_reseeding():
    pipeline = _SyntheticPipeline(_SyntheticTransformer(), reseed_global_rng=False)
    generator = torch.Generator().manual_seed(44)
    verification = verify_reference_capture(
        pipeline,
        _make_run(pipeline, generator=generator, expand_prompts=True),
        revision="pinned-revision",
        inputs=_trace_inputs(),
        generators=generator,
    )
    assert verification.passed is True


def test_verify_reference_capture_with_prompt_expansion_reseed():
    pipeline = _SyntheticPipeline(_SyntheticTransformer(), reseed_global_rng=True)
    generator = torch.Generator().manual_seed(45)
    verification = verify_reference_capture(
        pipeline,
        _make_run(pipeline, generator=generator, expand_prompts=True),
        revision="pinned-revision",
        inputs=_trace_inputs(),
        generators=generator,
    )
    assert verification.passed is True


def test_tensor_record_paths_do_not_collide_for_dotted_or_typed_keys():
    class _CollidingKeysTransformer(torch.nn.Module):
        @contextmanager
        def cache_context(self, name: str, **kwargs: Any) -> Iterator[None]:
            yield

        def forward(self, hidden_states: torch.Tensor) -> dict[Any, Any]:
            return {
                "a.b": hidden_states,
                "a": {"b": hidden_states * 2.0},
                1: hidden_states * 3.0,
                "1": hidden_states * 4.0,
            }

    transformer = _CollidingKeysTransformer()
    pipeline = _TransformerOnlyPipeline(transformer)
    hooks = ReferenceCaptureHooks(
        pipeline,
        revision="rev",
        inputs={"x": torch.tensor([1.0])},
    )
    with hooks:
        transformer(hidden_states=torch.tensor([1.0]))
    trace = hooks.trace()
    outputs = trace.passes[0].outputs
    assert set(outputs) == {
        "output.a\\.b",
        "output.a.b",
        "output.<int:1>",
        "output.1",
    }
    expected_values = {
        "output.a\\.b": torch.tensor([1.0]),
        "output.a.b": torch.tensor([2.0]),
        "output.<int:1>": torch.tensor([3.0]),
        "output.1": torch.tensor([4.0]),
    }
    for key, expected_tensor in expected_values.items():
        assert outputs[key].digest == _independent_digest(expected_tensor)


def test_tensor_record_input_paths_do_not_collide_for_positional_and_escaped_keys():
    class _CollidingInputsTransformer(torch.nn.Module):
        @contextmanager
        def cache_context(self, name: str, **kwargs: Any) -> Iterator[None]:
            yield

        def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            return torch.tensor([0.0])

    transformer = _CollidingInputsTransformer()
    pipeline = _TransformerOnlyPipeline(transformer)
    hooks = ReferenceCaptureHooks(
        pipeline,
        revision="rev",
        inputs={"x": torch.tensor([1.0])},
    )
    tensors = {
        "args[0]": torch.tensor([1.0]),
        "arg0": torch.tensor([2.0]),
        "a\\.b": torch.tensor([3.0]),
        "a.b": torch.tensor([4.0]),
    }
    with hooks:
        transformer(
            torch.tensor([1.0]),
            arg0=torch.tensor([2.0]),
            **{
                "a.b": torch.tensor([3.0]),
                "a": {"b": torch.tensor([4.0])},
            },
        )
    trace = hooks.trace()
    captured_inputs = trace.passes[0].inputs
    assert set(captured_inputs) == set(tensors)
    for key, expected_tensor in tensors.items():
        assert captured_inputs[key].digest == _independent_digest(expected_tensor)


def test_reinstall_resets_capture_session_state():
    transformer = _SyntheticTransformer()
    pipeline = _SyntheticPipeline(transformer)
    hooks = ReferenceCaptureHooks(pipeline, revision="rev", inputs=_trace_inputs())
    with hooks:
        _make_run(pipeline, generator=torch.Generator().manual_seed(46))()
    first_trace = hooks.trace()
    assert len(first_trace.passes) == 4
    with hooks:
        _make_run(pipeline, generator=torch.Generator().manual_seed(47))()
    second_trace = hooks.trace()
    assert len(second_trace.passes) == 4
    assert [captured.index for captured in second_trace.passes] == [0, 1, 2, 3]
    assert len(second_trace.events) == 16


def test_post_forward_treats_exception_output_as_failed_pass():
    transformer = _SyntheticTransformer()
    pipeline = _SyntheticPipeline(transformer)
    hooks = ReferenceCaptureHooks(pipeline, revision="rev", inputs=_trace_inputs())
    hooks.install()
    try:
        hooks._pre_forward(transformer, (), {"hidden_states": torch.tensor([1.0])})
        hooks._post_forward(transformer, (), RuntimeError("boom"))
        assert hooks.passes == ()
        assert hooks.events[-1].kind == "forward_failed"
        assert hooks._pending == []
    finally:
        hooks.detach()


def test_cuda_rng_snapshot_failure_is_surfaced(monkeypatch):
    """CUDA RNG verification is intentionally fail-closed when CUDA is available."""
    pipeline = _SyntheticPipeline(_SyntheticTransformer())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def fail_cuda_state() -> list[torch.Tensor]:
        raise RuntimeError("cuda state unavailable")

    monkeypatch.setattr(torch.cuda, "get_rng_state_all", fail_cuda_state)
    with pytest.raises(ReferenceCaptureError, match="CUDA RNG state"):
        verify_reference_capture(
            pipeline,
            lambda: None,
            revision="rev",
            inputs=_trace_inputs(),
        )


def test_verification_fails_on_incomplete_nonfinite_capture():
    transformer = _IdentityTransformer()
    pipeline = _TransformerOnlyPipeline(transformer)
    nan_input = torch.tensor([float("nan")])
    verification = verify_reference_capture(
        pipeline,
        lambda: pipeline.transformer(hidden_states=nan_input),
        revision="rev",
        inputs={"x": torch.tensor([1.0])},
    )
    assert verification.output_unchanged is True
    assert verification.rng_unchanged is True
    assert verification.capture_complete is False
    assert verification.capture_issues
    assert verification.passed is False


def test_verification_fails_on_unsupported_output_type():
    class _UnsupportedOutputTransformer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.output = object()

        @contextmanager
        def cache_context(self, name: str, **kwargs: Any) -> Iterator[None]:
            yield

        def forward(self, hidden_states: torch.Tensor) -> object:
            return self.output

    transformer = _UnsupportedOutputTransformer()
    pipeline = _TransformerOnlyPipeline(transformer)
    verification = verify_reference_capture(
        pipeline,
        lambda: pipeline.transformer(hidden_states=torch.tensor([1.0])),
        revision="rev",
        inputs={"x": torch.tensor([1.0])},
    )
    assert verification.output_unchanged is True
    assert verification.capture_complete is False
    assert any("unsupported output type" in issue for issue in verification.capture_issues)
    assert verification.passed is False


def test_reference_capture_trace_round_trip_digest_and_branch_conversion():
    transformer = _SyntheticTransformer()
    pipeline = _SyntheticPipeline(transformer)
    hooks = ReferenceCaptureHooks(pipeline, revision="rev", inputs=_trace_inputs())
    with hooks:
        _make_run(pipeline, generator=torch.Generator().manual_seed(48))()
    trace = hooks.trace()
    trace.validate()
    assert trace.digest != "0" * 64
    assert len(trace.passes) == 4
    assert [captured.branch for captured in trace.passes] == [
        "positive",
        "negative",
        "positive",
        "negative",
    ]
    branches = trace.branch_traces()
    assert [branch.name for branch in branches] == [
        "positive",
        "negative",
        "positive",
        "negative",
    ]
    assert all(branch.video_velocity.role == "video_velocity" for branch in branches)
    assert all(branch.audio_velocity.role == "audio_velocity" for branch in branches)

    loaded = ReferenceCaptureTrace.from_json_text(trace.to_json())
    assert loaded.digest == trace.digest
    assert loaded.to_dict() == trace.to_dict()
    loaded.validate()

    tampered = trace.to_dict()
    tampered["revision"] = "changed"
    with pytest.raises(ReferenceCaptureError, match="corrupted trace digest"):
        ReferenceCaptureTrace.from_dict(tampered)


def test_reference_capture_trace_rejects_zero_digest_on_load_and_construction():
    transformer = _SyntheticTransformer()
    pipeline = _SyntheticPipeline(transformer)
    hooks = ReferenceCaptureHooks(pipeline, revision="rev", inputs=_trace_inputs())
    with hooks:
        _make_run(pipeline, generator=torch.Generator().manual_seed(50))()
    trace = hooks.trace()

    zero_revision = trace.to_dict()
    zero_revision["revision"] = "changed"
    zero_revision["digest"] = "0" * 64
    with pytest.raises(ReferenceCaptureError, match="all zeros"):
        ReferenceCaptureTrace.from_dict(zero_revision)

    zero_missing_pass = trace.to_dict()
    zero_missing_pass["passes"] = zero_missing_pass["passes"][:-1]
    zero_missing_pass["digest"] = "0" * 64
    with pytest.raises(ReferenceCaptureError, match="all zeros"):
        ReferenceCaptureTrace.from_dict(zero_missing_pass)

    with pytest.raises(ReferenceCaptureError, match="all zeros"):
        ReferenceCaptureTrace(
            revision=trace.revision,
            inputs=trace.inputs,
            passes=trace.passes,
            events=trace.events,
            digest="0" * 64,
        )


def test_verification_fails_when_cfg_pass_is_missing_audio_velocity():
    class _VideoOnlyTransformer(torch.nn.Module):
        @contextmanager
        def cache_context(self, name: str, **kwargs: Any) -> Iterator[None]:
            yield

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states * 2.0

    transformer = _VideoOnlyTransformer()
    pipeline = _TransformerOnlyPipeline(transformer)

    def run() -> tuple[torch.Tensor, torch.Tensor]:
        with transformer.cache_context("cond"):
            cond = transformer(hidden_states=torch.tensor([1.0]))
        with transformer.cache_context("uncond"):
            uncond = transformer(hidden_states=torch.tensor([2.0]))
        return cond, uncond

    verification = verify_reference_capture(
        pipeline,
        run,
        revision="rev",
        inputs={"x": torch.tensor([1.0])},
    )
    assert verification.output_unchanged is True
    assert verification.rng_unchanged is True
    assert verification.capture_complete is False
    assert any("audio_velocity" in issue for issue in verification.capture_issues)
    assert verification.passed is False


def test_reference_capture_trace_rejects_reordered_or_duplicate_passes():
    transformer = _SyntheticTransformer()
    pipeline = _SyntheticPipeline(transformer)
    hooks = ReferenceCaptureHooks(pipeline, revision="rev", inputs=_trace_inputs())
    with hooks:
        _make_run(pipeline, generator=torch.Generator().manual_seed(49))()
    trace = hooks.trace()
    reordered = (trace.passes[3], trace.passes[0], trace.passes[1], trace.passes[2])
    with pytest.raises(ReferenceCaptureError, match="ordered with contiguous indices"):
        ReferenceCaptureTrace.create(
            revision=trace.revision,
            inputs=trace.inputs,
            passes=reordered,
            events=trace.events,
        )
    duplicated = (trace.passes[0], trace.passes[0], trace.passes[1], trace.passes[2])
    with pytest.raises(ReferenceCaptureError, match="ordered with contiguous indices"):
        ReferenceCaptureTrace.create(
            revision=trace.revision,
            inputs=trace.inputs,
            passes=duplicated,
            events=trace.events,
        )


def test_invalid_capture_inputs_are_rejected():
    transformer = _SyntheticTransformer()
    pipeline = _SyntheticPipeline(transformer)
    tensor = torch.zeros(2)
    record = TensorRecord.from_tensor(
        tensor,
        name="x",
        role="pass_input",
        layout="captured",
    )
    output_record = TensorRecord.from_tensor(
        tensor,
        name="y",
        role="pass_output",
        layout="captured",
    )
    with pytest.raises(ReferenceCaptureError, match="transformer"):
        ReferenceCaptureHooks(object(), revision="rev", inputs={"x": tensor})
    with pytest.raises(ReferenceCaptureError, match="revision"):
        ReferenceCaptureHooks(pipeline, revision="", inputs={"x": tensor})
    with pytest.raises(ReferenceCaptureError, match="layout"):
        ReferenceCaptureHooks(pipeline, revision="rev", inputs={"x": tensor}, layout="")
    with pytest.raises(ReferenceCaptureError, match="inputs"):
        ReferenceCaptureHooks(pipeline, revision="rev", inputs={})
    with pytest.raises(ReferenceCaptureError, match="inputs"):
        ReferenceCaptureHooks(pipeline, revision="rev", inputs=[])
    with pytest.raises(ReferenceCaptureError, match="TensorRecord"):
        ReferenceCaptureHooks(pipeline, revision="rev", inputs={"x": "bad"})
    with pytest.raises(ReferenceCaptureError, match="passes"):
        ReferenceCaptureTrace(revision="rev", inputs={"x": record}, passes=(), events=())
    with pytest.raises(ReferenceCaptureError, match="CapturedPass"):
        ReferenceCaptureTrace(
            revision="rev",
            inputs={"x": record},
            passes=(object(),),
            events=(),
        )
    with pytest.raises(ReferenceCaptureError, match="HookEvent"):
        ReferenceCaptureTrace(
            revision="rev",
            inputs={"x": record},
            passes=(
                CapturedPass(
                    index=0,
                    context="cond",
                    inputs={"x": record},
                    outputs={"y": output_record},
                ),
            ),
            events=(object(),),
        )
    with pytest.raises(ReferenceCaptureError, match="schema_version"):
        ReferenceCaptureTrace(
            revision="rev",
            inputs={"x": record},
            passes=(),
            events=(),
            schema_version="other",
        )

    hooks = ReferenceCaptureHooks(pipeline, revision="rev", inputs={"x": tensor})
    hooks.install()
    with pytest.raises(ReferenceCaptureError, match="already installed"):
        hooks.install()
    hooks.detach()
    with pytest.raises(ReferenceCaptureError, match="callable"):
        verify_reference_capture(
            pipeline,
            object(),
            revision="rev",
            inputs={"x": tensor},
        )
    with pytest.raises(ReferenceCaptureError, match="torch.Generator"):
        verify_reference_capture(
            pipeline,
            lambda: None,
            revision="rev",
            inputs={"x": tensor},
            generators=(object(),),
        )


def test_tensor_mismatch_handles_expanded_and_sliced_single_element():
    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    sliced = base[:1, 0]
    assert sliced.stride(-1) == 4
    assert (
        reference_capture._tensor_mismatch(
            sliced, torch.tensor([0.0]), expected_device="cpu", actual_device="cpu"
        )
        is None
    )
    expanded = torch.tensor(1000.0).expand(1)
    assert expanded.stride(-1) == 0
    assert (
        reference_capture._tensor_mismatch(
            expanded, torch.tensor([1000.0]), expected_device="cpu", actual_device="cpu"
        )
        is None
    )
    assert (
        reference_capture._tensor_mismatch(
            sliced, torch.tensor([1.0]), expected_device="cpu", actual_device="cpu"
        )
        == "tensor bytes differ"
    )
