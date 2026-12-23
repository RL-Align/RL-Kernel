# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 Preview dual-CFG Flow UniPC binding (RFC #1114 row 09)."""

from __future__ import annotations

import base64
import functools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_engine.models.magi2.dual_cfg_unipc import (
    DEFAULT_AUDIO_CFG_SCALE,
    DEFAULT_VIDEO_CFG_SCALE,
    DualCFGStepResult,
    DualCFGUniPCConfig,
    DualCFGUniPCSampler,
    DualCFGUniPCState,
    apply_cfg_velocity,
)
from rl_engine.models.magi2.evidence import (
    EvidenceManifest,
    EvidenceTrace,
    StepRecord,
    TensorRecord,
    compare_traces,
)
from rl_engine.models.magi2.flow_unipc import (
    FlowUniPCConfig,
    FlowUniPCState,
    FlowUniPCStateMachine,
)

_FIXTURE_PATH = Path(__file__).parent / "fixtures" / "dual_cfg_unipc_official_fixture.json"
_VIDEO_SHAPE = (1, 2, 2, 2)
_AUDIO_SHAPE = (1, 1, 3)
# Row 08 uses closed-form FP32 scalar coefficients; one step from an official
# state can differ by ~1 ULP from SandAI's torch.linalg.solve path.
_SINGLE_STEP_ATOL = 1e-6
_SINGLE_STEP_RTOL = 1e-6
# Measured free-running 100-step drift on the pinned fixture is ~1.6e-5 max abs.
_ROLLOUT_ATOL = 1e-4


@functools.lru_cache(maxsize=1)
def _load_fixture() -> dict:
    return json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))


def _decode_tensor(entry: dict) -> torch.Tensor:
    assert entry["dtype"] == "float32"
    array = np.frombuffer(base64.b64decode(entry["data"]), dtype="<f4").copy()
    return torch.from_numpy(array).reshape(tuple(entry["shape"]))


def _decode_optional(entry: dict | None) -> torch.Tensor | None:
    return None if entry is None else _decode_tensor(entry)


def _decode_steps(fixture: dict) -> dict[str, torch.Tensor]:
    return {key: _decode_tensor(entry) for key, entry in fixture["steps"].items()}


def _entering_latent(
    fixture: dict, steps: dict[str, torch.Tensor], step_index: int, modality: str
) -> torch.Tensor:
    if step_index == 0:
        return _decode_tensor(fixture[f"initial_{modality}_latent"])
    return steps[f"next_{modality}_latent"][step_index - 1]


def _decode_state(entry: dict) -> FlowUniPCState:
    return FlowUniPCState(
        step_index=entry["step_index"],
        lower_order_nums=entry["lower_order_nums"],
        this_order=entry["this_order"],
        last_sample=_decode_optional(entry["last_sample"]),
        model_outputs=tuple(_decode_optional(item) for item in entry["model_outputs"]),
        timestep_list=tuple(entry["timestep_list"]),
    )


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    a_bytes = a.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8)
    b_bytes = b.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8)
    return bool(torch.equal(a_bytes, b_bytes))


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().float() - b.detach().float()).abs().max().item())


def _assert_close_tensor(
    got: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float,
    rtol: float = 0.0,
    label: str,
) -> None:
    assert got.shape == expected.shape, f"{label}: shape {got.shape} != {expected.shape}"
    assert got.dtype == expected.dtype, f"{label}: dtype {got.dtype} != {expected.dtype}"
    diff = _max_abs_diff(got, expected)
    assert torch.allclose(got, expected, atol=atol, rtol=rtol), f"{label}: max abs diff {diff}"


def _assert_flow_state_bits_equal(got: FlowUniPCState, expected: FlowUniPCState) -> None:
    assert got.step_index == expected.step_index
    assert got.lower_order_nums == expected.lower_order_nums
    assert got.this_order == expected.this_order
    assert got.timestep_list == expected.timestep_list
    if expected.last_sample is None:
        assert got.last_sample is None
    else:
        assert got.last_sample is not None
        assert _same_bits(got.last_sample, expected.last_sample)
    assert len(got.model_outputs) == len(expected.model_outputs)
    for got_out, exp_out in zip(got.model_outputs, expected.model_outputs, strict=True):
        if exp_out is None:
            assert got_out is None
        else:
            assert got_out is not None
            assert _same_bits(got_out, exp_out)


def _assert_dual_state_bits_equal(got: DualCFGUniPCState, expected: DualCFGUniPCState) -> None:
    _assert_flow_state_bits_equal(got.video, expected.video)
    _assert_flow_state_bits_equal(got.audio, expected.audio)


def _randn(gen: torch.Generator, shape: tuple[int, ...]) -> torch.Tensor:
    return torch.randn(shape, generator=gen, dtype=torch.float32)


def _prediction_inputs(gen: torch.Generator) -> dict[str, torch.Tensor]:
    return {
        "video_cond": _randn(gen, _VIDEO_SHAPE),
        "video_uncond": _randn(gen, _VIDEO_SHAPE),
        "audio_cond": _randn(gen, _AUDIO_SHAPE),
        "audio_uncond": _randn(gen, _AUDIO_SHAPE),
    }


def _make_step_inputs(seed: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    inputs = _prediction_inputs(gen)
    inputs["video_latent"] = _randn(gen, _VIDEO_SHAPE)
    inputs["audio_latent"] = _randn(gen, _AUDIO_SHAPE)
    return inputs


def _make_rollout_inputs(
    num_steps: int, seed: int
) -> tuple[list[dict[str, torch.Tensor]], torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    steps = [_prediction_inputs(gen) for _ in range(num_steps)]
    return steps, _randn(gen, _VIDEO_SHAPE), _randn(gen, _AUDIO_SHAPE)


def _step(
    sampler: DualCFGUniPCSampler,
    inputs: dict[str, torch.Tensor],
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor,
    *,
    timestep: int | None = None,
) -> DualCFGStepResult:
    return sampler.step(
        video_cond=inputs["video_cond"],
        video_uncond=inputs["video_uncond"],
        audio_cond=inputs["audio_cond"],
        audio_uncond=inputs["audio_uncond"],
        video_latent=video_latent,
        audio_latent=audio_latent,
        timestep=timestep,
    )


def _assert_result_bits_equal(got: DualCFGStepResult, expected: DualCFGStepResult) -> None:
    assert _same_bits(got.video_guided_velocity, expected.video_guided_velocity)
    assert _same_bits(got.audio_guided_velocity, expected.audio_guided_velocity)
    assert _same_bits(got.next_video_latent, expected.next_video_latent)
    assert _same_bits(got.next_audio_latent, expected.next_audio_latent)


def _run_steps(
    sampler: DualCFGUniPCSampler,
    steps: list[dict[str, torch.Tensor]],
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor,
) -> list[DualCFGStepResult]:
    results: list[DualCFGStepResult] = []
    for step in steps:
        result = _step(
            sampler,
            step,
            video_latent,
            audio_latent,
            timestep=int(sampler.timesteps[sampler.step_index].item()),
        )
        results.append(result)
        video_latent = result.next_video_latent
        audio_latent = result.next_audio_latent
    return results


def test_default_config_and_validation() -> None:
    config = DualCFGUniPCConfig()
    assert config.video_cfg_scale == DEFAULT_VIDEO_CFG_SCALE == 5.0
    assert config.audio_cfg_scale == DEFAULT_AUDIO_CFG_SCALE == 7.0
    assert config.scheduler == FlowUniPCConfig()

    for bad_scale in (-1.0, float("nan"), float("inf"), True, "5.0", None):
        with pytest.raises(ValueError, match="video_cfg_scale"):
            DualCFGUniPCConfig(video_cfg_scale=bad_scale)
        with pytest.raises(ValueError, match="audio_cfg_scale"):
            DualCFGUniPCConfig(audio_cfg_scale=bad_scale)
    with pytest.raises(ValueError, match="scheduler"):
        DualCFGUniPCConfig(scheduler="not-a-config")  # type: ignore[arg-type]
    # Optional official CFG transforms are out of row 09 scope and fail closed.
    with pytest.raises(TypeError):
        DualCFGUniPCConfig(use_dynamic_cfg=True)  # type: ignore[call-arg]

    with pytest.raises(TypeError, match="DualCFGUniPCConfig"):
        DualCFGUniPCSampler("not-a-config")  # type: ignore[arg-type]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cfg_velocity_matches_pinned_formula(dtype: torch.dtype) -> None:
    gen = torch.Generator().manual_seed(7)
    cond = torch.randn(_VIDEO_SHAPE, generator=gen, dtype=torch.float32).to(dtype)
    uncond = torch.randn(_VIDEO_SHAPE, generator=gen, dtype=torch.float32).to(dtype)
    cond_orig, uncond_orig = cond.clone(), uncond.clone()

    got = apply_cfg_velocity(cond, uncond, 5.0)
    scale = torch.tensor(5.0, dtype=dtype)
    expected = uncond + scale * (cond - uncond)
    assert got.dtype == dtype
    assert _same_bits(got, expected)
    assert _same_bits(cond, cond_orig) and _same_bits(uncond, uncond_orig)

    for bad_cond, bad_uncond in (
        (cond.to(torch.float64), uncond),
        (cond, uncond.to(torch.float64)),
        (cond, uncond[:, :1]),
        (torch.full_like(cond, float("nan")), uncond),
        (torch.zeros((0, *_VIDEO_SHAPE[1:]), dtype=dtype), uncond),
    ):
        with pytest.raises((TypeError, ValueError)):
            apply_cfg_velocity(bad_cond, bad_uncond, 5.0)
    with pytest.raises(ValueError, match="guidance_scale"):
        apply_cfg_velocity(cond, uncond, float("nan"))
    with pytest.raises(TypeError, match="torch.Tensor"):
        apply_cfg_velocity([1.0], uncond, 5.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="floating-point"):
        apply_cfg_velocity(cond.to(torch.int32), uncond.to(torch.int32), 5.0)


def test_step_matches_standalone_modality_state_machines() -> None:
    scheduler_config = FlowUniPCConfig(num_inference_steps=5)
    sampler = DualCFGUniPCSampler(DualCFGUniPCConfig(scheduler=scheduler_config))
    video_machine = FlowUniPCStateMachine(scheduler_config)
    audio_machine = FlowUniPCStateMachine(scheduler_config)
    steps, video_latent, audio_latent = _make_rollout_inputs(5, seed=31)

    for index, step in enumerate(steps):
        expected_video_velocity = apply_cfg_velocity(step["video_cond"], step["video_uncond"], 5.0)
        expected_audio_velocity = apply_cfg_velocity(step["audio_cond"], step["audio_uncond"], 7.0)
        expected_video = video_machine.step(
            expected_video_velocity, video_latent, timestep=int(video_machine.timesteps[index])
        )
        expected_audio = audio_machine.step(
            expected_audio_velocity, audio_latent, timestep=int(audio_machine.timesteps[index])
        )

        result = _step(sampler, step, video_latent, audio_latent)
        assert _same_bits(result.video_guided_velocity, expected_video_velocity)
        assert _same_bits(result.audio_guided_velocity, expected_audio_velocity)
        assert _same_bits(result.next_video_latent, expected_video.prev_sample)
        assert _same_bits(result.next_audio_latent, expected_audio.prev_sample)
        assert result.step_index == index
        assert result.timestep == int(sampler.timesteps[index])
        assert result.is_terminal == (index == 4)

        video_latent = result.next_video_latent
        audio_latent = result.next_audio_latent

    assert sampler.is_finished
    assert sampler.step_index == 5
    got_state = sampler.snapshot()
    assert got_state.video.step_index == video_machine.step_index == 5
    assert got_state.audio.step_index == audio_machine.step_index == 5


def test_mixed_precision_step_rounds_product_like_official_cuda() -> None:
    inputs = _make_step_inputs(seed=73)
    for key in ("video_cond", "video_uncond", "audio_cond", "audio_uncond"):
        inputs[key] = inputs[key].to(torch.bfloat16)
    sampler = DualCFGUniPCSampler()
    result = _step(sampler, inputs, inputs["video_latent"], inputs["audio_latent"])

    assert result.video_guided_velocity.dtype == torch.bfloat16
    assert result.audio_guided_velocity.dtype == torch.bfloat16
    assert result.next_video_latent.dtype == torch.float32
    assert result.next_audio_latent.dtype == torch.float32
    sigma = float(sampler.sigmas[0].item())
    for modality, velocity, latent, step_result in (
        (
            "video",
            result.video_guided_velocity,
            inputs["video_latent"],
            result.video_step,
        ),
        (
            "audio",
            result.audio_guided_velocity,
            inputs["audio_latent"],
            result.audio_step,
        ),
    ):
        product = (sigma * velocity.float()).to(velocity.dtype)
        expected_x0 = (latent - product).to(latent.dtype)
        assert _same_bits(
            step_result.converted_model_output, expected_x0
        ), f"{modality} converted model output differs from CUDA scalar promotion"


def test_invalid_step_inputs_are_atomic_and_finish_rejects() -> None:
    config = DualCFGUniPCConfig(scheduler=FlowUniPCConfig(num_inference_steps=3))
    sampler = DualCFGUniPCSampler(config)
    inputs = _make_step_inputs(seed=13)
    before = sampler.snapshot()

    invalid_cases = [
        {"video_cond": torch.full_like(inputs["video_cond"], float("nan"))},
        {"audio_latent": inputs["audio_latent"][:, :, :1]},
        {"video_latent": inputs["video_latent"] + 0.0, "timestep": -1},
        {"audio_cond": inputs["audio_cond"].to(torch.float64)},
    ]
    for overrides in invalid_cases:
        call = {**inputs, **overrides}
        timestep = call.pop("timestep", None)
        with pytest.raises((TypeError, ValueError)):
            sampler.step(**call, timestep=timestep)
        assert sampler.step_index == 0
        _assert_dual_state_bits_equal(sampler.snapshot(), before)

    first = sampler.step(**inputs)
    assert first.step_index == 0 and sampler.step_index == 1

    # Latent metadata changes after the first step are rejected without advancing.
    after_first = sampler.snapshot()
    with pytest.raises(ValueError, match="shape|dtype|device"):
        sampler.step(
            **{**inputs, "video_latent": first.next_video_latent.to(torch.bfloat16)},
            timestep=int(sampler.timesteps[1]),
        )
    assert sampler.step_index == 1
    _assert_dual_state_bits_equal(sampler.snapshot(), after_first)

    # Complete remaining steps, then reject stepping past the terminal step.
    video_latent, audio_latent = first.next_video_latent, first.next_audio_latent
    for _ in range(2):
        result = sampler.step(
            video_cond=inputs["video_cond"],
            video_uncond=inputs["video_uncond"],
            audio_cond=inputs["audio_cond"],
            audio_uncond=inputs["audio_uncond"],
            video_latent=video_latent,
            audio_latent=audio_latent,
        )
        video_latent, audio_latent = result.next_video_latent, result.next_audio_latent
    assert sampler.is_finished
    with pytest.raises(RuntimeError, match="already completed"):
        sampler.step(
            video_cond=inputs["video_cond"],
            video_uncond=inputs["video_uncond"],
            audio_cond=inputs["audio_cond"],
            audio_uncond=inputs["audio_uncond"],
            video_latent=video_latent,
            audio_latent=audio_latent,
        )

    sampler.reset()
    assert sampler.step_index == 0 and not sampler.is_finished
    replayed = sampler.step(**inputs)
    assert _same_bits(replayed.next_video_latent, first.next_video_latent)
    assert _same_bits(replayed.next_audio_latent, first.next_audio_latent)


@pytest.mark.parametrize("target_offset", [0, 1, 2])
def test_official_fixture_target_steps(target_offset: int) -> None:
    fixture = _load_fixture()
    meta = fixture["meta"]
    packed = _decode_steps(fixture)
    case = fixture["target_steps"][target_offset]
    step_index = case["step_index"]
    assert step_index == meta["target_steps"][target_offset]

    sampler = DualCFGUniPCSampler(
        DualCFGUniPCConfig(
            video_cfg_scale=meta["video_cfg_scale"],
            audio_cfg_scale=meta["audio_cfg_scale"],
            scheduler=FlowUniPCConfig(
                num_inference_steps=meta["num_inference_steps"],
                num_train_timesteps=meta["num_train_timesteps"],
                solver_order=meta["solver_order"],
                solver_type=meta["solver_type"],
                shift=meta["shift"],
            ),
        )
    )
    sampler.load_state(
        DualCFGUniPCState(
            video=_decode_state(case["pre_state"]["video"]),
            audio=_decode_state(case["pre_state"]["audio"]),
        )
    )
    result = sampler.step(
        video_cond=packed["video_cond"][step_index],
        video_uncond=packed["video_uncond"][step_index],
        audio_cond=packed["audio_cond"][step_index],
        audio_uncond=packed["audio_uncond"][step_index],
        video_latent=_entering_latent(fixture, packed, step_index, "video"),
        audio_latent=_entering_latent(fixture, packed, step_index, "audio"),
        timestep=case["timestep"],
    )

    assert result.step_index == step_index
    assert result.timestep == case["timestep"]
    assert result.is_terminal == (step_index == meta["num_inference_steps"] - 1)
    # Guided velocities must match the pinned official sampler bit-for-bit.
    assert _same_bits(result.video_guided_velocity, packed["guided_video_velocity"][step_index])
    assert _same_bits(result.audio_guided_velocity, packed["guided_audio_velocity"][step_index])

    checks = (
        ("video", result.next_video_latent, packed["next_video_latent"][step_index]),
        ("audio", result.next_audio_latent, packed["next_audio_latent"][step_index]),
    )
    for label, got, expected in checks:
        _assert_close_tensor(
            got,
            expected,
            atol=_SINGLE_STEP_ATOL,
            rtol=_SINGLE_STEP_RTOL,
            label=f"{label} latent at step {step_index}",
        )

    snapshot = sampler.snapshot()
    for modality, got_state in (("video", snapshot.video), ("audio", snapshot.audio)):
        exp_state = _decode_state(case["post_state"][modality])
        assert got_state.step_index == exp_state.step_index
        assert got_state.lower_order_nums == exp_state.lower_order_nums
        assert got_state.this_order == exp_state.this_order
        assert got_state.timestep_list == exp_state.timestep_list
        assert got_state.last_sample is not None and exp_state.last_sample is not None
        _assert_close_tensor(
            got_state.last_sample,
            exp_state.last_sample,
            atol=_SINGLE_STEP_ATOL,
            label=f"{modality} last_sample at step {step_index}",
        )
        for slot, (got_out, exp_out) in enumerate(
            zip(got_state.model_outputs, exp_state.model_outputs, strict=True)
        ):
            if exp_out is None:
                assert got_out is None
            else:
                assert got_out is not None
                _assert_close_tensor(
                    got_out,
                    exp_out,
                    atol=_SINGLE_STEP_ATOL,
                    label=f"{modality} model_outputs[{slot}] at step {step_index}",
                )


def test_official_fixture_full_100_step_trajectory() -> None:
    fixture = _load_fixture()
    meta = fixture["meta"]
    sampler = DualCFGUniPCSampler()
    assert meta["video_cfg_scale"] == sampler.config.video_cfg_scale
    assert meta["audio_cfg_scale"] == sampler.config.audio_cfg_scale
    assert sampler.num_inference_steps == meta["num_inference_steps"] == 100
    assert _same_bits(sampler.sigmas, _decode_tensor(fixture["sigmas"]))
    assert sampler.timesteps.tolist() == fixture["timesteps"]

    packed = _decode_steps(fixture)
    video_latent = _decode_tensor(fixture["initial_video_latent"])
    audio_latent = _decode_tensor(fixture["initial_audio_latent"])
    first_divergence: tuple[int, float, float] | None = None
    max_video_diff = 0.0
    max_audio_diff = 0.0
    for index, timestep in enumerate(fixture["timesteps"]):
        result = sampler.step(
            video_cond=packed["video_cond"][index],
            video_uncond=packed["video_uncond"][index],
            audio_cond=packed["audio_cond"][index],
            audio_uncond=packed["audio_uncond"][index],
            video_latent=video_latent,
            audio_latent=audio_latent,
            timestep=timestep,
        )
        assert result.step_index == index
        assert result.timestep == timestep
        assert result.is_terminal == (index == meta["num_inference_steps"] - 1)
        # CFG binding must be exact at every one of the 100 steps.
        assert _same_bits(result.video_guided_velocity, packed["guided_video_velocity"][index])
        assert _same_bits(result.audio_guided_velocity, packed["guided_audio_velocity"][index])

        expected_video = packed["next_video_latent"][index]
        expected_audio = packed["next_audio_latent"][index]
        assert result.next_video_latent.shape == expected_video.shape
        assert result.next_audio_latent.shape == expected_audio.shape
        video_diff = _max_abs_diff(result.next_video_latent, expected_video)
        audio_diff = _max_abs_diff(result.next_audio_latent, expected_audio)
        max_video_diff = max(max_video_diff, video_diff)
        max_audio_diff = max(max_audio_diff, audio_diff)
        if first_divergence is None and (video_diff > 0.0 or audio_diff > 0.0):
            first_divergence = (index, video_diff, audio_diff)
        if index == 0:
            assert _same_bits(result.next_video_latent, expected_video)
            assert _same_bits(result.next_audio_latent, expected_audio)

        video_latent = result.next_video_latent
        audio_latent = result.next_audio_latent

    assert sampler.is_finished and sampler.step_index == 100
    # Free-running drift is documented in the fixture generation notes and comes from
    # row 08's ~1 ULP scalar coefficients, not from CFG binding.
    assert max_video_diff <= _ROLLOUT_ATOL, (
        f"video rollout drift {max_video_diff} exceeds {_ROLLOUT_ATOL}; "
        f"first divergence {first_divergence}"
    )
    assert max_audio_diff <= _ROLLOUT_ATOL, (
        f"audio rollout drift {max_audio_diff} exceeds {_ROLLOUT_ATOL}; "
        f"first divergence {first_divergence}"
    )


def test_perturbing_one_modality_history_leaves_other_untouched() -> None:
    config = DualCFGUniPCConfig(scheduler=FlowUniPCConfig(num_inference_steps=5))
    reference = DualCFGUniPCSampler(config)
    steps, video_latent, audio_latent = _make_rollout_inputs(5, seed=101)
    first_two = _run_steps(reference, steps[:2], video_latent, audio_latent)
    base_state = reference.snapshot()
    next_inputs = steps[2]
    video_input = first_two[-1].next_video_latent
    audio_input = first_two[-1].next_audio_latent

    base_result = _step(reference, next_inputs, video_input, audio_input)

    def perturbed_state(modality: str) -> DualCFGUniPCState:
        target = base_state.video if modality == "video" else base_state.audio
        assert target.last_sample is not None
        perturbed = FlowUniPCState(
            step_index=target.step_index,
            lower_order_nums=target.lower_order_nums,
            this_order=target.this_order,
            last_sample=target.last_sample + 0.25,
            model_outputs=tuple(
                item + 0.125 if item is not None else None for item in target.model_outputs
            ),
            timestep_list=target.timestep_list,
        )
        if modality == "video":
            return DualCFGUniPCState(video=perturbed, audio=base_state.audio)
        return DualCFGUniPCState(video=base_state.video, audio=perturbed)

    video_perturbed = DualCFGUniPCSampler(config)
    video_perturbed.load_state(perturbed_state("video"))
    video_result = _step(video_perturbed, next_inputs, video_input, audio_input)
    assert _same_bits(video_result.video_guided_velocity, base_result.video_guided_velocity)
    assert not _same_bits(video_result.next_video_latent, base_result.next_video_latent)
    # Audio update is byte-identical despite perturbed video history.
    assert _same_bits(video_result.audio_guided_velocity, base_result.audio_guided_velocity)
    assert _same_bits(video_result.next_audio_latent, base_result.next_audio_latent)
    _assert_flow_state_bits_equal(video_perturbed.snapshot().audio, reference.snapshot().audio)

    audio_perturbed = DualCFGUniPCSampler(config)
    audio_perturbed.load_state(perturbed_state("audio"))
    audio_result = _step(audio_perturbed, next_inputs, video_input, audio_input)
    assert _same_bits(audio_result.audio_guided_velocity, base_result.audio_guided_velocity)
    assert not _same_bits(audio_result.next_audio_latent, base_result.next_audio_latent)
    assert _same_bits(audio_result.video_guided_velocity, base_result.video_guided_velocity)
    assert _same_bits(audio_result.next_video_latent, base_result.next_video_latent)
    _assert_flow_state_bits_equal(audio_perturbed.snapshot().video, reference.snapshot().video)

    # Changing one modality's CFG scale must not change the other modality's update.
    video_scale_changed = DualCFGUniPCSampler(
        DualCFGUniPCConfig(
            video_cfg_scale=3.0,
            audio_cfg_scale=7.0,
            scheduler=FlowUniPCConfig(num_inference_steps=5),
        )
    )
    scale_result = _step(video_scale_changed, steps[0], video_latent, audio_latent)
    baseline_first = _step(DualCFGUniPCSampler(config), steps[0], video_latent, audio_latent)
    assert not _same_bits(scale_result.video_guided_velocity, baseline_first.video_guided_velocity)
    assert _same_bits(scale_result.audio_guided_velocity, baseline_first.audio_guided_velocity)
    assert _same_bits(scale_result.next_audio_latent, baseline_first.next_audio_latent)


def _trace_from_results(
    manifest: EvidenceManifest, results: list[DualCFGStepResult]
) -> EvidenceTrace:
    steps = []
    for result in results:
        tensors = [
            TensorRecord.from_tensor(
                result.video_guided_velocity,
                key="video_guided_velocity",
                modality="video",
                operator="dual_cfg_unipc",
            ),
            TensorRecord.from_tensor(
                result.audio_guided_velocity,
                key="audio_guided_velocity",
                modality="audio",
                operator="dual_cfg_unipc",
            ),
            TensorRecord.from_tensor(
                result.next_video_latent,
                key="next_video_latent",
                modality="video",
                operator="dual_cfg_unipc",
            ),
            TensorRecord.from_tensor(
                result.next_audio_latent,
                key="next_audio_latent",
                modality="audio",
                operator="dual_cfg_unipc",
            ),
        ]
        scheduler_state = {
            "step_index": result.step_index,
            "timestep": result.timestep,
            "is_terminal": result.is_terminal,
            "video": {
                "used_corrector": result.video_step.used_corrector,
                "predictor_order": result.video_step.predictor_order,
                "sigma_current": result.video_step.sigma_current,
                "sigma_next": result.video_step.sigma_next,
            },
            "audio": {
                "used_corrector": result.audio_step.used_corrector,
                "predictor_order": result.audio_step.predictor_order,
                "sigma_current": result.audio_step.sigma_current,
                "sigma_next": result.audio_step.sigma_next,
            },
        }
        steps.append(
            StepRecord(
                step=result.step_index,
                timestep=result.timestep,
                tensors=tensors,
                scheduler_state=scheduler_state,
            )
        )
    return EvidenceTrace.create(manifest=manifest, steps=steps)


def test_snapshot_load_reset_and_evidence_trace_round_trip() -> None:
    config = DualCFGUniPCConfig(scheduler=FlowUniPCConfig(num_inference_steps=4))
    steps, video_latent, audio_latent = _make_rollout_inputs(4, seed=17)
    sampler = DualCFGUniPCSampler(config)
    baseline_results: list[DualCFGStepResult] = []
    mid_snapshot: DualCFGUniPCState | None = None
    mid_video: torch.Tensor | None = None
    mid_audio: torch.Tensor | None = None
    current_video, current_audio = video_latent, audio_latent
    for index, step in enumerate(steps):
        if index == 2:
            mid_snapshot = sampler.snapshot()
            mid_video, mid_audio = current_video.clone(), current_audio.clone()
        result = _step(sampler, step, current_video, current_audio)
        baseline_results.append(result)
        current_video, current_audio = result.next_video_latent, result.next_audio_latent
    assert mid_snapshot is not None and mid_video is not None and mid_audio is not None
    end_snapshot = sampler.snapshot()
    live_before_mutation = sampler.snapshot()

    # Mutating a snapshot must not leak into the live sampler state.
    assert end_snapshot.video.last_sample is not None
    end_snapshot.video.last_sample.add_(1.0)
    _assert_dual_state_bits_equal(sampler.snapshot(), live_before_mutation)
    assert sampler.step_index == 4

    # Reset and re-run: every step must be bitwise identical.
    sampler.reset()
    assert sampler.step_index == 0
    current_video, current_audio = video_latent.clone(), audio_latent.clone()
    for index, step in enumerate(steps):
        result = _step(sampler, step, current_video, current_audio)
        _assert_result_bits_equal(result, baseline_results[index])
        current_video, current_audio = result.next_video_latent, result.next_audio_latent

    # Restore the mid-trajectory snapshot on a fresh sampler and finish the rollout.
    replayed = DualCFGUniPCSampler(config)
    replayed.load_state(mid_snapshot)
    assert replayed.step_index == 2
    replay_video, replay_audio = mid_video.clone(), mid_audio.clone()
    for index in range(2, 4):
        result = _step(replayed, steps[index], replay_video, replay_audio)
        _assert_result_bits_equal(result, baseline_results[index])
        replay_video, replay_audio = result.next_video_latent, result.next_audio_latent

    # A failed paired load is atomic: both modalities stay at their previous state.
    invalid_audio = replace(
        mid_snapshot.audio,
        last_sample=mid_snapshot.audio.last_sample.to(torch.float64),
    )
    atomicity_sampler = DualCFGUniPCSampler(config)
    before_failed_load = atomicity_sampler.snapshot()
    with pytest.raises(ValueError):
        atomicity_sampler.load_state(
            DualCFGUniPCState(video=mid_snapshot.video, audio=invalid_audio)
        )
    assert atomicity_sampler.step_index == 0
    _assert_dual_state_bits_equal(atomicity_sampler.snapshot(), before_failed_load)

    # Evidence schema round-trip: identical traces match, perturbed velocity localizes.
    manifest = EvidenceManifest.create(
        profile="magi2-cpu-dual-cfg-unipc-v1",
        code_revision="073c84f2102ec3c9287623113a103c14402770ad",
        weights_revision="2dea51b64db47ee5b4402d36fd90829a0c58913b",
        adapter_version="base-v0",
        runtime={
            "backend": "cpu",
            "device": "cpu",
            "topology": "single-device",
            "dtype": "float32",
            "deterministic_flags": {"strict_mode": True},
        },
        scheduler_config={
            "solver": "dual_cfg_flow_unipc",
            "solver_order": 2,
            "solver_type": "bh2",
            "shift": 7.0,
            "num_inference_steps": 4,
            "video_cfg_scale": 5.0,
            "audio_cfg_scale": 7.0,
        },
    )
    baseline_trace = _trace_from_results(manifest, baseline_results)
    repeated_trace = _trace_from_results(manifest, baseline_results)
    assert compare_traces(baseline_trace, repeated_trace).matched

    perturbed_results = list(baseline_results)
    perturbed_results[0] = replace(
        perturbed_results[0],
        video_guided_velocity=perturbed_results[0].video_guided_velocity + 0.25,
    )
    perturbed_trace = _trace_from_results(manifest, perturbed_results)
    report = compare_traces(baseline_trace, perturbed_trace)
    assert not report.matched
    assert report.kind == "tensor_digest_mismatch"
    assert report.step == 0
    assert report.tensor_key == "video_guided_velocity"
    assert report.modality == "video"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_repeatability_is_bitwise_deterministic() -> None:
    config = DualCFGUniPCConfig(scheduler=FlowUniPCConfig(num_inference_steps=4))
    steps, video_latent, audio_latent = _make_rollout_inputs(4, seed=55)
    device = torch.device("cuda")

    def run_once() -> list[tuple[torch.Tensor, torch.Tensor]]:
        sampler = DualCFGUniPCSampler(config)
        video = video_latent.to(device)
        audio = audio_latent.to(device)
        outputs = []
        for step in steps:
            result = sampler.step(
                video_cond=step["video_cond"].to(device),
                video_uncond=step["video_uncond"].to(device),
                audio_cond=step["audio_cond"].to(device),
                audio_uncond=step["audio_uncond"].to(device),
                video_latent=video,
                audio_latent=audio,
            )
            assert result.next_video_latent.device.type == "cuda"
            assert result.next_audio_latent.device.type == "cuda"
            outputs.append((result.next_video_latent, result.next_audio_latent))
            video, audio = result.next_video_latent, result.next_audio_latent
        return outputs

    first = run_once()
    second = run_once()
    for (video_a, audio_a), (video_b, audio_b) in zip(first, second, strict=True):
        assert _same_bits(video_a, video_b)
        assert _same_bits(audio_a, audio_b)
