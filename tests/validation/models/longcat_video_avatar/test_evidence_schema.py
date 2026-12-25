# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
from dataclasses import replace

import pytest
import torch

from rl_engine.validation.models.longcat_video_avatar.evidence_schema import (
    AvatarTrace,
    CaptureProfile,
    TensorRecord,
    TraceStep,
)


@pytest.fixture
def trace():
    profile = CaptureProfile(
        checkpoint_sha256="a" * 64,
        code_revision="abc1234",
        device="cpu",
        driver="cpu",
        torch_version=torch.__version__,
        dtype="bfloat16",
        attention_route="math",
        deterministic=True,
        tf32=False,
        scheduler_sha256="b" * 64,
    )
    video = torch.arange(12, dtype=torch.float32).reshape(1, 2, 2, 1, 3)
    update = torch.tensor([0, 1]).view(1, 1, 2, 1, 1)
    steps = [
        TraceStep(
            index=i,
            adapter="dmd" if i < 4 else "opsd",
            profile_id=profile.identity,
            prediction=TensorRecord.capture(video - i, "BCTHW", role="prediction"),
            next_latents=TensorRecord.capture(
                video + update * (i + 1), "BCTHW", role="next_latents"
            ),
        )
        for i in range(8)
    ]
    return AvatarTrace(
        profile=profile,
        initial_rng_state=TensorRecord.capture(
            torch.Generator().manual_seed(17).get_state(), "N", role="initial_rng_state"
        ),
        initial_latents=TensorRecord.capture(video, "BCTHW", role="initial_latents"),
        image_mask=TensorRecord.capture(torch.tensor([[True, False]]), "BT", role="image_mask"),
        prompt_embeds=TensorRecord.capture(
            torch.ones(1, 1, 3, 4, dtype=torch.bfloat16), "BNSD", role="prompt_embeds"
        ),
        prompt_attention_mask=TensorRecord.capture(
            torch.tensor([[1, 1, 0]]), "BS", role="prompt_attention_mask"
        ),
        speech_features=TensorRecord.capture(
            torch.arange(50.0).reshape(5, 5, 2), "TGD", role="speech_features"
        ),
        audio_windows=TensorRecord.capture(
            torch.arange(-2, 7).clamp(0, 4).unfold(0, 5, 1), "TW", role="audio_windows"
        ),
        sigmas=TensorRecord.capture(torch.linspace(1, 0, 9), "S", role="sigmas"),
        steps=steps,
    )


def test_round_trip_preserves_tensor_identity(trace):
    restored = AvatarTrace.from_json(trace.to_json())
    assert restored == trace
    samples = torch.arange(50.0)
    reshaped = TensorRecord.capture(samples.reshape(1, 5, 10), "TGD", role="speech_features")
    assert restored.speech_features.sha256 != reshaped.sha256
    changed = TensorRecord.capture(samples.flip(0).reshape(5, 5, 2), "TGD", role="speech_features")
    other = replace(trace, speech_features=changed)
    assert json.loads(other.to_json())["sha256"] != json.loads(trace.to_json())["sha256"]


@pytest.mark.parametrize("step, wrong, expected", [(3, "opsd", "dmd"), (4, "dmd", "opsd")])
def test_wrong_phase(trace, step, wrong, expected):
    data = json.loads(trace.to_json())
    data["steps"][step]["adapter"] = wrong
    with pytest.raises(ValueError, match=f"step {step} with {expected}"):
        AvatarTrace.from_json(json.dumps(data))


def test_missing_step(trace):
    data = json.loads(trace.to_json())
    del data["steps"][4]
    with pytest.raises(ValueError, match="eight AI2V steps"):
        AvatarTrace.from_json(json.dumps(data))


@pytest.mark.parametrize(
    "name", ["image_mask", "prompt_embeds", "prompt_attention_mask", "speech_features", "sigmas"]
)
def test_missing_record_is_a_trace_error(trace, name):
    data = json.loads(trace.to_json())
    del data[name]
    with pytest.raises(ValueError, match=name):
        AvatarTrace.from_json(json.dumps(data))


@pytest.mark.parametrize(
    "role, layout, values",
    [
        ("audio_windows", "TW", [[0, 0, 1, -7, 3]]),
        ("image_mask", "BT", [[False, False]]),
        ("image_mask", "BT", [[True, True]]),
        ("sigmas", "S", torch.linspace(1, 0.1, 9)),
    ],
)
def test_reject_invalid_input_values(role, layout, values):
    with pytest.raises(ValueError, match=role):
        TensorRecord.capture(torch.as_tensor(values), layout, role=role)


def test_mixed_profiles(trace):
    data = json.loads(trace.to_json())
    data["steps"][3]["profile_id"] = "c" * 64
    with pytest.raises(ValueError, match="profile mismatch at step 3"):
        AvatarTrace.from_json(json.dumps(data))


def test_corrupt_tensor_digest(trace):
    data = json.loads(trace.to_json())
    data["steps"][7]["next_latents"]["sha256"] = "d" * 64
    with pytest.raises(ValueError, match="trace digest mismatch"):
        AvatarTrace.from_json(json.dumps(data))


def test_strided_singleton_has_the_same_digest_as_dense():
    sample = torch.arange(1, 5, dtype=torch.bfloat16)[::4]
    dense = torch.ones(1, dtype=torch.bfloat16)
    assert TensorRecord.capture(sample, "N", role="sample") == TensorRecord.capture(
        dense, "N", role="sample"
    )


@pytest.mark.parametrize("field, value", [("code_revision", " "), ("tf32", None)])
def test_incomplete_profile(trace, field, value):
    with pytest.raises(ValueError, match="profile"):
        replace(trace.profile, **{field: value})


@pytest.mark.parametrize(
    "name, shape",
    [
        ("image_mask", [1, 3]),
        ("audio_windows", [2, 5]),
        ("prompt_embeds", [1, 2, 3, 4]),
        ("prompt_attention_mask", [1, 2]),
        ("speech_features", [5, 4, 2]),
        ("sigmas", [8]),
    ],
)
def test_mismatched_input_shape(trace, name, shape):
    data = json.loads(trace.to_json())
    data[name]["shape"] = shape
    with pytest.raises(ValueError, match=name):
        AvatarTrace.from_json(json.dumps(data))


def test_reject_prediction_in_latent_slot_even_with_matching_shape(trace):
    step = trace.steps[0]
    with pytest.raises(ValueError, match="wrong tensor role at step 0"):
        replace(step, next_latents=step.prediction)


def test_prediction_must_cover_the_full_clip(trace):
    short = TensorRecord.capture(torch.zeros(1, 2, 1, 1, 3), "BCTHW", role="prediction")
    with pytest.raises(ValueError, match="step 0"):
        replace(trace, steps=(replace(trace.steps[0], prediction=short), *trace.steps[1:]))


def test_reject_reordered_steps_within_one_phase(trace):
    steps = trace.steps
    with pytest.raises(ValueError, match="expected step 0"):
        replace(trace, steps=(steps[1], steps[0], *steps[2:]))


def test_reject_nonfinite_before_hashing():
    with pytest.raises(ValueError, match="nonfinite values in prediction"):
        TensorRecord.capture(torch.tensor([0.0, float("nan")]), "N", role="prediction")


def test_first_segment_requires_fp32_latents(trace):
    with pytest.raises(ValueError, match="FP32 BCTHW"):
        replace(trace, initial_latents=replace(trace.initial_latents, dtype="torch.bfloat16"))
