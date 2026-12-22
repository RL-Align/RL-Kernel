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
    steps = tuple(
        TraceStep(
            index=i,
            adapter="dmd" if i < 4 else "opsd",
            profile_id=profile.identity,
            prediction=TensorRecord.capture(video - i, "BCTHW"),
            next_latents=TensorRecord.capture(video + update * (i + 1), "BCTHW"),
        )
        for i in range(8)
    )
    return AvatarTrace(
        profile=profile,
        initial_rng_state=TensorRecord.capture(torch.Generator().manual_seed(17).get_state(), "N"),
        initial_latents=TensorRecord.capture(video, "BCTHW"),
        image_mask=TensorRecord.capture(torch.tensor([[True, False]]), "BT"),
        audio_windows=TensorRecord.capture(torch.arange(25).reshape(5, 5), "TW"),
        steps=steps,
    )


def test_round_trip_preserves_tensor_identity(trace):
    restored = AvatarTrace.from_json(trace.to_json())
    assert restored == trace
    samples = torch.arange(25).reshape(5, 5)
    assert restored.audio_windows == TensorRecord.capture(samples, "TW")
    reshaped = TensorRecord.capture(samples.reshape(1, 25), "TW")
    assert restored.audio_windows.sha256 != reshaped.sha256


def test_missing_step_and_wrong_phase(trace):
    data = json.loads(trace.to_json())
    data["steps"][4]["adapter"] = "dmd"
    with pytest.raises(ValueError, match="step 4 with opsd"):
        AvatarTrace.from_json(json.dumps(data))
    del data["steps"][4]
    with pytest.raises(ValueError, match="eight AI2V steps"):
        AvatarTrace.from_json(json.dumps(data))


def test_missing_record_is_a_trace_error(trace):
    data = json.loads(trace.to_json())
    del data["image_mask"]
    with pytest.raises(ValueError, match="image_mask"):
        AvatarTrace.from_json(json.dumps(data))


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
    assert TensorRecord.capture(sample, "N") == TensorRecord.capture(dense, "N")


@pytest.mark.parametrize("field, value", [("code_revision", " "), ("tf32", None)])
def test_incomplete_profile(trace, field, value):
    with pytest.raises(ValueError, match="profile"):
        replace(trace.profile, **{field: value})


def test_trace_tensor_roles(trace):
    with pytest.raises(ValueError, match="image_mask"):
        replace(trace, image_mask=TensorRecord.capture(torch.ones(1, 3, dtype=torch.bool), "BT"))
    with pytest.raises(ValueError, match="audio indices"):
        replace(trace, audio_windows=TensorRecord.capture(torch.arange(10).reshape(2, 5), "TW"))
    wrong = replace(trace.steps[0], next_latents=trace.image_mask)
    with pytest.raises(ValueError, match="step 0"):
        replace(trace, steps=(wrong, *trace.steps[1:]))


def test_prediction_must_cover_the_full_clip(trace):
    short = TensorRecord.capture(torch.zeros(1, 2, 1, 1, 3), "BCTHW")
    with pytest.raises(ValueError, match="step 0"):
        replace(trace, steps=(replace(trace.steps[0], prediction=short), *trace.steps[1:]))
