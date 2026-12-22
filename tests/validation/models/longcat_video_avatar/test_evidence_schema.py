# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json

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
    video = torch.arange(12, dtype=torch.bfloat16).reshape(1, 2, 2, 1, 3)
    steps = tuple(
        TraceStep(
            index=i,
            adapter="dmd" if i < 4 else "opsd",
            profile_id=profile.identity,
            prediction=TensorRecord.capture(video - i, "BCTHW"),
            next_latents=TensorRecord.capture(video + i + 1, "BCTHW"),
        )
        for i in range(8)
    )
    return AvatarTrace(
        profile=profile,
        initial_rng_state=TensorRecord.capture(torch.Generator().manual_seed(17).get_state(), "N"),
        initial_latents=TensorRecord.capture(video, "BCTHW"),
        image_mask=TensorRecord.capture(torch.tensor([[True, False]]), "BT"),
        audio_windows=TensorRecord.capture(torch.arange(10).reshape(2, 5), "TW"),
        steps=steps,
    )


def test_round_trip_preserves_tensor_identity(trace):
    restored = AvatarTrace.from_json(trace.to_json())
    assert restored == trace
    samples = torch.arange(10).reshape(2, 5)
    assert restored.audio_windows == TensorRecord.capture(samples, "TW")
    reshaped = TensorRecord.capture(samples.reshape(5, 2), "TW")
    assert restored.audio_windows.sha256 != reshaped.sha256


def test_missing_step_and_wrong_phase(trace):
    data = json.loads(trace.to_json())
    data["steps"][4]["adapter"] = "dmd"
    with pytest.raises(ValueError, match="step 4 with opsd"):
        AvatarTrace.from_json(json.dumps(data))
    del data["steps"][4]
    with pytest.raises(ValueError, match="eight AI2V steps"):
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
