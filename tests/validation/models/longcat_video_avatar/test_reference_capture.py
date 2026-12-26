# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA integration with the pinned LongCat-Video checkout on PYTHONPATH."""

from unittest.mock import patch

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires one CUDA GPU")


@pytest.mark.parametrize("frames", [5, 93])
def test_capture_preserves_run(reference, generate, frames):
    from rl_engine.validation.models.longcat_video_avatar.evidence_schema import (
        AvatarTrace,
        TensorRecord,
    )

    pipe, _ = reference
    baseline, rng, _ = generate(frames, observe=False)
    cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
    output, observed_rng, capture = generate(frames)
    assert torch.equal(cpu, torch.get_rng_state())
    assert torch.equal(cuda, torch.cuda.get_rng_state())
    assert torch.equal(rng, observed_rng)
    assert torch.equal(output.view(torch.uint8), baseline.view(torch.uint8))
    assert not pipe.dit._forward_hooks
    trace = capture.trace
    assert AvatarTrace.from_json(trace.to_json()) == trace
    assert [s.adapter for s in trace.steps] == ["dmd"] * 4 + ["opsd"] * 4
    assert capture.events[:3] == ["get_audio_embedding_whisper", "encode_prompt", "prepare_latents"]
    assert capture.events[3:] == ["set_lora_mix_step", "dit", "step"] * 8
    assert torch.equal(output, capture.tensors["7.next_latents"])
    assert torch.equal(
        capture.tensors["initial_rng_state"],
        torch.Generator(device="cuda").manual_seed(17).get_state(),
    )
    # Only the suffix is denoised. The scheduler receives the negated raw prediction.
    replay = capture.tensors["initial_latents"].clone()
    deltas = capture.tensors["sigmas"].diff()
    for i, step in enumerate(trace.steps):
        prediction = capture.tensors[f"{i}.prediction"]
        assert step.prediction == TensorRecord.capture(prediction, "BCTHW", role="prediction")
        replay[:, :, 1:] -= deltas[i] * prediction[:, :, 1:]
        assert torch.equal(replay, capture.tensors[f"{i}.next_latents"]), i
        assert step.next_latents == TensorRecord.capture(replay, "BCTHW", role="next_latents")

    def perturb(module, args, result):
        handle.remove()
        return result + 0.25

    with pipe.dit.register_forward_hook(perturb) as handle:
        changed, _, bad = generate(frames)
    assert not torch.equal(changed.view(torch.uint8), baseline.view(torch.uint8))
    assert bad.trace.steps[0].next_latents != trace.steps[0].next_latents


def test_disabled_adapters(reference, generate):
    dit = reference[0].dit
    dit.disable_all_loras()
    try:
        with pytest.raises(ValueError, match="active LoRAs"):
            generate()
    finally:
        dit.enable_lora_mix("dmd", "opsd", mix_alpha=1.0, mix_steps=4)


def test_changed_first_frame(reference, generate):
    pipe, _ = reference
    prepare = pipe.prepare_latents
    latents = None

    def remember(**kwargs):
        nonlocal latents
        latents = prepare(**kwargs)
        return latents

    def overwrite(module, args):
        if pipe.scheduler.step_index == 4:
            latents[:, :, :1].add_(1)

    with (
        patch.object(pipe, "prepare_latents", remember),
        pipe.dit.register_forward_pre_hook(overwrite),
    ):
        with pytest.raises(ValueError, match="first frame at step 4"):
            generate()


def test_shifted_audio_windows(generate):
    with pytest.raises(ValueError, match="audio does not match"):
        generate(start_frame=1)


def test_hooks_removed_after_exception(reference):
    from rl_engine.validation.models.longcat_video_avatar.reference_capture import capture_reference

    pipe, profile = reference
    hooks = tuple(pipe.dit._forward_hooks)
    with pytest.raises(RuntimeError, match="stop"):
        with capture_reference(pipe, profile):
            raise RuntimeError("stop")
    assert tuple(pipe.dit._forward_hooks) == hooks
    assert "set_lora_mix_step" not in vars(pipe.dit)
    assert "step" not in vars(pipe.scheduler)
    assert (
        not {"get_audio_embedding_whisper", "encode_prompt", "prepare_latents"} & vars(pipe).keys()
    )
