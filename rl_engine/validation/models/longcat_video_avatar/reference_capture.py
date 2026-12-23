# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Observe one distilled single-avatar AI2V run on the pinned LongCat pipeline."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from unittest.mock import patch

import torch

from rl_engine.models.longcat_video_avatar.audio_window_indices import audio_window_indices

from .evidence_schema import PHASES, AvatarTrace, CaptureProfile, TensorRecord, TraceStep

REFERENCE_REVISION = "58eb336edc5c8c63389838727e40b8c18434e54e"


@dataclass
class ReferenceCapture:
    """CPU copies survive in-place latent updates and hook removal."""

    tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)
    trace: AvatarTrace = field(init=False, repr=False)

    def record(self, role, tensor, layout, step=None):
        value = tensor.detach().to("cpu", copy=True)
        self.tensors[role if step is None else f"{step}.{role}"] = value
        return TensorRecord.capture(value, layout, role=role)


@contextmanager
def capture_reference(pipe, profile: CaptureProfile):
    """Wrap Whisper preprocessing and generate_ai2v in one scope. Read trace after exit."""
    if profile.code_revision != REFERENCE_REVISION:
        raise ValueError("expected the pinned LongCat-Video revision")
    mix = pipe.dit.lora_mix_config
    if not mix or (mix["mix_steps"], mix["mix_alpha"]) != (4, 1.0):
        raise ValueError("expected the four-step DMD / four-step OPSD profile")

    capture = ReferenceCapture()
    record = capture.record
    inputs = {}
    profile_id = profile.identity
    expected = ["get_audio_embedding_whisper", "encode_prompt", "prepare_latents"]
    expected += ["set_lora_mix_step", "dit", "step"] * len(PHASES)
    steps = []
    phases = []
    predictions = []

    def event(name):
        i = len(capture.events)
        if i == len(expected) or expected[i] != name:
            raise ValueError(f"unexpected AI2V event {name} at position {i}")
        capture.events.append(name)

    def speech(features):
        inputs["speech_features"] = record("speech_features", features, "TGD")

    def text(result):
        inputs["prompt_embeds"] = record("prompt_embeds", result[0], "BNSD")
        inputs["prompt_attention_mask"] = record("prompt_attention_mask", result[1], "BS")

    prepare = pipe.prepare_latents
    first_frame = None

    def initial(**kwargs):
        nonlocal first_frame
        event("prepare_latents")
        state = kwargs["generator"].get_state()
        inputs["initial_rng_state"] = record("initial_rng_state", state, "N")
        latents = prepare(**kwargs)
        # Keep a live view of the buffer the pipeline updates in place.
        first_frame = latents[:, :, :1]
        inputs["initial_latents"] = record("initial_latents", latents, "BCTHW")
        inputs["sigmas"] = record("sigmas", pipe.scheduler.sigmas, "S")
        return latents

    select = pipe.dit.set_lora_mix_step
    mix_keys = sorted((mix["dmd_key"], mix["opsd_key"]))

    def phase(step_index):
        event("set_lora_mix_step")
        result = select(step_index)
        if sorted(pipe.dit.active_loras) != mix_keys:
            raise ValueError("active LoRAs must match the DMD and OPSD mix keys")
        dmd = pipe.dit.lora_dict[mix["dmd_key"]]
        opsd = pipe.dit.lora_dict[mix["opsd_key"]]
        if dmd.use_lora == opsd.use_lora:
            raise ValueError("expected exactly one active adapter")
        phases.append((step_index, "dmd" if dmd.use_lora else "opsd"))
        return result

    def prediction(module, args, kwargs, output):
        event("dit")
        if not predictions:
            mask = kwargs["timestep"] == 0
            inputs["image_mask"] = record("image_mask", mask, "BT")
            features = capture.tensors["speech_features"]
            audio = kwargs["audio_embs"]
            windows = audio_window_indices(len(features), audio.shape[1])
            if not torch.equal(audio.detach().cpu(), features[windows].unsqueeze(0)):
                raise ValueError("DiT audio does not match the captured speech windows")
            inputs["audio_windows"] = record("audio_windows", windows, "TW")
        predictions.append(record("prediction", output, "BCTHW", len(predictions)))

    def update(result):
        i = len(steps)
        fixed = first_frame.detach().cpu()
        if not torch.equal(fixed, capture.tensors["initial_latents"][:, :, :1]):
            raise ValueError(f"changed first frame at step {i}")
        full = torch.cat((fixed, result[0].detach().cpu()), dim=2)
        index, adapter = phases[i]
        latents = record("next_latents", full, "BCTHW", i)
        steps.append(TraceStep(index, adapter, profile_id, predictions[i], latents))

    def observe(obj, method, callback):
        original = getattr(obj, method)

        def wrapped(*args, **kwargs):
            event(method)
            result = original(*args, **kwargs)
            callback(result)
            return result

        return patch.object(obj, method, wrapped)

    with ExitStack() as stack:
        stack.enter_context(observe(pipe, "get_audio_embedding_whisper", speech))
        stack.enter_context(observe(pipe, "encode_prompt", text))
        stack.enter_context(patch.object(pipe, "prepare_latents", initial))
        stack.enter_context(patch.object(pipe.dit, "set_lora_mix_step", phase))
        stack.callback(pipe.dit.register_forward_hook(prediction, with_kwargs=True).remove)
        stack.enter_context(observe(pipe.scheduler, "step", update))
        yield capture

    if len(capture.events) != len(expected):
        raise ValueError("incomplete AI2V capture")
    capture.trace = AvatarTrace(profile=profile, steps=tuple(steps), **inputs)
