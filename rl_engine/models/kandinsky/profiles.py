# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pinned Kandinsky 6.0 checkpoint profiles."""

from __future__ import annotations

from pathlib import Path

from rl_engine.models.kandinsky.checkpoint import CheckpointProfile

LITE_PROFILE = "kandinsky-6.0-lite-5s"
LITE_REPO_ID = "kandinskylab/Kandinsky-6.0-Lite-5s-Diffusers"
LITE_REVISION = "8ec017692475fd8e7908d8e75442bba0737649af"

VIDEO_VAE_SCALING_FACTOR = 0.476986
AUDIO_VAE_SCALING_FACTOR = 0.5302
AUDIO_SAMPLE_RATE = 44100
AUDIO_DOWNSAMPLE_FACTOR = 1024
SCHEDULER_SHIFT = 5.0
SCHEDULER_NUM_TRAIN_TIMESTEPS = 1000
TRANSFORMER_PATCH_SIZE = (1, 2, 2)
AUDIO_FREQS_SCALING = 0.144

LITE_COMPONENT_ROLES = {
    "pipeline": "pipeline",
    "transformer": "dit",
    "text_encoder": "qwen_text_encoder",
    "tokenizer": "qwen_tokenizer",
    "text_encoder_2": "clip_text_encoder",
    "tokenizer_2": "clip_tokenizer",
    "vae": "video_vae",
    "audio_vae": "audio_vae",
    "vocoder": "vocoder",
    "scheduler": "scheduler",
}
REQUIRED_COMPONENTS = tuple(LITE_COMPONENT_ROLES)

LITE_CONFIG_CONTRACT = {
    "transformer": {
        "patch_size": list(TRANSFORMER_PATCH_SIZE),
        "audio_freqs_scaling": AUDIO_FREQS_SCALING,
    },
    "vae": {"scaling_factor": VIDEO_VAE_SCALING_FACTOR},
    "audio_vae": {
        "scaling_factor": AUDIO_VAE_SCALING_FACTOR,
        "sample_rate": AUDIO_SAMPLE_RATE,
        "downsample_factor": AUDIO_DOWNSAMPLE_FACTOR,
    },
    "scheduler": {
        "shift": SCHEDULER_SHIFT,
        "num_train_timesteps": SCHEDULER_NUM_TRAIN_TIMESTEPS,
    },
}

LITE_MANIFEST_FINGERPRINT = "3220c70d5add461520ccb207353b206b835a3cde904e165715582e4166446e18"
LITE_PROFILE_SPEC = CheckpointProfile(
    profile=LITE_PROFILE,
    repo_id=LITE_REPO_ID,
    revision=LITE_REVISION,
    component_roles=LITE_COMPONENT_ROLES,
    config_contract=LITE_CONFIG_CONTRACT,
    manifest_fingerprint=LITE_MANIFEST_FINGERPRINT,
)
LITE_MANIFEST_PATH = Path(__file__).with_name("pinned_lite_5s.json")
