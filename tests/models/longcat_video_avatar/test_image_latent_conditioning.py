# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_engine.models.longcat_video_avatar.image_latent_conditioning import (
    ImageLatentConditioner,
    _image_tensor,
    frame_timesteps,
)
from rl_engine.models.longcat_video_avatar.schedule_phase_plan import SchedulePhasePlan
from rl_engine.models.longcat_video_avatar.video_latent_layout import VideoLatentLayout


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_image_tensor(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    # Exhaust all 8-bit values against the pipeline's CPU division and per-image view.
    rgb = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    pixels = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
    expected = (pixels * 2 - 1).to(device).unsqueeze(0).unsqueeze(2)
    actual = _image_tensor(rgb, torch.tensor(255.0, device=device), torch.float32)
    assert torch.equal(actual, expected) and actual.stride() == expected.stride()


def test_frame_timesteps():
    t = SchedulePhasePlan().timesteps
    layout = VideoLatentLayout()
    steps = frame_timesteps(t, layout)
    assert steps.dtype == torch.bfloat16 and steps.shape == (8, 24)
    assert not steps[:, 0].any()
    assert torch.equal(steps[:, 1:], t.bfloat16()[:, None].expand(8, 23))
    assert torch.equal(frame_timesteps(t[2], layout), steps[2:3])
    with pytest.raises(ValueError, match="timestep"):
        frame_timesteps(t.view(2, 4), layout)


@torch.random.fork_rng()
@torch.no_grad()
def test_image_conditioning():
    root = os.getenv("LONGCAT_VIDEO_ROOT")
    if not root or not torch.cuda.is_available():
        pytest.skip("requires LONGCAT_VIDEO_ROOT and CUDA")
    from longcat_video.pipeline_longcat_video_avatar import (
        AutoencoderKLWan,
        LongCatVideoAvatarPipeline,
    )
    from PIL import Image

    native = ImageLatentConditioner(Path(root)).cuda()
    vae = (
        AutoencoderKLWan.from_pretrained(Path(root) / "vae", torch_dtype=torch.bfloat16)
        .eval()
        .cuda()
    )
    pipe = LongCatVideoAvatarPipeline(None, None, vae, None, None, model_type="avatar-v1.5")
    layout = VideoLatentLayout()
    torch.manual_seed(17)
    image = Image.fromarray(torch.randint(256, (534, 897, 3), dtype=torch.uint8).numpy())
    height, width = pipe.get_condition_shape(image, "480p", scale_factor_spatial=16)
    assert (height, width) == (layout.height, layout.width)
    pixels = pipe.video_processor.preprocess(image, height=height, width=width, resize_mode="crop")
    noise = torch.randn(1, *layout.latent_shape, 2, device="cuda")[..., 0]
    assert not noise.is_contiguous()
    expected = pipe.prepare_latents(
        image=pixels.cuda().bfloat16(),
        num_cond_frames=1,
        dtype=torch.float32,
        device="cuda",
        latents=noise.clone(),
    )
    original = noise.clone()
    actual = native(image, noise, layout)
    assert actual.shape == (1, 16, 24, 60, 104) and actual.dtype == torch.float32
    assert torch.equal(actual, expected)
    assert torch.equal(noise, original)
    constants = native._constants
    native.bfloat16()
    assert torch.equal(actual, native(image, noise.contiguous(), layout))
    assert native._constants is constants
    # Probe both sides and the exact midpoints between adjacent 480p buckets.
    for h in (549, 550, 551, 624, 625, 626):
        candidate = image.resize((1000, h))
        if pipe.get_condition_shape(candidate, "480p", 16) == (height, width):
            assert native(candidate, noise, layout).shape == actual.shape
        else:
            with pytest.raises(ValueError, match="bucket"):
                native(candidate, noise, layout)
    with pytest.raises(ValueError, match="layout"):
        native(image, noise.expand(2, -1, -1, -1, -1), layout)
    with pytest.raises(ValueError, match="layout"):
        native(image, noise.transpose(-1, -2), layout)
    with pytest.raises(ValueError, match="FP32"):
        native(image, noise.bfloat16(), layout)
