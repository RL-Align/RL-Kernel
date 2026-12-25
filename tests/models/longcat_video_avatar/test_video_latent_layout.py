# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.models.longcat_video_avatar.video_latent_layout import VideoLatentLayout


def test_indexed_wan_layout():
    layout = VideoLatentLayout()
    assert layout.latent_shape == (16, 24, 60, 104)
    # LongCat-Video 58eb336, DiT.unpatchify: (Nt Nh Nw) (Tp Hp Wp C_out).
    # Label each latent voxel with its source offset in the official token stream.
    c = torch.arange(16)[:, None, None, None]
    t = torch.arange(24)[:, None, None]
    h = torch.arange(60)[:, None]
    w = torch.arange(104)
    token = (t * 30 + h // 2) * 52 + w // 2
    latents = (token * 64 + (h % 2 * 2 + w % 2) * 16 + c).unsqueeze(0)
    patches = torch.arange(37440 * 64).view(1, 37440, 64)

    assert torch.equal(layout.pack(latents), patches)
    assert torch.equal(layout.unpack(patches), latents)
    mask = layout.first_frame_mask(2)
    assert mask.dtype == torch.bool
    assert mask.tolist() == [[True] + [False] * 23] * 2
    with pytest.raises(ValueError, match="BCTHW"):
        layout.pack(latents.transpose(-1, -2))


@pytest.mark.parametrize("frames", [0, 92, 94])
def test_invalid_frame_count(frames):
    with pytest.raises(ValueError, match="video frames"):
        VideoLatentLayout(frames=frames)


def test_integer_geometry():
    with pytest.raises(ValueError, match="integer"):
        VideoLatentLayout(frames=True)
    with pytest.raises(ValueError, match="integer"):
        VideoLatentLayout(height=480.0)
