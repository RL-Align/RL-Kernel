# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Speech windows for the 25 fps LongCat-Video-Avatar 1.6 path."""

import torch


def audio_window_indices(
    num_audio_frames: int, num_video_frames: int, *, start_frame: int = 0
) -> torch.Tensor:
    """Index the full 25 fps audio feature stream for a video segment.

    Each row spans two frames on either side of the absolute video frame.
    Clamp to the recording boundaries, including when a segment outlasts the audio.
    """
    if num_audio_frames < 1:
        raise ValueError("at least one audio frame is required")

    centers = torch.arange(start_frame, start_frame + num_video_frames)
    return (centers[:, None] + torch.arange(-2, 3)).clamp_(0, num_audio_frames - 1)
