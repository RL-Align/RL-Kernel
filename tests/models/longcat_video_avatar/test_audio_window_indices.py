# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import torch

from rl_engine.models.longcat_video_avatar.audio_window_indices import audio_window_indices


def test_short_clip_repeats_boundary_features():
    features = torch.tensor([11, 23, 37])
    indices = audio_window_indices(3, 4)
    assert features[indices].tolist() == [
        [11, 11, 11, 23, 37],
        [11, 11, 23, 37, 37],
        [11, 23, 37, 37, 37],
        [23, 37, 37, 37, 37],
    ]


def test_continuation_uses_absolute_audio_positions():
    # A 93-frame segment with 13 frames of overlap resumes at frame 80.
    indices = audio_window_indices(173, 93, start_frame=80)
    assert indices.shape == (93, 5)
    assert indices[0].tolist() == [78, 79, 80, 81, 82]
    assert indices[-1].tolist() == [170, 171, 172, 172, 172]
    assert torch.equal(indices[:, 2], torch.arange(80, 173))
    assert torch.equal(audio_window_indices(173, 93)[-13:], indices[:13])
