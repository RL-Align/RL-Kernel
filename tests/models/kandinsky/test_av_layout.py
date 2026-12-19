# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU layout and integer index fixture tests for Kandinsky 6.0 Lite."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.kandinsky.av_layout import (
    AUDIO_CHANNELS,
    AUDIO_LENGTH,
    AUDIO_SHAPE,
    VIDEO_LATENT_CHANNELS,
    VIDEO_LATENT_SHAPE,
    VIDEO_PATCH_DIM,
    VIDEO_PATCH_SIZE,
    VIDEO_PATCH_TOKENS,
    audio_channel_first_indices,
    audio_channel_first_to_last,
    audio_channel_last_indices,
    audio_channel_last_to_first,
    validate_audio_channel_first_shape,
    validate_audio_channel_last_shape,
    validate_video_latent_shape,
    video_patch_pack,
    video_patch_pack_indices,
    video_patch_unpack,
)


def _video_latents() -> torch.Tensor:
    total = 1
    for dim in VIDEO_LATENT_SHAPE:
        total *= dim
    return torch.arange(total, dtype=torch.float32).reshape(VIDEO_LATENT_SHAPE)


def _audio_latents() -> torch.Tensor:
    total = AUDIO_SHAPE[0] * AUDIO_SHAPE[1] * AUDIO_SHAPE[2]
    return torch.arange(total, dtype=torch.float32).reshape(AUDIO_SHAPE)


def test_video_patch_pack_shapes_and_round_trip():
    video = _video_latents()
    tokens = video_patch_pack(video)
    assert tokens.shape == (1, VIDEO_PATCH_TOKENS, VIDEO_PATCH_DIM)
    reconstructed = video_patch_unpack(tokens, VIDEO_LATENT_SHAPE)
    assert reconstructed.shape == video.shape
    assert torch.equal(reconstructed, video)

    # Reversed dtype and non-trivial batch of the same geometry.
    bf16 = torch.randn(2, VIDEO_LATENT_CHANNELS, 2, 4, 6, dtype=torch.bfloat16)
    packed = video_patch_pack(bf16, patch_size=VIDEO_PATCH_SIZE)
    assert packed.shape == (2, 2 * 2 * 3, VIDEO_LATENT_CHANNELS * 4)
    assert torch.equal(video_patch_unpack(packed, bf16.shape), bf16)


def test_video_patch_integer_index_fixture_boundaries():
    indices = video_patch_pack_indices()
    assert indices.shape == (1, VIDEO_PATCH_TOKENS, VIDEO_PATCH_DIM)
    assert indices.dtype == torch.int64
    assert int(indices[0, 0, 0]) == 0
    assert int(indices[0, 0, 1]) == 1
    assert int(indices[0, 1, 0]) == 2
    assert int(indices[0, 0, 4]) == 31 * 60 * 108
    assert int(indices[0, -1, 0]) == 200770
    assert int(indices[0, -1, -1]) == indices.numel() - 1

    total = indices.numel()
    assert torch.equal(
        torch.sort(indices.reshape(-1)).values,
        torch.arange(total, dtype=torch.int64),
    )
    video = _video_latents()
    assert torch.equal(
        video.reshape(-1)[indices],
        video_patch_pack(video),
    )


def test_video_swapped_time_width_axes_fail_index_fixture_even_if_reversible():
    canonical = video_patch_pack_indices()
    tokens = canonical.reshape(
        1,
        VIDEO_LATENT_SHAPE[2],
        VIDEO_LATENT_SHAPE[3] // VIDEO_PATCH_SIZE[1],
        VIDEO_LATENT_SHAPE[4] // VIDEO_PATCH_SIZE[2],
        VIDEO_PATCH_DIM,
    )
    swapped = tokens.permute(0, 3, 2, 1, 4).reshape(1, VIDEO_PATCH_TOKENS, VIDEO_PATCH_DIM)
    assert torch.equal(
        torch.sort(swapped.reshape(-1)).values,
        torch.arange(swapped.numel(), dtype=torch.int64),
    )
    assert not torch.equal(swapped, canonical)
    assert int(swapped[0, 1, 0]) == 60 * 108
    assert int(swapped[0, 1, 0]) != int(canonical[0, 1, 0])


def test_audio_channel_layout_round_trip():
    audio = _audio_latents()
    channel_last = audio_channel_first_to_last(audio)
    assert channel_last.shape == (AUDIO_SHAPE[0], AUDIO_LENGTH, AUDIO_CHANNELS)
    assert channel_last.is_contiguous()
    assert torch.equal(audio_channel_last_to_first(channel_last), audio)

    channel_last_bf16 = torch.randn(2, AUDIO_CHANNELS, 7, dtype=torch.bfloat16)
    converted = audio_channel_first_to_last(channel_last_bf16)
    assert converted.shape == (2, 7, AUDIO_CHANNELS)
    assert torch.equal(audio_channel_last_to_first(converted), channel_last_bf16)


def test_audio_integer_index_fixture_boundaries_and_swap_sensitivity():
    indices = audio_channel_last_indices()
    assert indices.shape == (1, AUDIO_LENGTH, AUDIO_CHANNELS)
    assert indices.dtype == torch.int64
    audio = _audio_latents()
    assert int(indices[0, 0, 0]) == 0
    assert int(indices[0, 0, 1]) == AUDIO_LENGTH
    assert int(indices[0, 1, 0]) == 1
    assert int(indices[0, 0, -1]) == (AUDIO_CHANNELS - 1) * AUDIO_LENGTH
    assert int(indices[0, -1, -1]) == indices.numel() - 1
    assert torch.equal(
        audio.reshape(-1)[indices],
        audio_channel_first_to_last(audio),
    )

    inverse = audio_channel_first_indices()
    assert inverse.shape == AUDIO_SHAPE
    assert int(inverse[0, 1, 0]) == 1
    assert int(inverse[0, 0, 1]) == AUDIO_CHANNELS
    assert torch.equal(
        audio_channel_first_to_last(audio).reshape(-1)[inverse],
        audio,
    )

    naive_reshape = audio.reshape(1, AUDIO_LENGTH, AUDIO_CHANNELS)
    assert torch.equal(naive_reshape.reshape(AUDIO_SHAPE), audio)
    naive_indices = torch.arange(audio.numel(), dtype=torch.int64).reshape(
        1, AUDIO_LENGTH, AUDIO_CHANNELS
    )
    assert int(naive_indices[0, 0, 1]) == 1
    assert not torch.equal(naive_indices, indices)
    assert int(naive_indices[0, 0, 1]) != int(indices[0, 0, 1])


@pytest.mark.parametrize(
    "shape",
    [
        (16, 31, 60, 108),
        (1, 15, 31, 60, 108),
        (1, 16, 31, 61, 108),
        (1, 16, 31, 60, 109),
        (1, 16, 0, 60, 108),
        (1, 16, 31, 60, -108),
    ],
)
def test_video_invalid_shapes(shape):
    with pytest.raises(ValueError):
        validate_video_latent_shape(shape)


def test_video_invalid_patch_size_and_inputs():
    video = torch.zeros(1, VIDEO_LATENT_CHANNELS, 2, 4, 6)
    with pytest.raises(ValueError, match="patch_size"):
        video_patch_pack(video, patch_size=(1, 2))
    with pytest.raises(ValueError, match="patch_size"):
        video_patch_pack(video, patch_size=(1, 0, 2))
    with pytest.raises(TypeError, match="torch.Tensor"):
        video_patch_pack([[1.0]])
    with pytest.raises(ValueError, match="packed video tokens"):
        video_patch_unpack(torch.zeros(1, 999, 64), VIDEO_LATENT_SHAPE)
    with pytest.raises(ValueError, match="packed video batch"):
        video_patch_unpack(torch.zeros(2, VIDEO_PATCH_TOKENS, VIDEO_PATCH_DIM), VIDEO_LATENT_SHAPE)


@pytest.mark.parametrize(
    "shape",
    [
        (40, 218),
        (1, 39, AUDIO_LENGTH),
        (1, AUDIO_CHANNELS, 0),
        (1, -1, AUDIO_LENGTH),
    ],
)
def test_audio_invalid_channel_first_shapes(shape):
    with pytest.raises(ValueError):
        validate_audio_channel_first_shape(shape)


@pytest.mark.parametrize(
    "shape",
    [
        (218, AUDIO_CHANNELS),
        (1, 218, AUDIO_CHANNELS - 1),
        (1, 0, AUDIO_CHANNELS),
    ],
)
def test_audio_invalid_channel_last_shapes(shape):
    with pytest.raises(ValueError):
        validate_audio_channel_last_shape(shape)


def test_audio_conversion_rejects_invalid_tensor_inputs():
    with pytest.raises(TypeError, match="torch.Tensor"):
        audio_channel_first_to_last([[1.0]])
    with pytest.raises(ValueError, match="audio channels"):
        audio_channel_first_to_last(torch.zeros(1, AUDIO_CHANNELS - 1, AUDIO_LENGTH))
    with pytest.raises(ValueError, match="audio channels"):
        audio_channel_last_to_first(torch.zeros(1, AUDIO_LENGTH, AUDIO_CHANNELS + 1))
