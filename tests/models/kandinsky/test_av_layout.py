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
    KANDINSKY_LITE_AUDIO_CHANNEL_LAST_SHAPE,
    KANDINSKY_LITE_AUDIO_SPEC,
    KANDINSKY_LITE_VIDEO_SPEC,
    KANDINSKY_LITE_VISUAL_INPUT_SPEC,
    VIDEO_LATENT_CHANNELS,
    VIDEO_LATENT_SHAPE,
    VIDEO_PATCH_DIM,
    VIDEO_PATCH_SIZE,
    VIDEO_PATCH_TOKENS,
    AudioLayoutSpec,
    VideoPatchSpec,
)


def _video_latents() -> torch.Tensor:
    total = 1
    for dim in VIDEO_LATENT_SHAPE:
        total *= dim
    return torch.arange(total, dtype=torch.float32).reshape(VIDEO_LATENT_SHAPE)


def _audio_latents() -> torch.Tensor:
    total = AUDIO_SHAPE[0] * AUDIO_SHAPE[1] * AUDIO_SHAPE[2]
    return torch.arange(total, dtype=torch.float32).reshape(AUDIO_SHAPE)


def test_video_patchify_input_and_output_round_trip():
    video = _video_latents()
    spec = KANDINSKY_LITE_VIDEO_SPEC
    input_tokens = spec.patchify_input(video)
    assert input_tokens.shape == (1, VIDEO_PATCH_TOKENS, VIDEO_PATCH_DIM)
    assert torch.equal(spec.unpatchify_input(input_tokens, VIDEO_LATENT_SHAPE), video)

    output_tokens = spec.patchify_output(video)
    assert output_tokens.shape == (1, VIDEO_PATCH_TOKENS, VIDEO_PATCH_DIM)
    assert torch.equal(spec.unpatchify_output(output_tokens, VIDEO_LATENT_SHAPE), video)
    assert not torch.equal(input_tokens, output_tokens)

    bf16 = torch.randn(2, VIDEO_LATENT_CHANNELS, 2, 4, 6, dtype=torch.bfloat16)
    for patchify, unpatchify in (
        (spec.patchify_input, spec.unpatchify_input),
        (spec.patchify_output, spec.unpatchify_output),
    ):
        packed = patchify(bf16)
        assert packed.shape == (2, 2 * 2 * 3, VIDEO_LATENT_CHANNELS * 4)
        assert torch.equal(unpatchify(packed, bf16.shape), bf16)


def test_video_patch_index_fixtures_match_reference_orders():
    spec = KANDINSKY_LITE_VIDEO_SPEC
    input_indices = spec.input_patchify_indices(VIDEO_LATENT_SHAPE)
    output_indices = spec.output_unpatchify_indices(VIDEO_LATENT_SHAPE)

    assert input_indices.shape == (1, VIDEO_PATCH_TOKENS, VIDEO_PATCH_DIM)
    assert output_indices.shape == (1, VIDEO_PATCH_TOKENS, VIDEO_PATCH_DIM)
    assert input_indices.dtype == torch.int64
    assert output_indices.dtype == torch.int64
    assert input_indices[0, 0, :5].tolist() == [0, 200880, 401760, 602640, 803520]
    assert output_indices[0, 0, :5].tolist() == [0, 1, 108, 109, 200880]
    assert not torch.equal(input_indices, output_indices)

    video = _video_latents()
    bthwc = video.permute(0, 2, 3, 4, 1)
    reference_input = (
        bthwc.reshape(1, 31, 1, 30, 2, 54, 2, 16)
        .permute(0, 1, 3, 5, 2, 4, 6, 7)
        .flatten(4, 7)
        .flatten(1, 3)
    )
    assert torch.equal(input_indices, reference_input)

    reference_output = (
        video.reshape(1, 16, 31, 1, 30, 2, 54, 2)
        .permute(0, 2, 4, 6, 1, 3, 5, 7)
        .reshape(1, VIDEO_PATCH_TOKENS, VIDEO_PATCH_DIM)
    )
    assert torch.equal(output_indices, reference_output)
    assert torch.equal(video.reshape(-1)[input_indices], spec.patchify_input(video))
    assert torch.equal(video.reshape(-1)[output_indices], spec.patchify_output(video))


def test_swapped_video_patch_orders_fail_index_fixture():
    spec = KANDINSKY_LITE_VIDEO_SPEC
    input_indices = spec.input_patchify_indices(VIDEO_LATENT_SHAPE)
    output_indices = spec.output_unpatchify_indices(VIDEO_LATENT_SHAPE)
    assert int(input_indices[0, 0, 1]) == 200880
    assert int(output_indices[0, 0, 1]) == 1
    assert int(input_indices[0, 0, 1]) != int(output_indices[0, 0, 1])

    video = _video_latents()
    assert not torch.equal(spec.patchify_input(video), spec.patchify_output(video))


def test_video_swapped_time_width_axes_fail_index_fixture_even_if_reversible():
    spec = KANDINSKY_LITE_VIDEO_SPEC
    canonical = spec.input_patchify_indices(VIDEO_LATENT_SHAPE)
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
    spec = KANDINSKY_LITE_AUDIO_SPEC
    audio = _audio_latents()
    channel_last = spec.to_channel_last(audio)
    assert channel_last.shape == (AUDIO_SHAPE[0], AUDIO_LENGTH, AUDIO_CHANNELS)
    assert channel_last.is_contiguous()
    assert torch.equal(spec.to_channel_first(channel_last), audio)

    channel_last_bf16 = torch.randn(2, AUDIO_CHANNELS, 7, dtype=torch.bfloat16)
    converted = spec.to_channel_last(channel_last_bf16)
    assert converted.shape == (2, 7, AUDIO_CHANNELS)
    assert torch.equal(spec.to_channel_first(converted), channel_last_bf16)


def test_audio_integer_index_fixture_boundaries_and_swap_sensitivity():
    spec = KANDINSKY_LITE_AUDIO_SPEC
    indices = spec.channel_last_indices(AUDIO_SHAPE)
    assert indices.shape == (1, AUDIO_LENGTH, AUDIO_CHANNELS)
    assert indices.dtype == torch.int64
    audio = _audio_latents()
    assert int(indices[0, 0, 0]) == 0
    assert int(indices[0, 0, 1]) == AUDIO_LENGTH
    assert int(indices[0, 1, 0]) == 1
    assert int(indices[0, 0, -1]) == (AUDIO_CHANNELS - 1) * AUDIO_LENGTH
    assert int(indices[0, -1, -1]) == indices.numel() - 1
    assert torch.equal(audio.reshape(-1)[indices], spec.to_channel_last(audio))

    inverse = spec.channel_first_indices(KANDINSKY_LITE_AUDIO_CHANNEL_LAST_SHAPE)
    assert inverse.shape == AUDIO_SHAPE
    assert int(inverse[0, 1, 0]) == 1
    assert int(inverse[0, 0, 1]) == AUDIO_CHANNELS
    assert torch.equal(spec.to_channel_last(audio).reshape(-1)[inverse], audio)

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
        KANDINSKY_LITE_VIDEO_SPEC.validate_shape(shape)


def test_video_invalid_patch_size_and_inputs():
    spec = KANDINSKY_LITE_VIDEO_SPEC
    with pytest.raises(ValueError, match="patch_size"):
        VideoPatchSpec(channels=VIDEO_LATENT_CHANNELS, patch_size=(1, 2))
    with pytest.raises(ValueError, match="patch_size"):
        VideoPatchSpec(channels=VIDEO_LATENT_CHANNELS, patch_size=(1, 0, 2))
    with pytest.raises(TypeError, match="torch.Tensor"):
        spec.patchify_input([[1.0]])
    with pytest.raises(TypeError, match="torch.Tensor"):
        spec.patchify_output([[1.0]])
    with pytest.raises(TypeError, match="torch.Tensor"):
        spec.unpatchify_input([[1.0]], VIDEO_LATENT_SHAPE)
    with pytest.raises(ValueError, match="packed video tokens"):
        spec.unpatchify_input(torch.zeros(1, 999, 64), VIDEO_LATENT_SHAPE)
    with pytest.raises(ValueError, match="packed video tokens"):
        spec.unpatchify_output(torch.zeros(1, 999, 64), VIDEO_LATENT_SHAPE)
    with pytest.raises(ValueError, match="packed video batch"):
        spec.unpatchify_input(
            torch.zeros(2, VIDEO_PATCH_TOKENS, VIDEO_PATCH_DIM),
            VIDEO_LATENT_SHAPE,
        )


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
        KANDINSKY_LITE_AUDIO_SPEC.validate_channel_first_shape(shape)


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
        KANDINSKY_LITE_AUDIO_SPEC.validate_channel_last_shape(shape)


def test_audio_conversion_rejects_invalid_tensor_inputs():
    spec = KANDINSKY_LITE_AUDIO_SPEC
    with pytest.raises(TypeError, match="torch.Tensor"):
        spec.to_channel_last([[1.0]])
    with pytest.raises(ValueError, match="audio channels"):
        spec.to_channel_last(torch.zeros(1, AUDIO_CHANNELS - 1, AUDIO_LENGTH))
    with pytest.raises(ValueError, match="audio channels"):
        spec.to_channel_first(torch.zeros(1, AUDIO_LENGTH, AUDIO_CHANNELS + 1))


def test_custom_layout_specs_support_other_models():
    video_spec = VideoPatchSpec(channels=8, patch_size=(2, 1, 2))
    video = torch.arange(2 * 8 * 4 * 3 * 6, dtype=torch.float32).reshape(2, 8, 4, 3, 6)
    for patchify, unpatchify in (
        (video_spec.patchify_input, video_spec.unpatchify_input),
        (video_spec.patchify_output, video_spec.unpatchify_output),
    ):
        tokens = patchify(video)
        assert tokens.shape == (2, 2 * 3 * 3, 8 * 2 * 1 * 2)
        assert torch.equal(unpatchify(tokens, video.shape), video)

    visual_spec = KANDINSKY_LITE_VISUAL_INPUT_SPEC
    assert visual_spec.channels == 33
    assert visual_spec.patch_dim == 33 * 4
    visual_input = torch.arange(2 * 33 * 2 * 4 * 6, dtype=torch.float32).reshape(2, 33, 2, 4, 6)
    visual_tokens = visual_spec.patchify_input(visual_input)
    assert visual_tokens.shape == (2, 12, 132)
    assert torch.equal(
        visual_spec.unpatchify_input(visual_tokens, visual_input.shape), visual_input
    )

    audio_spec = AudioLayoutSpec(channels=7, sample_rate=16000, hop_size=320)
    audio = torch.arange(2 * 7 * 11, dtype=torch.float32).reshape(2, 7, 11)
    converted = audio_spec.to_channel_last(audio)
    assert converted.shape == (2, 11, 7)
    assert torch.equal(audio_spec.to_channel_first(converted), audio)
    assert audio_spec.channel_last_indices(audio.shape).shape == (2, 11, 7)


def test_layout_spec_validation():
    with pytest.raises(ValueError, match="channels"):
        VideoPatchSpec(channels=0, patch_size=(1, 2, 2))
    with pytest.raises(ValueError, match="channels"):
        AudioLayoutSpec(channels=0)
    with pytest.raises(ValueError, match="sample_rate"):
        AudioLayoutSpec(channels=40, sample_rate=0)
    with pytest.raises(ValueError, match="hop_size"):
        AudioLayoutSpec(channels=40, hop_size=0)
