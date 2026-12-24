# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the LTX-2.5 audio-video latent layout (RFC #1208 row 03).

A round trip cannot prove an order: every wrong packing below passes its own. The proof is an
oracle that lists coordinates and adds up exact fractions; set ``LTX2_REF``, as for row 05's
tests, to also compare with the pinned code. Without a GPU, the CUDA cases skip.
"""

from __future__ import annotations

import functools
import itertools
from fractions import Fraction

import numpy as np
import pytest
import torch

from rl_engine.models.ltx.layout import (
    LayoutError,
    audio_positions,
    pack_audio,
    pack_video,
    unpack_audio,
    unpack_video,
    video_positions,
)
from tests.models.ltx.test_guidance_branch_plan import ltx_ref  # noqa: F401

CPU = torch.device("cpu")
# Unpacked [B, C, F, H, W] and [B, C, T, mel]. The released grid has 16 frames and 16 rows, so
# swapping those keeps every shape; the reduced grid has three different sizes.
GRIDS = {
    "released": ((2, 128, 16, 16, 24), (2, 8, 126, 16)),
    "reduced": ((2, 128, 7, 8, 12), (2, 8, 51, 16)),
}
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
on_both_grids = pytest.mark.parametrize("grid", GRIDS)

# Oracle. It is independent of the module and of the pinned code because it has no reshape,
# permute, stride or offset formula, clamp or torch arithmetic: rows come from listing coordinates
# and reading the latent at each one, times from walking along the clip and dividing exactly.


def _oracle_video_rows(latent):
    cells = list(itertools.product(*map(range, latent.shape[2:])))
    rows = [[sample[:, f, h, w] for f, h, w in cells] for sample in latent.numpy()]
    return torch.from_numpy(np.array(rows))


def _oracle_audio_rows(latent):
    _, channels, frames, mels = latent.shape
    features = list(itertools.product(range(channels), range(mels)))
    rows = [
        [[sample[c, t, m] for c, m in features] for t in range(frames)] for sample in latent.numpy()
    ]
    return torch.from_numpy(np.array(rows))


@functools.lru_cache(maxsize=None)
def _fp32(exact):
    """Round a fraction once. Going through FP64 alone would round twice."""
    near = np.float32(float(exact))
    around = (near, np.nextafter(near, np.float32("-inf")), np.nextafter(near, np.float32("inf")))
    return min(around, key=lambda value: abs(Fraction(float(value)) - exact))


def _spans(first, later, count, per_unit=1):
    """The [start, end) of ``count`` steps laid end to end, in units of ``per_unit`` steps."""
    edges = list(itertools.accumulate([0, first] + [later] * (count - 1)))
    return [[_fp32(Fraction(edge, per_unit)) for edge in span] for span in zip(edges, edges[1:])]


def _oracle_video_positions(shape, fps):
    batch, _, frames, height, width = shape
    # The causal encoder gives the first latent frame one pixel frame and every later one eight.
    axes = _spans(1, 8, frames, fps), _spans(32, 32, height), _spans(32, 32, width)
    cells = list(itertools.product(*axes))
    return torch.from_numpy(np.array([[[cell[a] for cell in cells] for a in range(3)]] * batch))


def _oracle_audio_positions(shape):
    # One mel frame, then four each; a mel frame is 160 samples at 16 kHz, so 100 per second.
    return torch.from_numpy(np.array([[_spans(1, 4, shape[2], 100)]] * shape[0]))


def _numbered(shape):
    """A latent whose values are all different."""
    return torch.from_numpy(np.arange(np.prod(shape), dtype=np.int64).reshape(shape))


def _masks(shape):
    """FP32 one-channel mask of three samples: two different patterns, then no active token."""
    sizes = shape[2:] if len(shape) == 5 else (shape[2], 1)
    index = _numbered((1, 1, *sizes))
    return torch.cat([(index * 7919 + salt) % 17 / 16 for salt in (0, 9)] + [index * 0.0])


def _bits(tensor):
    integer = {2: torch.int16, 4: torch.int32, 8: torch.int64}[tensor.itemsize]
    return tensor.contiguous().view(integer)


def _first_difference(actual, expected):
    """The first index whose bits differ, or None. Dtype, shape and device must always agree."""
    assert (actual.dtype, actual.shape) == (expected.dtype, expected.shape)
    assert actual.device == expected.device
    different = (_bits(actual) != _bits(expected)).nonzero()
    return tuple(different[0].tolist()) if len(different) else None


def _max_ulp(actual, expected):
    assert (actual.dtype, actual.shape) == (expected.dtype, expected.shape)
    # In int32 the difference between x and -x overflows and would count as below 1.
    return (_bits(actual.cpu()).long() - _bits(expected).long()).abs().max()


# Wrong layouts, to show that the oracle can fail. They never touch the module.


def _pack_in_order(latent, order):
    """Pack with the axes of ``order`` from slowest to fastest, and undo exactly that."""
    axes = [2 + "fhw".index(axis) for axis in order]
    tokens = latent.permute(0, *axes, 1).flatten(1, 3)
    grid = tokens.unflatten(1, [latent.shape[axis] for axis in axes])
    return tokens, grid.permute(0, 4, *(1 + order.index(axis) for axis in "fhw"))


def _formula_positions(sizes, batch, scale, offset, rate, axes):
    index = np.indices(sizes).reshape(len(sizes), -1)
    bounds = np.stack([index, index + 1], axis=-1) * np.reshape(scale, (-1, 1, 1))
    bounds[0] = np.maximum(bounds[0] - offset, 0)
    bounds = bounds[list(axes)].astype(np.float32)
    bounds[0] /= np.float32(rate)
    return torch.from_numpy(np.stack([bounds] * batch))


VIDEO_RULE = {"scale": (8, 32, 32), "offset": 7, "rate": 24, "axes": (0, 1, 2)}
AUDIO_RULE = {"scale": 4, "offset": 3, "rate": 100, "axes": (0,)}
# Each change makes one mistake. The index is (batch, axis, token, start or end).
POSITION_CONTROLS = {
    "video-height-width-swapped": ("video", {"axes": (0, 2, 1)}, (0, 1, 1, 0)),
    "video-no-causal-offset": ("video", {"offset": 0}, (0, 0, 0, 1)),
    "video-frames-not-seconds": ("video", {"rate": 1}, (0, 0, 0, 1)),
    "video-latent-indices": ("video", {"scale": 1, "offset": 0, "rate": 1}, (0, 0, 0, 1)),
    "audio-no-causal-offset": ("audio", {"offset": 0}, (0, 0, 0, 1)),
    "audio-one-token-late": ("audio", {"offset": -1}, (0, 0, 0, 0)),
    "audio-frames-not-seconds": ("audio", {"rate": 1}, (0, 0, 0, 1)),
    "audio-latent-indices": ("audio", {"scale": 1, "offset": 0, "rate": 1}, (0, 0, 0, 1)),
}


@on_both_grids
@pytest.mark.parametrize("order", ["fwh", "hfw", "hwf", "wfh", "whf"])
def test_oracle_rejects_other_video_orders(grid, order):
    latent = _numbered(GRIDS[grid][0])
    expected = _oracle_video_rows(latent)
    assert _first_difference(_pack_in_order(latent, "fhw")[0], expected) is None
    tokens, restored = _pack_in_order(latent, order)
    assert torch.equal(restored, latent)
    # Width still changes fastest in "hfw", so that one first differs where the first row ends.
    token = latent.shape[4] if order == "hfw" else 1
    assert _first_difference(tokens, expected) == (0, token, 0)


@on_both_grids
def test_oracle_rejects_mel_before_channel(grid):
    latent = _numbered(GRIDS[grid][1])
    tokens = latent.permute(0, 2, 3, 1).flatten(2)
    assert torch.equal(tokens.unflatten(2, (16, 8)).permute(0, 3, 1, 2), latent)
    assert _first_difference(tokens, _oracle_audio_rows(latent)) == (0, 0, 1)


@on_both_grids
@pytest.mark.parametrize("control", POSITION_CONTROLS)
def test_oracle_rejects_wrong_positions(grid, control):
    stream, change, first = POSITION_CONTROLS[control]
    video, audio = GRIDS[grid]
    if stream == "video":
        sizes, rule, expected = video[2:], VIDEO_RULE, _oracle_video_positions(video, 24)
    else:
        sizes, rule, expected = audio[2:3], AUDIO_RULE, _oracle_audio_positions(audio)
    assert _first_difference(_formula_positions(sizes, 2, **rule), expected) is None
    wrong = _formula_positions(sizes, 2, **{**rule, **change})
    assert _first_difference(wrong, expected) == first


@on_both_grids
def test_oracle_rejects_wrong_masks(grid):
    video, audio = map(_masks, GRIDS[grid])
    swapped, _ = _pack_in_order(video, "fwh")
    assert _first_difference(swapped, _oracle_video_rows(video)) == (0, 1, 0)
    for mask, rows in ((video, _oracle_video_rows), (audio, _oracle_audio_rows)):
        one_pattern_for_all = rows(mask[:1].expand_as(mask))
        assert _first_difference(one_pattern_for_all, rows(mask)) == (1, 0, 0)


@on_both_grids
@pytest.mark.parametrize("make", [_numbered, _masks], ids=["latents", "masks"])
def test_packing_matches_index_oracle_and_inverts(grid, make):
    for shape, pack, unpack, oracle_rows in (
        (GRIDS[grid][0], pack_video, unpack_video, _oracle_video_rows),
        (GRIDS[grid][1], pack_audio, unpack_audio, _oracle_audio_rows),
    ):
        unpacked = make(shape)
        tokens = pack(unpacked)
        assert _first_difference(tokens, oracle_rows(unpacked)) is None
        assert _first_difference(unpack(tokens, unpacked.shape), unpacked) is None


def test_packing_keeps_the_gradient():
    for shape, pack, unpack in (
        (VIDEO, pack_video, unpack_video),
        (AUDIO, pack_audio, unpack_audio),
    ):
        latent = torch.zeros(shape, requires_grad=True)
        weight = _numbered(shape).float()
        (unpack(pack(latent), shape) * weight).sum().backward()
        assert torch.equal(latent.grad, weight)


def test_row_order_of_released_grid_literals():
    video, audio = map(_numbered, GRIDS["released"])
    cells = {0: (0, 0, 0), 1: (0, 0, 1), 24: (0, 1, 0), 384: (1, 0, 0), 6143: (15, 15, 23)}
    for token, (f, h, w) in cells.items():
        assert torch.equal(pack_video(video)[:, token], video[:, :, f, h, w]), f"token {token}"
    # Feature 16 is the first mel bin of channel 1.
    for feature, (c, m) in {0: (0, 0), 1: (0, 1), 16: (1, 0), 127: (7, 15)}.items():
        assert torch.equal(pack_audio(audio)[:, :, feature], audio[:, c, :, m]), feature


@on_both_grids
@pytest.mark.parametrize("fps", [24.0, 30, 1000])
def test_cpu_positions_match_fraction_oracle(grid, fps):
    video, audio = GRIDS[grid]
    actual = video_positions(video, fps, device=CPU)
    assert _first_difference(actual, _oracle_video_positions(video, int(fps))) is None
    actual = audio_positions(audio, device=CPU)
    assert _first_difference(actual, _oracle_audio_positions(audio)) is None


@on_both_grids
@pytest.mark.parametrize("fps", [24000 / 1001, 29.97])
def test_fractional_frame_rate(grid, fps):
    """The reference divides in FP32 by the rounded rate, so the last bit may differ."""
    video, _ = GRIDS[grid]
    expected = _oracle_video_positions(video, Fraction(fps))
    assert _max_ulp(video_positions(video, fps, device=CPU), expected) <= 1


def test_released_position_literals():
    video, audio = GRIDS["released"]
    for positions in (_oracle_video_positions(video, 24), video_positions(video, 24.0, device=CPU)):
        for token, bounds in {
            0: [[0, 1 / 24], [0, 32], [0, 32]],  # pixel frames 0 to 1
            1: [[0, 1 / 24], [0, 32], [32, 64]],
            24: [[0, 1 / 24], [32, 64], [0, 32]],
            384: [[1 / 24, 9 / 24], [0, 32], [0, 32]],  # eight pixel frames, as all later ones
            6143: [[113 / 24, 121 / 24], [480, 512], [736, 768]],
        }.items():
            assert torch.equal(positions[:, :, token], torch.tensor([bounds] * 2)), token
    for positions in (_oracle_audio_positions(audio), audio_positions(audio, device=CPU)):
        for token, bounds in {0: [0, 0.01], 1: [0.01, 0.05], 125: [4.97, 5.01]}.items():
            assert torch.equal(positions[:, :, token], torch.tensor([[bounds]] * 2)), token


@needs_cuda
@on_both_grids
def test_cuda_positions_are_within_one_ulp_of_oracle(grid):
    """CUDA divides by a scalar through its reciprocal, so its last bit may differ from the CPU."""
    video, audio = GRIDS[grid]
    device = torch.device("cuda", 0)
    for actual, expected in (
        (video_positions(video, 24.0, device=device), _oracle_video_positions(video, 24)),
        (audio_positions(audio, device=device), _oracle_audio_positions(audio)),
    ):
        assert actual.device == device
        assert _max_ulp(actual, expected) <= 1


VIDEO, AUDIO = GRIDS["reduced"]
REJECTED = {
    "video-rank": lambda: pack_video(torch.zeros(VIDEO[1:])),
    "video-empty": lambda: pack_video(torch.zeros(2, 128, 0, 8, 12)),
    # Without a channel check, both pack to a plausible [2, 49152, 16].
    "video-frames-first": lambda: pack_video(torch.zeros(2, 16, 128, 16, 24)),
    "video-channels-last": lambda: pack_video(torch.zeros(2, 16, 16, 24, 128)),
    "video-mask-frames-first": lambda: pack_video(torch.zeros(2, 7, 1, 8, 12)),
    "audio-rank": lambda: pack_audio(torch.zeros(AUDIO[1:])),
    "audio-swapped": lambda: pack_audio(torch.zeros(2, 16, 51, 8)),
    # 672 and 51 tokens fit; one more would be padding.
    "video-padded": lambda: unpack_video(torch.zeros(2, 673, 128), VIDEO),
    "video-short": lambda: unpack_video(torch.zeros(2, 671, 128), VIDEO),
    "video-token-width": lambda: unpack_video(torch.zeros(2, 672, 127), VIDEO),
    "video-token-batch": lambda: unpack_video(torch.zeros(1, 672, 128), VIDEO),
    "video-unpack-channels": lambda: unpack_video(torch.zeros(2, 672, 16), (2, 16, 7, 8, 12)),
    "audio-padded": lambda: unpack_audio(torch.zeros(2, 52, 128), AUDIO),
    "unpack-swapped": lambda: unpack_audio(torch.zeros(2, 51, 128), (2, 16, 51, 8)),
    "video-positions-rank": lambda: video_positions(VIDEO[1:], 24.0, device=CPU),
    "video-positions-frames-first": lambda: video_positions((2, 7, 128, 8, 12), 24.0, device=CPU),
    "video-positions-no-device": lambda: video_positions(VIDEO, 24.0, device=None),
    "audio-positions-no-device": lambda: audio_positions(AUDIO, device=None),
    "audio-positions-empty": lambda: audio_positions((2, 8, 0, 16), device=CPU),
    "fps-zero": lambda: video_positions(VIDEO, 0.0, device=CPU),
    "fps-negative": lambda: video_positions(VIDEO, -24.0, device=CPU),
    "fps-bool": lambda: video_positions(VIDEO, True, device=CPU),
    "fps-frame-duration": lambda: video_positions(VIDEO, 1 / 24, device=CPU),
    "fps-above-range": lambda: video_positions(VIDEO, 1001, device=CPU),
    # In FP32 this would make every time zero.
    "fps-too-large": lambda: video_positions(VIDEO, 1e39, device=CPU),
    "fps-infinite": lambda: video_positions(VIDEO, float("inf"), device=CPU),
    "fps-nan": lambda: video_positions(VIDEO, float("nan"), device=CPU),
    # A tensor can give other bits, through its device or its dtype.
    "fps-tensor": lambda: video_positions(VIDEO, torch.tensor(24.0), device=CPU),
}


@pytest.mark.parametrize("case", REJECTED)
def test_unsupported_input_is_rejected(case):
    with pytest.raises(LayoutError):
        REJECTED[case]()


@on_both_grids
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=needs_cuda)])
def test_live_reference_layout(ltx_ref, grid, device):  # noqa: F811
    from ltx_core.components.patchifiers import AudioPatchifier, VideoLatentPatchifier
    from ltx_core.tools import AudioLatentTools, VideoLatentTools
    from ltx_core.types import AudioLatentShape, VideoLatentShape

    device = torch.device(device)
    video_shape, audio_shape = GRIDS[grid]
    video_tools = VideoLatentTools(VideoLatentPatchifier(1), VideoLatentShape(*video_shape), 24.0)
    audio_tools = AudioLatentTools(AudioPatchifier(1), AudioLatentShape(*audio_shape))
    video, audio = ((_numbered(s) % 4093 / 1024).bfloat16().to(device) for s in GRIDS[grid])
    video_state = video_tools.create_initial_state(device, torch.bfloat16, video)
    audio_state = audio_tools.create_initial_state(device, torch.bfloat16, audio)
    video_mask, audio_mask = (_masks(s).to(device) for s in GRIDS[grid])
    first_frame = torch.zeros(2, 1, *video_shape[2:], device=device)
    first_frame[:, :, 0] = 1

    video_spans = video_positions(video_shape, 24.0, device=device)
    for name, actual, expected in (
        ("video tokens", pack_video(video), video_state.latent),
        ("audio tokens", pack_audio(audio), audio_state.latent),
        ("video mask", pack_video(video_mask), video_tools.patchifier.patchify(video_mask)),
        ("audio mask", pack_audio(audio_mask), audio_tools.patchifier.patchify(audio_mask)),
        ("first-frame marker", pack_video(first_frame), video_state.keyframes_mask),
        ("video positions", video_spans, video_state.positions),
        ("audio positions", audio_positions(audio_shape, device=device), audio_state.positions),
    ):
        assert _first_difference(actual, expected) is None, name
    for fps in (24000 / 1001, 29.97):
        tools = VideoLatentTools(VideoLatentPatchifier(1), VideoLatentShape(*video_shape), fps)
        expected = tools.create_initial_state(device, torch.bfloat16, video).positions
        assert _first_difference(video_positions(video_shape, fps, device=device), expected) is None
    if device == CPU:
        # The oracle itself is right about the pinned code.
        expected = _oracle_video_positions(video_shape, 24)
        assert _first_difference(video_state.positions, expected) is None
        expected = _oracle_audio_positions(audio_shape)
        assert _first_difference(audio_state.positions, expected) is None
