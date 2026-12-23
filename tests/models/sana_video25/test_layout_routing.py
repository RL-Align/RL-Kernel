# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU layout, rotary inputs and layer routing for RFC #1177 row 05."""

import cmath
from dataclasses import FrozenInstanceError, replace
from itertools import product
from unittest.mock import Mock

import pytest
import torch

from rl_engine.models.sana_video25.layout_routing import (
    LayerRouteEntry,
    RopeGridSpec,
    VideoGridSpec,
    build_attention_routing_table,
    build_rope_frequencies,
    build_video_positions,
    get_softmax_layer_indices,
    pack_video_tokens_thw,
    unpack_video_tokens_thw,
)

# Independent release expectations from NVlabs/Sana@21146e6, not production constants.
SOFTMAX_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
AXES = {128: (44, 42, 42), 256: (88, 84, 84)}
SMALL = (2, 3, 5, 7, 11)


def test_released_video_grid():
    grid = VideoGridSpec.released_768p_5s()
    assert grid.shape == (1, 128, 16, 24, 42)
    assert grid.thw == (16, 24, 42)
    assert grid.num_tokens == 16128
    assert grid.patch_size == (1, 1, 1)
    assert VideoGridSpec.from_shape(torch.Size(grid.shape)) == grid
    with pytest.raises(FrozenInstanceError):
        grid.frames = 1


@pytest.mark.parametrize(
    "shape, count", [(SMALL, 385), ((1, 1, 1, 1, 1), 1), ((1, 2, 1, 1, 1024), 1024)]
)
def test_grid_from_shape(shape, count):
    grid = VideoGridSpec.from_shape(shape)
    assert grid.shape == shape
    assert grid.thw == shape[2:]
    assert grid.num_tokens == count


@pytest.mark.parametrize(
    "shape, message",
    [
        ((1, 2, 3, 4), "rank-5"),
        ((1, 2, 3, 4, 5, 6), "rank-5"),
        ((0, 2, 3, 4, 5), "B must"),
        ((1, 0, 3, 4, 5), "C must"),
        ((1, 2, -1, 4, 5), "T must"),
        ((1, 2, 3, 0, 5), "H must"),
        ((1, 2, 3, 4, 0), "W must"),
        ((True, 2, 3, 4, 5), "B must"),
        ((1, 2, 3.5, 4, 5), "T must"),
        ((1, 2, 1025, 1, 1), "RoPE limit"),
        ((1, 2, 1, 1025, 1), "RoPE limit"),
        ((1, 2, 1, 1, 1025), "RoPE limit"),
    ],
)
def test_invalid_grid_before_dispatch(shape, message):
    dispatch = Mock()
    with pytest.raises(ValueError, match=message):
        dispatch(VideoGridSpec.from_shape(shape))
    dispatch.assert_not_called()


@pytest.mark.parametrize("patch", [(2, 2, 2), (1, 2, 2), (1, 1), (1, 0, 1), (True, 1, 1)])
def test_invalid_patch_size(patch):
    with pytest.raises(ValueError, match="patch_size"):
        VideoGridSpec(1, 128, 16, 24, 42, patch_size=patch)


@pytest.mark.parametrize("dtype", [torch.int64, torch.float32, torch.bfloat16])
def test_released_grid_roundtrip(dtype):
    grid = VideoGridSpec.released_768p_5s()
    x = torch.arange(128 * 16128).reshape(grid.shape).to(dtype)
    if dtype.is_floating_point:
        x[0, 0, 0, 0, 0] = -0.0
    tokens = pack_video_tokens_thw(x, grid)
    assert tokens.shape == (1, 16128, 128)
    assert tokens.dtype == x.dtype and tokens.device == x.device
    restored = unpack_video_tokens_thw(tokens, grid)
    assert restored.shape == x.shape
    assert restored.dtype == x.dtype and restored.device == x.device
    assert torch.equal(restored.contiguous().view(torch.uint8), x.view(torch.uint8))


def _sentinel():
    b, c, t, h, w = torch.meshgrid(*(torch.arange(d) for d in SMALL), indexing="ij")
    return (((b * 3 + c) * 5 + t) * 7 + h) * 11 + w


def _reference_pack(x):
    batch, channels, frames, height, width = x.shape
    result = x.new_empty((batch, frames * height * width, channels))
    for t, h, w in product(range(frames), range(height), range(width)):
        result[:, (t * height + h) * width + w, :] = x[:, :, t, h, w]
    return result


def _check_tokens(actual, expected):
    assert actual.shape == expected.shape
    if not torch.equal(actual, expected):
        b, n, c = (actual != expected).nonzero()[0].tolist()
        thw = (n // 77, n // 11 % 7, n % 11)
        raise AssertionError(f"first mismatch at b={b}, n={n}, c={c}, expected THW={thw}")


@pytest.mark.parametrize("strided", [False, True])
def test_pack_mixed_radix_sentinel(strided):
    x = _sentinel()
    if strided:
        x = x.transpose(3, 4).contiguous().transpose(3, 4)
        assert not x.is_contiguous()
    tokens = pack_video_tokens_thw(x, VideoGridSpec.from_shape(SMALL))
    _check_tokens(tokens, _reference_pack(x))


@pytest.mark.parametrize("axes", [(2, 3), (3, 4), (2, 4), (1, 2), None])
def test_sentinel_detects_same_shape_corruption(axes):
    x = _sentinel()
    grid = VideoGridSpec.from_shape(SMALL)
    if axes is None:
        bad = pack_video_tokens_thw(x, grid).roll(1, dims=1)
    else:
        bad = pack_video_tokens_thw(x.transpose(*axes).reshape(SMALL), grid)
    expected = _reference_pack(x)
    with pytest.raises(AssertionError, match="first mismatch"):
        _check_tokens(bad, expected)


def test_unpack_independent_strided_tokens():
    grid = VideoGridSpec.from_shape(SMALL)
    tokens = torch.arange(2 * 385 * 6).reshape(2, 385, 6)[:, :, ::2]
    assert not tokens.is_contiguous()
    video = unpack_video_tokens_thw(tokens, grid)
    assert video.shape == SMALL
    for n in range(385):
        assert torch.equal(video[:, :, n // 77, n // 11 % 7, n % 11], tokens[:, n, :])


@pytest.mark.parametrize("shape", [(1, 385, 3), (2, 384, 3), (2, 385, 4), (2, 1155)])
def test_bad_token_shape(shape):
    with pytest.raises(ValueError, match="expected BNC"):
        unpack_video_tokens_thw(torch.empty(shape), VideoGridSpec.from_shape(SMALL))


def test_bad_video_shape_same_token_count():
    with pytest.raises(ValueError, match="expected BCTHW"):
        pack_video_tokens_thw(torch.empty(2, 3, 5, 11, 7), VideoGridSpec.from_shape(SMALL))


@pytest.mark.parametrize("thw", [(1, 1, 1), (2, 2, 3), (16, 24, 42)])
def test_video_positions(thw):
    t, h, w = thw
    positions = build_video_positions(VideoGridSpec(1, 128, *thw))
    n = torch.arange(t * h * w)
    expected = torch.stack((n // (h * w), n // w % h, n % w), dim=1)
    assert positions.dtype == torch.int64
    assert torch.equal(positions, expected)


@pytest.mark.parametrize("dim", [64, 128.0, True])
def test_invalid_rope_dimension(dim):
    with pytest.raises(ValueError, match="head_dim"):
        RopeGridSpec(dim)


def _reference_frequencies(thw, dims):
    # Scalar oracle independent of the production outer product and broadcast.
    rows = []
    for coord in product(*(range(d) for d in thw)):
        rows.append(
            [
                cmath.exp(1j * pos / 10000 ** (2 * j / dim))
                for pos, dim in zip(coord, dims, strict=True)
                for j in range(dim // 2)
            ]
        )
    return torch.tensor(rows, dtype=torch.complex128)


@pytest.mark.parametrize("dim", [128, 256])
def test_rope_against_scalar_reference(dim):
    spec = RopeGridSpec(dim)
    assert spec.thw_dims == AXES[dim]
    grid = VideoGridSpec(2, 3, 2, 3, 5)
    freqs = build_rope_frequencies(grid, spec)
    assert freqs.shape == (1, 1, 30, dim // 2)
    expected = _reference_frequencies((2, 3, 5), AXES[dim])
    torch.testing.assert_close(freqs[0, 0], expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("dim", [128, 256])
def test_released_rope_axis_independence(dim):
    freqs = build_rope_frequencies(VideoGridSpec.released_768p_5s(), RopeGridSpec(dim))
    assert freqs.shape == (1, 1, 16128, dim // 2)
    assert freqs.dtype == torch.complex128 and freqs.device.type == "cpu"
    parts = freqs[0, 0].split([d // 2 for d in AXES[dim]], dim=-1)
    for axis, offset in enumerate((1008, 42, 1)):
        for i, part in enumerate(parts):
            assert torch.equal(part[0], part[offset]) == (i != axis)


def test_released_attention_routing():
    assert get_softmax_layer_indices() == SOFTMAX_LAYERS
    routes = build_attention_routing_table()
    assert len(routes) == 40
    for i, route in enumerate(routes):
        kind, dim = ("softmax", 256) if i in SOFTMAX_LAYERS else ("linear", 128)
        assert route.layer_idx == i
        assert route.attention_type == kind
        assert route.rope_kind == f"rope_{kind}"
        assert route.rope_spec.head_dim == dim
        assert route.rope_spec.thw_dims == AXES[dim]
    with pytest.raises(FrozenInstanceError):
        routes[0].attention_type = "softmax"


@pytest.mark.parametrize("idx", [-1, 40, True, 1.5])
def test_invalid_layer_index(idx):
    with pytest.raises(ValueError, match="layer index"):
        LayerRouteEntry(idx, "linear")


def test_invalid_attention_type():
    with pytest.raises(ValueError, match="attention type"):
        LayerRouteEntry(0, "unknown")


@pytest.mark.parametrize("idx, kind, dim", [(3, "linear", 128), (4, "softmax", 256)])
def test_a04_single_layer_routing_perturbation(idx, kind, dim):
    """Row 05 checks the route. Attention output divergence needs rows 10 and 11."""
    baseline = build_attention_routing_table()
    changed = list(baseline)
    changed[idx] = replace(changed[idx], attention_type=kind)
    assert [i for i in range(40) if baseline[i] != changed[i]] == [idx]
    assert changed[idx].rope_kind == f"rope_{kind}"
    assert changed[idx].rope_spec.head_dim == dim
    assert baseline[idx].rope_spec != changed[idx].rope_spec
    assert baseline == build_attention_routing_table()
