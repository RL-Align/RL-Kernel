# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Kandinsky video/audio rotary position embeddings (RFC #1209 row 13)."""

from __future__ import annotations

import math

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.kandinsky.av_rope import (
    DEFAULT_MAX_PERIOD,
    KANDINSKY_LITE_AXES_DIMS,
    KANDINSKY_LITE_VIDEO_SCALE_FACTOR,
    KandinskyAVRoPE,
    KandinskyRoPE1D,
    KandinskyRoPE3D,
    RoPEError,
    apply_cross_attention_rope,
    apply_rotary,
    get_freqs,
)
from rl_engine.models.kandinsky.profiles import AUDIO_FREQS_SCALING

_CONTRACT = load_contract()


def _ws1_tol(judgment: str, op_class: str, dtype: torch.dtype) -> dict[str, float]:
    spec = resolve_tolerance(_CONTRACT, judgment=judgment, op_class=op_class, dtype=dtype)
    return {"atol": spec.atol, "rtol": spec.rtol}


ELEMENTWISE_TOL = _ws1_tol("forward_accuracy", "elementwise", torch.float32)
ELEMENTWISE_GRAD_TOL = _ws1_tol("gradient_accuracy", "elementwise", torch.float32)


def _reference_freqs(
    dim: int,
    *,
    max_period: float = DEFAULT_MAX_PERIOD,
    scaling: float = 1.0,
) -> torch.Tensor:
    half = dim // 2
    return (
        torch.exp(
            -math.log(max_period)
            * torch.arange(half, dtype=torch.float64)
            / torch.tensor(half, dtype=torch.float64)
        )
        * scaling
    )


def _reference_angles_1d(
    pos: torch.Tensor,
    dim: int,
    *,
    max_period: float = DEFAULT_MAX_PERIOD,
    scaling: float = 1.0,
) -> torch.Tensor:
    freqs = _reference_freqs(dim, max_period=max_period, scaling=scaling)
    return pos.to(torch.float64)[:, None] * freqs[None, :]


def _reference_angles_3d(
    pos: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    axes_dims: tuple[int, int, int],
    *,
    max_period: float = DEFAULT_MAX_PERIOD,
    scale_factor: tuple[float, float, float] = KANDINSKY_LITE_VIDEO_SCALE_FACTOR,
) -> torch.Tensor:
    num_frames, height, width = (int(p.shape[0]) for p in pos)
    axis_angles = [
        _reference_angles_1d(p, dim, max_period=max_period) / scale
        for p, dim, scale in zip(pos, axes_dims, scale_factor, strict=True)
    ]
    angles_t, angles_h, angles_w = axis_angles
    return torch.cat(
        [
            angles_t.view(num_frames, 1, 1, -1).expand(num_frames, height, width, -1),
            angles_h.view(1, height, 1, -1).expand(num_frames, height, width, -1),
            angles_w.view(1, 1, width, -1).expand(num_frames, height, width, -1),
        ],
        dim=-1,
    )


def _reference_rotate_half_pairs(
    x: torch.Tensor, angles: torch.Tensor, sequence_axis: int
) -> torch.Tensor:
    """Independent FP64 rotation using explicit cos/sin pair formulas."""
    assert x.dim() == 4
    assert angles.dim() == 2
    assert x.shape[sequence_axis] == angles.shape[0]
    if sequence_axis == 1:
        expanded = angles[None, :, None, :]
    elif sequence_axis == 2:
        expanded = angles[None, None, :, :]
    else:
        raise AssertionError(f"unsupported sequence axis {sequence_axis}")
    cos, sin = torch.cos(expanded), torch.sin(expanded)
    pairs = x.to(torch.float64).reshape(*x.shape[:-1], -1, 2)
    x0, x1 = pairs[..., 0], pairs[..., 1]
    out0 = cos * x0 - sin * x1
    out1 = sin * x0 + cos * x1
    return torch.stack([out0, out1], dim=-1).reshape(*x.shape)


def _assert_close(candidate: torch.Tensor, reference: torch.Tensor, tol: dict[str, float]) -> None:
    torch.testing.assert_close(
        candidate.detach().to(device="cpu", dtype=torch.float64),
        reference.detach().to(device="cpu", dtype=torch.float64),
        **tol,
    )


def _rms1_mismatch(candidate: torch.Tensor, reference: torch.Tensor, tol: dict[str, float]) -> bool:
    scale = reference.detach().to(device="cpu", dtype=torch.float64).square().mean().sqrt()
    assert scale > 0
    try:
        _assert_close(candidate / scale, reference / scale, tol)
    except AssertionError:
        return True
    return False


def test_rope_shapes_and_angle_tables_follow_fp64_reference():
    axes_dims = (8, 10, 14)
    head_dim = sum(axes_dims)
    video_pos = (
        torch.tensor([0, 1, 3, 0]),
        torch.tensor([0, 1]),
        torch.tensor([0, 2]),
    )
    audio_pos = torch.tensor([0, 1, 2, 5, 7])
    video = KandinskyRoPE3D(axes_dims, max_pos=(8, 4, 4))
    audio = KandinskyRoPE1D(head_dim, max_pos=16, freqs_scaling=AUDIO_FREQS_SCALING)

    video_angles = video.angles_for(video_pos, KANDINSKY_LITE_VIDEO_SCALE_FACTOR)
    expected_video_angles = _reference_angles_3d(
        video_pos,
        axes_dims,
        scale_factor=KANDINSKY_LITE_VIDEO_SCALE_FACTOR,
    )
    assert video_angles.shape == (4, 2, 2, head_dim // 2)
    _assert_close(video_angles, expected_video_angles, ELEMENTWISE_TOL)
    # The appended image tail reuses temporal position zero.
    assert torch.equal(video_angles[3], video_angles[0])

    audio_angles = audio.angles_for(audio_pos)
    expected_audio_angles = _reference_angles_1d(
        audio_pos,
        head_dim,
        scaling=AUDIO_FREQS_SCALING,
    )
    assert audio_angles.shape == (5, head_dim // 2)
    _assert_close(audio_angles, expected_audio_angles, ELEMENTWISE_TOL)

    video_table = video(video_pos, KANDINSKY_LITE_VIDEO_SCALE_FACTOR)
    audio_table = audio(audio_pos)
    assert video_table.shape == (4, 2, 2, 1, head_dim // 2, 2, 2)
    assert audio_table.shape == (5, 1, head_dim // 2, 2, 2)
    assert video_table.dtype == torch.float32
    assert audio_table.dtype == torch.float32
    assert video.angles_0.dtype == torch.float32
    assert audio.angles.dtype == torch.float32

    # Compare cos/sin with FP64 values computed from the same FP32 angles.
    expected_video_rope = (
        torch.stack(
            [
                torch.cos(video_angles.double()),
                -torch.sin(video_angles.double()),
                torch.sin(video_angles.double()),
                torch.cos(video_angles.double()),
            ],
            dim=-1,
        )
        .view(*video_angles.shape, 2, 2)
        .unsqueeze(-4)
    )
    expected_audio_rope = (
        torch.stack(
            [
                torch.cos(audio_angles.double()),
                -torch.sin(audio_angles.double()),
                torch.sin(audio_angles.double()),
                torch.cos(audio_angles.double()),
            ],
            dim=-1,
        )
        .view(*audio_angles.shape, 2, 2)
        .unsqueeze(-4)
    )
    _assert_close(video_table, expected_video_rope, ELEMENTWISE_TOL)
    _assert_close(audio_table, expected_audio_rope, ELEMENTWISE_TOL)


def test_height_width_axis_swap_is_visible_with_asymmetric_axes():
    torch.manual_seed(4)
    axes_dims = (8, 10, 14)
    swapped_axes_dims = (8, 14, 10)
    head_dim = sum(axes_dims)
    video_pos = (
        torch.tensor([0, 1]),
        torch.tensor([0, 2]),
        torch.tensor([0, 1, 3]),
    )
    correct = KandinskyRoPE3D(axes_dims, max_pos=(8, 4, 4))
    swapped = KandinskyRoPE3D(swapped_axes_dims, max_pos=(8, 4, 4))
    correct_table = correct(video_pos, KANDINSKY_LITE_VIDEO_SCALE_FACTOR)
    swapped_table = swapped(video_pos, KANDINSKY_LITE_VIDEO_SCALE_FACTOR)
    assert correct_table.shape == swapped_table.shape == (2, 2, 3, 1, head_dim // 2, 2, 2)
    assert not torch.allclose(correct_table, swapped_table)
    assert float((correct_table - swapped_table).abs().max()) > 1e-3

    video_q = torch.randn(2, 2 * 2 * 3, 2, head_dim)
    rotated = apply_rotary(video_q, correct_table.flatten(0, 2))
    wrong_rotated = apply_rotary(video_q, swapped_table.flatten(0, 2))
    assert _rms1_mismatch(wrong_rotated, rotated, ELEMENTWISE_TOL)


_DEVICES = [torch.device("cpu")]
if torch.cuda.is_available():
    _DEVICES.append(torch.device("cuda"))
_DEVICE_IDS = [f"{device.type}:{index}" for index, device in enumerate(_DEVICES)]


@pytest.mark.parametrize("device", _DEVICES, ids=_DEVICE_IDS)
def test_rotated_qk_and_input_gradients_match_fp32_reference(device):
    torch.manual_seed(0)
    axes_dims = (8, 10, 14)
    head_dim = sum(axes_dims)
    video_pos_cpu = (torch.tensor([0, 2, 0]), torch.tensor([1, 2]), torch.tensor([0, 3]))
    audio_pos_cpu = torch.tensor([0, 2, 4, 5])
    video_pos = tuple(pos.to(device) for pos in video_pos_cpu)
    audio_pos = audio_pos_cpu.to(device)
    rope = KandinskyAVRoPE(
        axes_dims,
        audio_axes_dims=axes_dims,
        audio_freqs_scaling=AUDIO_FREQS_SCALING,
        video_scale_factor=KANDINSKY_LITE_VIDEO_SCALE_FACTOR,
        max_pos_video=(8, 4, 4),
        max_pos_audio=16,
    ).to(device)

    batch, heads = 2, 2
    num_video_tokens = 3 * 2 * 2
    num_audio_tokens = int(audio_pos_cpu.numel())
    video_q = torch.randn(
        batch, num_video_tokens, heads, head_dim, device=device, requires_grad=True
    )
    audio_q = torch.randn(
        batch, num_audio_tokens, heads, head_dim, device=device, requires_grad=True
    )
    video_table = rope.video_table(video_pos)
    audio_table = rope.audio_table(audio_pos)
    assert video_table.shape == (num_video_tokens, 1, head_dim // 2, 2, 2)
    assert audio_table.shape == (num_audio_tokens, 1, head_dim // 2, 2, 2)
    assert video_table.device.type == device.type
    assert audio_table.device.type == device.type

    rotated_video = apply_rotary(video_q, video_table)
    rotated_audio = apply_rotary(audio_q, audio_table)
    grad_video = torch.randn_like(rotated_video)
    grad_audio = torch.randn_like(rotated_audio)
    (rotated_video * grad_video).sum().backward()
    (rotated_audio * grad_audio).sum().backward()

    ref_video_q = video_q.detach().to(device="cpu", dtype=torch.float64).requires_grad_(True)
    ref_audio_q = audio_q.detach().to(device="cpu", dtype=torch.float64).requires_grad_(True)

    def ref_grad(angles: torch.Tensor, x: torch.Tensor, grad: torch.Tensor, seq_axis: int):
        out = _reference_rotate_half_pairs(x, angles, seq_axis)
        out.backward(grad.detach().to(device="cpu", dtype=torch.float64))
        return out, x.grad

    expected_video_angles = _reference_angles_3d(
        video_pos_cpu,
        axes_dims,
        scale_factor=KANDINSKY_LITE_VIDEO_SCALE_FACTOR,
    ).flatten(0, 2)
    expected_audio_angles = _reference_angles_1d(
        audio_pos_cpu,
        head_dim,
        scaling=AUDIO_FREQS_SCALING,
    )
    ref_video_out, ref_video_grad = ref_grad(
        expected_video_angles,
        ref_video_q,
        grad_video,
        1,
    )
    ref_audio_out, ref_audio_grad = ref_grad(
        expected_audio_angles,
        ref_audio_q,
        grad_audio,
        1,
    )

    _assert_close(rotated_video, ref_video_out, ELEMENTWISE_TOL)
    _assert_close(rotated_audio, ref_audio_out, ELEMENTWISE_TOL)
    assert video_q.grad is not None
    assert audio_q.grad is not None
    _assert_close(video_q.grad, ref_video_grad, ELEMENTWISE_GRAD_TOL)
    _assert_close(audio_q.grad, ref_audio_grad, ELEMENTWISE_GRAD_TOL)


def test_audio_frequency_scaling_and_video_axis_scaling_are_sensitive():
    torch.manual_seed(2)
    axes_dims = (8, 10, 14)
    head_dim = sum(axes_dims)
    audio_pos = torch.tensor([0, 3, 7])
    audio_correct = KandinskyRoPE1D(head_dim, max_pos=16, freqs_scaling=AUDIO_FREQS_SCALING)
    audio_wrong = KandinskyRoPE1D(head_dim, max_pos=16, freqs_scaling=1.0)
    audio_table_correct = audio_correct(audio_pos)
    audio_table_wrong = audio_wrong(audio_pos)
    assert audio_table_correct.shape == audio_table_wrong.shape
    assert not torch.allclose(audio_table_correct, audio_table_wrong)
    assert float((audio_table_correct - audio_table_wrong).abs().max()) > 1e-3

    audio_q = torch.randn(2, int(audio_pos.numel()), 2, head_dim)
    rotated_audio = apply_rotary(audio_q, audio_table_correct)
    wrong_rotated_audio = apply_rotary(audio_q, audio_table_wrong)
    assert _rms1_mismatch(wrong_rotated_audio, rotated_audio, ELEMENTWISE_TOL)

    video_pos = (torch.tensor([0, 2]), torch.tensor([0, 2]), torch.tensor([0, 3]))
    video_correct = KandinskyRoPE3D(axes_dims, max_pos=(8, 4, 4))
    table_correct = video_correct(video_pos, KANDINSKY_LITE_VIDEO_SCALE_FACTOR)
    table_unscaled = video_correct(video_pos, (1.0, 1.0, 1.0))
    assert not torch.allclose(table_correct, table_unscaled)
    assert float((table_correct - table_unscaled).abs().max()) > 1e-3

    unscaled_spatial = video_correct(video_pos, (1.0, 1.0, 2.0))
    assert not torch.allclose(table_correct, unscaled_spatial)
    assert float((table_correct - unscaled_spatial).abs().max()) > 1e-3

    video_q = torch.randn(2, 2 * 2 * 2, 2, head_dim)
    rotated_video = apply_rotary(video_q, table_correct.flatten(0, 2))
    wrong_rotated_video = apply_rotary(video_q, table_unscaled.flatten(0, 2))
    assert _rms1_mismatch(wrong_rotated_video, rotated_video, ELEMENTWISE_TOL)
    wrong_spatial_video = apply_rotary(video_q, unscaled_spatial.flatten(0, 2))
    assert _rms1_mismatch(wrong_spatial_video, rotated_video, ELEMENTWISE_TOL)


def test_cross_attention_rope_uses_each_stream_table_and_can_be_disabled():
    torch.manual_seed(1)
    axes_dims = (8, 10, 14)
    head_dim = sum(axes_dims)
    video_pos = (torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([0, 1]))
    audio_pos = torch.tensor([0, 1, 2])
    rope = KandinskyAVRoPE(
        axes_dims,
        audio_axes_dims=axes_dims,
        max_pos_video=(4, 4, 4),
        max_pos_audio=8,
    )
    video_table = rope.video_table(video_pos)
    audio_table = rope.audio_table(audio_pos)
    video_q = torch.randn(2, video_table.shape[0], 3, head_dim)
    audio_k = torch.randn(2, audio_table.shape[0], 3, head_dim)

    rotated_q, rotated_k = apply_cross_attention_rope(
        video_q,
        audio_k,
        query_rope=video_table,
        key_rope=audio_table,
        enabled=True,
    )
    assert torch.equal(rotated_q, apply_rotary(video_q, video_table))
    assert torch.equal(rotated_k, apply_rotary(audio_k, audio_table))
    wrong_video_table = rope.video_table(video_pos, (1.0, 1.0, 1.0))
    assert not torch.allclose(rotated_q, apply_rotary(video_q, wrong_video_table))

    # Reverse direction: audio queries use the 1D table, video keys the 3D table.
    audio_q = torch.randn(2, audio_table.shape[0], 3, head_dim)
    video_k = torch.randn(2, video_table.shape[0], 3, head_dim)
    rotated_audio_q, rotated_video_k = apply_cross_attention_rope(
        audio_q,
        video_k,
        query_rope=audio_table,
        key_rope=video_table,
        enabled=True,
    )
    assert torch.equal(rotated_audio_q, apply_rotary(audio_q, audio_table))
    assert torch.equal(rotated_video_k, apply_rotary(video_k, video_table))
    wrong_audio_table = KandinskyRoPE1D(head_dim, max_pos=8, freqs_scaling=1.0)(audio_pos)
    assert not torch.allclose(rotated_audio_q, apply_rotary(audio_q, wrong_audio_table))

    # The AV rope holder exposes only the two stream tables; text cross-attention
    # intentionally has no rotary table.
    assert tuple(rope._modules) == ("video_rope", "audio_rope")

    unchanged_q, unchanged_k = apply_cross_attention_rope(
        video_q,
        audio_k,
        query_rope=video_table,
        key_rope=audio_table,
        enabled=False,
    )
    assert unchanged_q is video_q
    assert unchanged_k is audio_k


def test_rope_tables_remain_float32_after_dtype_and_device_moves():
    audio = KandinskyRoPE1D(32, max_pos=16)
    original_audio_angles = audio.angles.clone()
    audio = audio.to(dtype=torch.bfloat16)
    assert audio.angles.dtype == torch.float32
    assert torch.equal(audio.angles, original_audio_angles)
    table = audio(torch.tensor([0, 1]))
    assert table.dtype == torch.float32

    video = KandinskyRoPE3D((8, 10, 14), max_pos=(4, 4, 4))
    original_video_angles = [getattr(video, f"angles_{axis}").clone() for axis in range(3)]
    video = video.to(dtype=torch.bfloat16)
    for axis, original in enumerate(original_video_angles):
        assert getattr(video, f"angles_{axis}").dtype == torch.float32
        assert torch.equal(getattr(video, f"angles_{axis}"), original)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        moved_video = video.to(device)
        moved_audio = audio.to(device)
        assert moved_video.angles_0.device.type == device.type
        assert moved_video.angles_0.dtype == torch.float32
        assert moved_audio.angles.device.type == device.type
        assert moved_audio.angles.dtype == torch.float32
        for axis, original in enumerate(original_video_angles):
            assert torch.equal(getattr(moved_video, f"angles_{axis}").cpu(), original)
        assert torch.equal(moved_audio.angles.cpu(), original_audio_angles)
        pos = (
            torch.tensor([0, 1], device=device),
            torch.tensor([0, 1], device=device),
            torch.tensor([0, 1], device=device),
        )
        table = moved_video(pos)
        assert table.device.type == device.type
        assert table.dtype == torch.float32
        x = torch.randn(2, 8, 2, 32, device=device, requires_grad=True)
        y = apply_rotary(x, table.flatten(0, 2))
        loss = y.square().sum()
        loss.backward()
        assert x.grad is not None
        assert bool(torch.isfinite(x.grad).all().item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU is required")
def test_angles_are_bit_identical_across_cpu_cuda_and_meta_creation():
    device = torch.device("cuda", torch.cuda.current_device())
    cpu_audio = KandinskyRoPE1D(32, max_pos=16)
    expected_audio_angles = cpu_audio.angles.clone()
    moved_audio = KandinskyRoPE1D(32, max_pos=16).to(device)
    direct_audio = KandinskyRoPE1D(32, max_pos=16, device=device)
    meta_audio = KandinskyRoPE1D(32, max_pos=16, device="meta").to_empty(device=device)
    # Inference engines may build modules under a default-device context (vLLM).
    with torch.device(device):
        context_audio = KandinskyRoPE1D(32, max_pos=16)
    for other in (moved_audio, direct_audio, meta_audio, context_audio):
        assert other.angles.device.type == device.type
        assert other.angles.dtype == torch.float32
        assert torch.equal(other.angles.cpu(), expected_audio_angles)

    axes_dims = (8, 10, 14)
    cpu_video = KandinskyRoPE3D(axes_dims, max_pos=(4, 4, 4))
    expected_video_angles = [getattr(cpu_video, f"angles_{axis}").clone() for axis in range(3)]
    moved_video = KandinskyRoPE3D(axes_dims, max_pos=(4, 4, 4)).to(device)
    direct_video = KandinskyRoPE3D(axes_dims, max_pos=(4, 4, 4), device=device)
    meta_video = KandinskyRoPE3D(axes_dims, max_pos=(4, 4, 4), device="meta").to_empty(
        device=device
    )
    with torch.device(device):
        context_video = KandinskyRoPE3D(axes_dims, max_pos=(4, 4, 4))
    for other in (moved_video, direct_video, meta_video, context_video):
        for axis in range(3):
            got = getattr(other, f"angles_{axis}")
            assert got.device.type == device.type
            assert got.dtype == torch.float32
            assert torch.equal(got.cpu(), expected_video_angles[axis])

    video_pos = (
        torch.tensor([0, 1], device=device),
        torch.tensor([0, 2], device=device),
        torch.tensor([0, 1, 3], device=device),
    )
    audio_pos = torch.tensor([0, 2, 5], device=device)
    ref_video = cpu_video(video_pos, KANDINSKY_LITE_VIDEO_SCALE_FACTOR)
    ref_audio = cpu_audio(audio_pos)
    for video, audio in (
        (moved_video, moved_audio),
        (direct_video, direct_audio),
        (meta_video, meta_audio),
        (context_video, context_audio),
    ):
        assert torch.equal(video(video_pos, KANDINSKY_LITE_VIDEO_SCALE_FACTOR), ref_video)
        assert torch.equal(audio(audio_pos), ref_audio)


def test_empty_position_axes_and_meta_materialization_are_supported():
    rope_1d = KandinskyRoPE1D(32, max_pos=8)
    empty_table = rope_1d(torch.empty(0, dtype=torch.long))
    assert empty_table.shape == (0, 1, 16, 2, 2)
    x_empty = torch.randn(2, 0, 3, 32)
    assert apply_rotary(x_empty, empty_table).shape == (2, 0, 3, 32)

    rope_3d = KandinskyRoPE3D((8, 10, 14), max_pos=(4, 4, 4))
    empty_video_table = rope_3d(
        (
            torch.empty(0, dtype=torch.long),
            torch.tensor([0], dtype=torch.long),
            torch.tensor([0], dtype=torch.long),
        )
    )
    assert empty_video_table.shape == (0, 1, 1, 1, 16, 2, 2)

    model = KandinskyAVRoPE(max_pos_video=(4, 4, 4), max_pos_audio=8)
    expected_video = model.video_rope.angles_0.clone()
    expected_audio = model.audio_rope.angles.clone()
    meta = KandinskyAVRoPE(
        max_pos_video=(4, 4, 4),
        max_pos_audio=8,
        device="meta",
    )
    assert meta.video_rope.angles_0.is_meta
    meta.to_empty(device="cpu")
    assert not meta.video_rope.angles_0.is_meta
    assert meta.video_rope.angles_0.dtype == torch.float32
    assert meta.audio_rope.angles.dtype == torch.float32
    assert torch.equal(meta.video_rope.angles_0, expected_video)
    assert torch.equal(meta.audio_rope.angles, expected_audio)


def test_narrow_integer_positions_are_normalized_before_indexing():
    rope = KandinskyRoPE1D(32, max_pos=8)
    long_pos = torch.tensor([0, 1, 7], dtype=torch.long)
    expected = rope(long_pos)
    assert torch.equal(rope(long_pos.to(torch.int16)), expected)
    assert torch.equal(rope(long_pos.to(torch.uint8)), expected)
    assert torch.equal(rope(long_pos.to(torch.int32)), expected)
    assert torch.equal(rope.angles_for(long_pos.to(torch.uint8)), rope.angles[long_pos])

    rope3d = KandinskyRoPE3D((8, 10, 14), max_pos=(4, 4, 4))
    pos = (
        torch.tensor([0, 1, 3], dtype=torch.uint8),
        torch.tensor([0, 2], dtype=torch.int16),
        torch.tensor([0, 3], dtype=torch.int32),
    )
    expected_3d = rope3d(
        (
            pos[0].to(torch.long),
            pos[1].to(torch.long),
            pos[2].to(torch.long),
        )
    )
    assert torch.equal(rope3d(pos), expected_3d)


def test_matches_pinned_diffusers_rope_modules_when_installed():
    transformer_kandinsky6 = pytest.importorskip(
        "diffusers.models.transformers.transformer_kandinsky6"
    )
    axes_dims = (8, 10, 14)
    video_pos = (torch.tensor([0, 2, 0]), torch.tensor([1, 2]), torch.tensor([0, 3]))
    audio_pos = torch.tensor([0, 2, 4, 5])
    video = KandinskyRoPE3D(axes_dims, max_pos=(8, 4, 4))
    video_ref = transformer_kandinsky6.Kandinsky6RoPE3D(axes_dims, max_pos=(8, 4, 4))
    for axis in range(3):
        assert torch.equal(getattr(video, f"angles_{axis}"), getattr(video_ref, f"angles_{axis}"))
    table = video(video_pos, KANDINSKY_LITE_VIDEO_SCALE_FACTOR)
    ref_table = video_ref(video_pos, KANDINSKY_LITE_VIDEO_SCALE_FACTOR)
    assert torch.equal(table, ref_table)

    audio = KandinskyRoPE1D(sum(axes_dims), max_pos=16, freqs_scaling=AUDIO_FREQS_SCALING)
    audio_ref = transformer_kandinsky6.Kandinsky6RoPE1D(
        sum(axes_dims), max_pos=16, freqs_scaling=AUDIO_FREQS_SCALING
    )
    assert torch.equal(audio.angles, audio_ref.angles)
    assert torch.equal(audio(audio_pos), audio_ref(audio_pos))

    torch.manual_seed(4)
    query = torch.randn(2, int(audio_pos.numel()), 2, sum(axes_dims))
    rotated = apply_rotary(query, audio(audio_pos))
    rotated_ref = transformer_kandinsky6.apply_rotary(query, audio_ref(audio_pos))
    assert torch.equal(rotated, rotated_ref)


def test_invalid_rope_configurations_and_positions_are_rejected():
    with pytest.raises(RoPEError, match="dim"):
        get_freqs(0)
    with pytest.raises(RoPEError, match="even"):
        KandinskyRoPE1D(31)
    with pytest.raises(RoPEError, match="freqs_scaling"):
        KandinskyRoPE1D(32, freqs_scaling=0.0)
    with pytest.raises(RoPEError, match="axes_dims"):
        KandinskyRoPE3D((8, 12))
    with pytest.raises(RoPEError, match="even"):
        KandinskyRoPE3D((8, 11, 12))
    with pytest.raises(RoPEError, match="max_pos"):
        KandinskyRoPE1D(32, max_pos=0)
    with pytest.raises(RoPEError, match="scale_factor"):
        KandinskyRoPE3D((8, 10, 14))(
            (
                torch.tensor([0]),
                torch.tensor([0]),
                torch.tensor([0]),
            ),
            (1.0, 0.0, 2.0),
        )

    rope_1d = KandinskyRoPE1D(32, max_pos=8)
    with pytest.raises(RoPEError, match="integer"):
        rope_1d(torch.tensor([0.0, 1.0]))
    with pytest.raises(RoPEError, match=r"\[0, 8\)"):
        rope_1d(torch.tensor([8]))
    with pytest.raises(RoPEError, match="1D"):
        rope_1d(torch.tensor([[0, 1]]))

    rope_3d = KandinskyRoPE3D((8, 10, 14), max_pos=(4, 4, 4))
    with pytest.raises(RoPEError, match="3 axis"):
        rope_3d((torch.tensor([0]), torch.tensor([0])))  # type: ignore[arg-type]
    with pytest.raises(RoPEError, match=r"\[0, 4\)"):
        rope_3d(
            (
                torch.tensor([0, 4]),
                torch.tensor([0]),
                torch.tensor([0]),
            )
        )

    x = torch.randn(1, 2, 1, 32)
    bad_rope = torch.zeros(2, 1, 8, 2, 2)
    with pytest.raises(RoPEError, match="half-dimension"):
        apply_rotary(x, bad_rope)
    with pytest.raises(RoPEError, match="boolean"):
        apply_cross_attention_rope(
            x,
            x,
            query_rope=bad_rope,
            key_rope=bad_rope,
            enabled=1,  # type: ignore[arg-type]
        )
    assert KANDINSKY_LITE_AXES_DIMS == (16, 24, 24)
    assert isinstance(KandinskyAVRoPE(), torch.nn.Module)
