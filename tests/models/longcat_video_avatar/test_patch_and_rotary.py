# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch
from torch.nn import functional as F

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.longcat_video_avatar.patch_and_rotary import (
    PatchEmbed3D,
    Rotary3D,
    rotary_angles,
)
from rl_engine.models.longcat_video_avatar.video_latent_layout import VideoLatentLayout

LAYOUT = VideoLatentLayout(frames=9, height=32, width=48)
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def check(actual, expected, op="elementwise", *, grad=False):
    tol = resolve_tolerance(
        load_contract(),
        judgment="gradient_accuracy" if grad else "forward_accuracy",
        op_class=op,
        dtype=actual.dtype,
    )
    torch.testing.assert_close(actual.double(), expected.double(), atol=tol.atol, rtol=tol.rtol)


def test_patch_order_and_unpatch():
    # Route each channel and spatial tap to a distinct output channel.
    embed = PatchEmbed3D(64)
    with torch.no_grad():
        taps = torch.eye(64).view(64, 1, 2, 2, 16)
        embed.proj.weight.copy_(taps.permute(0, 4, 1, 2, 3))
        embed.proj.bias.zero_()
    x = torch.arange(2 * 16 * 3 * 4 * 6, dtype=torch.float32).reshape(2, 16, 3, 4, 6)
    tokens = embed(x, LAYOUT)
    assert torch.equal(tokens, LAYOUT.pack(x))
    assert tokens.shape == (2, 18, 64)
    assert torch.equal(LAYOUT.unpack(tokens), x)


def reference_angles(t, h, w, dtype):
    # 44 temporal channels and 42 per spatial axis in a 128-wide head.
    pos = torch.arange(t * h * w)
    coords = (pos // (h * w), pos // w % h, pos % w)
    parts = [
        p[:, None] / 10000 ** (torch.arange(0, d, 2, dtype=dtype) / d)
        for p, d in zip(coords, (44, 42, 42), strict=True)
    ]
    return torch.cat(parts, dim=1)


def test_rotary_table():
    angles = rotary_angles(VideoLatentLayout())
    assert angles.shape == (37440, 64) and angles.dtype == torch.float32
    check(angles, reference_angles(24, 30, 52, torch.float64))
    table = Rotary3D(VideoLatentLayout())
    assert table.cos.dtype == table.sin.dtype == torch.float32
    check(table.cos, angles.double().cos())
    check(table.sin, angles.double().sin())


@CUDA
@torch.random.fork_rng()
@torch.autocast("cuda", enabled=False)
def test_patch_gradients():
    torch.manual_seed(17)
    # Two patches keep the weight and bias gradients near unit RMS.
    layout = VideoLatentLayout(frames=5, height=16, width=16)
    embed = PatchEmbed3D(32).cuda().bfloat16()
    torch.nn.init.normal_(embed.proj.weight, std=1 / 8)
    x = torch.randn(
        1, *layout.latent_shape, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    inputs = (x, *embed.parameters())
    fp32 = tuple(a.detach().float().requires_grad_() for a in inputs)
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        y = embed(x, layout)
        assert torch.equal(y, embed(x.float(), layout))
        latent, weight, bias = fp32
        # Row 03 packs channels last inside a patch. Conv3d stores them first.
        ref = F.linear(layout.pack(latent), weight.permute(0, 2, 3, 4, 1).flatten(1), bias)
        check(y, ref, "reduction")
        dy = torch.randn_like(y)
        grads = torch.autograd.grad(y, inputs, dy)
        expected = torch.autograd.grad(ref, fp32, dy.float())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old
    for actual, gold in zip(grads, expected, strict=True):
        check(actual, gold, "reduction", grad=True)


@CUDA
@torch.random.fork_rng()
def test_conditioned_rotations():
    torch.manual_seed(17)
    rotate = Rotary3D(LAYOUT, device="cuda")
    raw = torch.randn(2, 1, 2, 18, 128, device="cuda", dtype=torch.float32).unbind()
    inputs = tuple(x.bfloat16().requires_grad_() for x in raw)
    fp32 = tuple(x.detach().float().requires_grad_() for x in inputs)
    # The upstream rotate_half rule repeats each phase over two adjacent channels.
    phase = reference_angles(3, 2, 3, torch.float32).cuda().repeat_interleave(2, dim=-1)

    def reference(x):
        a, b = x[..., ::2], x[..., 1::2]
        half = torch.stack((-b, a), dim=-1).flatten(-2)
        return x * phase.cos() + half * phase.sin()

    for y, x in zip(rotate(*raw), raw, strict=True):
        assert y.dtype == torch.float32
        check(y, reference(x))
    ref = tuple(reference(x) for x in fp32)
    actual = rotate(*inputs)
    suffix = tuple(x[:, :, 6:] for x in inputs)
    shifted = rotate(*suffix, token_offset=6)
    wrong = rotate(*suffix)
    for i, (y, gold) in enumerate(zip(actual, ref, strict=True)):
        assert y.dtype == torch.bfloat16 and torch.equal(y, gold.bfloat16())
        check(y, gold)
        assert torch.equal(shifted[i], y[:, :, 6:])
        with pytest.raises(AssertionError):
            check(wrong[i], gold[:, :, 6:])
    dy = tuple(torch.randn_like(x) for x in actual)
    grads = torch.autograd.grad(actual, inputs, dy)
    expected = torch.autograd.grad(ref, fp32, tuple(d.float() for d in dy))
    for grad, gold in zip(grads, expected, strict=True):
        check(grad, gold, grad=True)
