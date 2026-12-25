# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Timestep embedder, caption MLP and final layer against references, wrong frames and wrong casts.

Operations that run in FP32 are compared with FP64, and operations that run in BF16 with FP32.
"""

import pytest
import torch
import torch.nn.functional as F
from torch.func import functional_call

from rl_engine.models.longcat_video_avatar.embedders_and_final_layer import (
    TimestepEmbedder,
    timestep_angles,
)
from rl_engine.models.longcat_video_avatar.schedule_phase_plan import SchedulePhasePlan
from rl_engine.validation.models.longcat_video_avatar.strict_probe import error_over_tier
from tests.models.longcat_video_avatar.test_modulation import check_rounded_once, draw, run

BF16, FP32, FP64 = torch.bfloat16, torch.float32, torch.float64
BATCH, FRAMES, EMBED = 2, 4, 512
SCHEDULE = SchedulePhasePlan().timesteps  # row 05's eight steps, FP32
# Steps after `step`, for each generated frame of each sample.
OFFSETS = {"ai2v": [[0, 0, 0], [3, 3, 3]], "all different": [[0, 1, 2], [3, 4, 5]]}


def frame_timesteps(step, case="ai2v"):
    """FP32 [B, T] timesteps with the fixed first frame at zero."""
    return F.pad(SCHEDULE[(torch.tensor(OFFSETS[case]) + step) % 8], (1, 0))


def load(module, seed, device, dtype=BF16):
    """BF16 values that keep each layer near an RMS of 1. The biases reveal unmasked padding."""
    state = {
        name: draw(seed + i, *x.shape, rms=0.5 if x.ndim == 1 else 1.5 * x.shape[1] ** -0.5)
        for i, (name, x) in enumerate(module.state_dict().items())
    }
    module.load_state_dict(state)
    return module.to(BF16).to(device, dtype)


def with_weights(layer, *weights):
    return dict(zip(layer.state_dict(), weights, strict=True))


def reference(call, inputs, cotangent, dtype=FP64):
    results = run(call, [x.to(dtype) for x in inputs], cotangent.to(dtype))
    return [x.double() for x in results]


def ratio(actual, expected, dtype=FP32, op="reduction", judgment="forward_accuracy"):
    """Error as a share of the tier of ``dtype``."""
    assert expected.dtype == FP64 and actual.shape == expected.shape
    return error_over_tier(actual, expected, str(dtype)[6:], op, judgment)


def check_tiers(label, actual, expected, dtype, op="reduction"):
    """The output and each gradient hold the tier, and wrong values of each one miss it."""
    for i, (x, ref) in enumerate(zip(actual, expected, strict=True)):
        judgment = "gradient_accuracy" if i else "forward_accuracy"
        error = ratio(x, ref, dtype, op, judgment)
        print(f"{label} [{i}]: {error:.3g}")
        assert error <= 1, i
        for factor in (0, 0.5, 1.1):
            assert ratio(x * factor, ref, dtype, op, judgment) > 1, (i, factor)


def linear(x, weight, bias):
    return x @ weight.mT + bias


def reference_angles(t, base=10000, last=128):
    return t.double()[..., None] / base ** (torch.arange(128, device=t.device).double() / last)


def reference_waves(t):
    angles = reference_angles(t)
    return torch.cat((angles.cos(), angles.sin()), -1)


def reference_mlp(x, weight0, bias0, weight2, bias2):
    x = linear(x, weight0, bias0)
    return linear(x * torch.sigmoid(x), weight2, bias2)


def reference_embedding(t, layer):
    return reference_mlp(reference_waves(t.to(BF16)), *(p.double() for p in layer.parameters()))


@pytest.mark.parametrize("case", OFFSETS)
@torch.no_grad()
def test_embedding_meets_the_fp32_tier(device, case):
    layer = load(TimestepEmbedder(), 0, device)
    errors = []
    for step in range(8):
        t = frame_timesteps(step, case).to(device)
        actual, expected = layer(t), reference_embedding(t, layer)
        assert actual.dtype == FP32 and actual.shape == (BATCH, FRAMES, EMBED)
        for i in range(BATCH):
            for f in range(FRAMES):
                errors.append(ratio(actual[i, f], expected[i, f]))
                assert errors[-1] <= 1, (step, i, f)

        waves = reference_waves(t.to(BF16)).float()
        weight0, bias0, weight2, bias2 = layer.parameters()
        wrong = {
            "one frame late": layer(t.roll(1, 1)),
            "zero on the last frame": layer(t.flip(1)),
            "generated time on the first frame": layer(t[:, [1, 1, 2, 3]]),
            "zero everywhere": layer(torch.zeros_like(t)),
            "samples exchanged": layer(t.flip(0)),
            "first sample's timesteps": layer(t[[0, 0]]),
            "frames read as samples": layer(t.mT.reshape(BATCH, FRAMES)),
            "sigma": layer(t / 1000),
            "sine first": layer.mlp(waves.roll(128, -1)),
            "BF16 linears": F.linear(
                F.silu(F.linear(waves.to(BF16), weight0, bias0)), weight2, bias2
            ),
        }
        if case == "all different":
            wrong["generated frames exchanged"] = layer(t[:, [0, 2, 1, 3]])
        for name, value in wrong.items():
            assert ratio(value, expected) > 1, (step, name)
    print(f"timestep embedder, each frame: {max(errors):.3g}")


@torch.no_grad()
def test_timesteps_are_rounded_once(device):
    """Rounding moves the steps 2 to 6 by at least 0.5. At the others it is small or nothing."""
    layer, t = load(TimestepEmbedder(), 0, device), SCHEDULE[None, 2:7].to(device)
    assert torch.equal(layer(t), layer(t.to(BF16)))
    expected = reference_embedding(t, layer)
    assert ratio(layer(t), expected) <= 1
    unrounded = reference_mlp(reference_waves(t), *(p.double() for p in layer.parameters()))
    for i in range(5):
        assert ratio(unrounded[0, i], expected[0, i]) > 1, i


@torch.no_grad()
def test_sinusoid(device):
    t = F.pad(SCHEDULE.to(BF16).float(), (1, 0)).to(device)
    angles, expected = timestep_angles(t, 128), reference_angles(t)
    assert angles.dtype == FP32
    error = ratio(angles, expected, op="elementwise")
    # The frequencies come from the CPU: `exp` can have other bits on the card.
    assert torch.equal(angles.cpu(), timestep_angles(t.cpu(), 128))

    seen, layer = [], load(TimestepEmbedder(), 0, device)
    with layer.mlp.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0])):
        layer(t[None])
    angles = angles.double()
    waves_error = ratio(seen[0], torch.cat((angles.cos(), angles.sin()), -1), op="elementwise")
    print(f"angles: {error:.3g}, cosine and sine: {waves_error:.3g}")
    assert error <= 1 and waves_error <= 1
    for wrong in (reference_angles(t, last=127), reference_angles(t, base=1000)):
        assert ratio(wrong, expected, op="elementwise") > 1


def test_timestep_mlp_gradients(device):
    t = frame_timesteps(3).to(device)
    waves, cotangent = reference_waves(t.to(BF16)).float(), draw(10, BATCH, FRAMES, EMBED)
    wide, narrow = (load(TimestepEmbedder(), 0, device, dtype) for dtype in (FP32, BF16))

    def call(layer):
        def embed(waves, *weights):
            # The sinusoid has no gradient of its own, so the MLP gets a leaf in its place.
            with layer.mlp.register_forward_pre_hook(lambda *_: waves.flatten(0, 1)):
                return functional_call(layer, with_weights(layer, *weights), (t,))

        return embed

    cotangent = cotangent.to(device)
    actual = run(call(wide), [waves, *wide.parameters()], cotangent)
    expected = reference(reference_mlp, [waves, *wide.parameters()], cotangent)
    check_tiers("timestep MLP", actual, expected, FP32)
    # The released weights are BF16. Only their gradients are rounded.
    released = run(call(narrow), [waves, *narrow.parameters()], cotangent)
    check_rounded_once(released, actual, [FP32] * 2 + [BF16] * 4)
