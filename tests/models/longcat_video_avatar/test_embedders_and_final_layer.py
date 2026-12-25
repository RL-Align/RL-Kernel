# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Timestep embedder, caption MLP and final layer against references, wrong frames and wrong casts.

Operations that run in FP32 are compared with FP64, and operations that run in BF16 with FP32.
"""

from contextlib import ExitStack

import pytest
import torch
import torch.nn.functional as F
from torch.func import functional_call

from rl_engine.models.longcat_video_avatar.embedders_and_final_layer import (
    CaptionEmbedder,
    TimestepEmbedder,
    timestep_angles,
)
from rl_engine.models.longcat_video_avatar.schedule_phase_plan import SchedulePhasePlan
from rl_engine.validation.models.longcat_video_avatar.strict_probe import error_over_tier
from tests.models.longcat_video_avatar.test_modulation import check_rounded_once, draw, run

BF16, FP32, FP64 = torch.bfloat16, torch.float32, torch.float64
BATCH, FRAMES, EMBED, WIDTH, WORDS = 2, 4, 512, 128, 16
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


def record_layers(module, call):
    """The output of ``call`` and, for each leaf of ``module``, its input and output."""
    seen = {}

    def keep(layer, inputs, output):
        seen[layer] = inputs[0], output

    with ExitStack() as hooks:
        for layer in module.modules():
            if not list(layer.children()):
                hooks.enter_context(layer.register_forward_hook(keep))
        return call(), seen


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

    layer, angles = load(TimestepEmbedder(), 0, device), angles.double()
    waves, _ = record_layers(layer, lambda: layer(t[None]))[1][layer.mlp[0]]
    waves_error = ratio(waves, torch.cat((angles.cos(), angles.sin()), -1), op="elementwise")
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


def reference_gelu(x):
    return 0.5 * x * (1 + torch.tanh((2 / torch.pi) ** 0.5 * (x + 0.044715 * x**3)))


def caption_inputs(device, dtype):
    """Each sample has its own number of words before the padding."""
    layer = load(CaptionEmbedder(96, WIDTH), 20, device, dtype)
    tokens = draw(30, BATCH, 1, WORDS, 96, dtype=BF16).to(device, dtype)
    mask = (torch.arange(WORDS) < torch.tensor([[5], [11]])).long().to(device)
    return layer, tokens, mask, draw(31, BATCH, WORDS, WIDTH, dtype=BF16).to(device, dtype)


@pytest.mark.parametrize("dtype, wide", [(BF16, FP32), (FP32, FP64)], ids=["bf16", "fp32"])
def test_caption_operations_meet_their_tier(device, dtype, wide):
    """Each operation on the tensors and the cotangent that it received inside the module."""
    layer, tokens, mask, cotangent = caption_inputs(device, dtype)
    (output, _), seen = record_layers(layer, lambda: layer(tokens.requires_grad_(), mask))
    for x in (x for pair in seen.values() for x in pair):
        x.retain_grad()
    output.backward(cotangent)
    calls = linear, reference_gelu, linear
    for part, call, op in zip(layer.y_proj, calls, ("reduction", "elementwise", "reduction")):
        x, y = seen[part]
        actual = [y.detach(), x.grad, *(p.grad for p in part.parameters())]
        assert {value.dtype for value in actual} == {dtype}
        expected = reference(call, [x, *part.parameters()], y.grad, wide)
        check_tiers(f"caption {type(part).__name__} {dtype}", actual, expected, dtype, op)
        if op == "elementwise":
            exact_gelu = ratio(F.gelu(x).detach(), expected[0], dtype, op)
            print(f"caption, exact GELU {dtype}: {exact_gelu:.3g}")
            assert exact_gelu > 1 or dtype == BF16  # the BF16 tier cannot see the difference


@pytest.mark.parametrize("dtype, wide", [(BF16, FP32), (FP32, FP64)], ids=["bf16", "fp32"])
def test_padding_is_zeroed_after_the_mlp(device, dtype, wide):
    layer, tokens, mask, cotangent = caption_inputs(device, dtype)

    def call(tokens, *weights):
        return functional_call(layer, with_weights(layer, *weights), (tokens, mask))[0]

    def whole(tokens, weight0, bias0, weight2, bias2):
        hidden = reference_gelu(linear(tokens, weight0, bias0))
        return linear(hidden, weight2, bias2)[:, 0] * mask[..., None]

    inputs = [tokens, *layer.parameters()]
    actual, expected = run(call, inputs, cotangent), reference(whole, inputs, cotangent, wide)
    assert {value.dtype for value in actual} == {dtype}
    # In BF16 the errors of the layers add up, so the gradients of the whole MLP are only printed.
    graded = 1 if dtype == BF16 else len(actual)
    check_tiers(f"caption MLP {dtype}", actual[:graded], expected[:graded], dtype)
    for x, ref in zip(actual[graded:], expected[graded:]):
        error = ratio(x, ref, dtype, judgment="gradient_accuracy")
        print(f"caption MLP {dtype}, gradient, not graded: {error:.3g}")
    padded = mask == 0
    assert not actual[0][padded].any() and not actual[1][:, 0][padded].any()

    with torch.no_grad():
        every_word = torch.ones_like(mask)
        output, attended = layer(tokens, mask)
        # The blocks attend to all words, so the zeros stay in the text.
        assert attended.dtype == mask.dtype and torch.equal(attended, every_word)
        wrong = {
            "zeroed before": layer(tokens * mask[:, None, :, None], every_word),
            "not zeroed": layer(tokens, every_word),
            "one word late": layer(tokens, mask.roll(1, 1)),
            "masks exchanged": layer(tokens, mask.flip(0)),
            "first sample's mask": layer(tokens, mask[[0, 0]]),
        }
        for name, (value, _) in wrong.items():
            assert ratio(value, expected[0], dtype) > 1, name
        # A product, as in the pinned code: `masked_fill` would hide a NaN and lose the sign.
        assert torch.equal(output.signbit(), layer(tokens, every_word)[0].signbit())
        tokens = tokens.detach().clone()
        tokens[:, 0][padded] = torch.nan
        assert torch.equal(layer(tokens, mask)[0].isnan().all(-1), padded)
