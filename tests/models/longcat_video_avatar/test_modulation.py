# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The learned norm, per-frame modulation and residual gates against FP64.

Each wrong cast order and frame must fail.

The BF16 tier does not see a changed cast order. So the FP32 value before the output cast is
graded, and the BF16 output must equal that value rounded once.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.longcat_video_avatar import modulation
from rl_engine.models.longcat_video_avatar.modulation import (
    AdaLNModulation,
    FP32LayerNorm,
    FP32Linear,
    gated_residual,
    modulate,
)
from rl_engine.models.longcat_video_avatar.schedule_phase_plan import SchedulePhasePlan
from rl_engine.validation.models.longcat_video_avatar.strict_probe import error_over_tier

BF16, FP32, FP64 = torch.bfloat16, torch.float32, torch.float64
BATCH, FRAMES, SIZE, WIDTH, EMBED = 2, 4, 6, 128, 512  # SIZE is the number of tokens per frame
STATE, VALUES = (BATCH, FRAMES * SIZE, WIDTH), (BATCH, FRAMES, 1, WIDTH)
# Row 05's grid: the first frame is fixed, and each sample is at its own step.
STEPS = SchedulePhasePlan().timesteps[[0, 3]].tolist()
TIMESTEPS = {
    "ai2v": [[0.0, step, step, step] for step in STEPS],
    "all different": [[0.0, 250.0, 500.0, 750.0], [125.0, 375.0, 625.0, 875.0]],
}


def draw(seed, *shape, rms=1.0, dtype=FP32):
    """Drawn on the CPU, so that every card gets the same values."""
    return (torch.randn(shape, generator=torch.Generator().manual_seed(seed)) * rms).to(dtype)


def rounded(x):
    return x.to(BF16).to(x.dtype)


def embed(timesteps):
    """[B, T] timesteps to FP32 [B, T, EMBED], as the pinned embedder does, with random weights."""
    timesteps = torch.tensor(timesteps).to(BF16).float()
    angles = timesteps[..., None] * torch.exp(-math.log(10000) * torch.arange(128) / 128)
    first, second = draw(90, 256, EMBED, rms=128**-0.5), draw(91, EMBED, EMBED, rms=0.07)
    return F.silu(torch.cat((angles.cos(), angles.sin()), -1) @ first) @ second


def adaln(device, dtype, count=6):
    layer = AdaLNModulation(EMBED, WIDTH, count)
    weight = draw(1, count * WIDTH, EMBED, rms=0.6 * EMBED**-0.5, dtype=BF16)
    layer.load_state_dict({"1.weight": weight, "1.bias": draw(2, count * WIDTH, rms=0.1)})
    return layer.to(BF16).to(device, dtype)


def run(call, inputs, cotangent):
    """The output and the gradient of each input, which must stay as it is."""
    leaves = [x.detach().clone().requires_grad_() for x in inputs]
    output = call(*leaves)
    result = [output.detach(), *torch.autograd.grad(output, leaves, cotangent.to(output.dtype))]
    assert all(map(torch.equal, leaves, inputs))
    return result


def reference(call, inputs, cotangent):
    return run(call, [x.to(FP64) for x in inputs], cotangent.to(FP64))


def ratio(actual, expected, op_class="reduction", judgment="forward_accuracy", dtype=FP32):
    """Error as a share of the tier. The dtype is asserted, because the tier depends on it."""
    assert (actual.dtype, expected.dtype) == (dtype, FP64) and actual.shape == expected.shape
    return error_over_tier(actual, expected, str(dtype)[6:], op_class, judgment)


def check_tiers(actual, expected, op_classes):
    """The output and each gradient hold the FP32 tier, and wrong values of each one miss it."""
    for i, (x, ref, op) in enumerate(zip(actual, expected, op_classes, strict=True)):
        judgment = "gradient_accuracy" if i else "forward_accuracy"
        assert ratio(x, ref, op, judgment) <= 1, i
        for factor in (0, 0.5, 1.1):
            assert ratio(x * factor, ref, op, judgment) > 1, (i, factor)


def check_rounded_once(narrow, wide, dtypes):
    for i, (x, y, dtype) in enumerate(zip(narrow, wide, dtypes, strict=True)):
        assert x.dtype == dtype and torch.equal(x, y.to(dtype)), i


def reference_adaln(t, weight, bias):
    return (t * torch.sigmoid(t)) @ weight.mT + bias


def by_frame(call, x, *values):
    """Apply ``call`` to the tokens of one frame of one sample at a time."""
    size = x.shape[1] // values[0].shape[1]
    samples = []
    for i, tokens in enumerate(x):
        frames = enumerate(tokens.split(size))
        samples.append(torch.cat([call(z, *(v[i, f, 0] for v in values)) for f, z in frames]))
    return torch.stack(samples)


def reference_modulate(x, shift, scale):
    def frame(z, shift, scale):
        z = z - z.mean(-1, keepdim=True)
        return z / (z.square().mean(-1, keepdim=True) + 1e-6).sqrt() * (1 + scale) + shift

    return by_frame(frame, x, shift, scale)


def reference_residual(x, update, gate):
    return x + by_frame(lambda z, gate: z * gate, update, gate)


def modulate_frames(x, shift, scale):
    return modulate(x, shift, scale, frames=FRAMES)


def residual_frames(x, update, gate):
    return gated_residual(x, update, gate, frames=FRAMES)


def test_adaln_values_meet_the_fp32_tier(device):
    t = embed(TIMESTEPS["ai2v"]).to(device)
    cotangent = draw(3, BATCH, FRAMES, 6 * WIDTH).to(device)

    def call(layer):
        def values(t, weight, bias):
            state = {"1.weight": weight, "1.bias": bias}
            parts = torch.func.functional_call(layer, state, (t,))
            assert [part.shape for part in parts] == [VALUES] * 6
            return torch.cat(parts, -1).squeeze(2)

        return values

    wide, narrow = adaln(device, FP32), adaln(device, BF16)
    assert list(narrow.state_dict()) == ["1.weight", "1.bias"]
    actual = run(call(wide), [t, *wide.parameters()], cotangent)
    expected = reference(reference_adaln, [t, *wide.parameters()], cotangent)
    check_tiers(actual, expected, ["reduction"] * 4)
    # The released weights are BF16. Only their gradients are rounded.
    released = run(call(narrow), [t, *narrow.parameters()], cotangent)
    check_rounded_once(released, actual, [FP32, FP32, BF16, BF16])

    with torch.no_grad():
        weight, bias = narrow.parameters()
        for wrong in (
            F.linear(F.silu(t).to(BF16), weight, bias).float(),
            call(narrow)(rounded(t), weight, bias),
            narrow[1](t),  # no SiLU
        ):
            assert ratio(wrong, expected[0]) > 1


@pytest.mark.parametrize("bias", [True, False])
def test_fp32_linear_widens_a_bf16_input(device, bias):
    """The final layer hands a BF16 state to its FP32 linear."""
    layer = FP32Linear(WIDTH, 64, bias=bias)
    state = {"weight": draw(1, 64, WIDTH, rms=WIDTH**-0.5), "bias": draw(2, 64)}
    layer.load_state_dict({name: state[name] for name in layer.state_dict()})
    layer = layer.to(device, BF16)
    x, cotangent = draw(3, *STATE, dtype=BF16).to(device), draw(4, *STATE[:2], 64).to(device)

    def call(x, *parameters):
        names = layer.state_dict()
        return torch.func.functional_call(layer, dict(zip(names, parameters)), (x,))

    def linear(x, weight, bias=0):
        return x @ weight.mT + bias

    inputs = [x, *layer.parameters()]
    actual = run(call, [x.float() for x in inputs], cotangent)
    check_tiers(actual, reference(linear, inputs, cotangent), ["reduction"] * len(actual))
    check_rounded_once(run(call, inputs, cotangent), actual, [FP32] + [BF16] * len(inputs))


@pytest.mark.parametrize("rms", [1.0, 2.0**-10])
def test_fp32_layer_norm(device, rms):
    """The learned norm in front of the text and the audio attention.

    At an RMS of 2^-10 the variance is about ``eps``, so a wrong ``eps`` is seen.
    """
    layer = FP32LayerNorm(WIDTH)
    assert [(n, z.shape) for n, z in layer.named_parameters()] == [
        ("weight", (WIDTH,)),
        ("bias", (WIDTH,)),
    ]
    x, weight = draw(15, *STATE, rms=rms, dtype=BF16), 1 + draw(16, WIDTH, rms=0.2)
    inputs = [z.to(device, BF16) for z in (x, weight, draw(17, WIDTH, rms=0.1))]
    cotangent = draw(18, *STATE, dtype=BF16).to(device)

    def call(x, weight, bias):
        return torch.func.functional_call(layer, {"weight": weight, "bias": bias}, (x,))

    def affine_norm(x, weight, bias, eps=1e-6):
        x = x - x.mean(-1, keepdim=True)
        return x / (x.square().mean(-1, keepdim=True) + eps).sqrt() * weight + bias

    actual = run(call, [z.float() for z in inputs], cotangent)
    expected = reference(affine_norm, inputs, cotangent)
    check_tiers(actual, expected, ["reduction"] * 4)
    check_rounded_once(run(call, inputs, cotangent), actual, [BF16] * 4)
    # The state decides the dtype of the output, not the parameters.
    assert torch.equal(call(inputs[0].float(), *inputs[1:]), actual[0])
    with torch.autocast(device.type, dtype=BF16):
        assert torch.equal(call(*inputs), actual[0].to(BF16))

    x, weight, bias = (z.float() for z in inputs)
    one, zero = torch.ones_like(weight), torch.zeros_like(bias)
    wrong = {
        "no weight": call(x, one, bias),
        "no bias": call(x, weight, zero),
        "rounded norm": rounded(call(x, one, zero)) * weight + bias,
        "rounded product": rounded(call(x, weight, zero)) + bias,
    }
    if rms < 1:
        for eps in (0, 1e-8, 1e-5):
            wide = (z.to(FP64) for z in inputs)
            wrong[f"eps {eps}"] = affine_norm(*wide, eps).to(FP32)
    for name, value in wrong.items():
        assert ratio(value, expected[0]) > 1, name


def test_modulate_cast_order(device, monkeypatch):
    x = draw(10, *STATE, dtype=BF16).to(device)
    shift, scale = draw(11, *VALUES, rms=0.5).to(device), draw(12, *VALUES, rms=0.3).to(device)
    cotangent = draw(13, *STATE, dtype=BF16).to(device)
    expected = reference(reference_modulate, [x, shift, scale], cotangent)
    actual = run(modulate_frames, [x.float(), shift, scale], cotangent)
    check_tiers(actual, expected, ["reduction"] * 4)
    check_rounded_once(
        run(modulate_frames, [x, shift, scale], cotangent), actual, [BF16, BF16, FP32, FP32]
    )

    product = modulate_frames(x.float(), torch.zeros_like(shift), scale)
    wrong = {
        "shift": modulate_frames(x.float(), rounded(shift), scale),
        "scale": modulate_frames(x.float(), shift, rounded(scale)),
        "1 + scale": modulate_frames(x.float(), shift, rounded(scale + 1) - 1),
        "product": rounded(product) + shift.expand(-1, -1, SIZE, -1).flatten(1, 2),
    }
    # LayerNorm_FP32 returns the dtype of its input, so BF16 if the state is not widened first.
    norm = modulation._layer_norm
    monkeypatch.setattr(modulation, "_layer_norm", lambda x: norm(x).to(BF16))
    wrong["norm"] = modulate_frames(x.float(), shift, scale)
    for name, value in wrong.items():
        assert ratio(value, expected[0]) > 1, name
        assert not torch.equal(value.to(BF16), actual[0].to(BF16)), name
    assert not torch.equal(modulate_frames(x, shift, scale), actual[0].to(BF16))


def test_gated_residual_cast_order(device):
    x, update = (draw(seed, *STATE, dtype=BF16).to(device) for seed in (20, 21))
    gate = draw(22, *VALUES, rms=0.7).to(device)
    cotangent = draw(23, *STATE, dtype=BF16).to(device)
    expected = reference(reference_residual, [x, update, gate], cotangent)
    actual = run(residual_frames, [x.float(), update.float(), gate], cotangent)
    check_tiers(actual, expected, ["elementwise"] * 3 + ["reduction"])
    check_rounded_once(
        run(residual_frames, [x, update, gate], cotangent), actual, [BF16, BF16, BF16, FP32]
    )

    product = residual_frames(torch.zeros_like(x).float(), update.float(), gate)
    for name, value in {
        "product": x.float() + rounded(product),
        "gate": residual_frames(x.float(), update.float(), rounded(gate)),
    }.items():
        assert ratio(value, expected[0], "elementwise") > 1, name
        assert not torch.equal(value.to(BF16), actual[0].to(BF16)), name


@pytest.mark.parametrize("case", TIMESTEPS)
@torch.no_grad()
def test_frames_get_their_own_values(device, case):
    """From the timesteps to the BF16 state, for the values of the MLP sublayer."""
    t = embed(TIMESTEPS[case]).to(device)
    layer = adaln(device, BF16)
    x, update = (draw(seed, *STATE, dtype=BF16).to(device) for seed in (30, 31))
    values = reference_adaln(t.to(FP64), *(p.to(FP64) for p in layer.parameters()))
    shift, scale, gate = values.unsqueeze(2).chunk(6, -1)[3:]
    modulated = reference_modulate(x.to(FP64), shift, scale)
    residual = reference_residual(x.to(FP64), update.to(FP64), gate)

    def ratios(t, x=x, update=update, pick=(3, 4, 5), restore=lambda y: y):
        shift, scale, gate = (layer(t)[i] for i in pick)
        y, z = modulate_frames(x, shift, scale), residual_frames(x, update, gate)
        return (
            ratio(restore(y), modulated, dtype=BF16),
            ratio(restore(z), residual, "elementwise", dtype=BF16),
        )

    assert all(r <= 1 for r in ratios(t))
    wrong = {
        "fixed frame everywhere": t[:, [0, 0, 0, 0]],
        "generated frame everywhere": t[:, [1, 1, 1, 1]],
        "one frame late": t[:, [3, 0, 1, 2]],
        "one frame early": t[:, [1, 2, 3, 0]],
        "first sample's timesteps": t[[0, 0]],
        "samples exchanged": t[[1, 0]],
    }
    if case == "all different":
        wrong["generated frames exchanged"] = t[:, [0, 2, 1, 3]]
    for name, value in wrong.items():
        assert all(r > 1 for r in ratios(value)), name
    assert all(r > 1 for r in ratios(t, pick=(0, 1, 2)))  # the attention sublayer
    assert ratios(t, pick=(4, 3, 5))[0] > 1  # shift and scale exchanged
    no_gate = residual_frames(x, update, torch.ones(VALUES, device=device))
    assert ratio(no_gate, residual, "elementwise", dtype=BF16) > 1

    def exchange(y, rows):  # [B, rows * columns, C] to [B, columns * rows, C]
        return y.unflatten(1, (rows, -1)).transpose(1, 2).flatten(1, 2)

    swapped = [exchange(y, FRAMES) for y in (x, update)]  # the frame is the fast token axis
    assert all(r > 1 for r in ratios(t, *swapped, restore=lambda y: exchange(y, SIZE)))


def test_low_energy_state(device, monkeypatch):
    """At an RMS of 1 a wrong epsilon stays far below the tier."""
    x = draw(40, *STATE, rms=2**-10, dtype=BF16).to(device)
    shift, scale = draw(41, *VALUES, rms=0.5).to(device), draw(42, *VALUES, rms=0.3).to(device)
    cotangent = draw(43, *STATE).to(device)
    expected = reference(reference_modulate, [x, shift, scale], cotangent)
    actual = run(modulate_frames, [x.float(), shift, scale], cotangent)
    check_tiers(actual, expected, ["reduction"] * 4)
    for eps in (1e-5, 1e-8):
        monkeypatch.setattr(
            modulation, "_layer_norm", lambda x, eps=eps: F.layer_norm(x, x.shape[-1:], eps=eps)
        )
        assert ratio(modulate_frames(x.float(), shift, scale), expected[0]) > 1, eps


def test_outer_autocast_changes_nothing(device):
    """The backward runs outside of the autocast, as PyTorch asks. Inside it, `mm` would be BF16."""
    t, layer = embed(TIMESTEPS["ai2v"]).to(device), adaln(device, BF16)
    x, update = (draw(seed, *STATE, dtype=BF16).to(device) for seed in (50, 51))
    cotangent = draw(52, *STATE, dtype=BF16).to(device)

    def sublayer(enabled):
        def call(x, update, t):
            with torch.autocast(device.type, dtype=BF16, enabled=enabled):
                probe = F.linear(t, layer[1].weight.float())
                assert probe.dtype == (BF16 if enabled else FP32)
                *_, shift, scale, gate = layer(t)
                return residual_frames(x, modulate_frames(update, shift, scale), gate)

        return run(call, [x, update, t], cotangent)

    check_rounded_once(sublayer(True), sublayer(False), [BF16, BF16, BF16, FP32])


@torch.no_grad()
def test_memory_layout_does_not_matter(device):
    """A transposed view and its contiguous copy give the same bits."""
    x, update = (draw(s, *STATE, dtype=BF16).mT.contiguous().mT.to(device) for s in (60, 61))
    shift, scale = (draw(s, *VALUES, rms=0.3).to(device) for s in (62, 63))
    assert not x.is_contiguous()
    copies = x.contiguous(), update.contiguous()
    assert torch.equal(modulate_frames(x, shift, scale), modulate_frames(copies[0], shift, scale))
    assert torch.equal(residual_frames(x, update, scale), residual_frames(*copies, scale))


def test_wrong_inputs_are_refused():
    """One case for each check: without that check, its case fails."""
    layer = adaln("cpu", BF16)
    t, x, v = draw(1, BATCH, FRAMES, EMBED), draw(2, *STATE, dtype=BF16), draw(3, *VALUES)

    def refused(message, call, *args, **kwargs):
        with pytest.raises(ValueError, match=message):
            call(*args, **kwargs)

    refused("timestep embedding", layer, t.to(BF16))  # an FSDP input cast makes one
    refused("timestep embedding", layer, t[0])
    refused("BF16 or FP32 input", layer[1], t.half())
    for dtype in (torch.float16, FP64, torch.int8):  # a cast to FP32 would hide them
        for name, parameter in layer[1].state_dict().items():
            wrong = {name: parameter.to(dtype)}
            refused(f"FP32 {name}", torch.func.functional_call, layer[1], wrong, (t,))
        norm = FP32LayerNorm(WIDTH)
        refused("FP32 input", norm, x.to(dtype))
        for name, parameter in norm.state_dict().items():
            wrong = {name: parameter.to(dtype)}
            refused(f"FP32 {name}", torch.func.functional_call, norm, wrong, (x,))

    def modulated(x, value, frames):
        modulate(x, value, value, frames=frames)

    def gated(x, value, frames):
        gated_residual(x, x, value, frames=frames)

    for call in (modulated, gated):
        refused("state", call, x.half(), v, FRAMES)
        refused("state", call, x[0], v, FRAMES)
        refused("whole frames", call, x[:, :SIZE], v[:, :1], True)
        refused("whole frames", call, x, v, 0)
        refused("whole frames", call, x[:, :0], v, FRAMES)
        refused("whole frames", call, x, v[:, [0, 1, 2, 3, 0]], 5)
        refused("must be FP32", call, x, v, 2)

    wrong_values = {
        "dtype": v.to(BF16),
        "frames": v[:, :1],  # the pinned code would use one frame's values for all frames
        "samples": v[:1],
        "width": v[..., :1],
        "device": v.to("meta"),
    }
    for name, wrong in wrong_values.items():
        refused("shift must be FP32", modulate, x, wrong, v, frames=FRAMES)
        refused("scale must be FP32", modulate, x, v, wrong, frames=FRAMES)
        refused("gate must be FP32", gated_residual, x, x, wrong, frames=FRAMES)
    for update in (x.float(), x[:, :, :1], x.to("meta")):
        refused("update", gated_residual, x, update, v, frames=FRAMES)
