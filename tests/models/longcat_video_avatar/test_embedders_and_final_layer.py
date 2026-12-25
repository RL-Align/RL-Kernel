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
    FinalLayer,
    TimestepEmbedder,
    _timestep_angles,
)
from rl_engine.models.longcat_video_avatar.modulation import modulate
from rl_engine.models.longcat_video_avatar.schedule_phase_plan import SchedulePhasePlan
from rl_engine.models.longcat_video_avatar.video_latent_layout import VideoLatentLayout
from rl_engine.validation.models.longcat_video_avatar.strict_probe import error_over_tier
from rl_engine.validation.models.longcat_video_avatar.strict_profile import (
    StrictProfileError,
    check_strict_run,
    current_profile_id,
    record_run,
    strict_environment,
)
from tests.models.longcat_video_avatar.test_modulation import (
    check_rounded_once,
    draw,
    reference_adaln,
    reference_modulate,
    run,
)

BF16, FP32, FP64 = torch.bfloat16, torch.float32, torch.float64
BATCH, FRAMES, SIZE, WORDS = 2, 4, 6, 16  # SIZE is the number of tokens per frame
EMBED, WIDTH = 512, 128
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


def call_with(layer, weights, *args, **kwargs):
    return functional_call(layer, dict(zip(layer.state_dict(), weights, strict=True)), args, kwargs)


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
    angles, expected = _timestep_angles(t, 128), reference_angles(t)
    assert angles.dtype == FP32
    error = ratio(angles, expected, op="elementwise")
    # The frequencies come from the CPU: `exp` can have other bits on the card.
    assert torch.equal(angles.cpu(), _timestep_angles(t.cpu(), 128))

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
                return call_with(layer, weights, t)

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
        return call_with(layer, weights, tokens, mask)[0]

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
            "one word too many": layer(tokens, F.pad(mask[:, :-1], (1, 0), value=1)),
            "one word too few": layer(tokens, F.pad(mask[:, 1:], (0, 1))),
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


def final_layer_inputs(device, dtype):
    """The state has a mean, so that the norm matters, and frame 0 has the embedding of zero."""
    layer = load(FinalLayer(WIDTH), 40, device, dtype)
    state = (draw(50, BATCH, FRAMES * SIZE, WIDTH) + 0.5).to(BF16).to(device, dtype)
    embedding = load(TimestepEmbedder(), 0, device)(frame_timesteps(3).to(device)).detach()
    return layer, state, embedding, draw(51, BATCH, FRAMES * SIZE, 64).to(device)


def reference_final_layer(x, embedding, weight, bias, adaln_weight, adaln_bias):
    values = reference_adaln(embedding, adaln_weight, adaln_bias).unsqueeze(2)
    return linear(reference_modulate(x, *values.chunk(2, -1)), weight, bias)


def test_final_layer(device):
    def call(layer):
        def head(x, embedding, *weights):
            return call_with(layer, weights, x, embedding, frames=FRAMES)

        return head

    # Without the inner rounding, everything holds the FP32 tier.
    layer, state, embedding, cotangent = final_layer_inputs(device, FP32)
    inputs = [state, embedding, *layer.parameters()]
    expected = reference(reference_final_layer, inputs, cotangent)
    actual = run(call(layer), inputs, cotangent)
    check_tiers("final layer, FP32 state", actual, expected, FP32)

    # The released model rounds the modulated state to BF16. The linear after it runs in FP32.
    layer, state, embedding, _ = final_layer_inputs(device, BF16)
    inputs = [state, embedding, *layer.parameters()]
    output, seen = record_layers(layer, lambda: layer(state, embedding, frames=FRAMES))
    rounded = seen[layer.linear][0].detach()
    assert rounded.dtype == BF16 and output.dtype == FP32
    weight, bias = layer.linear.parameters()
    exact = linear(rounded.double(), weight.double(), bias.double()).detach()
    with torch.no_grad():
        shift, scale = layer.adaLN_modulation(embedding)
        check_tiers("final linear on its BF16 input", [output], [exact], FP32)
        unrounded = modulate(state.float(), shift, scale, frames=FRAMES)
        assert ratio(layer.linear(unrounded), exact) > 1
        assert ratio(F.linear(rounded, weight, bias), exact) > 1

    actual = run(call(layer), inputs, cotangent)
    assert [value.dtype for value in actual] == [FP32, BF16, FP32] + [BF16] * 4
    check_tiers("final layer, BF16 state", actual, expected, BF16)
    with torch.no_grad():
        plain = state.float().unflatten(1, (FRAMES, -1)) * (scale + 1) + shift
        wrong = {
            "one frame late": layer(state, embedding.roll(1, 1), frames=FRAMES),
            "samples exchanged": layer(state, embedding.flip(0), frames=FRAMES),
            "first sample's embedding": layer(state, embedding[[0, 0]], frames=FRAMES),
            "shift and scale exchanged": layer.linear(modulate(state, scale, shift, frames=FRAMES)),
            "no norm": layer.linear(plain.flatten(1, 2)),
        }
        for name, value in wrong.items():
            assert ratio(value, expected[0], BF16) > 1, name


def modules(caption_sizes=(), final_layer_sizes=()):
    parts = {
        "t_embedder": TimestepEmbedder(),
        "y_embedder": CaptionEmbedder(*caption_sizes),
        "final_layer": FinalLayer(*final_layer_sizes),
    }
    return torch.nn.ModuleDict(parts)


class Spy(torch.nn.Module):
    """Stands for the blocks of the pinned model: keeps their inputs and returns a chosen state."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, x, text, embedding, text_lengths, *_):
        assert x.shape == self.state.shape
        self.seen = text, embedding, text_lengths
        return self.state


PINNED_CASES = {
    "one sample": (VideoLatentLayout(9, 64, 96), 256, 192, 16, 1),
    "two samples": (VideoLatentLayout(9, 64, 96), 256, 192, 16, 2),
    "full width": (VideoLatentLayout(93, 128, 128), 4096, 4096, 512, 2),
}


@pytest.mark.parametrize("case", PINNED_CASES)
def test_pinned_model_has_these_bits(device, case):
    """The whole forward of the pinned model. On the CPU, its FP32 parts need FP32 weights."""
    vendor = pytest.importorskip("longcat_video.modules.avatar.longcat_video_dit_avatar")
    layout, width, channels, words, batch = PINNED_CASES[case]
    _, frames, height, columns = layout.latent_shape
    dtype = BF16 if device.type == "cuda" else FP32
    pinned = vendor.LongCatVideoAvatarTransformer3DModel(
        hidden_size=width,
        depth=0,
        num_heads=width // 128,
        caption_channels=channels,
        cp_split_hw=(1, 1),
        text_tokens_zero_pad=True,
        audio_block=5,
        audio_channel=8,
        intermediate_dim=8,
        output_dim=8,
    ).to(device, dtype)
    native = load(modules([channels, width], [width]), 60, device, dtype)
    missing, unexpected = pinned.load_state_dict(native.state_dict(), strict=False)
    assert not unexpected and all(x.startswith(("x_embedder.", "audio_proj.")) for x in missing)

    tokens = height * columns // 4 * frames
    state = draw(80, batch, tokens, width, dtype=BF16).to(device, dtype).requires_grad_()
    # A transposed view: the memory layout of the text may not matter.
    text = draw(81, batch, 1, channels, words, dtype=BF16).to(device, dtype).mT.requires_grad_()
    mask = (torch.arange(words) < torch.tensor([[words // 3], [words - 3]])[:batch]).long()
    mask = mask.to(device)
    leaves = [text, state, *native.parameters()]
    pinned_leaves = [text, state, *(pinned.get_parameter(n) for n in native.state_dict())]
    cotangents = [draw(82, batch, words, width, dtype=BF16).to(device, dtype)]
    cotangents.append(draw(83, batch, tokens, 64).to(device))
    for step in range(8) if width < 4096 else (3,):
        t = SCHEDULE[(step + 3 * torch.arange(batch)) % 8, None].expand(-1, frames - 1)
        t = F.pad(t, (1, 0)).to(device)
        pinned.blocks = torch.nn.ModuleList([Spy(state)])
        expected = pinned(
            torch.zeros(batch, *layout.latent_shape, device=device),
            t if dtype == BF16 else t.to(BF16),  # it rounds them to the dtype of its weights
            text,
            mask,
            num_cond_latents=1,
            audio_embs=torch.zeros(batch, 4 * frames - 3, 5, 5, 8, device=device),
        )
        pinned_text, pinned_embedding, lengths = pinned.blocks[0].seen

        embedding = native["t_embedder"](t)
        tokens_out, attended = native["y_embedder"](text, mask)
        patches = native["final_layer"](state, embedding, frames=frames)
        assert attended.sum(1).tolist() == lengths
        gradients = torch.autograd.grad([tokens_out, patches], leaves, cotangents)
        actual = [embedding, tokens_out.flatten(0, 1)[None], layout.unpack(patches), *gradients]
        pinned_cotangents = [cotangents[0].flatten(0, 1)[None], layout.unpack(cotangents[1])]
        gradients = torch.autograd.grad([pinned_text, expected], pinned_leaves, pinned_cotangents)
        expected = [pinned_embedding, pinned_text, expected, *gradients]
        assert len(actual) == 17
        for i, (x, y) in enumerate(zip(actual, expected, strict=True)):
            assert x.dtype == y.dtype and x.any(), (step, i)
            assert torch.equal(x, y) and torch.equal(x.signbit(), y.signbit()), (step, i)


def test_strict_record(card, monkeypatch):
    """The profile lists BF16 and FP32 for the DiT, so each module's dtypes are checked here."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        profile_id = current_profile_id()
    except StrictProfileError as error:
        pytest.skip(str(error))
    frames, size, width, words = 24, 64, 4096, 512
    embedder = load(TimestepEmbedder(), 0, card)
    caption = load(CaptionEmbedder(width, width), 20, card)
    head = load(FinalLayer(width), 40, card)
    t = F.pad(SCHEDULE[3].expand(1, frames - 1), (1, 0)).to(card)
    text = draw(30, 1, 1, words, width, dtype=BF16).to(card)
    mask = (torch.arange(words, device=card) < 100).long()[None]
    state = draw(50, 1, frames * size, width, dtype=BF16).to(card)
    embedding = embedder(t).detach()

    linears = ["aten::addmm", "aten::mm"]
    norm = ["aten::native_layer_norm", "aten::native_layer_norm_backward"]
    cases = {
        "embedder": (embedder, lambda: embedder(t), [], linears, "float32"),
        "caption": (caption, lambda text: caption(text, mask)[0], [text], linears, "bfloat16"),
        "final layer": (
            head,
            lambda state, embedding: head(state, embedding, frames=frames),
            [state, embedding],
            linears + norm,
            "float32",
        ),
    }
    for name, (module, call, inputs, routes, dtype) in cases.items():
        results = []
        for _ in range(2):
            leaves = [x.detach().clone().requires_grad_() for x in inputs]
            with strict_environment(profile_id), record_run(profile_id, "dit") as record:
                output = call(*leaves)
                cotangent = torch.ones_like(output)
                gradients = torch.autograd.grad(output, [*leaves, *module.parameters()], cotangent)
            check_strict_run(record.record, profile_id, "dit", required={})
            dtypes = record.record.dtypes
            found = {x: dtypes[x] for x in linears + norm if x in dtypes}
            assert found == dict.fromkeys(routes, [dtype]), name
            results.append([output, *gradients])
        assert all(map(torch.equal, *results)), name


def test_names_and_shapes():
    """The names and shapes in the header of the released checkpoint."""
    with torch.device("meta"):
        state = modules().state_dict()
    assert {name: tuple(x.shape) for name, x in state.items()} == {
        "t_embedder.mlp.0.weight": (512, 256),
        "t_embedder.mlp.0.bias": (512,),
        "t_embedder.mlp.2.weight": (512, 512),
        "t_embedder.mlp.2.bias": (512,),
        "y_embedder.y_proj.0.weight": (4096, 4096),
        "y_embedder.y_proj.0.bias": (4096,),
        "y_embedder.y_proj.2.weight": (4096, 4096),
        "y_embedder.y_proj.2.bias": (4096,),
        "final_layer.linear.weight": (64, 4096),
        "final_layer.linear.bias": (64,),
        "final_layer.adaLN_modulation.1.weight": (8192, 512),
        "final_layer.adaLN_modulation.1.bias": (8192,),
    }


@pytest.mark.parametrize("dtype", [BF16, FP32], ids=["bf16", "fp32"])
def test_outer_autocast(device, dtype):
    """The backward runs outside of the autocast, as PyTorch asks."""
    embedder = load(TimestepEmbedder(), 0, device, dtype)
    caption, tokens, mask, text_cotangent = caption_inputs(device, dtype)
    head, state, embedding, cotangent = final_layer_inputs(device, dtype)
    t = frame_timesteps(3).to(device)
    cases = {
        "embedder": (embedder, [t], embedding),
        "caption": (lambda tokens: caption(tokens, mask)[0], [tokens], text_cotangent),
        "final layer": (lambda *x: head(*x, frames=FRAMES), [state, embedding], cotangent),
    }
    for name, (call, inputs, dy) in cases.items():

        def under_autocast(*leaves):
            with torch.autocast(device.type, dtype=BF16):
                assert F.linear(state.float(), head.linear.weight.float()).dtype == BF16
                return call(*leaves)

        results = run(call, inputs, dy), run(under_autocast, inputs, dy)
        for x, y in zip(*results, strict=True):
            assert x.dtype == y.dtype and torch.equal(x, y), name


def test_wrong_inputs_are_refused():
    """One case for each check: without that check, its case fails."""
    cpu = torch.device("cpu")
    embedder = load(TimestepEmbedder(), 0, cpu)
    caption, tokens, mask, _ = caption_inputs(cpu, BF16)
    head, state, embedding, _ = final_layer_inputs(cpu, BF16)
    t = frame_timesteps(3)

    def refused(message, call, *args, **kwargs):
        with pytest.raises(ValueError, match=message):
            call(*args, **kwargs)

    refused("timesteps", embedder, t[:, 1])  # the pinned model would use it for frame 0 too
    refused("timesteps", embedder, t[..., None])
    refused("timesteps", embedder, t.long())

    refused("text states like the weights", caption, tokens.float(), mask)
    for dtype in (torch.float16, FP64):  # a cast of the whole model makes one
        refused(
            "BF16 or FP32", load(CaptionEmbedder(96, WIDTH), 20, cpu, dtype), tokens.to(dtype), mask
        )
    refused("text states and", caption, tokens[:, 0], mask)
    refused("text states and", caption, tokens, mask[..., None])
    refused("text states and", caption, tokens.expand(-1, 2, -1, -1), mask)
    refused("text states and", caption, tokens, mask[:1])  # it would broadcast
    refused("text states and", caption, tokens, mask[:, :1])
    refused("int64 mask", caption, tokens, mask.float())
    refused("zeros and ones", caption, tokens, mask * 2)
    negative, late = mask.clone(), mask.clone()
    negative[1, -1], late[1, -1] = -1, 1
    refused("zeros and ones", caption, tokens, negative)
    refused("padding before a word", caption, tokens, late)
    refused("padding before a word", caption, tokens, 1 - mask)
    refused("padding before a word", caption, tokens, mask.flip(1))
    assert not caption(tokens, torch.zeros_like(mask))[0].any()  # the pinned model accepts it

    refused("state in .*bfloat16 like the weights", head, state.float(), embedding, frames=FRAMES)
    wide = final_layer_inputs(cpu, FP32)[0]
    refused("state in .*float32 like the weights", wide, state, embedding, frames=FRAMES)
    refused("timestep embedding", head, state, embedding.to(BF16), frames=FRAMES)
    refused("shift must be FP32", head, state, embedding[:, :1], frames=FRAMES)
    refused("shift must be FP32", head, state, embedding[:1], frames=FRAMES)
    refused("shift must be FP32", head, state, embedding, frames=2)
    refused("whole frames", head, state[:, 1:], embedding, frames=FRAMES)
