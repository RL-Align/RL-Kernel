# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The audio attention of a block with its norm and AdaLN, for one speaker and one fixed latent.

The BF16 tier shows a wrong operand, frame or sample. Only the bits show where a value is rounded.
In FP32, the whole sublayer and its gradients are graded against FP64.
"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from rl_engine.models.longcat_video_avatar import audio_cross_attention as module
from rl_engine.models.longcat_video_avatar import head_attention, modulation
from rl_engine.models.longcat_video_avatar.audio_cross_attention import (
    AudioCrossAttention,
    audio_sublayer,
)
from rl_engine.models.longcat_video_avatar.audio_feature_projection import AudioFeatureProjection
from rl_engine.models.longcat_video_avatar.audio_window_indices import audio_window_indices
from rl_engine.models.longcat_video_avatar.modulation import (
    AdaLNModulation,
    FP32LayerNorm,
    gated_residual,
    modulate,
)
from rl_engine.validation.models.longcat_video_avatar.strict_profile import (
    check_strict_run,
    record_run,
    strict_environment,
)
from tests.models.longcat_video_avatar.test_block_mlp import differing, tier_ratio
from tests.models.longcat_video_avatar.test_head_attention import reference_norm, written_out_norm
from tests.models.longcat_video_avatar.test_modulation import (
    BF16,
    EMBED,
    FP32,
    FP64,
    STEPS,
    TIMESTEPS,
    draw,
    embed,
)

BATCH, FRAMES, SIZE, WIDTH, AUDIO, HEAD_DIM = 2, 4, 24, 512, 64, 128
ATTENTION = "audio_cross_attn."
TIER_RANGE, BITS_RANGE = (0.8, 1.2), (0.6, 2.1)  # of the head norm weights


class Sublayer(nn.Module):
    """The audio part of a block, under the names of the checkpoint."""

    def __init__(self, width, audio_width):
        super().__init__()
        self.audio_adaLN_modulation = AdaLNModulation(EMBED, width, 3)
        self.audio_cross_attn = AudioCrossAttention(
            width, audio_width, width // HEAD_DIM, audio_prenorm=False
        )
        self.pre_video_crs_attn_norm = FP32LayerNorm(width)

    def forward(self, x, audio, t, **changed):
        parts = {
            "norm": self.pre_video_crs_attn_norm,
            "attention": self.audio_cross_attn,
            "adaln": self.audio_adaLN_modulation,
        }
        return audio_sublayer(x, audio, t, frames=t.shape[1], **{**parts, **changed})


def draw_weights(device, width=WIDTH, audio_width=AUDIO, norm_range=TIER_RANGE, seed=200):
    """BF16 weights under the names of the checkpoint, so that every state has an RMS near 1."""
    with torch.device("meta"):
        shapes = {n: tuple(p.shape) for n, p in Sublayer(width, audio_width).named_parameters()}
    weights = {}
    for seed, (name, shape) in enumerate(shapes.items(), seed):
        if name.endswith(("q_norm.weight", "k_norm.weight")):
            low, high = norm_range
            value = torch.rand(shape, generator=torch.Generator().manual_seed(seed))
            value = low + (high - low) * value
        elif name.endswith("norm.weight"):
            value = 1 + draw(seed, *shape, rms=0.2)
        elif name.endswith("bias"):
            value = draw(seed, *shape, rms=0.1)
        else:
            value = draw(seed, *shape, rms=(0.6 if "adaLN" in name else 1) * shape[-1] ** -0.5)
        weights[name] = value.to(device, BF16)
    return weights


def draw_inputs(device, timesteps, width=WIDTH, audio_width=AUDIO, size=SIZE, seed=1):
    """The state, the audio tokens, the embedding and a cotangent."""
    batch, frames = len(timesteps), len(timesteps[0])
    x, cotangent = (draw(s, batch, frames * size, width, dtype=BF16) for s in (seed, seed + 1))
    audio = draw(seed + 2, batch, frames, 32, audio_width, dtype=BF16)
    x[0, 0, :4] = -0.0
    return [z.to(device) for z in (x, audio, embed(timesteps), cotangent)]


def make(weights):
    with torch.device("meta"):
        layer = Sublayer(
            weights["pre_video_crs_attn_norm.weight"].shape[0],
            weights[f"{ATTENTION}kv_linear.weight"].shape[1],
        )
    layer.load_state_dict(weights, assign=True)
    return layer.requires_grad_()


def ours(weights, x, audio, t):
    return torch.func.functional_call(make(weights), weights, (x, audio, t))


class Zeros(nn.Module):
    """A sublayer of the pinned block that adds nothing."""

    def __init__(self, count=1, pair=False):
        super().__init__()
        self.count, self.pair = count, pair

    def forward(self, x, *_, **__):
        zeros = x.new_zeros(*x.shape[:-1], self.count)
        return (zeros, None) if self.pair else zeros


def pinned(weights, x, audio, t):
    """``LongCatAvatarSingleStreamBlock.forward`` with only its audio part switched on."""
    dit = pytest.importorskip("longcat_video.modules.avatar.longcat_video_dit_avatar")
    (_, tokens, width), frames = x.shape, t.shape[1]
    with torch.device("meta"):
        block = dit.LongCatAvatarSingleStreamBlock(
            width,
            width // HEAD_DIM,
            4,
            EMBED,
            output_dim=audio.shape[-1],
            audio_prenorm=False,
            enable_flashattn2=True,
        )
    block.adaLN_modulation, block.pre_crs_attn_norm = Zeros(6 * width), nn.Identity()
    block.attn, block.cross_attn, block.ffn = Zeros(width, pair=True), Zeros(width), Zeros(width)
    assert block.state_dict().keys() == weights.keys()
    if x.device.type == "cpu":  # its autocast is for CUDA only
        weights = {n: w.float() if "adaLN" in n else w for n, w in weights.items()}
    args = x, None, t, None, (frames, 1, tokens // frames), 1
    kwargs = {"audio_hidden_states": audio.flatten(0, 1)}
    return torch.func.functional_call(block, weights, args, kwargs)


def written_out(weights, x, audio, t):
    """The same operators as in the pinned forward, for a machine without that package."""
    (batch, tokens, width), frames = x.shape, t.shape[1]
    size, heads = tokens // frames, width // HEAD_DIM

    def linear(x, name):
        return F.linear(x, *(weights[f"{ATTENTION}{name}.{part}"] for part in ("weight", "bias")))

    def head_norm(x, name):
        return written_out_norm(x, weights[f"{ATTENTION}{name}.weight"])

    weight, bias = (weights[f"audio_adaLN_modulation.1.{n}"].float() for n in ("weight", "bias"))
    shift, scale, gate = F.linear(F.silu(t[:, 1:]), weight, bias).unsqueeze(2).chunk(3, dim=-1)
    weight, bias = (weights[f"pre_video_crs_attn_norm.{n}"].float() for n in ("weight", "bias"))
    state = F.layer_norm(x.float(), (width,), weight, bias, 1e-6).to(BF16)
    q = linear(state[:, size:].reshape(-1, size, width), "q_linear")
    q = head_norm(q.view(-1, size, heads, HEAD_DIM).permute(0, 2, 1, 3), "q_norm")
    kv = linear(audio[:, 1:].reshape(-1, *audio.shape[2:]), "kv_linear")
    k, v = kv.view(len(kv), -1, 2, heads, HEAD_DIM).permute(2, 0, 3, 1, 4).unbind(0)
    update = head_attention.flash_attention(
        *(z.transpose(1, 2) for z in (q, head_norm(k, "k_norm"), v))
    )
    update = linear(update.reshape(-1, size, width), "proj").view(batch, -1, size, width)
    update = F.layer_norm(update.float(), (width,), None, None, 1e-6) * (scale + 1) + shift
    update = (gate * update.to(BF16)).view(batch, -1, width)
    zeros = torch.zeros(batch, size, width, dtype=BF16, device=x.device)
    return (x + torch.cat([zeros, update], dim=1)).to(BF16)


def linear(x, weight, bias):
    return x @ weight.mT + bias


def attention(q, k, v):
    """[N, H, S, D] to [N, S, H * D]."""
    scores = torch.einsum("nhqd,nhkd->nhqk", q, k) / HEAD_DIM**0.5
    return torch.einsum("nhqk,nhkd->nqhd", scores.softmax(-1), v).flatten(2)


def reference(weights, x, audio, t):
    """The sublayer in the dtype of its inputs, one frame of one sample at a time."""
    size, heads = x.shape[1] // t.shape[1], x.shape[-1] // HEAD_DIM

    def layer_norm(x):
        x = x - x.mean(-1, keepdim=True)
        return x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()

    def parameters(name):
        return weights[f"{name}.weight"], weights[f"{name}.bias"]

    def split(x):
        return x.unflatten(-1, (heads, HEAD_DIM)).transpose(0, 1)[None]

    def generated(x, audio, t):
        t = linear(t * torch.sigmoid(t), *parameters("audio_adaLN_modulation.1"))
        shift, scale, gate = t.chunk(3)
        weight, bias = parameters("pre_video_crs_attn_norm")
        q = linear(layer_norm(x) * weight + bias, *parameters(f"{ATTENTION}q_linear"))
        k, v = linear(audio, *parameters(f"{ATTENTION}kv_linear")).chunk(2, -1)
        q = reference_norm(split(q), weights[f"{ATTENTION}q_norm.weight"])
        k = reference_norm(split(k), weights[f"{ATTENTION}k_norm.weight"])
        update = linear(attention(q, k, split(v))[0], *parameters(f"{ATTENTION}proj"))
        return x + gate * (layer_norm(update) * (1 + scale) + shift)

    samples = []
    for x, audio, t in zip(x, audio, t, strict=True):
        first, *later = zip(x.split(size), audio, t, strict=True)
        samples.append(torch.cat([first[0], *(generated(*frame) for frame in later)]))
    return torch.stack(samples)


def trace(call, weights, x, audio, t, cotangent, dtype=None):
    """The output and the gradients of the state, the audio, the embedding and the weights."""
    leaves = [z.detach().to(dtype or z.dtype, copy=True) for z in (x, audio, t, *weights.values())]
    leaves = [z.requires_grad_() for z in leaves]
    output = call(dict(zip(weights, leaves[3:])), *leaves[:3])
    grads = torch.autograd.grad(output, leaves, cotangent.to(output.dtype))
    assert all(z.isfinite().all() and z.any() for z in (output, *grads))
    names = "output", *(f"gradient of {name}" for name in ("state", "audio", "t", *weights))
    return {n: z.detach() for n, z in zip(names, (output, *grads), strict=True)}


def check_tier(name, actual, expected, op_class="reduction"):
    """The tensor holds its tier, and wrong values of it miss it. Return the ratio."""
    judgment = "gradient_accuracy" if name.startswith("gradient") else "forward_accuracy"
    right = tier_ratio(actual, expected, op_class, judgment)
    assert right <= 1, (name, right)
    for factor in (0, 0.5, 1.1):
        assert tier_ratio(actual * factor, expected, op_class, judgment) > 1, (name, factor)
    return right


def test_operations_meet_their_tier(device, pinned_attention):
    """Each operation of the attention in BF16, graded on the tensors that it received.

    On the CPU, attention is a softmax: that part shows nothing about FlashAttention.
    """
    layer = make(draw_weights(device))
    x, audio, t, cotangent = draw_inputs(device, TIMESTEPS["ai2v"])
    seen = {}
    for name, part in layer.audio_cross_attn.named_children():
        part.register_forward_hook(
            lambda part, args, output, name=name: seen.__setitem__(
                name, [output, args[0], *part.parameters()]
            )
        )
    layer.audio_adaLN_modulation.register_forward_pre_hook(
        lambda _, args: seen.__setitem__("adaln", args[0].shape)
    )
    output = layer(x.requires_grad_(), audio.requires_grad_(), t)
    assert seen.pop("adaln") == (BATCH, FRAMES - 1, EMBED)
    assert list(seen) == ["q_linear", "kv_linear", "q_norm", "k_norm", "proj"]
    # Heads before tokens, as in the pinned code. The bits of a gradient can depend on it.
    for name, count in (("q_norm", SIZE), ("k_norm", 32)):
        frames = BATCH * (FRAMES - 1)
        assert seen[name][1].shape == (frames, WIDTH // HEAD_DIM, count, HEAD_DIM)
    tensors = [z for part in seen.values() for z in part]
    grads = iter(torch.autograd.grad(output, tensors, cotangent))
    grads = {name: [next(grads) for _ in part] for name, part in seen.items()}

    def values(kv):  # the second half of the key-value linear
        return kv[..., WIDTH:].unflatten(-1, (-1, HEAD_DIM)).transpose(1, 2)

    # The attention lies between the head norms and the last linear.
    for part in (seen, grads):
        inputs = part["q_norm"][0], part["k_norm"][0], values(part["kv_linear"][0])
        part["attention"] = [part["proj"][1], *inputs]
    calls = {
        "q_linear": linear,
        "kv_linear": linear,
        "q_norm": reference_norm,
        "k_norm": reference_norm,
        "attention": attention,
        "proj": linear,
    }
    for name, call in calls.items():
        actual, *inputs = seen[name]
        inputs = [z.detach().float().requires_grad_() for z in inputs]
        expected = call(*inputs)
        wanted = torch.autograd.grad(expected, inputs, grads[name][0].float())
        op_class = "attention" if name == "attention" else "reduction"
        ratios = [check_tier(name, actual.detach(), expected.detach(), op_class)]
        for i, (z, right) in enumerate(zip(grads[name][1:], wanted, strict=True)):
            ratios.append(check_tier(f"gradient {i} of {name}", z, right, op_class))
        print(f"{device.type} {name}:", [f"{r:.3f}" for r in ratios])


def test_fp32_sublayer_meets_the_fp32_tier(device, softmax_attention):
    """The value and every gradient against FP64. FlashAttention takes no FP32."""
    inputs = draw_weights(device), *draw_inputs(device, TIMESTEPS["all different"])
    actual = trace(ours, *inputs, dtype=FP32)
    expected = trace(reference, *inputs, dtype=FP64)
    for name, z in actual.items():
        print(f"{device.type} {name}: {check_tier(name, z, expected[name]):.3f}")


@pytest.mark.parametrize("case", TIMESTEPS)
def test_output_and_wrong_variants(device, pinned_attention, monkeypatch, case):
    weights = draw_weights(device)
    x, audio, t, _ = draw_inputs(device, TIMESTEPS[case])
    wide = {n: w.float() for n, w in weights.items()}
    expected = reference(wide, x.float(), audio.float(), t)
    actual = ours(weights, x, audio, t)
    print(f"{device.type} {case}: {check_tier('output', actual, expected):.3f}")

    layer = make(weights).requires_grad_(False)
    norm, attention = layer.pre_video_crs_attn_norm, layer.audio_cross_attn
    adaln = layer.audio_adaLN_modulation

    def input_modulated(x, audio, t):
        shift, scale, gate = adaln(t[:, 1:])
        state = modulate(norm(x)[:, SIZE:], shift, scale, frames=FRAMES - 1)
        update = attention(state, audio[:, 1:])
        later = gated_residual(x[:, SIZE:], update, gate, frames=FRAMES - 1)
        return torch.cat((x[:, :SIZE], later), 1)

    def all_frames(x, audio):
        audio = audio.flatten(1, 2)[:, None]
        return attention(x, audio.expand(-1, FRAMES - 1, -1, -1))

    def exchanged(t):
        shift, scale, gate = adaln(t)
        return scale, shift, gate

    def no_gate(t):
        shift, scale, gate = adaln(t)
        return shift, scale, torch.ones_like(gate)

    wrong = {
        "input modulated": input_modulated(x, audio, t),
        "shift and scale exchanged": layer(x, audio, t, adaln=exchanged),
        "no gate": layer(x, audio, t, adaln=no_gate),
        "timesteps of the frames before": layer(x, audio, t[:, [0, 0, 1, 2]]),
        "timestep of the fixed frame": layer(x, audio, t[:, [0, 0, 0, 0]]),
        "timesteps of the first sample": layer(x, audio, t[[0, 0]]),
        "tokens of all frames": layer(x, audio, t, attention=all_frames),
        "audio one frame late": layer(x, audio[:, [0, 0, 1, 2]], t),
        "audio of the first sample": layer(x, audio[[0, 0]], t),
        "no norm of the state": layer(x, audio, t, norm=lambda x: x),
        "norm without weight and bias": layer(x, audio, t, norm=FP32LayerNorm(WIDTH).to(device)),
        "no audio": x,
    }
    with monkeypatch.context() as patch:
        patch.setattr(modulation, "_layer_norm", lambda x: x)
        wrong["no norm of the update"] = layer(x, audio, t)
    for name, value in wrong.items():
        error = tier_ratio(value, expected, "reduction")
        print(f"  {name}: {error:.3g}")
        assert error > 1, name


def wide_modulate(x, shift, scale, *, frames):
    return modulate(x.float(), shift, scale, frames=frames)


def wide_residual(x, update, gate, *, frames):
    return gated_residual(x.float(), update, gate, frames=frames).to(BF16)


@pytest.mark.parametrize("wanted", [pinned, written_out])
@pytest.mark.parametrize(
    "timesteps, norm_range",
    [
        (TIMESTEPS["ai2v"], TIER_RANGE),
        (TIMESTEPS["all different"], BITS_RANGE),
        (TIMESTEPS["all different"][:1], BITS_RANGE),
    ],
    ids=["ai2v", "all different", "one sample"],
)
def test_branch_matches_bits(device, pinned_attention, monkeypatch, timesteps, norm_range, wanted):
    """The output and the gradients of the state, the audio, the embedding and each weight."""
    weights = draw_weights(device, norm_range=norm_range)
    inputs = weights, *draw_inputs(device, timesteps)
    expected = trace(wanted, *inputs)
    assert not differing(trace(ours, *inputs), expected)
    # The update must be rounded before the gate.
    monkeypatch.setattr(module, "modulate", wide_modulate)
    monkeypatch.setattr(module, "gated_residual", wide_residual)
    assert "output" in differing(trace(ours, *inputs), expected)


@pytest.mark.parametrize("device", ["cuda"], indirect=True)
@pytest.mark.parametrize("batch, size", [(2, 16), (1, 1560)])
@pytest.mark.parametrize("wanted", [pinned, written_out])
def test_full_width_matches_bits(device, pinned_attention, wanted, batch, size):
    """24 latent frames at the released width. One sample has the 1,560 tokens of a real frame."""
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 16 * 2**30:
        pytest.skip("requires 16 GiB of free GPU memory")
    weights = draw_weights(device, 4096, 768, BITS_RANGE)
    timesteps = [[0.0] + [step] * 23 for step in STEPS[:batch]]
    inputs = weights, *draw_inputs(device, timesteps, 4096, 768, size)
    assert not differing(trace(ours, *inputs), trace(wanted, *inputs))


def test_conditioning_latent(device, pinned_attention):
    """The tokens of the fixed first latent pass, and nothing of that latent acts on the others."""
    weights = draw_weights(device)
    x, audio, t, cotangent = draw_inputs(device, TIMESTEPS["all different"])
    result = trace(ours, weights, x, audio, t, cotangent)
    output = result["output"]
    assert torch.equal(output[:, :SIZE], x[:, :SIZE])
    # The pinned sum turns -0.0 into +0.0.
    assert x[0, 0, :4].signbit().all() and not output[0, 0, :4].signbit().any()
    assert torch.equal(result["gradient of state"][:, :SIZE], cotangent[:, :SIZE])
    for name in ("audio", "t"):
        gradient = result[f"gradient of {name}"]
        assert not gradient[:, 0].any() and gradient[:, 1:].flatten(2).any(-1).all(), name


@torch.no_grad()
def test_shifted_audio_window(device, pinned_attention):
    """The first latent that a shifted speech window changes, from the features to the state.

    The recording is longer than the video. If both ended together, the last windows would be
    clamped to the same frame, and a shift of them would change nothing.
    """
    frames, recorded = 1 + 4 * (FRAMES - 1), 20
    weights = draw_weights(device)
    x, _, t, _ = draw_inputs(device, TIMESTEPS["ai2v"])
    projection = AudioFeatureProjection(channels=16, intermediate_dim=32, output_dim=AUDIO)
    for seed, parameter in enumerate(projection.parameters(), 300):
        scale = parameter.shape[-1] ** -0.5 if parameter.ndim > 1 else 0.1
        parameter.copy_(draw(seed, *parameter.shape, rms=scale))
    projection.norm.weight.fill_(1)
    projection.to(device, BF16)
    features = draw(310, BATCH, recorded, 5, 16, dtype=BF16).to(device)
    windows = audio_window_indices(recorded, frames)
    late = audio_window_indices(recorded, frames, start_frame=1)

    def run(windows):
        return ours(weights, x, projection(features[:, windows]), t).unflatten(1, (FRAMES, SIZE))

    right = run(windows)

    def changed_latents(windows):
        equal = (run(windows) == right).flatten(2).all(-1)
        assert torch.equal(equal[0], equal[1])  # both samples
        return [latent for latent in range(FRAMES) if not equal[0, latent]]

    assert changed_latents(windows) == []
    assert changed_latents(late) == [1, 2, 3]  # the fixed latent has no audio
    for frame in range(1, frames):
        latent = 1 + (frame - 1) // 4
        shifted = torch.cat((windows[:frame], late[frame:]))
        assert changed_latents(shifted) == list(range(latent, FRAMES)), frame
        one = torch.cat((windows[:frame], late[frame : frame + 1], windows[frame + 1 :]))
        assert changed_latents(one) == [latent], frame


def test_strict_record(card, profile_id):
    pytest.importorskip("flash_attn")
    inputs = draw_weights(card), *draw_inputs(card, TIMESTEPS["ai2v"])
    required = {
        "flash_attn::_flash_attn_forward": 1,
        "flash_attn::_flash_attn_backward[deterministic]": 1,
    }

    def record():
        with strict_environment(profile_id), record_run(profile_id, "dit") as run:
            result = trace(ours, *inputs)
        check_strict_run(run.record, profile_id, "dit", required=required)
        return result, run.record

    (first, run), (second, _) = record(), record()
    assert not differing(first, second)
    norm = "aten::native_layer_norm"
    assert (run.routes[norm], run.dtypes[norm]) == (2, ["float32"])  # of the state and the update
    assert run.dtypes[f"{norm}_backward"] == ["float32"]


def test_names_and_shapes():
    """As in the released checkpoint, below ``blocks.N``."""
    with torch.device("meta"):
        layer = Sublayer(4096, 768)
    assert {name: tuple(z.shape) for name, z in layer.state_dict().items()} == {
        "audio_adaLN_modulation.1.weight": (12288, 512),
        "audio_adaLN_modulation.1.bias": (12288,),
        "audio_cross_attn.q_linear.weight": (4096, 4096),
        "audio_cross_attn.q_linear.bias": (4096,),
        "audio_cross_attn.q_norm.weight": (128,),
        "audio_cross_attn.k_norm.weight": (128,),
        "audio_cross_attn.kv_linear.weight": (8192, 768),
        "audio_cross_attn.kv_linear.bias": (8192,),
        "audio_cross_attn.proj.weight": (4096, 4096),
        "audio_cross_attn.proj.bias": (4096,),
        "pre_video_crs_attn_norm.weight": (4096,),
        "pre_video_crs_attn_norm.bias": (4096,),
    }


def test_wrong_inputs_are_refused(softmax_attention):
    """One case for each check. The stand-in attention takes what FlashAttention would refuse."""
    layer = make(draw_weights("cpu", 256, 16))
    x, audio, t, _ = draw_inputs("cpu", [[0.0, 1.0, 2.0]] * 2, 256, 16, size=4)
    attention = layer.audio_cross_attn
    parts = {
        "norm": layer.pre_video_crs_attn_norm,
        "attention": attention,
        "adaln": layer.audio_adaLN_modulation,
    }
    assert layer(x, audio, t).shape == x.shape

    def refused(message, call, *args, **kwargs):
        with pytest.raises(ValueError, match=message):
            call(*args, **kwargs)

    for state, tokens in ((x.float(), audio), (x, audio.float()), (x.half(), audio.half())):
        refused("one dtype", layer, state, tokens, t)
        refused("one dtype", attention, state, tokens)
    refused("timestep embedding", layer, x, audio, t.to(BF16))
    for wrong in (t[:, :2], t[:1], t[:, [0, 1, 2, 2]]):
        refused("2 samples of 3 frames", audio_sublayer, x, audio, wrong, frames=3, **parts)
    for wrong in (
        audio[:, :2],  # one generated frame takes the tokens of two
        audio[:1],
        audio.flatten(0, 1).unflatten(0, (3, 2)),  # as many tokens in all
        audio.flatten(0, 1),  # the layout of the pinned block
        audio[:, :, 0],
    ):
        refused("audio must be", layer, x, wrong, t)
    refused("audio must be", attention, x, audio[:1])
    for state in (x[0], x.unflatten(1, (3, -1))):
        refused("audio must be", layer, state, audio, t)
        refused("audio must be", attention, state, audio)
    refused("audio must be", attention, x, audio.flatten(0, 1))
    refused("whole frames", layer, x[:, :-1], audio, t)
    refused("whole frames", layer, x[:, :0], audio, t)
    refused("whole frames", attention, x[:, :-1], audio)
    refused("whole frames", attention, x, audio[:, :0])
    for frames in (1, 0, True, 3.0):
        refused("at least 2", audio_sublayer, x, audio, t, frames=frames, **parts)
    refused("at least 2", layer, x, audio[:, :1], t[:, :1])

    for prenorm in (True, None, 0, "false"):
        refused("audio_prenorm", AudioCrossAttention, 256, 16, 2, audio_prenorm=prenorm)
    with pytest.raises(TypeError, match="audio_prenorm"):
        AudioCrossAttention(256, 16, 2)
    for heads in (3, 0, -2):
        refused("heads", AudioCrossAttention, 256, 16, heads, audio_prenorm=False)
