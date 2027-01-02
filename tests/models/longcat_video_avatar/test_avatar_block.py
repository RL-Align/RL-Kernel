# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""One whole block: self-attention, text, audio and MLP in the pinned order.

The block in BF16 is compared by its bits with the pinned one. In FP32, with softmax attention, it
is graded against the formulas in FP64, and each wrong block misses the tier at its first wrong
sublayer. The tests of the sublayers grade the BF16 operations.

The text has 102 words in one sample and 7 in the other. From 32 words on, a mask of the text would
be all ones on the 32 audio tokens of a frame, and nothing would show that they share it.
"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from rl_engine.models.longcat_video_avatar import avatar_block, head_attention
from rl_engine.models.longcat_video_avatar.avatar_block import AvatarBlock
from rl_engine.models.longcat_video_avatar.distill_adapter_loader import DISTILL_TARGETS
from rl_engine.models.longcat_video_avatar.lora_target_map import TRAINING_TARGETS
from rl_engine.models.longcat_video_avatar.modulation import AdaLNModulation
from rl_engine.models.longcat_video_avatar.patch_and_rotary import Rotary3D
from rl_engine.models.longcat_video_avatar.video_latent_layout import VideoLatentLayout
from rl_engine.validation.models.longcat_video_avatar.strict_profile import (
    check_strict_run,
    record_run,
    strict_environment,
)
from tests.models.longcat_video_avatar import test_audio_cross_attention as audio_tests
from tests.models.longcat_video_avatar import test_block_mlp as mlp_tests
from tests.models.longcat_video_avatar import test_self_attention as self_tests
from tests.models.longcat_video_avatar import test_text_cross_attention as text_tests
from tests.models.longcat_video_avatar.test_block_mlp import differing, tier_ratio
from tests.models.longcat_video_avatar.test_head_attention import reference_norm
from tests.models.longcat_video_avatar.test_modulation import (
    BF16,
    FP32,
    FP64,
    draw,
    reference_adaln,
    reference_modulate,
    reference_residual,
)

LAYOUT, SIZE = self_tests.LAYOUT, self_tests.SIZE  # 5 latents of 4 x 6 tokens
FRAMES, HEAD_DIM, WORDS = LAYOUT.latent_shape[1], 128, (102, 7)
TIER_RANGE, BITS_RANGE = (0.8, 1.2), (0.6, 2.1)  # of the head norm weights
PARTS = {"attn": "self_attn", "cross_attn": "text_attn", "audio_cross_attn": "audio_attn"}
PARTS["ffn"] = "ffn"
STREAMS = [f"{name}.output" for name in (*PARTS.values(), "block")]


def draw_weights(device, width=512, audio_width=64, norms=TIER_RANGE):
    """BF16 weights under the names of the checkpoint, from the tests of the four sublayers."""
    attention = self_tests.draw_weights(device, width=width, norms=norms)
    weights = {
        **{f"attn.{name}": z for name, z in attention.items()},
        **text_tests.draw_weights(device, width, norms),
        **audio_tests.draw_weights(device, width, audio_width, norms),
        **mlp_tests.draw_weights(width, device),
    }
    del weights["attn.weight"]  # of a stand-in
    return weights


def draw_inputs(device, batch=2, layout=LAYOUT, width=512, audio_width=64):
    """The state, the text, the audio tokens, the timestep embedding and a cotangent."""
    _, frames, height, columns = layout.latent_shape
    steps = [torch.linspace(0, 999 - 124 * i, frames).tolist() for i in range(batch)]
    x, audio, t, cotangent = audio_tests.draw_inputs(
        device, steps, width, audio_width, height * columns // 4, seed=500
    )
    text = draw(510, batch, 512, width, dtype=BF16)
    for sample, words, zero in zip(text, WORDS, (0.0, -0.0)):  # the caption MLP gives both zeros
        sample[words:] = zero
    return x, text.to(device), audio, t, cotangent


def hook(block, index={}):
    """Collect the output of each sublayer, or its element ``index[name]`` where it is a tuple."""
    seen = {}

    def keep(name):
        def hook(_, args, output):
            seen[f"{PARTS[name]}.output"] = output[index[name]] if name in index else output

        return hook

    for name in PARTS:
        block.get_submodule(name).register_forward_hook(keep(name))
    return seen


def ours(weights, x, text, audio, t, layout=LAYOUT):
    width = x.shape[-1]
    with torch.device("meta"):
        block = AvatarBlock(width, width // HEAD_DIM, audio.shape[-1], audio_prenorm=False)
    seen = hook(block)
    args = block, weights, (x, text, audio, t, Rotary3D(layout, HEAD_DIM, device=x.device))
    output = torch.func.functional_call(*args)
    return {**seen, "block.output": output}


def pinned(weights, x, text, audio, t, layout=LAYOUT):
    dit = pytest.importorskip("longcat_video.modules.avatar.longcat_video_dit_avatar")
    batch, _, width = x.shape
    with torch.device("meta"):
        block = dit.LongCatAvatarSingleStreamBlock(
            width,
            width // HEAD_DIM,
            4,
            t.shape[-1],
            output_dim=audio.shape[-1],
            audio_prenorm=False,
            enable_flashattn2=True,
            cp_split_hw=[1, 1],
        )
    assert block.state_dict().keys() == weights.keys()
    # Self-attention also returns a map, and audio attention the zeros of the fixed latent.
    seen = hook(block, {"attn": 0, "audio_cross_attn": 1})
    if x.device.type == "cpu":  # its autocast is for CUDA only
        weights = {n: z.float() if "adaLN" in n else z for n, z in weights.items()}
    args = x, text.reshape(1, -1, width), t, [512] * batch, self_tests.grid(layout), 1
    kwargs = {"audio_hidden_states": audio.flatten(0, 1)}
    output = torch.func.functional_call(block, weights, args, kwargs)
    return {**seen, "block.output": output}


def reference(weights, x, text, audio, t):
    """The block from its formulas, in the dtype of its inputs."""

    def linear(x, name):
        return x @ weights[f"{name}.weight"].mT + weights.get(f"{name}.bias", 0)

    def adaln(t, name, count):
        values = reference_adaln(t, weights[f"{name}.1.weight"], weights[f"{name}.1.bias"])
        return values.unsqueeze(2).chunk(count, -1)

    def heads(x, norm=None):
        x = x.unflatten(-1, (-1, HEAD_DIM)).transpose(1, 2)
        return x if norm is None else reference_norm(x, weights[f"audio_cross_attn.{norm}.weight"])

    shift, scale, gate, *mlp = adaln(t, "adaLN_modulation", 6)
    own = {name: weights[f"attn.{name}"] for name in self_tests.WEIGHTS}
    video = self_tests.written_reference(own, reference_modulate(x, shift, scale))
    x = reference_residual(x, video, gate)

    words = text_tests.reference_update(weights, x, text)
    words = torch.cat((torch.zeros_like(x[:, :SIZE]), words), 1)
    x = x + words

    norm = [weights[f"pre_video_crs_attn_norm.{name}"] for name in ("weight", "bias")]
    state = reference_modulate(x, *(z.expand(*t.shape[:2], 1, -1) for z in (norm[1], norm[0] - 1)))
    q = linear(state[:, SIZE:].reshape(-1, SIZE, x.shape[-1]), "audio_cross_attn.q_linear")
    k, v = linear(audio[:, 1:].flatten(0, 1), "audio_cross_attn.kv_linear").chunk(2, -1)
    speech = audio_tests.attention(heads(q, "q_norm"), heads(k, "k_norm"), heads(v))
    speech = linear(speech, "audio_cross_attn.proj").reshape(len(x), -1, x.shape[-1])
    shift, scale, gate = adaln(t[:, 1:], "audio_adaLN_modulation", 3)
    later = reference_residual(x[:, SIZE:], reference_modulate(speech, shift, scale), gate)
    x = torch.cat((x[:, :SIZE], later), 1)

    shift, scale, gate = mlp
    state = reference_modulate(x, shift, scale)
    hidden = linear(state, "ffn.w1")
    hidden = linear(hidden * torch.sigmoid(hidden) * linear(state, "ffn.w3"), "ffn.w2")
    outputs = video, words, speech, hidden, reference_residual(x, hidden, gate)
    return dict(zip(STREAMS, outputs, strict=True))


def trace(call, weights, x, text, audio, t, cotangent, dtype=None, **kwargs):
    """The five streams and the gradients of the four inputs and the weights."""
    tensors = x, text, audio, t, *weights.values()
    leaves = [z.detach().to(dtype or z.dtype, copy=True).requires_grad_() for z in tensors]
    result = call(dict(zip(weights, leaves[4:])), *leaves[:4], **kwargs)
    assert sorted(result) == sorted(STREAMS)
    output = result["block.output"]
    grads = torch.autograd.grad(output, leaves, cotangent.to(output.dtype))
    names = (f"gradient of {name}" for name in ("state", "text", "audio", "t", *weights))
    result = {name: result[name] for name in STREAMS} | dict(zip(names, grads, strict=True))
    assert all(z.isfinite().all() and z.any() for z in result.values())
    return {name: z.detach().cpu() for name, z in result.items()}


def test_fp32_block_meets_the_tier(device, softmax_attention):
    """Each stream and gradient against FP64. FlashAttention takes no FP32."""
    inputs = draw_weights(device), *draw_inputs(device)
    actual = trace(ours, *inputs, dtype=FP32)
    expected = trace(reference, *inputs, dtype=FP64)
    assert len(expected) == 5 + 4 + 33
    for name, z in actual.items():
        print(f"{device.type} {name}: {audio_tests.check_tier(name, z, expected[name]):.3f}")


def mask_keys(patch, text_mask, audio_mask):
    """Drop the keys that the ``[B, 512]`` and ``[B, 32]`` masks turn off.

    No FlashAttention call of the block takes a mask. Audio is the call with 32 keys.
    """
    plain, packed = head_attention.flash_attention, head_attention.flash_attention_varlen

    def masked(q, k, v):
        if k.shape[1] != 32:
            return plain(q, k, v)
        kept = audio_mask.repeat_interleave(len(k) // len(audio_mask), 0)
        frames = zip(q.split(1), k.split(1), v.split(1), kept, strict=True)
        return torch.cat([plain(q, k[:, keep], v[:, keep]) for q, k, v, keep in frames])

    def masked_varlen(q, k, v, q_lens, k_lens):
        kept = text_mask.flatten()
        return packed(q, k[kept], v[kept], q_lens, text_mask.sum(1).tolist())

    patch.setattr(head_attention, "flash_attention", masked)
    patch.setattr(head_attention, "flash_attention_varlen", masked_varlen)


# The first stream that each wrong block has to change.
MISTAKES = {
    "text and audio swapped": "text_attn",
    "audio reads the state before the text": "audio_attn",
    "text attention without its norm": "text_attn",
    "audio attention without its norm": "audio_attn",
    "learned norms exchanged": "text_attn",
    "AdaLN of attention and MLP exchanged": "self_attn",
    "shift and scale of the MLP exchanged": "ffn",
    "gates exchanged": "text_attn",
    "height and width exchanged": "self_attn",
    "text of the other sample": "text_attn",
    "audio of the other sample": "audio_attn",
    "t of the other sample": "self_attn",
    "text mask on the audio": "audio_attn",
    "audio mask on the text": "text_attn",
    "text mask on both": "text_attn",
}


def make_mistake(name, patch, weights, inputs):
    """Change the shipped block, its weights or its inputs. Return the arguments of ``ours``."""
    weights, inputs, held = dict(weights), dict(zip(("x", "text", "audio", "t"), inputs)), []
    text, audio = avatar_block.add_text_attention, avatar_block.audio_sublayer
    order = {
        "AdaLN of attention and MLP exchanged": (3, 4, 5, 0, 1, 2),
        "shift and scale of the MLP exchanged": (0, 1, 2, 4, 3, 5),
        "gates exchanged": (0, 1, 5, 3, 4, 2),
    }.get(name)

    def hold(x, *args, **kwargs):
        held.append((x, args, kwargs))
        return x if name == "text and audio swapped" else text(x, *args, **kwargs)

    def late_text(x, *args, **kwargs):
        x, (_, args, kwargs) = audio(x, *args, **kwargs), held.pop()
        return text(x, *args, **kwargs)

    def early_audio(x, *args, **kwargs):
        before = held.pop()[0]
        return x + audio(before, *args, **kwargs) - before

    if name == "text and audio swapped":
        patch.setattr(avatar_block, "add_text_attention", hold)
        patch.setattr(avatar_block, "audio_sublayer", late_text)
    elif name == "audio reads the state before the text":
        patch.setattr(avatar_block, "add_text_attention", hold)
        patch.setattr(avatar_block, "audio_sublayer", early_audio)
    elif name.endswith("without its norm"):
        part, call = ("audio_sublayer", audio) if "audio" in name else ("add_text_attention", text)
        patch.setattr(avatar_block, part, lambda *a, **k: call(*a, **{**k, "norm": lambda x: x}))
    elif name == "learned norms exchanged":
        for part in ("weight", "bias"):
            one, other = f"pre_crs_attn_norm.{part}", f"pre_video_crs_attn_norm.{part}"
            weights[one], weights[other] = weights[other], weights[one]
    elif order:
        adaln = AdaLNModulation.forward

        def reordered(layer, t):
            values = adaln(layer, t)
            return [values[i] for i in order] if layer.count == 6 else values

        patch.setattr(AdaLNModulation, "forward", reordered)
    elif name == "height and width exchanged":
        inputs["layout"] = VideoLatentLayout(LAYOUT.frames, LAYOUT.width, LAYOUT.height)
    elif name.endswith("of the other sample"):
        inputs[name.split()[0]] = inputs[name.split()[0]].flip(0)
    else:
        words = inputs["text"].any(-1)
        speech = F.pad(torch.ones_like(words[:, :32]), (0, 480))
        masks = {
            "text mask on the audio": (torch.ones_like(words), words[:, :32]),
            "audio mask on the text": (speech, speech[:, :32]),
            "text mask on both": (words, words[:, :32]),
        }
        mask_keys(patch, *masks[name])
    return {"weights": weights, **inputs}


@torch.no_grad()
@pytest.mark.parametrize("name", MISTAKES)
def test_wrong_block_fails(device, softmax_attention, monkeypatch, name):
    """In FP32, on the forward that is shipped. The streams before the mistake stay right."""
    weights = {key: z.float() for key, z in draw_weights(device).items()}
    inputs = [z.float() for z in draw_inputs(device)[:4]]
    wide = {key: z.double() for key, z in weights.items()}
    expected = reference(wide, *(z.double() for z in inputs))

    wrong = ours(**make_mistake(name, monkeypatch, weights, inputs))
    ratios = [tier_ratio(wrong[stream], expected[stream], "reduction") for stream in STREAMS]
    print(f"{device.type} {name}:", [f"{ratio:.3g}" for ratio in ratios])
    first = STREAMS.index(f"{MISTAKES[name]}.output")
    assert all(ratio <= 1 for ratio in ratios[:first])
    assert ratios[first] > 1 and ratios[-1] > 1


@torch.no_grad()
def test_text_and_audio_keys_are_independent(device, pinned_attention, monkeypatch):
    """Other text with other word counts leaves the keys and values of the audio, and vice versa."""
    weights, (x, text, audio, t, _) = draw_weights(device), draw_inputs(device)
    other_text, other_audio = text.flip(0, 2), audio.flip(0, 3)
    other_text[:, 5:] = 0  # so that the longest prompt of the batch has fewer than 32 words
    plain, packed = head_attention.flash_attention, head_attention.flash_attention_varlen

    def keys(text, audio, shared):
        """The keys and values that reach FlashAttention, for the text and for the audio."""
        seen = {"text": [], "audio": []}

        def spy(q, k, v):
            if len(q) != len(x):  # self-attention has one row per sample
                seen["audio"] += [k, v]
            return plain(q, k, v)

        def packed_spy(q, k, v, *lengths):
            seen["text"] += [k, v]
            return packed(q, k, v, *lengths)

        with monkeypatch.context() as patch:
            patch.setattr(head_attention, "flash_attention", spy)
            patch.setattr(head_attention, "flash_attention_varlen", packed_spy)
            if shared:
                words = text.any(-1)
                mask_keys(patch, words, words[:, :32])
            output = ours(weights, x, text, audio, t)["block.output"]
            assert output.dtype == BF16
        return seen["text"], seen["audio"]

    def same(one, other):
        return len(one) == len(other) and all(map(torch.equal, one, other))

    of_text, of_audio = keys(text, audio, shared=False)
    assert [len(z) for z in of_text] == [2 * 512] * 2
    assert [z.shape[:2] for z in of_audio] == [(2 * (FRAMES - 1), 32)] * 2
    changed, kept = keys(other_text, audio, shared=False)
    assert same(kept, of_audio) and not same(changed, of_text)
    kept, changed = keys(text, other_audio, shared=False)
    assert same(kept, of_text) and not same(changed, of_audio)
    _, masked = keys(text, audio, shared=True)
    _, other_masked = keys(other_text, audio, shared=True)
    assert masked and not same(masked, other_masked)


@pytest.mark.parametrize("transposed", [False, True])  # the patch embedding gives such a view
@pytest.mark.parametrize("batch", [1, 2])
def test_pinned_block_matches_bits(device, pinned_attention, monkeypatch, batch, transposed):
    """The five streams and the gradients of the four inputs and the 33 weights."""
    weights = draw_weights(device, norms=BITS_RANGE)
    x, *inputs = draw_inputs(device, batch)
    inputs = weights, x.mT.contiguous().mT if transposed else x, *inputs
    expected = trace(pinned, *inputs)
    assert not differing(trace(ours, *inputs), expected)
    make_mistake("text and audio swapped", monkeypatch, weights, inputs[1:5])
    assert differing(trace(ours, *inputs), expected)[0] == "text_attn.output"


@pytest.mark.parametrize("device", ["cuda"], indirect=True)
@pytest.mark.parametrize(
    "layout, batch, free",
    [(VideoLatentLayout(93, 64, 64), 2, 8), (VideoLatentLayout(), 1, 32)],
    ids=["16 tokens per latent", "full grid"],
)
def test_full_width_matches_bits(device, pinned_attention, layout, batch, free):
    """24 latents at the released width, and the released grid of 1,560 tokens per latent."""
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < free * 2**30:
        pytest.skip(f"requires {free} GiB of free GPU memory")
    torch.cuda.reset_peak_memory_stats()
    inputs = draw_weights(device, 4096, 768, BITS_RANGE), *draw_inputs(
        device, batch, layout, 4096, 768
    )
    expected = trace(pinned, *inputs, layout=layout)
    assert not differing(trace(ours, *inputs, layout=layout), expected)
    print(f"peak: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


def test_strict_record(card, profile_id):
    """Four FlashAttention calls, and no other attention route.

    The whole BF16 block is only printed against the formulas in FP32: correct code can miss the
    tier there, and the tests of the sublayers grade each operation.
    """
    pytest.importorskip("flash_attn")
    inputs = draw_weights(card), *draw_inputs(card)
    calls = {
        f"flash_attn::_flash_attn_{name}{direction}": count
        for name, count in (("", 3), ("varlen_", 1))
        for direction in ("forward", "backward[deterministic]")
    }

    def record():
        with strict_environment(profile_id), record_run(profile_id, "dit") as run:
            result = trace(ours, *inputs)
        return result, run.record

    (first, run), (second, _) = record(), record()
    check_strict_run(run, profile_id, "dit", required=calls)
    assert not differing(first, second)
    for name, right in trace(reference, *inputs, dtype=FP32).items():
        if first[name].dtype == BF16:  # the gradient of t is FP32
            judgment = "gradient_accuracy" if name.startswith("gradient") else "forward_accuracy"
            print(f"BF16 {name}: {tier_ratio(first[name], right, 'reduction', judgment):.3f}")


def test_names_and_shapes():
    """The names and shapes that the sublayer tests pin, and the linears for the adapters."""
    with torch.device("meta"):
        block, own = AvatarBlock(audio_prenorm=False), self_tests.SelfAttention()
        parts = text_tests.Sublayer(4096), audio_tests.Sublayer(4096, 768), mlp_tests.Block(4096)
    expected = {name: z.shape for part in parts for name, z in part.state_dict().items()}
    del expected["attn.weight"]  # of a stand-in
    expected |= {f"attn.{name}": z.shape for name, z in own.state_dict().items()}
    assert {name: z.shape for name, z in block.state_dict().items()} == expected
    assert len(expected) == 33
    assert [block.get_submodule(name).heads for name in list(PARTS)[:3]] == [32] * 3
    for name in (*TRAINING_TARGETS, *DISTILL_TARGETS):
        if name.startswith("dit.blocks.0."):
            assert type(block.get_submodule(name.removeprefix("dit.blocks.0."))) is nn.Linear


def test_wrong_inputs_are_refused(softmax_attention):
    """The checks of the sublayers reach the caller."""
    weights, (x, text, audio, t, _) = draw_weights("cpu"), draw_inputs("cpu")
    right = {"x": x, "text": text, "audio": audio, "t": t}
    assert ours(weights, **right)["block.output"].shape == x.shape
    for wrong, message in (
        ({"t": t[:, 1:]}, "shift must be"),
        ({"t": t[:1]}, "shift must be"),
        ({"t": t.to(BF16)}, "timestep embedding"),
        ({"audio": audio[:, 1:]}, "audio must be"),
        ({"audio": audio[:1]}, "audio must be"),
        ({"audio": audio.float()}, "one dtype"),
        ({"audio": audio[:, :, :7]}, "expected 32 audio tokens"),
        ({"text": text[:1]}, "text must be"),
        ({"text": text[:, :102]}, "text must be"),
        ({"text": text.float()}, "text must be"),
        ({"x": x[:, :-SIZE]}, "whole frames"),
        ({"layout": VideoLatentLayout(13, 64, 96)}, "shift must be"),
        ({"layout": VideoLatentLayout(17, 64, 64)}, "tokens"),
    ):
        with pytest.raises(ValueError, match=message):
            ours(weights, **{**right, **wrong})
    with pytest.raises(ValueError, match="audio_prenorm"):
        AvatarBlock(512, 4, audio_prenorm=True)
    with pytest.raises(TypeError, match="audio_prenorm"):
        AvatarBlock(512, 4)
