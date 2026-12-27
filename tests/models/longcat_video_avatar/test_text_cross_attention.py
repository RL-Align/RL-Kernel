# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The text attention of a block with its norm and its residual without a gate.

The two samples have 102 and 37 words, and zeros up to 512 tokens. The BF16 tier shows a wrong
operand, sample or mask. Only the bits show where a value is rounded. In FP32, the whole sublayer
and its gradients are graded against FP64.
"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from rl_engine.models.longcat_video_avatar import head_attention
from rl_engine.models.longcat_video_avatar.modulation import FP32LayerNorm, gated_residual
from rl_engine.models.longcat_video_avatar.text_cross_attention import (
    TEXT_TOKENS,
    TextCrossAttention,
    add_text_attention,
)
from rl_engine.validation.models.longcat_video_avatar.strict_profile import (
    check_strict_run,
    record_run,
    strict_environment,
)
from tests.models.longcat_video_avatar.test_block_mlp import differing, tier_ratio
from tests.models.longcat_video_avatar.test_head_attention import (
    norm_rounded_once,
    reference_norm,
    same_bits,
    written_out_norm,
)
from tests.models.longcat_video_avatar.test_modulation import BF16, FP32, FP64, draw

FRAMES, SIZE, WIDTH, HEAD_DIM = 4, 24, 512, 128
WORDS = (102, 37)
TIER_RANGE, BITS_RANGE = (0.8, 1.2), (0.6, 2.1)  # of the head norm weights


class Sublayer(nn.Module):
    """The text part of a block, under the names of the checkpoint."""

    def __init__(self, width):
        super().__init__()
        self.pre_crs_attn_norm = FP32LayerNorm(width)
        self.cross_attn = TextCrossAttention(width, width // HEAD_DIM)

    def forward(self, x, text, frames=FRAMES, fixed_frames=1, **changed):
        parts = {"norm": self.pre_crs_attn_norm, "attention": self.cross_attn, **changed}
        return add_text_attention(x, text, frames=frames, fixed_frames=fixed_frames, **parts)

    def update(self, x, text, fixed_frames=1):
        """The output of the attention for the generated tokens."""
        update = self.cross_attn(
            self.pre_crs_attn_norm(x), text, frames=FRAMES, fixed_frames=fixed_frames
        )
        return update[:, fixed_frames * SIZE :]


def draw_weights(device, width=WIDTH, norm_range=TIER_RANGE, seed=400):
    """BF16 weights under the names of the checkpoint."""
    with torch.device("meta"):
        shapes = {name: tuple(p.shape) for name, p in Sublayer(width).named_parameters()}
    weights = {}
    for seed, (name, shape) in enumerate(shapes.items(), seed):
        if name.endswith(("q_norm.weight", "k_norm.weight")):
            low, high = norm_range
            value = torch.rand(shape, generator=torch.Generator().manual_seed(seed))
            value = low + (high - low) * value
        elif name.endswith("norm.weight"):
            value = 1 + draw(seed, *shape, rms=0.2)
        elif name.endswith("bias"):
            value = draw(seed, *shape, rms=0.3)
        else:  # the mean over 512 values is small
            value = draw(seed, *shape, rms=(2 if "proj" in name else 1) * width**-0.5)
        weights[name] = value.to(device, BF16)
    return weights


def draw_inputs(device, batch=2, width=WIDTH, tokens=FRAMES * SIZE, seed=1):
    """The state, the text and a cotangent."""
    x, cotangent = (draw(s, batch, tokens, width, dtype=BF16) for s in (seed, seed + 1))
    x = 2 * x + 1  # so that a missing norm and a norm without its weight are different mistakes
    text = draw(seed + 2, batch, TEXT_TOKENS, width, dtype=BF16)
    for i, words in enumerate(WORDS[:batch]):
        text[i, words:] = (0.0, -0.0)[i]  # the caption MLP gives both zeros
    return [z.to(device) for z in (x, text, cotangent)]


def make(weights):
    with torch.device("meta"):
        layer = Sublayer(len(weights["pre_crs_attn_norm.weight"]))
    layer.load_state_dict(weights, assign=True)
    return layer.requires_grad_()


def ours(weights, x, text, frames=FRAMES, fixed_frames=1):
    with torch.device("meta"):
        layer = Sublayer(x.shape[-1])
    return torch.func.functional_call(layer, weights, (x, text, frames, fixed_frames))


def pinned(weights, x, text, frames=FRAMES, fixed_frames=1):
    """The two modules and the sum of ``LongCatAvatarSingleStreamBlock.forward``."""
    attention = pytest.importorskip("longcat_video.modules.attention")
    blocks = pytest.importorskip("longcat_video.modules.blocks")
    batch, tokens, width = x.shape
    with torch.device("meta"):
        block = nn.Module()
        block.pre_crs_attn_norm = blocks.LayerNorm_FP32(width, eps=1e-6, elementwise_affine=True)
        block.cross_attn = attention.MultiHeadCrossAttention(
            width, width // HEAD_DIM, enable_flashattn2=True
        )
    assert block.state_dict().keys() == weights.keys()

    def forward(x, y, y_seqlen, shape):
        state = block.pre_crs_attn_norm(x)
        return x + block.cross_attn(state, y, y_seqlen, num_cond_latents=fixed_frames, shape=shape)

    block.forward = forward
    args = x, text.reshape(1, -1, width), [TEXT_TOKENS] * batch, (frames, 1, tokens // frames)
    return torch.func.functional_call(block, weights, args)


def written_out(weights, x, text, frames=FRAMES, fixed_frames=1):
    """The same operators as in the pinned forward, for a machine without that package."""
    (batch, tokens, width), fixed = x.shape, fixed_frames * (x.shape[1] // frames)

    def linear(x, name):
        return F.linear(x, *(weights[f"cross_attn.{name}.{part}"] for part in ("weight", "bias")))

    weight, bias = (weights[f"pre_crs_attn_norm.{part}"].float() for part in ("weight", "bias"))
    state = F.layer_norm(x.float(), (width,), weight, bias, 1e-6).to(BF16)
    q = linear(state[:, fixed:], "q_linear").view(1, -1, width // HEAD_DIM, HEAD_DIM)
    kv = linear(text.reshape(1, -1, width), "kv_linear")
    k, v = kv.view(1, -1, 2, width // HEAD_DIM, HEAD_DIM).unbind(2)
    q = written_out_norm(q, weights["cross_attn.q_norm.weight"])
    k = written_out_norm(k, weights["cross_attn.k_norm.weight"])
    lengths = [tokens - fixed] * batch, [TEXT_TOKENS] * batch
    update = head_attention.flash_attention_varlen(q[0], k[0], v[0], *lengths)
    update = linear(update.reshape(batch, -1, width), "proj")
    zeros = torch.zeros((batch, fixed, width), dtype=BF16, device=x.device)
    return x + torch.cat([zeros, update], dim=1)


def linear(x, weight, bias):
    return x @ weight.mT + bias


def attention(q, k, v):
    """[B, H, S, D] to [B, S, H * D]."""
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) / HEAD_DIM**0.5
    return torch.einsum("bhqk,bhkd->bqhd", scores.softmax(-1), v).flatten(2)


def reference_update(weights, x, text, fixed_frames=1, wrong=None):
    """The attention with its norm in the dtype of its inputs, one sample at a time."""

    def parameters(name):
        return weights[f"{name}.weight"], weights[f"{name}.bias"]

    def split(x):
        return x.unflatten(-1, (-1, HEAD_DIM)).transpose(0, 1)[None]

    updates = []
    for state, tokens, words in zip(x, text, WORDS):
        state = state[fixed_frames * SIZE :]
        state = state - state.mean(-1, keepdim=True)
        state = state / (state.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        weight, bias = parameters("pre_crs_attn_norm")
        q = linear(state * weight + bias, *parameters("cross_attn.q_linear"))
        weight, bias = parameters("cross_attn.kv_linear")
        kv = linear(tokens, weight, bias)
        if wrong == "words only":
            kv = kv[:words]
        k, v = kv.chunk(2, -1)
        q = reference_norm(split(q), weights["cross_attn.q_norm.weight"])
        k = reference_norm(split(k), weights["cross_attn.k_norm.weight"])
        updates.append(linear(attention(q, k, split(v))[0], *parameters("cross_attn.proj")))
    return torch.stack(updates)


def reference(weights, x, text, fixed_frames=1, wrong=None):
    fixed = fixed_frames * SIZE
    update = reference_update(weights, x, text, fixed_frames, wrong)
    return torch.cat((x[:, :fixed], x[:, fixed:] + update), 1)


def trace(call, weights, x, text, cotangent, dtype=BF16, **kwargs):
    """The output and the gradients of the state, the text and the weights."""
    leaves = [z.detach().to(dtype, copy=True).requires_grad_() for z in (x, text)]
    leaves += [z.detach().to(dtype, copy=True).requires_grad_() for z in weights.values()]
    output = call(dict(zip(weights, leaves[2:])), *leaves[:2], **kwargs)
    grads = torch.autograd.grad(output, leaves, cotangent.to(dtype))
    assert all(z.isfinite().all() and z.any() for z in (output, *grads))
    names = "output", *(f"gradient of {name}" for name in ("state", "text", *weights))
    return {name: z.detach() for name, z in zip(names, (output, *grads), strict=True)}


def tier(name, actual, expected, op_class):
    judgment = "gradient_accuracy" if name.startswith("gradient") else "forward_accuracy"
    return tier_ratio(actual, expected, op_class, judgment)


def check_tier(name, actual, expected, op_class):
    """The tensor holds its tier, and wrong values of it miss it. Return the ratio."""
    right = tier(name, actual, expected, op_class)
    assert right <= 1, (name, right)
    for factor in (0, 0.5, 1.1):
        assert tier(name, actual * factor, expected, op_class) > 1, (name, factor)
    return right


def only_words(call):
    """The attention call with a mask on the zeroed tokens, which the pinned code does not have."""

    def masked(q, k, v, q_lens, k_lens):
        assert k_lens == [TEXT_TOKENS] * len(q_lens)
        words = WORDS[: len(k_lens)]
        kept = [torch.arange(n) + i * TEXT_TOKENS for i, n in enumerate(words)]
        kept = torch.cat(kept).to(k.device)
        return call(q, k[kept], v[kept], q_lens, words)

    return masked


@torch.no_grad()
def test_zeroed_tokens_use_the_bias(device, pinned_attention, monkeypatch):
    """Their keys and values are those of the bias, normed with the weight of ``k_norm``.

    Without a rotation, exchanged ``q_norm`` and ``k_norm`` are the same function of the same
    weights, so no tier of the whole sublayer can show them. This test does.
    """
    weights, seen = draw_weights(device), []
    x, text, _ = draw_inputs(device)
    call = head_attention.flash_attention_varlen

    def spy(q, k, v, q_lens, k_lens):
        seen.append((k, v, q_lens, k_lens))
        return call(q, k, v, q_lens, k_lens)

    monkeypatch.setattr(head_attention, "flash_attention_varlen", spy)
    ours(weights, x, text)
    ((k, v, q_lens, k_lens),) = seen
    assert (q_lens, k_lens) == ([(FRAMES - 1) * SIZE] * 2, [TEXT_TOKENS] * 2)
    key, value = weights["cross_attn.kv_linear.bias"].view(2, -1, HEAD_DIM)
    key = written_out_norm(key, weights["cross_attn.k_norm.weight"])
    for actual, wanted in ((k, key), (v, value)):
        assert wanted.any(-1).all()
        for tokens, words in zip(actual.split(TEXT_TOKENS), WORDS, strict=True):
            assert same_bits(tokens[words:], wanted.expand(len(tokens) - words, -1, -1)).all()
            assert (tokens[:words] != wanted).any(-1).all()


def record_operations(layer, x, text, cotangent):
    """For each operation its output and inputs, and the gradients of all of them."""
    seen = {}
    hooks = [
        part.register_forward_hook(
            lambda part, args, output, name=name: seen.__setitem__(
                name, [output, args[0], *part.parameters()]
            )
        )
        for name, part in layer.cross_attn.named_children()
    ]
    output = layer(x.requires_grad_(), text.requires_grad_())
    for hook in hooks:
        hook.remove()
    assert seen.keys() == {"q_linear", "kv_linear", "q_norm", "k_norm", "proj"}
    tensors = [z for part in seen.values() for z in part]
    grads = iter(torch.autograd.grad(output, tensors, cotangent))
    grads = {name: [next(grads) for _ in part] for name, part in seen.items()}

    def values(kv):  # the second half of the key-value linear
        kv = kv[..., WIDTH:].reshape(len(x), TEXT_TOKENS, -1, HEAD_DIM)
        return kv.transpose(1, 2)

    # The attention lies between the head norms and the last linear.
    for part in (seen, grads):
        inputs = part["q_norm"][0], part["k_norm"][0], values(part["kv_linear"][0])
        part["attention"] = [part["proj"][1], *inputs]
    return seen, grads


def rounded_attention(q, k, v):
    return attention(q.float(), k.float(), v.float()).to(BF16)


def test_operations_meet_their_tier(device, pinned_attention):
    """Each BF16 operation, graded on the tensors that it received.

    The gradients of FlashAttention can miss the tier on these tensors, so they are printed, and a
    softmax on the same tensors has to hold it. They have the bits of the pinned module.
    """
    layer = make(draw_weights(device))
    seen, grads = record_operations(layer, *draw_inputs(device))
    softmax = [z.detach().requires_grad_() for z in seen["attention"][1:]]
    output = rounded_attention(*softmax)
    seen["softmax"] = [output, *softmax]
    d_output = grads["attention"][0]
    grads["softmax"] = [d_output, *torch.autograd.grad(output, softmax, d_output)]
    for name, call, op_class in (
        ("q_linear", linear, "reduction"),
        ("kv_linear", linear, "reduction"),
        ("q_norm", reference_norm, "reduction"),
        ("k_norm", reference_norm, "reduction"),
        ("proj", linear, "reduction"),
        ("softmax", attention, "attention"),
        ("attention", attention, "attention"),
    ):
        actual, *inputs = seen[name]
        inputs = [z.detach().float().requires_grad_() for z in inputs]
        expected = call(*inputs)
        wanted = torch.autograd.grad(expected, inputs, grads[name][0].float())
        ratios = [check_tier(name, actual.detach(), expected.detach(), op_class)]
        for i, (z, right) in enumerate(zip(grads[name][1:], wanted, strict=True)):
            grade = tier if (name, device.type) == ("attention", "cuda") else check_tier
            ratios.append(grade(f"gradient {i} of {name}", z, right, op_class))
        print(f"{device.type} {name}:", [f"{r:.3f}" for r in ratios])


def test_whole_sublayer_in_fp32(device, softmax_attention):
    """The value and every gradient against FP64. FlashAttention takes no FP32."""
    inputs = draw_weights(device), *draw_inputs(device)
    actual = trace(ours, *inputs, dtype=FP32)
    expected = trace(reference, *inputs, dtype=FP64)
    for name, z in actual.items():
        print(f"{device.type} {name}: {check_tier(name, z, expected[name], 'reduction'):.3f}")
    masked = trace(reference, *inputs, dtype=FP64, wrong="words only")
    # The gradient of the last bias is the sum of the cotangents, whatever the attention does.
    for name in expected.keys() - {"gradient of cross_attn.proj.bias"}:
        assert tier(name, masked[name].float(), expected[name], "reduction") > 1, name


@pytest.mark.parametrize("fixed_frames", [0, 1, 2])
def test_fixed_frames_get_zero(device, pinned_attention, fixed_frames):
    weights, fixed = draw_weights(device), fixed_frames * SIZE
    x, text, _ = draw_inputs(device)
    layer = make(weights)

    def attend(x, fixed_frames):
        return layer.cross_attn(x, text, frames=FRAMES, fixed_frames=fixed_frames).detach()

    update = attend(x, fixed_frames)
    zeros = torch.zeros_like(x[:, :fixed])
    assert same_bits(update[:, :fixed], zeros).all() and update[:, fixed:].any(-1).all()
    other = x.clone()
    other[:, :fixed] = other[:, :fixed].flip(-1) + 1
    assert torch.equal(attend(other, fixed_frames), update)


@torch.no_grad()
def test_residual_has_no_gate(device, pinned_attention):
    layer, seen = make(draw_weights(device)), {}
    x, text, _ = draw_inputs(device)
    x[:, :, :4] = -0.0  # the pinned sum turns -0.0 of a fixed token into +0.0
    layer.cross_attn.register_forward_hook(
        lambda _, args, output: seen.__setitem__("update", output)
    )
    layer.cross_attn.proj.register_forward_hook(
        lambda _, args, output: seen.__setitem__("hidden", args[0])
    )
    state, update = layer(x, text), seen["update"]
    assert update.dtype == BF16
    assert same_bits(state, (x.float() + update.float()).to(BF16)).all()
    assert not state[:, :SIZE, :4].signbit().any()

    gate = draw(9, len(x), FRAMES, 1, WIDTH).to(device)
    gated = gated_residual(x, update, gate, frames=FRAMES)
    assert not same_bits(state, gated)[:, SIZE:].all()
    weight, bias = (z.float() for z in layer.cross_attn.proj.parameters())
    unrounded = torch.cat(
        (update[:, :SIZE].float(), linear(seen["hidden"].float(), weight, bias)), 1
    )
    assert not same_bits(state, (x.float() + unrounded).to(BF16)).all()


@torch.no_grad()
def test_batch_of_two_prompts(device, pinned_attention, monkeypatch):
    """A sample alone and in a batch with another state and prompt, at the attention tier.

    The bits can differ, as in the pinned code. With a fixed latent, the tokens of a batch are no
    contiguous tensor, and the linear rounds before it adds the bias. The counts are printed.
    """
    weights = draw_weights(device)
    x, text, _ = draw_inputs(device)
    layer, seen = make(weights), {}
    for name, part in layer.cross_attn.named_children():
        part.register_forward_hook(
            lambda _, args, output, name=name: seen.__setitem__(name, output)
        )

    def run(*samples):
        samples = list(samples)
        update = layer.update(x[samples], text[samples])
        return update, dict(seen)

    wide = {name: z.float() for name, z in weights.items()}
    expected = reference_update(wide, x.float(), text.float())
    both, stages = run(0, 1)
    alone = []
    for i in (0, 1):
        (one,), parts = run(i)
        alone.append(one)
        errors = (
            check_tier("alone", one, expected[i], "attention"),
            check_tier("in the batch", both[i], expected[i], "attention"),
            check_tier("one against the other", both[i], one.float(), "attention"),
        )
        print(f"{device.type} sample {i}:", [f"{error:.3f}" for error in errors])
        for name, z in parts.items():
            count = (~same_bits(z.flatten(), stages[name].reshape(2, -1)[i])).sum().item()
            print(f"  {name}: {count} of {z.numel()} values have other bits")

    call = head_attention.flash_attention_varlen
    for name, wrong, samples in (
        ("words only", only_words(call), (0, 1)),
        ("one segment", lambda q, k, v, *_: call(q, k, v, [len(q)], [len(k)]), (0, 1)),
        (
            "prompts exchanged",
            lambda q, k, v, *n: call(q, k.roll(TEXT_TOKENS, 0), v.roll(TEXT_TOKENS, 0), *n),
            (0, 1),
        ),
        (
            "first prompt for both",
            lambda q, k, v, *n: call(q, *(z[:TEXT_TOKENS].repeat(2, 1, 1) for z in (k, v)), *n),
            (1,),
        ),
    ):
        monkeypatch.setattr(head_attention, "flash_attention_varlen", wrong)
        update, _ = run(0, 1)
        for i in samples:
            for right in (expected[i], alone[i].float()):
                error = tier_ratio(update[i], right, "attention")
                assert error > 1, (name, i)
            print(f"  {name}, sample {i}: {error:.3g}")


BIT_CASES = [(b, fixed, False) for b in (1, 2) for fixed in (0, 1, 2)] + [(2, 1, True)]


@pytest.mark.parametrize("wanted", [pinned, written_out])
@pytest.mark.parametrize("batch, fixed_frames, transposed", BIT_CASES)
def test_sublayer_matches_bits(
    device, pinned_attention, monkeypatch, batch, fixed_frames, transposed, wanted
):
    """The output and the gradients of the state, the text and each weight."""
    weights = draw_weights(device, norm_range=BITS_RANGE)
    inputs = draw_inputs(device, batch)
    x, text, cotangent = (z.mT.contiguous().mT if transposed else z for z in inputs)
    # Three frames of 32 tokens here, and four of 24 in the other tests.
    inputs, kwargs = (weights, x, text, cotangent), {"frames": 3, "fixed_frames": fixed_frames}
    expected = trace(wanted, *inputs, **kwargs)
    assert not differing(trace(ours, *inputs, **kwargs), expected)
    masked = only_words(head_attention.flash_attention_varlen)
    for change in (
        (head_attention, "flash_attention_varlen", masked),
        (head_attention.HeadRMSNorm, "forward", lambda norm, x: norm_rounded_once(x, norm.weight)),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(*change)
            assert "output" in differing(trace(ours, *inputs, **kwargs), expected), change


@pytest.mark.parametrize("device", ["cuda"], indirect=True)
@pytest.mark.parametrize("batch, size", [(2, 16), (1, 1560)])
@pytest.mark.parametrize("wanted", [pinned, written_out])
def test_full_width_matches_bits(device, pinned_attention, wanted, batch, size):
    """24 latent frames at the released width. One sample has the 1,560 tokens of a real frame."""
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 16 * 2**30:
        pytest.skip("requires 16 GiB of free GPU memory")
    weights = draw_weights(device, 4096, BITS_RANGE)
    inputs = weights, *draw_inputs(device, batch, 4096, 24 * size)
    expected = trace(wanted, *inputs, frames=24)
    assert not differing(trace(ours, *inputs, frames=24), expected)


def test_strict_record(card, profile_id, monkeypatch):
    pytest.importorskip("flash_attn")
    inputs = draw_weights(card), *draw_inputs(card)
    required = {
        "flash_attn::_flash_attn_varlen_forward": 1,
        "flash_attn::_flash_attn_varlen_backward[deterministic]": 1,
    }

    def record():
        with strict_environment(profile_id), record_run(profile_id, "dit") as run:
            result = trace(ours, *inputs)
        return result, run.record

    (first, run), (second, _) = record(), record()
    check_strict_run(run, profile_id, "dit", required=required)
    assert not differing(first, second)
    norm = "aten::native_layer_norm"
    assert (run.routes[norm], run.dtypes[norm]) == (1, ["float32"])
    assert run.dtypes[f"{norm}_backward"] == ["float32"]


def test_names_and_shapes():
    """As in the released checkpoint, below ``blocks.N``."""
    with torch.device("meta"):
        layer, attention = Sublayer(4096), TextCrossAttention()
    assert attention.heads == 32 and attention.proj.weight.shape == (4096, 4096)
    assert {name: tuple(z.shape) for name, z in layer.state_dict().items()} == {
        "pre_crs_attn_norm.weight": (4096,),
        "pre_crs_attn_norm.bias": (4096,),
        "cross_attn.q_linear.weight": (4096, 4096),
        "cross_attn.q_linear.bias": (4096,),
        "cross_attn.kv_linear.weight": (8192, 4096),
        "cross_attn.kv_linear.bias": (8192,),
        "cross_attn.q_norm.weight": (128,),
        "cross_attn.k_norm.weight": (128,),
        "cross_attn.proj.weight": (4096, 4096),
        "cross_attn.proj.bias": (4096,),
    }


def test_wrong_inputs_are_refused(softmax_attention):
    """One case for each check. The stand-in attention takes what FlashAttention would refuse."""
    layer = make(draw_weights("cpu", 256))
    x, text, _ = draw_inputs("cpu", width=256, tokens=8)
    attention = layer.cross_attn
    assert layer(x, text).shape == x.shape

    def refused(message, x, text, frames=FRAMES, fixed_frames=1):
        with pytest.raises(ValueError, match=message):
            attention(x, text, frames=frames, fixed_frames=fixed_frames)

    for wrong in (
        text[:, : max(WORDS)],  # trimmed to the longest prompt
        text[:1],  # one prompt for two states
        text.reshape(1, -1, 256),  # packed, as the pinned block takes it
        text[0],
        text.float(),
        text.to("meta"),
    ):
        refused("text must be", x, wrong)
    refused("text must be", x.float(), text)
    refused("BF16 or FP32", x.half(), text.half())
    refused("BF16 or FP32", x[0], text)
    for frames in (3, 0, -4, 4.0, True):
        refused("whole frames", x, text, frames=frames, fixed_frames=0)
    refused("whole frames", x[:, :0], text)
    for fixed_frames in (4, -1, 1.0, True, None):
        refused("fixed_frames must be", x, text, fixed_frames=fixed_frames)
    for wrong in (x[:, :-1], x[:, :1], x.to("meta"), x.float()):  # the sum would broadcast [:, :1]
        with pytest.raises(ValueError, match="the update must be"):
            layer(x, text, attention=lambda *_, wrong=wrong, **__: wrong)
    for width, heads in [(512, 3), (512, 0), (512, -4)]:
        with pytest.raises(ValueError, match="heads"):
            TextCrossAttention(width, heads)
