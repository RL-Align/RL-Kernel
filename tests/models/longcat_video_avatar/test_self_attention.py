# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Video self-attention of one LongCat block, and the isolation of its conditioning latent.

The module in FP32 is graded against FP64, each BF16 operation against FP32, and the BF16 module
is compared by its bits with the pinned one. On the CPU, FP32 softmax attention takes the place of
FlashAttention, so there the ratios of attention say nothing about FlashAttention.
"""

import sys

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from rl_engine.models.longcat_video_avatar import head_attention, self_attention
from rl_engine.models.longcat_video_avatar.patch_and_rotary import Rotary3D
from rl_engine.models.longcat_video_avatar.self_attention import SelfAttention
from rl_engine.models.longcat_video_avatar.video_latent_layout import VideoLatentLayout
from rl_engine.validation.models.longcat_video_avatar.strict_profile import (
    StrictProfileError,
    check_strict_run,
    record_run,
    strict_environment,
)
from tests.models.longcat_video_avatar.test_block_mlp import differing, tier_ratio
from tests.models.longcat_video_avatar.test_head_attention import reference_norm
from tests.models.longcat_video_avatar.test_modulation import BF16, FP32, draw, run
from tests.models.longcat_video_avatar.test_patch_and_rotary import reference_angles

WIDTH, HEADS, HEAD_DIM = 512, 4, 128
LAYOUT = VideoLatentLayout(frames=17, height=64, width=96)  # 5 latents of 4 x 6 tokens
GRID, SIZE, TOKENS = (5, 4, 6), 24, 120
WEIGHTS = ("qkv.weight", "qkv.bias", "q_norm.weight", "k_norm.weight", "proj.weight", "proj.bias")
NAMES = ("output", "gradient of x", *(f"gradient of {name}" for name in WEIGHTS))
ONES, RELEASED = (1.0, 1.0), (0.6, 2.1)  # the released norm weights have an RMS of 0.80 to 2.06
# What FlashAttention 2 holds at the BF16 tier on the inputs of this test for norm weights of a
# released size, out of "output", "dQ", "dK" and "dV". The other ones are only printed. With the
# released weights and other inputs, dV can miss the tier too.
HELD_FOR_RELEASED_NORMS = ("output", "dV")
CARD = pytest.mark.parametrize("device", ["cuda"], indirect=True)


def grid(layout):
    _, frames, height, width = layout.latent_shape
    return frames, height // 2, width // 2


def draw_weights(device, dtype=BF16, *, width=WIDTH, norms=RELEASED, seed=0):
    """BF16 weights that give Q, K, V and the output an RMS near 1."""

    def norm(seed):
        values = torch.rand(HEAD_DIM, generator=torch.Generator().manual_seed(seed))
        return norms[0] + (norms[1] - norms[0]) * values

    values = (
        draw(seed * 50 + 1, 3 * width, width, rms=width**-0.5),
        draw(seed * 50 + 2, 3 * width, rms=0.1),
        norm(seed * 50 + 3),
        norm(seed * 50 + 4),
        draw(seed * 50 + 5, width, width, rms=width**-0.5),
        draw(seed * 50 + 6, width, rms=0.1),
    )
    return {name: x.to(BF16).to(device, dtype) for name, x in zip(WEIGHTS, values, strict=True)}


def make_inputs(device, dtype=BF16, *, layout=LAYOUT, batch=2, seed=0, **kwargs):
    """The weights, the state and the cotangent."""
    weights = draw_weights(device, dtype, seed=seed, **kwargs)
    shape = (batch, torch.Size(grid(layout)).numel(), len(weights["proj.bias"]))
    x, cotangent = (draw(seed * 50 + i, *shape, dtype=BF16).to(device, dtype) for i in (8, 9))
    return weights, x, cotangent


def make_module(weights):
    width = len(weights["proj.bias"])
    with torch.device("meta"):
        module = SelfAttention(width, width // HEAD_DIM)
    module.load_state_dict(weights, assign=True)
    return module.requires_grad_()


def ours(weights, x, layout=LAYOUT):
    with torch.device("meta"):
        module = SelfAttention(x.shape[-1], x.shape[-1] // HEAD_DIM)
    rotary = Rotary3D(layout, HEAD_DIM, device=x.device)
    return torch.func.functional_call(module, weights, (x, rotary))


def trace(call, weights, x, cotangent, **kwargs):
    """The output and the gradients of the state and all weights, by name."""

    def values(x, *leaves):
        return call(dict(zip(weights, leaves)), x, **kwargs)

    result = run(values, (x, *weights.values()), cotangent)
    assert all(z.isfinite().all() and z.any() for z in result)
    return {name: z.cpu() for name, z in zip(NAMES, result, strict=True)}


def softmax(q, k, v):
    """Attention over [B, H, S, D] with the output [B, S, H * D], as ``attend`` has it."""
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) / HEAD_DIM**0.5
    return torch.einsum("bhqk,bhkd->bqhd", scores.softmax(-1), v).flatten(2)


def rotate(x, angles):
    """Turn each adjacent pair of [B, H, S, D] by the angle of its token."""
    turned = torch.view_as_complex(x.unflatten(-1, (-1, 2)).contiguous()) * torch.polar(
        torch.ones_like(angles), angles
    )
    return torch.view_as_real(turned).flatten(-2)


def written_reference(weights, x, wrong=None):
    """The attention from its definition in one precision, or with one named mistake."""
    w_qkv, b_qkv, w_q, w_k, w_proj, b_proj = (weights[name] for name in WEIGHTS)
    tokens = x @ w_qkv.mT + b_qkv
    if wrong == "heads before Q, K and V":
        q, k, v = tokens.unflatten(-1, (HEADS, 3, HEAD_DIM)).unbind(-2)
    else:
        q, k, v = (z.unflatten(-1, (HEADS, HEAD_DIM)) for z in tokens.chunk(3, -1))
    if wrong == "Q and K exchanged":
        q, k = k, q
    if wrong == "norm weights exchanged":
        w_q, w_k = w_k, w_q
    if wrong == "norm over the full width":
        q, k = (z / (z.square().mean((-2, -1), keepdim=True) + 1e-6).sqrt() for z in (q, k))
        q, k = q * w_q, k * w_k
    elif wrong != "no norm":
        q, k = reference_norm(q, w_q), reference_norm(k, w_k)
    q, k, v = (z.transpose(1, 2) for z in (q, k, v))

    angles = reference_angles(*GRID, x.dtype).to(x.device)
    late = torch.cat((angles[:SIZE], angles[:-SIZE]))  # the generated tokens from time 0 again
    if wrong != "no rotation":
        q = rotate(q, late if wrong == "no temporal offset" else angles)
        k = k if wrong == "K not rotated" else rotate(k, angles)
        v = rotate(v, angles) if wrong == "V rotated" else v

    size = 2 * SIZE if wrong == "two conditioning latents" else SIZE
    first = q[:, :, :size], k[:, :, :size], v[:, :, :size]
    if wrong == "one call for all tokens":
        first = q[:, :, :size], k, v
    rest = q[:, :, size:], k, v
    if wrong == "no conditioning keys":
        rest = q[:, :, size:], k[:, :, size:], v[:, :, size:]
    return torch.cat((softmax(*first), softmax(*rest)), 1) @ w_proj.mT + b_proj


MISTAKES = (
    "one call for all tokens",
    "no conditioning keys",
    "two conditioning latents",
    "no temporal offset",
    "no rotation",
    "K not rotated",
    "V rotated",
    "Q and K exchanged",
    "heads before Q, K and V",
    "norm weights exchanged",
    "norm over the full width",
    "no norm",
)


@pytest.mark.parametrize("seed", range(4))
def test_module_meets_the_fp32_tier(device, softmax_attention, seed):
    weights, x, cotangent = make_inputs(device, FP32, seed=seed)
    actual = trace(ours, weights, x, cotangent)
    wide = {name: z.double() for name, z in weights.items()}
    expected = trace(written_reference, wide, x.double(), cotangent.double())
    for name, right in expected.items():
        judgment = "forward_accuracy" if name == "output" else "gradient_accuracy"
        error = tier_ratio(actual[name], right, "attention", judgment)
        print(f"FP32 module, seed {seed}, {name}: {error:.4f}")
        assert error <= 1, name
        for factor in (0, 0.5, 1.1):
            assert tier_ratio(actual[name] * factor, right, "attention", judgment) > 1, name
    with torch.no_grad():
        for wrong in MISTAKES:
            output = written_reference(wide, x.double(), wrong).float().cpu()
            assert tier_ratio(output, expected["output"], "attention") > 1, wrong


class Recorder:
    """The tensors between the operations of one call of the real module."""

    def __init__(self, module, rotary, patch):
        self.module, self.rotary, self.seen, self.calls = module, rotary, {}, []
        self.layout, self.cos = rotary.layout, rotary.cos
        for name, part in module.named_children():
            part.register_forward_hook(
                lambda _, args, output, name=name: self.seen.__setitem__(name, (args[0], output))
            )
        attend = self_attention.attend

        def spy(*qkv):
            output = attend(*qkv)
            self.calls.append((qkv, output))
            return output

        patch.setattr(self_attention, "attend", spy)

    def __call__(self, q, k):
        output = self.rotary(q, k)
        self.seen["rotation"] = (q, k), output
        return output


@pytest.mark.parametrize("norms", [ONES, RELEASED])
def test_each_operation_meets_its_tier(device, pinned_attention, monkeypatch, norms):
    """Each BF16 operation is graded on the tensors that it received inside the module.

    The whole BF16 module is only printed: where gradients cancel, correct code misses the tier.
    """
    weights, x, cotangent = make_inputs(device, norms=norms)
    module, x = make_module(weights), x.requires_grad_()
    recorder = Recorder(module, Rotary3D(LAYOUT, HEAD_DIM, device=device), monkeypatch)
    output = module(x, recorder)
    w_qkv, b_qkv, w_q, w_k, w_proj, b_proj = parameters = [
        module.get_parameter(name) for name in WEIGHTS
    ]
    (_, qkv), (raw_q, q), (raw_k, k) = (recorder.seen[n] for n in ("qkv", "q_norm", "k_norm"))
    joined = recorder.seen["proj"][0]
    (turned_q, turned_k) = recorder.seen["rotation"][1]
    (first, first_out), (rest, rest_out) = recorder.calls

    def backward(output, inputs, cotangent):
        return torch.autograd.grad(output, inputs, cotangent, retain_graph=True)

    # Every cotangent is the module's own tensor: the bits of a backward can depend on its layout.
    d_joined, d_first_out, d_rest_out, d_turned_q, d_turned_k, d_q, d_k, d_raw_q, d_raw_k, d_qkv = (
        backward(
            output,
            (joined, first_out, rest_out, turned_q, turned_k, q, k, raw_q, raw_k, qkv),
            cotangent,
        )
    )
    d_first, d_rest = backward(first_out, first, d_first_out), backward(rest_out, rest, d_rest_out)
    d_w_q, d_w_k = backward(q, (w_q,), d_q)[0], backward(k, (w_k,), d_k)[0]
    dx, *d_linear = backward(qkv, (x, w_qkv, b_qkv), d_qkv)
    d_proj = backward(output, (w_proj, b_proj), cotangent)
    whole = backward(output, (x, *parameters), cotangent)

    # The operations below are all that the module does.
    _, _, d_v = (z.transpose(1, 2) for z in d_qkv.unflatten(-1, (3, HEADS, HEAD_DIM)).unbind(2))
    sums = [d.clone() for d in d_rest[1:]]
    for total, part in zip(sums, d_first[1:], strict=True):
        total[:, :, :SIZE] += part
    for actual, expected in (
        (joined, torch.cat((first_out, rest_out), 1)),
        (d_joined, torch.cat((d_first_out, d_rest_out), 1)),
        (d_turned_q, torch.cat((d_first[0], d_rest[0]), 2)),
        (d_turned_k, sums[0]),
        (d_v, sums[1]),
        (d_q, backward(turned_q, (q,), d_turned_q)[0]),
        (d_k, backward(turned_k, (k,), d_turned_k)[0]),
        (d_raw_q, backward(q, (raw_q,), d_q)[0]),
        (d_raw_k, backward(k, (raw_k,), d_k)[0]),
        *zip(whole, (dx, *d_linear, d_w_q, d_w_k, *d_proj), strict=True),
    ):
        assert torch.equal(actual, expected)

    def linear(x, weight, bias):
        return x @ weight.mT + bias

    def rotation(x):
        return rotate(x, reference_angles(*GRID, FP32).to(device))

    def grade(call, inputs, cotangent, actual, op_class):
        wide = run(call, [z.detach().float() for z in inputs], cotangent)
        for i, (z, right) in enumerate(zip(actual, wide, strict=True)):
            z, judgment = z.detach(), "gradient_accuracy" if i else "forward_accuracy"
            yield [tier_ratio(z * f, right, op_class, judgment) for f in (1, 0, 0.5, 1.1)]

    def check(name, *args, held=None):
        names = ("output", *(f"gradient {i}" for i in range(len(args[1]))))
        if name.startswith("attention"):
            names = ("output", "dQ", "dK", "dV")
        for part, (error, *wrong) in zip(names, grade(*args), strict=True):
            print(f"BF16 {device.type}, norms {norms}, {name}, {part}: {error:.3f}")
            if held is None or part in held:
                assert error <= 1, (name, part)
                assert all(ratio > 1 for ratio in wrong), (name, part, wrong)

    check("qkv", linear, (x, w_qkv, b_qkv), d_qkv, (qkv, dx, *d_linear), "reduction")
    check("q_norm", reference_norm, (raw_q, w_q), d_q, (q, d_raw_q, d_w_q), "reduction")
    check("k_norm", reference_norm, (raw_k, w_k), d_k, (k, d_raw_k, d_w_k), "reduction")
    projected = output, d_joined, *d_proj
    check("proj", linear, (joined, w_proj, b_proj), cotangent, projected, "reduction")
    for name, z, turned, d_turned, d_z, seed in (
        ("rotation of Q", q, turned_q, d_turned_q, d_q, 20),
        ("rotation of K", k, turned_k, d_turned_k, d_k, 21),
    ):
        inside = f"{name} inside the module"
        check(inside, rotation, (z,), d_turned, (turned, d_z), "elementwise")
        free = draw(seed, *z.shape, dtype=BF16).to(device)
        check(name, rotation, (z,), free, (turned, *backward(turned, z, free)), "elementwise")

    held = HELD_FOR_RELEASED_NORMS if (norms, device.type) == (RELEASED, "cuda") else None

    def rounded_softmax(q, k, v):
        return softmax(q.float(), k.float(), v.float()).to(BF16)

    for name, inputs, d_output, actual in (
        ("attention of the conditioning latent", first, d_first_out, (first_out, *d_first)),
        ("attention of the generated latents", rest, d_rest_out, (rest_out, *d_rest)),
    ):
        check(name, softmax, inputs, d_output, actual, "attention", held=held)
        # On the same tensors a softmax holds the tier, so a miss is FlashAttention's.
        simple = run(rounded_softmax, inputs, d_output)
        check(f"{name} as softmax", softmax, inputs, d_output, simple, "attention")
    exchanged = first_out, d_first[1], d_first[0], d_first[2]
    ratios = list(grade(softmax, first, d_first_out, exchanged, "attention"))
    assert ratios[1][0] > 1 and ratios[2][0] > 1

    wide = {name: z.float() for name, z in weights.items()}
    expected = trace(written_reference, wide, x.detach().float(), cotangent.float())
    for i, (z, right) in enumerate(zip((output, *whole), expected.values(), strict=True)):
        judgment = "gradient_accuracy" if i else "forward_accuracy"
        error = tier_ratio(z.detach().cpu(), right, "attention", judgment)
        distance = (z.detach().cpu().float() - right).norm() / right.norm()
        print(
            f"BF16 {device.type}, norms {norms}, module, {NAMES[i]}: {error:.3f}, L2 {distance:.2e}"
        )


def pinned(weights, x, layout=LAYOUT):
    avatar = pytest.importorskip("longcat_video.modules.avatar.attention")
    width = x.shape[-1]
    with torch.device("meta"):
        module = avatar.Attention(
            width, width // HEAD_DIM, enable_flashattn2=True, cp_split_hw=[1, 1]
        )
    options = {"shape": grid(layout), "num_cond_latents": 1}
    output, _ = torch.func.functional_call(module, weights, (x,), options)
    return output


def written_out(weights, x, layout=LAYOUT):
    """The same operators as in the pinned forward, for a machine without that package."""
    from flash_attn import flash_attn_func

    (batch, tokens, width), frames = x.shape, grid(layout)[0]
    heads, size = width // HEAD_DIM, tokens // frames
    # The pinned table rounds each inverse frequency first. A division gives other angles.
    positions = torch.cartesian_prod(*(torch.arange(n, dtype=FP32) for n in grid(layout)))
    phase = torch.cat(
        [
            position[:, None] * (1.0 / 10000 ** (torch.arange(0, d, 2, dtype=FP32) / d))
            for position, d in zip(positions.unbind(1), (44, 42, 42), strict=True)
        ],
        dim=1,
    )
    phase = phase.repeat_interleave(2, -1).to(x.device)
    cos, sin = phase.cos(), phase.sin()

    def norm(z, weight):
        wide = z.float()
        normed = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + 1e-6)
        return normed.type_as(z) * weight

    def half(z):
        a, b = z.unflatten(-1, (-1, 2)).unbind(-1)
        return torch.stack((-b, a), -1).flatten(-2)

    def turn(z):
        # The order counts: with ``half`` first, autograd adds the two gradients in another memory
        # layout, and the norm's backward sums them to other bits.
        wide = z.float()
        return (wide * cos + half(wide) * sin).type_as(z)

    def attention(q, k, v):
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        y = flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=HEAD_DIM**-0.5)
        return y.transpose(1, 2)

    qkv = F.linear(x, weights["qkv.weight"], weights["qkv.bias"])
    q, k, v = qkv.view(batch, tokens, 3, heads, HEAD_DIM).permute(2, 0, 3, 1, 4).unbind(0)
    q, k = turn(norm(q, weights["q_norm.weight"])), turn(norm(k, weights["k_norm.weight"]))
    first = attention(*(z[:, :, :size].contiguous() for z in (q, k, v)))
    rest = attention(q[:, :, size:].contiguous(), k, v)
    joined = torch.cat((first, rest), 2).contiguous().transpose(1, 2).reshape(x.shape)
    return F.linear(joined, weights["proj.weight"], weights["proj.bias"])


def check_bits(reference, inputs, patch, **kwargs):
    """Our module has the bits of ``reference``, and one rounding of the norm has other bits."""
    expected = trace(reference, *inputs, **kwargs)
    assert not differing(trace(ours, *inputs, **kwargs), expected)

    def rounded_once(norm, x):
        wide = x.float()
        scale = torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + 1e-6)
        return (wide * scale * norm.weight).to(x.dtype)

    with patch.context() as patch:
        patch.setattr(head_attention.HeadRMSNorm, "forward", rounded_once)
        assert "output" in differing(trace(ours, *inputs, **kwargs), expected)


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("reference", [pinned, written_out])
def test_module_matches_bits(device, pinned_attention, monkeypatch, reference, batch, transposed):
    weights, x, cotangent = make_inputs(device, batch=batch)
    if transposed:
        x = x.mT.contiguous().mT
    check_bits(reference, (weights, x, cotangent), monkeypatch)


@CARD
@pytest.mark.parametrize("reference", [pinned, written_out])
def test_module_of_full_width_matches_bits(device, pinned_attention, monkeypatch, reference):
    """24 latents of 16 tokens at width 4,096 and 32 heads."""
    layout = VideoLatentLayout(93, 64, 64)
    inputs = make_inputs(device, layout=layout, width=4096)
    check_bits(reference, inputs, monkeypatch, layout=layout)


@CARD
@pytest.mark.parametrize("reference", [pinned, written_out])
def test_full_grid_matches_bits(device, pinned_attention, reference):
    """24 latents of 1,560 tokens, one sample."""
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 16 * 2**30:
        pytest.skip("requires 16 GiB of free GPU memory")
    layout = VideoLatentLayout()
    inputs = make_inputs(device, layout=layout, width=4096, batch=1)
    expected = trace(reference, *inputs, layout=layout)
    assert not differing(trace(ours, *inputs, layout=layout), expected)


@CARD
def test_released_call_has_the_same_output(device):
    """The released backward may not repeat, so its gradients are only printed."""
    pytest.importorskip("flash_attn")
    inputs = make_inputs(device)
    actual, expected = trace(ours, *inputs), trace(pinned, *inputs)
    assert "output" not in differing(actual, expected)
    for name, right in expected.items():
        distance = (actual[name].float() - right.float()).norm() / right.float().norm()
        count = (actual[name] != right).sum().item()
        print(f"released call, {name}: {count} of {right.numel()} differ, L2 {distance:.2e}")


def test_conditioning_latent_attends_to_itself(device, pinned_attention):
    weights, x, cotangent = make_inputs(device)
    module = make_module(weights)
    other_generated, other_fixed = x.clone(), x.clone()
    other_generated[:, SIZE:] = draw(30, *x[:, SIZE:].shape, dtype=BF16).to(device)
    other_fixed[:, SIZE - 1] = draw(31, *x[:, 0].shape, dtype=BF16).to(device)

    def isolated(rotary):
        """Whether the output of the first latent, and its gradient, ignore the other tokens."""
        leaf = x.clone().requires_grad_()
        first = module(leaf, rotary)[:, :SIZE]
        grad = torch.autograd.grad(first, leaf, cotangent[:, :SIZE])[0]
        assert grad[:, :SIZE].any(-1).all()
        same = torch.equal(module(other_generated, rotary)[:, :SIZE], first)
        return same, not grad[:, SIZE:].any()

    rotary = Rotary3D(LAYOUT, HEAD_DIM, device=device)
    assert isolated(rotary) == (True, True)
    with torch.no_grad():
        changed = module(other_fixed, rotary) != module(x, rotary)
    assert changed.any(-1).all()  # each token, of both groups
    rotary.layout = VideoLatentLayout(9, 64, 160)  # as many tokens, but 40 per latent
    assert isolated(rotary) == (False, False)


def test_other_routes_are_refused(monkeypatch):
    inputs = make_inputs("cpu")[:2]
    monkeypatch.setitem(sys.modules, "flash_attn", None)
    with pytest.raises(RuntimeError, match="flash_attn is not installed"):
        ours(*inputs)
    monkeypatch.setitem(sys.modules, "flash_attn", object())
    with pytest.raises(ValueError, match="CUDA"):
        ours(*inputs)
    with pytest.raises(ValueError, match="q must be bfloat16"):
        ours(*make_inputs("cpu", FP32)[:2])


@CARD
def test_strict_record(device, profile_id, monkeypatch):
    package = pytest.importorskip("flash_attn")
    inputs = make_inputs(device)
    calls = {
        "flash_attn::_flash_attn_forward": 2,
        "flash_attn::_flash_attn_backward[deterministic]": 2,
    }

    def record():
        with strict_environment(profile_id), record_run(profile_id, "dit") as run:
            result = trace(ours, *inputs)
        return result, run.record

    (first, run), (second, _) = record(), record()
    check_strict_run(run, profile_id, "dit", required=calls)
    assert not differing(first, second)

    def pytorch(q, k, v):
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)

    for wrong, message in [
        (pytorch, "not approved|ran 0 times"),
        (package.flash_attn_func, "nondeterministic"),
    ]:
        monkeypatch.setattr(head_attention, "flash_attention", wrong)
        with pytest.raises(StrictProfileError, match=message):
            check_strict_run(record()[1], profile_id, "dit", required=calls)


def test_names_and_shapes():
    """As in the released checkpoint, below ``blocks.N.attn``."""
    with torch.device("meta"):
        module = SelfAttention()
    assert module.heads == 32
    assert {name: tuple(z.shape) for name, z in module.state_dict().items()} == {
        "qkv.weight": (12288, 4096),
        "qkv.bias": (12288,),
        "q_norm.weight": (128,),
        "k_norm.weight": (128,),
        "proj.weight": (4096, 4096),
        "proj.bias": (4096,),
    }


@torch.no_grad()
def test_linears_are_called_as_modules(device, pinned_attention):
    """A LoRA adapter replaces a linear by a module, so its weights must not be read."""

    class Doubled(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def forward(self, x):
            return self.base(x) * 2

    weights, x, _ = make_inputs(device)
    rotary = Rotary3D(LAYOUT, HEAD_DIM, device=device)
    before = make_module(weights)(x, rotary)
    for name in ("qkv", "proj"):
        module = make_module(weights)
        setattr(module, name, Doubled(getattr(module, name)))
        after = module(x, rotary)
        doubled = {n: z * 2 if n.startswith(name) else z for n, z in weights.items()}
        assert torch.equal(after, make_module(doubled)(x, rotary)), name
        assert not torch.equal(after, before), name


def test_wrong_inputs_are_refused(softmax_attention):
    weights, x, _ = make_inputs("cpu")
    rotary = Rotary3D(LAYOUT, HEAD_DIM)
    one_latent = Rotary3D(VideoLatentLayout(1, 64, 96), HEAD_DIM)
    module = make_module(weights)
    for state, table, message in [
        (x[0], rotary, "tokens"),
        (x.unsqueeze(2), rotary, "tokens"),
        (x[:, :-SIZE], rotary, "tokens"),
        (torch.cat((x, x), 1), rotary, "tokens"),
        (x[:, :SIZE], one_latent, "generated"),
    ]:
        with pytest.raises(ValueError, match=message):
            module(state, table)
    with torch.autocast("cpu", torch.float16), pytest.raises(ValueError, match="one dtype"):
        module(x, rotary)
    for name in ("q_norm", "k_norm"):
        mixed = make_module(weights)
        getattr(mixed, name).float()
        with pytest.raises(ValueError, match="one dtype"):
            mixed(x, rotary)
    for width, heads in [(512, 3), (512, 0), (512, -4)]:
        with pytest.raises(ValueError, match="divisible"):
            SelfAttention(width, heads)
