# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The SwiGLU MLP, and both sublayers of a block against the bits of the pinned code.

FP32 operations are graded against FP64, and BF16 operations against FP32. Attention is a stub.
"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from rl_engine.models.longcat_video_avatar import modulation
from rl_engine.models.longcat_video_avatar.feed_forward import SwiGLU
from rl_engine.models.longcat_video_avatar.modulation import (
    AdaLNModulation,
    gated_residual,
    modulate,
)
from rl_engine.validation.models.longcat_video_avatar.strict_probe import error_over_tier
from rl_engine.validation.models.longcat_video_avatar.strict_profile import (
    StrictProfileError,
    check_strict_run,
    current_profile_id,
    record_run,
    strict_environment,
)
from tests.models.longcat_video_avatar.test_modulation import (
    BF16,
    EMBED,
    FP32,
    FP64,
    STEPS,
    draw,
    embed,
)

FFN = ("ffn.w1.weight", "ffn.w2.weight", "ffn.w3.weight")


def draw_weights(width, device, dtype=BF16):
    """Weights under the names of the checkpoint, so that every result has an RMS near 1."""
    with torch.device("meta"):
        shapes = {name: tuple(p.shape) for name, p in Block(width).named_parameters()}
    rms = {name: shape[-1] ** -0.5 for name, shape in shapes.items()}
    rms["ffn.w2.weight"] *= 1.7  # the mean of silu(z)^2 is about 0.36
    rms["adaLN_modulation.1.weight"] *= 0.6
    rms["adaLN_modulation.1.bias"], rms["attn.weight"] = 0.1, 1.0
    return {
        name: draw(seed, *shape, rms=rms[name], dtype=BF16).to(device, dtype)
        for seed, (name, shape) in enumerate(shapes.items(), 100)
    }


class Attention(nn.Module):
    """A stand-in with the return value of the pinned attention."""

    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width))

    def forward(self, x, **_):
        return x * self.weight, None


class Block(nn.Module):
    """Both sublayers, composed as the transformer block does without text and audio."""

    def __init__(self, width):
        super().__init__()
        self.adaLN_modulation = AdaLNModulation(EMBED, width, 6)
        self.attn = Attention(width)
        self.ffn = SwiGLU(width)

    def forward(self, x, t, order=(0, 1, 2, 3, 4, 5)):
        frames = t.shape[1]
        values = self.adaLN_modulation(t)
        s1, c1, g1, s2, c2, g2 = (values[i] for i in order)
        x_attn = modulate(x, s1, c1, frames=frames)
        state = gated_residual(x, self.attn(x_attn)[0], g1, frames=frames)
        x_mlp = modulate(state, s2, c2, frames=frames)
        update = self.ffn(x_mlp)
        output = gated_residual(state, update, g2, frames=frames)
        return torch.cat(values, -1).squeeze(2), x_attn, state, x_mlp, update, output


NAMES = ("values", "attention input", "attention state", "MLP input", "MLP output", "output")


def ours(weights, x, t, **kwargs):
    with torch.device("meta"):
        block = Block(x.shape[-1])
    return torch.func.functional_call(block, weights, (x, t), kwargs)


def pinned(weights, x, t):
    """``LongCatAvatarSingleStreamBlock.forward``, with hooks for the values in between."""
    dit = pytest.importorskip("longcat_video.modules.avatar.longcat_video_dit_avatar")
    (_, tokens, width), frames, seen = x.shape, t.shape[1], {}
    with torch.device("meta"):
        block = dit.LongCatAvatarSingleStreamBlock(
            width, 32, 4, EMBED, output_dim=64, audio_prenorm=False
        )
        block.attn = Attention(width)
    for name in ("adaLN_modulation", "attn", "mod_norm_ffn", "ffn"):
        block.get_submodule(name).register_forward_hook(
            lambda _, args, output, name=name: seen.__setitem__(name, (args[0], output))
        )
    if x.device.type == "cpu":  # its autocast is for CUDA only
        weights = {n: w.float() if n.startswith("adaLN") else w for n, w in weights.items()}
    args = (x, None, t, None, (frames, 1, tokens // frames), 1)
    output = torch.func.functional_call(block, weights, args, {"skip_crs_attn": True})
    state = seen["mod_norm_ffn"][0]
    assert state.dtype == FP32 and torch.equal(state, state.to(BF16).float())
    values, x_attn = seen["adaLN_modulation"][1], seen["attn"][0]
    return values, x_attn, state.to(BF16).flatten(1, 2), *seen["ffn"], output


def written_out(weights, x, t):
    """The same operators as in the pinned forward, for a machine without that package."""
    (batch, tokens, width), frames, size = x.shape, t.shape[1], x.shape[1] // t.shape[1]

    def norm(x, shift, scale):
        x = F.layer_norm(x.view(batch, frames, size, width).float(), (width,), None, None, 1e-6)
        return (x * (scale + 1) + shift).to(BF16).view(batch, tokens, width)

    def add(x, update, gate):
        update = (gate * update.view(batch, frames, size, width)).view(batch, tokens, width)
        return (x + update).to(BF16)

    weight, bias = (weights[f"adaLN_modulation.1.{name}"].float() for name in ("weight", "bias"))
    values = F.linear(F.silu(t), weight, bias)
    s1, c1, g1, s2, c2, g2 = values.unsqueeze(2).chunk(6, dim=-1)
    x_attn = norm(x, s1, c1)
    state = add(x, x_attn * weights["attn.weight"], g1)
    x_mlp = norm(state, s2, c2)
    w1, w2, w3 = (weights[name] for name in FFN)
    update = F.linear(F.silu(F.linear(x_mlp, w1)) * F.linear(x_mlp, w3), w2)
    return values, x_attn, state, x_mlp, update, add(state, update, g2)


def block_inputs(device, width, frames, size, batch=2):
    """The state, the embedding of a fixed first and generated later frames, and a cotangent."""
    t = embed([[0.0] + [step] * (frames - 1) for step in STEPS[:batch]]).to(device)
    shape = (batch, frames * size, width)
    x, cotangent = (draw(seed, *shape, dtype=BF16).to(device) for seed in (70, 71))
    return draw_weights(width, device), x, t, cotangent


def trace(call, weights, x, t, cotangent, **kwargs):
    """The values of one forward and the gradients of its state, embedding and weights, by name."""
    leaves = [z.detach().clone().requires_grad_() for z in (x, t, *weights.values())]
    tensors = call(dict(zip(weights, leaves[2:])), *leaves[:2], **kwargs)
    grads = torch.autograd.grad(tensors[-1], leaves, cotangent)
    assert all(z.isfinite().all() and z.any() for z in (*tensors, *grads))
    names = (*NAMES, *(f"gradient of {name}" for name in ("state", "t", *weights)))
    return {n: z.detach().cpu() for n, z in zip(names, (*tensors, *grads), strict=True)}


def differing(actual, expected):
    """The names of all tensors with other bits. The sign of a zero counts."""
    assert actual.keys() == expected.keys()

    def same(x, y):
        integer = {BF16: torch.int16, FP32: torch.int32}[y.dtype]
        return x.dtype == y.dtype and torch.equal(x.view(integer), y.view(integer))

    return [name for name in expected if not same(actual[name], expected[name])]


def check_bits(reference, inputs, monkeypatch):
    """Our block has the bits of ``reference``, and each wrong block differs where it should."""
    expected = trace(reference, *inputs)
    assert not differing(trace(ours, *inputs), expected)

    weights, x, t, cotangent = inputs
    other_sublayer = trace(ours, *inputs, order=(3, 4, 5, 0, 1, 2))
    fixed_and_generated = trace(ours, weights, x, t.flip(1), cotangent)
    norm = modulation._layer_norm  # LayerNorm_FP32 on a state that was not widened
    with monkeypatch.context() as patch:
        patch.setattr(modulation, "_layer_norm", lambda x: norm(x).to(BF16))
        rounded_norm = trace(ours, *inputs)
    assert differing(other_sublayer, expected)[0] == "attention input"
    assert differing(fixed_and_generated, expected)[0] == "values"
    assert differing(rounded_norm, expected)[0] == "attention input"


@pytest.mark.parametrize("reference", [pinned, written_out])
def test_block_matches_bits(device, monkeypatch, reference):
    check_bits(reference, block_inputs(device, 512, frames=4, size=24), monkeypatch)


@pytest.mark.parametrize("reference", [pinned, written_out])
def test_block_of_full_width_matches_bits(card, monkeypatch, reference):
    check_bits(reference, block_inputs(card, 4096, frames=24, size=16), monkeypatch)


@pytest.mark.parametrize("reference", [pinned, written_out])
def test_full_grid_matches_bits(card, reference):
    """24 latent frames of 1,560 tokens, one sample."""
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 16 * 2**30:
        pytest.skip("requires 16 GiB of free GPU memory")
    inputs = block_inputs(card, 4096, frames=24, size=1560, batch=1)
    assert not differing(trace(ours, *inputs), trace(reference, *inputs))


def test_strict_record(card, monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        profile = current_profile_id()
    except StrictProfileError as error:
        pytest.skip(str(error))
    inputs = block_inputs(card, 512, frames=4, size=24)

    def record():
        with strict_environment(profile), record_run(profile, "dit") as run:
            result = trace(ours, *inputs)
        check_strict_run(run.record, profile, "dit", required={})
        return result, run.record

    (first, run), (second, _) = record(), record()
    assert not differing(first, second)
    norm, adaln = "aten::native_layer_norm", "aten::addmm"
    assert (run.routes[norm], run.dtypes[norm]) == (2, ["float32"])
    assert run.dtypes[f"{norm}_backward"] == ["float32"]
    assert (run.routes[adaln], run.dtypes[adaln]) == (1, ["float32"])  # the only bias
    # The profile lists a BF16 norm for the audio projector, so only the dtype above shows one.
    monkeypatch.setattr(
        modulation, "_layer_norm", lambda x: F.layer_norm(x.to(BF16), x.shape[-1:], eps=1e-6)
    )
    assert record()[1].dtypes[norm] == ["bfloat16"]


def tier_ratio(actual, expected, op_class, judgment="forward_accuracy"):
    """Error as a share of the tier of ``actual``. The dtypes are asserted."""
    assert (actual.dtype, expected.dtype) in ((BF16, FP32), (FP32, FP64))
    assert actual.shape == expected.shape
    return error_over_tier(actual, expected, str(actual.dtype)[6:], op_class, judgment)


def mlp_inputs(device, dtype, cancelling):
    x, cotangent = draw(80, 2, 24, 128), draw(81, 2, 24, 128)
    if cancelling:  # tokens with a common part, and a cotangent that sums to zero over them
        x = x + 5 * draw(82, 128)
        x = x / x.square().mean().sqrt()
        cotangent = cotangent - cotangent.mean(1, keepdim=True)
    return [z.to(BF16).to(device, dtype) for z in (x, cotangent)]


def make_mlp(device, dtype, width=128):
    with torch.device("meta"):
        layer = SwiGLU(width)
    weights = draw_weights(width, device, dtype)
    layer.load_state_dict({name[4:]: weights[name] for name in FFN}, assign=True)
    return layer.requires_grad_()


@pytest.mark.parametrize("cancelling", [False, True])
@pytest.mark.parametrize("dtype", [BF16, FP32])
def test_mlp_operations_meet_their_tier(device, dtype, cancelling):
    """Each operation is graded on the tensors that it received.

    The whole MLP is only printed: where gradients cancel, correct BF16 code misses the tier.
    """
    layer, (x, cotangent) = make_mlp(device, dtype), mlp_inputs(device, dtype, cancelling)
    x.requires_grad_()
    seen = {}
    for name, linear in layer.named_children():
        linear.register_forward_hook(
            lambda _, args, output, name=name: seen.__setitem__(name, (args[0], output))
        )
    y = layer(x)
    (_, gate), (_, value), (product, _) = (seen[name] for name in ("w1", "w3", "w2"))
    w1, w2, w3 = (getattr(layer, name).weight for name in ("w1", "w2", "w3"))

    def backward(output, inputs, cotangent):
        return torch.autograd.grad(output, inputs, cotangent, retain_graph=True)

    d_product, d_w2 = backward(y, (product, w2), cotangent)
    d_gate, d_value = backward(product, (gate, value), d_product)
    (dx1, d_w1), (dx3, d_w3) = backward(gate, (x, w1), d_gate), backward(value, (x, w3), d_value)
    whole = backward(y, (x, w1, w2, w3), cotangent)
    # The operations below are all that the MLP does.
    assert all(map(torch.equal, whole, (dx1 + dx3, d_w1, d_w2, d_w3)))

    def matmul(x, weight):
        return x @ weight.mT

    def swiglu(gate, value):
        return gate * torch.sigmoid(gate) * value

    def everything(x, w1, w2, w3):
        return matmul(swiglu(matmul(x, w1), matmul(x, w3)), w2)

    def grade(call, inputs, cotangent, actual, op_class):
        wide = {BF16: FP32, FP32: FP64}[dtype]
        leaves = [z.detach().to(wide).requires_grad_() for z in inputs]
        output = call(*leaves)
        expected = [output, *torch.autograd.grad(output, leaves, cotangent.to(wide))]
        for z, ref, kind in zip(actual, expected, ("forward", *["gradient"] * 4)):
            z, ref, args = z.detach(), ref.detach(), (op_class, f"{kind}_accuracy")
            yield [tier_ratio(z * factor, ref, *args) for factor in (1, 0, 0.5, 1.1)]

    for name, args in {
        "w1": (matmul, (x, w1), d_gate, (gate, dx1, d_w1), "reduction"),
        "w3": (matmul, (x, w3), d_value, (value, dx3, d_w3), "reduction"),
        "w2": (matmul, (product, w2), cotangent, (y, d_product, d_w2), "reduction"),
        "swiglu": (swiglu, (gate, value), d_product, (product, d_gate, d_value), "elementwise"),
    }.items():
        for i, (right, *wrong) in enumerate(grade(*args)):
            assert right <= 1, (name, i)
            assert all(r > 1 for r in wrong), (name, i, wrong)
    ratios = grade(everything, (x, w1, w2, w3), cotangent, (y, *whole), "reduction")
    print(f"whole MLP {dtype} cancelling={cancelling}:", [f"{r[0]:.3g}" for r in ratios])

    with torch.no_grad():
        expected = swiglu(*(z.to({BF16: FP32, FP32: FP64}[dtype]) for z in (gate, value)))
        for name, wrong in {
            "ReLU": F.relu(gate) * value,
            "exact GELU": F.gelu(gate) * value,
            "gate on w3": gate * F.silu(value),
            "no gate": value,
        }.items():
            assert tier_ratio(wrong, expected, "elementwise") > 1, name


@torch.no_grad()
def test_mlp_calls_its_linears(device):
    """A LoRA adapter replaces a linear by a module, so the MLP must not read the weights."""

    class Adapter(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def forward(self, x):
            return self.base(x) * 1.5

    layer, (x, _) = make_mlp(device, BF16), mlp_inputs(device, BF16, False)
    before = layer(x)
    for name in ("w1", "w2", "w3"):
        base = getattr(layer, name)
        setattr(layer, name, Adapter(base))
        after = layer(x)
        assert torch.equal(after, layer.w2(F.silu(layer.w1(x)) * layer.w3(x))), name
        assert not torch.equal(after, before), name
        setattr(layer, name, base)


def test_names_and_shapes():
    """As in the released checkpoint, below ``blocks.N``."""
    with torch.device("meta"):
        block, small = Block(4096), SwiGLU(512)
    del block.attn
    assert {name: tuple(z.shape) for name, z in block.state_dict().items()} == {
        "adaLN_modulation.1.weight": (24576, 512),
        "adaLN_modulation.1.bias": (24576,),
        "ffn.w1.weight": (11008, 4096),
        "ffn.w2.weight": (4096, 11008),
        "ffn.w3.weight": (11008, 4096),
    }
    assert small.w1.weight.shape == (1536, 512)  # 2/3 of 2048, rounded up to a multiple of 256
