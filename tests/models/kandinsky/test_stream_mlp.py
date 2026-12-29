# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Kandinsky 6.0 Lite feed-forward sublayer (RFC #1209 row 18).

FP32 references, written from the formulas, grade each operation on the tensors that it received,
and the whole sublayer from its inputs, for the value and every gradient. The bits of the pinned
operators show what the BF16 tiers do not. One test needs Diffusers at the pinned commit. ``-s``
shows the ratios: the largest error divided by the allowed one, after dividing both tensors by the
RMS of the reference. Random inputs are drawn on the CPU, so every device gets the same ones.
"""

from __future__ import annotations

import hashlib
import math
import os
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.kandinsky import stream_mlp
from rl_engine.models.kandinsky.checkpoint import load_lite_manifest
from rl_engine.models.kandinsky.stream_mlp import FeedForward, feed_forward_residual
from rl_engine.models.kandinsky.strict_cuda_profile import (
    DETERMINISTIC_CUBLAS_WORKSPACE_CONFIGS,
    LITE_STRICT_CUDA_PROFILE,
    QUALIFIED_CUDA_PROFILES,
    collect_cuda_runtime,
    strict_cuda_environment,
    validate_strict_cuda_runtime,
)
from rl_engine.models.kandinsky.time_modulation import (
    KandinskyFusedBlockModulation,
    ModulationParams,
    TimeModulationError,
    apply_gate_sum,
    apply_scale_shift,
    modulated_norm,
)

BF16, FP32 = torch.bfloat16, torch.float32
CONTRACT = load_contract()
# Width, inner width and number of tokens. The GPU sizes have the widths of the Lite config.
SIZES = {
    "cpu": {"video": (128, 512, 48), "audio": (64, 256, 21)},
    "cuda": {"video": (1792, 7168, 2048), "audio": (896, 3584, 218)},
}
SAMPLES = 2
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
every_device = pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=needs_cuda)])
every_stream = pytest.mark.parametrize("stream", ["video", "audio"])
every_dtype = pytest.mark.parametrize("dtype", [BF16, FP32], ids=["bf16", "fp32"])


@pytest.fixture(autouse=True)
def _full_fp32_products():
    """With TF32, which ``TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`` turns on, FP32 products on CUDA miss
    the FP32 tiers. ``NVIDIA_TF32_OVERRIDE=1`` can be removed only before the first cuBLAS call of
    the process, which a fixture cannot ensure."""
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(before)


def _normal(shape, seed, device, dtype, rms=1.0):
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    return (noise * rms).to(device, dtype)


def _feed_forward(stream, device, dtype):
    """Random weights that keep the output of each linear near an RMS of 1."""
    width, inner, _ = SIZES[device][stream]
    with torch.device("meta"):
        module = FeedForward(width, inner)
    # The mean square of the GELU of a normal value is about 0.43.
    weights = {
        "net.0.proj.weight": _normal((inner, width), 1, device, dtype, width**-0.5),
        "net.2.weight": _normal((width, inner), 2, device, dtype, (0.43 * inner) ** -0.5),
    }
    module.load_state_dict(weights, assign=True)
    return module.requires_grad_()


def _tokens(stream, device, dtype, seed, rms=1.0):
    width, _, tokens = SIZES[device][stream]
    return _normal((SAMPLES, tokens, width), seed, device, dtype, rms)


def _sublayer_inputs(stream, device, dtype, state_rms=1.0):
    """The state, and the shift, scale and gate of each sample."""
    values = [
        _normal((SAMPLES, SIZES[device][stream][0]), seed, device, dtype, rms)
        for seed, rms in ((11, 0.3), (12, 0.3), (13, 1.0))
    ]
    return [_tokens(stream, device, dtype, 10, state_rms), *values]


def _oracle_linear(x, weight):
    return x @ weight.mT


def _oracle_gelu(x):
    return x / 2 * (1 + torch.erf(x / math.sqrt(2)))


def _oracle_feed_forward(hidden, first, second):
    return _oracle_linear(_oracle_gelu(_oracle_linear(hidden, first)), second)


def _oracle_norm(x, shift, scale):
    centered = x - x.mean(-1, keepdim=True)
    deviation = (centered.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    return centered / deviation * (1 + scale[:, None]) + shift[:, None]


def _oracle_residual(x, out, gate):
    return x + gate[:, None] * out


def _oracle_sublayer(x, shift, scale, gate, *weights):
    return _oracle_residual(x, _oracle_feed_forward(_oracle_norm(x, shift, scale), *weights), gate)


def _pinned_operators(
    x, shift, scale, gate, *weights, eps=1e-5, norm_dtype=FP32, residual_dtype=FP32
):
    """The operators of the pinned block at ef7ba9b2, with their order and dtypes. The keyword
    arguments give wrong variants."""
    normed = F.layer_norm(x.to(norm_dtype), (x.shape[-1],), eps=eps)
    hidden = normed * (scale[:, None].to(norm_dtype) + 1.0) + shift[:, None].to(norm_dtype)
    out = F.linear(F.gelu(F.linear(hidden.to(x.dtype), weights[0])), weights[1])
    x, gate, out = (value.to(residual_dtype) for value in (x, gate[:, None], out))
    return (x + gate * out).to(weights[0].dtype)


def _run(call, inputs, cotangent, parameters=()):
    """The value of ``call``, and the gradients of the inputs and the parameters."""
    inputs = [x.detach().requires_grad_() for x in inputs]
    value = call(*inputs)
    return [value.detach(), *torch.autograd.grad(value, [*inputs, *parameters], cotangent)]


def _reference(oracle, inputs, cotangent):
    return _run(oracle, [x.float() for x in inputs], cotangent.float())


def _sublayer(module):
    def call(x, shift, scale, gate):
        return feed_forward_residual(x, ModulationParams(shift, scale, gate), module)

    return call


def _ratio(actual, expected, dtype, op_class="reduction", judgment="forward_accuracy"):
    tier = resolve_tolerance(CONTRACT, judgment=judgment, op_class=op_class, dtype=dtype)
    assert actual.shape == expected.shape
    actual, expected = actual.detach().double(), expected.detach().double()
    rms = expected.square().mean().sqrt()
    allowed = tier.atol + tier.rtol * expected.abs() / rms
    return ((actual - expected).abs() / rms / allowed).max().item()


def _ratios(actual, expected, op_class="reduction", factor=1.0):
    judgments = ["forward_accuracy"] + ["gradient_accuracy"] * (len(expected) - 1)
    dtype = actual[0].dtype
    return [
        _ratio(x.double() * factor, y, dtype, op_class, judgment)
        for x, y, judgment in zip(actual, expected, judgments, strict=True)
    ]


def _judge(label, actual, expected, op_class="reduction", held=True):
    """Compare the value and each gradient with the tier, or only print them. In the first case,
    results of NaN and of 0, 0.5 and 1.1 times the actual ones must miss it."""
    ratios = _ratios(actual, expected, op_class)
    print(f"\n{label}{'' if held else ', only printed'}: {[f'{x:.3g}' for x in ratios]}", end="")
    if held:
        assert all(ratio <= 1 for ratio in ratios), (label, ratios)
        for factor in (0.0, 0.5, 1.1, math.nan):
            wrong = _ratios(actual, expected, op_class, factor)
            assert not any(ratio <= 1 for ratio in wrong), (label, factor, wrong)


def _judge_wrong(label, wrong, held=True):
    """Every wrong result must miss the tier, or is only printed."""
    printed = {name: f"{ratio:.3g}" for name, ratio in wrong.items()}
    print(f"\n{label}, wrong{'' if held else ', only printed'}: {printed}", end="")
    assert not held or all(ratio > 1 for ratio in wrong.values()), (label, wrong)


def _same_bits(actual, expected):
    """Unlike ``torch.equal``, this tells -0.0 from 0.0."""
    same = actual.dtype == expected.dtype and actual.shape == expected.shape
    return same and torch.equal(*(x.contiguous().view(torch.uint8) for x in (actual, expected)))


def _changed(actual, expected):
    return (actual != expected).double().mean().item()


def _operations(module, hidden, cotangent):
    """One run of the module. For each operation and for the whole: the value and the gradients,
    the reference on the tensors that it received, and the class of its tier."""
    first, second = module.net[0].proj, module.net[2]
    seen = []
    hooks = [
        linear.register_forward_hook(lambda _, args, y: seen.extend((args[0], y)))
        for linear in (first, second)
    ]
    hidden = hidden.detach().requires_grad_()
    value = module(hidden)
    for hook in hooks:
        hook.remove()
    received, projected, activated, last = seen
    assert received is hidden and last is value
    weights = [first.weight, second.weight]
    of_hidden, of_projected, of_activated, *of_weights = torch.autograd.grad(
        value, [hidden, projected, activated, *weights], cotangent
    )
    whole = _reference(_oracle_feed_forward, [hidden, *weights], cotangent)
    return {
        "linear 1": (
            [projected, of_hidden, of_weights[0]],
            _reference(_oracle_linear, [hidden, weights[0]], of_projected),
            "reduction",
        ),
        "GELU": (
            [activated, of_projected],
            _reference(_oracle_gelu, [projected], of_activated),
            "elementwise",
        ),
        "linear 2": (
            [value, of_activated, of_weights[1]],
            _reference(_oracle_linear, [activated, weights[1]], cotangent),
            "reduction",
        ),
        "whole feed-forward": ([value, of_hidden, *of_weights], whole, "reduction"),
    }


# --- each operation -----------------------------------------------------------------------------


@every_dtype
@every_stream
@every_device
def test_each_operation_meets_its_tier(device, stream, dtype):
    """For independent random tokens. Tokens whose gradients cancel can miss it in BF16, as the
    next test prints."""
    x, shift, scale, gate = _sublayer_inputs(stream, device, dtype)
    hidden, cotangent = (_tokens(stream, device, dtype, seed) for seed in (20, 21))
    operations = _operations(_feed_forward(stream, device, dtype), hidden, cotangent)

    def norm(x, shift, scale):
        return modulated_norm(x, ModulationParams(shift, scale, None))

    for name, call, oracle, inputs, op_class in (
        ("norm and modulation", norm, _oracle_norm, [x, shift, scale], "reduction"),
        ("residual", apply_gate_sum, _oracle_residual, [x, hidden, gate], "elementwise"),
    ):
        reference = _reference(oracle, inputs, cotangent)
        operations[name] = (_run(call, inputs, cotangent), reference, op_class)
    for name, (actual, expected, op_class) in operations.items():
        assert {x.dtype for x in actual} == {dtype}
        _judge(f"{device} {stream} {dtype} {name}", actual, expected, op_class)


@every_dtype
@every_stream
@every_device
@pytest.mark.parametrize("tokens", ["shifted", "one-vector"])
def test_cancelling_gradients(device, stream, dtype, tokens):
    """The tokens of a sample share a vector, and their cotangents add up to about zero. The weight
    gradients then keep the rounding errors of large terms, so in BF16 correct code can miss the
    tier, in the pinned code too: there only the bits of the pinned operators hold them. For the
    linears the FP32 reference runs the same kernel, so it does not show their own error."""
    hidden, cotangent = (_tokens(stream, device, FP32, seed) for seed in (20, 21))
    shared = _normal((SAMPLES, 1, hidden.shape[-1]), 22, device, FP32)
    hidden = hidden + 0.3 * shared if tokens == "shifted" else 0.05 * hidden + shared
    cotangent = cotangent - cotangent.mean(1, keepdim=True)
    hidden, cotangent = hidden.to(dtype), cotangent.to(dtype)
    module = _feed_forward(stream, device, dtype)
    operations = _operations(module, hidden, cotangent)
    for name, (actual, expected, op_class) in operations.items():
        label = f"cancelling, {tokens}, {device} {stream} {dtype} {name}"
        _judge(label, actual, expected, op_class, held=dtype == FP32)
        if dtype == BF16:
            _judge(f"{label}, value and input", actual[:2], expected[:2], op_class)

    def pinned(hidden, first, second):
        return F.linear(F.gelu(F.linear(hidden, first)), second)

    expected = _run(pinned, [hidden, *module.parameters()], cotangent)
    assert all(map(_same_bits, operations["whole feed-forward"][0], expected))


@every_dtype
@every_stream
@every_device
def test_other_numbers_of_tokens_stay_in_the_tier(device, stream, dtype):
    """The bits of a token can depend on the number of tokens and samples in the call, in the pinned
    code too. The GPU model decides, so the number of values that differ is only printed."""
    module, hidden = _feed_forward(stream, device, dtype), _tokens(stream, device, dtype, 20)
    expected = _oracle_feed_forward(hidden.float(), *(w.float() for w in module.parameters()))
    with torch.no_grad():
        full = module(hidden)
        for samples, count in ((1, 1), (1, hidden.shape[1]), (2, hidden.shape[1] // 2)):
            part = module(hidden[:samples, :count])
            differing = int((part != full[:samples, :count]).sum())
            label = f"{device} {stream} {dtype}, {samples} x {count} tokens"
            _judge(f"{label}, {differing} differ", [part], [expected[:samples, :count]])


@every_stream
@every_device
def test_tanh_gelu_fails(device, monkeypatch, stream):
    """The two forms differ by less than 5e-4. The BF16 tiers hide that on these inputs, so FP32
    shows it by tier, and BF16 by the bits of the pinned operators."""
    gelu, calls = F.gelu, []

    def tanh(x, approximate="none"):
        calls.append(approximate)
        return gelu(x, approximate="tanh")

    for dtype in (FP32, BF16):
        module = _feed_forward(stream, device, dtype)
        inputs = _sublayer_inputs(stream, device, dtype)
        hidden, cotangent = (_tokens(stream, device, dtype, seed) for seed in (20, 21))
        pinned = _pinned_operators(*inputs, *module.parameters())
        with monkeypatch.context() as patch:
            patch.setattr(F, "gelu", tanh)
            sublayer = _sublayer(module)(*inputs)
            operations = _operations(module, hidden, cotangent)
        label = f"tanh GELU, {device} {stream} {dtype}"
        print(f"\n{label}: {_changed(sublayer, pinned):.1%} of the values differ", end="")
        assert not _same_bits(sublayer, pinned)
        ratios = {
            f"{name} {i}": ratio
            for name in ("GELU", "whole feed-forward")
            for i, ratio in enumerate(_ratios(*operations[name]))
        }
        _judge_wrong(label, ratios, held=dtype == FP32)
    assert calls == ["none"] * 4


# --- parameters ---------------------------------------------------------------------------------


def test_parameters_match_the_manifest():
    component = load_lite_manifest().component("transformer")
    pinned = {
        name: value
        for file in component.files.values()
        for name, value in (file.tensors or {}).items()
        if ".feed_forward." in name
    }
    config, expected = component.config_expect, {}
    video = (config["model_dim"], config["ff_dim"])
    audio = (config["model_dim_a"], config["ff_dim_a"])
    assert (*video, *audio) == (1792, 7168, 896, 3584)
    blocks = [(f"visual_transformer_blocks.{i}.video_dec_block", video) for i in range(32)]
    blocks += [(f"visual_transformer_blocks.{i}.audio_dec_block", audio) for i in range(32)]
    blocks += [(f"video_text_transformer_blocks.{i}", video) for i in range(2)]
    blocks += [(f"audio_text_transformer_blocks.{i}", audio) for i in range(2)]
    for prefix, sizes in blocks:
        with torch.device("meta"):
            state = FeedForward(*sizes).state_dict()
        for name, x in state.items():
            expected[f"{prefix}.feed_forward.{name}"] = ("BF16", tuple(x.shape))
    assert pinned == expected and len(pinned) == 136


@every_dtype
@every_stream
@every_device
def test_added_bias_fails(device, stream, dtype):
    """By name, strict loading rejects a bias, also one of zeros. By value, a bias of RMS 0.1 on one
    linear of the module misses the tier."""
    module, hidden = _feed_forward(stream, device, dtype), _tokens(stream, device, dtype, 20)
    expected = _oracle_feed_forward(hidden.float(), *(w.float() for w in module.parameters()))
    assert _ratio(module(hidden), expected, dtype) <= 1
    wrong = {}
    for name, linear in (("net.0.proj", module.net[0].proj), ("net.2", module.net[2])):
        bias = _normal((linear.out_features,), 30, device, dtype, 0.1)
        for value in (bias, bias * 0):
            with pytest.raises(RuntimeError, match=f'Unexpected key.*"{name}.bias"'):
                module.load_state_dict({**module.state_dict(), f"{name}.bias": value})
        linear.bias = torch.nn.Parameter(bias)
        wrong[name] = _ratio(module(hidden), expected, dtype)
        linear.bias = None
    _judge_wrong(f"added bias, {device} {stream} {dtype}", wrong)


# --- the sublayer -------------------------------------------------------------------------------


@every_dtype
@every_stream
@every_device
def test_sublayer_meets_the_fp32_tier(device, stream, dtype):
    """In BF16 the roundings of all operations add up, so the ratios of the whole sublayer are only
    printed; ``test_matches_the_pinned_operator_sequence`` compares its bits. The state has an RMS
    of 2, because the norm hardly changes one of 1."""
    module = _feed_forward(stream, device, dtype)
    inputs = _sublayer_inputs(stream, device, dtype, state_rms=2.0)
    cotangent, call = _tokens(stream, device, dtype, 21), _sublayer(module)
    actual = _run(call, inputs, cotangent, module.parameters())
    expected = _reference(_oracle_sublayer, [*inputs, *module.parameters()], cotangent)
    label = f"sublayer, {device} {stream} {dtype}"
    _judge(label, actual, expected, held=dtype == FP32)

    x, shift, scale, gate = inputs
    with torch.no_grad():
        wrong = {
            "shift and scale swapped": call(x, scale, shift, gate),
            "no gate": call(x, shift, scale, torch.ones_like(gate)),
            "values of the first sample": call(x, *(v[:1].expand_as(v) for v in inputs[1:])),
            "no residual": actual[0] - x,
        }
        with mock.patch.object(
            stream_mlp, "modulated_norm", lambda x, p: apply_scale_shift(x, x, p.scale, p.shift)
        ):
            wrong["no norm"] = call(*inputs)
        with mock.patch.object(
            stream_mlp, "apply_gate_sum", lambda x, out, gate: (x + out) * gate[:, None]
        ):
            wrong["gate on the sum"] = call(*inputs)
    _judge_wrong(label, {name: _ratio(y, expected[0], dtype) for name, y in wrong.items()})


@every_dtype
@every_stream
@every_device
def test_swapped_order_fails_at_the_mlp_output(device, stream, dtype):
    module, inputs = _feed_forward(stream, device, dtype), _sublayer_inputs(stream, device, dtype)
    x, shift, scale, gate = inputs
    weights = [w.float() for w in module.parameters()]
    hidden = _oracle_norm(x.float(), shift.float(), scale.float())
    expected, outputs = _oracle_feed_forward(hidden, *weights), []
    none = ModulationParams(shift * 0, scale * 0, gate)

    def modulation_after_the_residual(x, params):
        return modulated_norm(x, none)

    def residual_from_the_modulated_state(x, params):
        return modulated_norm(apply_scale_shift(x.float(), x, params.scale, params.shift), none)

    module.register_forward_hook(lambda _, args, out: outputs.append(out))
    with torch.no_grad():
        _sublayer(module)(*inputs)
        for wrong in (modulation_after_the_residual, residual_from_the_modulated_state):
            with mock.patch.object(stream_mlp, "modulated_norm", wrong):
                _sublayer(module)(*inputs)
    correct, after, before = outputs
    label = f"MLP output, {device} {stream} {dtype}"
    _judge(label, [correct], [expected], held=dtype == FP32)
    wrong = {"modulation after the residual": after, "residual from the modulated state": before}
    _judge_wrong(label, {name: _ratio(y, expected, dtype) for name, y in wrong.items()})


@every_dtype
@every_stream
@every_device
@pytest.mark.parametrize("state_rms", [1.0, 2.0**-9], ids=["rms1", "low"])
def test_matches_the_pinned_operator_sequence(device, stream, dtype, state_rms):
    """Bits show a wrong cast point, which the BF16 tiers hide on these inputs. ``eps`` shows in a
    state of low energy."""
    module = _feed_forward(stream, device, dtype)
    inputs = _sublayer_inputs(stream, device, dtype, state_rms)
    cotangent = _tokens(stream, device, dtype, 21)
    actual = _run(_sublayer(module), inputs, cotangent, module.parameters())
    everything = [*inputs, *module.parameters()]
    assert all(map(_same_bits, actual, _run(_pinned_operators, everything, cotangent)))

    variants = {}
    if state_rms < 1:
        variants["eps 1e-6"] = {"eps": 1e-6}
    if dtype == BF16:
        variants["norm in BF16"] = {"norm_dtype": BF16}
        variants["residual in BF16"] = {"residual_dtype": BF16}
    for name, wrong in variants.items():
        changed = _changed(_pinned_operators(*everything, **wrong), actual[0])
        print(f"\n{device} {stream} {dtype} {state_rms:.2g}, {name}: {changed:.1%} differ", end="")
        assert changed > 0


class _NoAttention(torch.nn.Module):
    def forward(self, x, *args, **kwargs):
        return torch.zeros_like(x)


@every_dtype
@every_device
@pytest.mark.parametrize("samples", [1, 2])
def test_matches_pinned_block_bits(device, dtype, samples):
    """The real paired block, with the settings of the Lite config. Its six attention layers return
    zeros, so the states reach the two feed-forward sublayers unchanged."""
    reference = pytest.importorskip(
        "diffusers.models.transformers.transformer_kandinsky6",
        reason="needs Diffusers with Kandinsky 6, at commit ef7ba9b2",
    )
    video, audio, time = SIZES[device]["video"], SIZES[device]["audio"], 32
    with torch.device("meta"):
        block = reference.Kandinsky6FusedTransformerDecoderBlock(
            *(video[0], time, video[1], 32, audio[0], time, audio[1], 32),
            ca_rope=True,
            cross_gates=True,
            fix_modulation=True,
        )
        modulation = KandinskyFusedBlockModulation(
            video[0], time, audio[0], time, cross_gates=True, fix_modulation=True
        )
        layers = {"video": FeedForward(*video[:2]), "audio": FeedForward(*audio[:2])}
    for part in (block.video_dec_block, block.audio_dec_block):
        part.self_attention = part.cross_attention = _NoAttention()
    block.va_cross_attention = block.av_cross_attention = _NoAttention()
    weights = {
        name: _normal(x.shape, 100 + i, device, dtype, x.shape[-1] ** -0.5)
        for i, (name, x) in enumerate(block.state_dict().items())
    }
    block.load_state_dict(weights, assign=True)
    native = {}
    for prefix, module in {
        "": modulation,
        "video_dec_block.feed_forward.": layers["video"],
        "audio_dec_block.feed_forward.": layers["audio"],
    }.items():
        names = [prefix + name for name in module.state_dict()]
        module.load_state_dict({n[len(prefix) :]: weights[n] for n in names}, assign=True)
        native.update({prefix + name: x for name, x in module.named_parameters()})
    assert native.keys() == weights.keys()

    def pinned_call(vis, aud, *times):
        return torch.cat([y.flatten() for y in block(vis, aud, None, None, times, None, None)])

    def native_call(vis, aud, *times):
        values = modulation(*times)
        vis = feed_forward_residual(vis, values.video.feed_forward, layers["video"])
        aud = feed_forward_residual(aud, values.audio.feed_forward, layers["audio"])
        return torch.cat([vis.flatten(), aud.flatten()])

    states = [_normal((samples, n, w), 40 + w, device, dtype) for w, _, n in (video, audio)]
    times = [_normal((samples, time), seed, device, dtype) for seed in (51, 52)]
    cotangent = _normal((sum(x.numel() for x in states),), 53, device, dtype)
    for layout in (lambda x: x, lambda x: x.mT.contiguous().mT):
        inputs, results = [*map(layout, states), *times], []
        for call, module in ((pinned_call, dict(block.named_parameters())), (native_call, native)):
            used = [name for name in weights if "va_mod" not in name and "av_mod" not in name]
            results.append(_run(call, inputs, cotangent, [module[name] for name in used]))
        same = dict(
            zip(["output", "video", "audio", "t_v", "t_a", *used], map(_same_bits, *results))
        )
        assert all(same.values()), same


# --- the strict environment ---------------------------------------------------------------------


@needs_cuda
@every_dtype
@every_stream
def test_cuda_repeats_are_exact(stream, dtype):
    """The runtime record is validated on a GPU with a profile. The sublayer has no attention."""
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in DETERMINISTIC_CUBLAS_WORKSPACE_CONFIGS:
        pytest.skip("set CUBLAS_WORKSPACE_CONFIG=:4096:8 before the run")
    profiles = {profile.qualified_sku: profile for profile in QUALIFIED_CUDA_PROFILES.profiles}
    profile = profiles.get(torch.cuda.get_device_name(0))
    module, inputs = _feed_forward(stream, "cuda", dtype), _sublayer_inputs(stream, "cuda", dtype)
    cotangent, digests = _tokens(stream, "cuda", dtype, 21), set()
    with strict_cuda_environment(profile or LITE_STRICT_CUDA_PROFILE):
        if profile:
            runtime = collect_cuda_runtime(profile=profile)
            validate_strict_cuda_runtime(runtime, profile)
            print("\n", runtime.to_dict(), end="")
        for _ in range(4):
            digest = hashlib.sha256()
            for x in _run(_sublayer(module), inputs, cotangent, module.parameters()):
                digest.update(x.contiguous().view(torch.uint8).cpu().numpy().tobytes())
            digests.add(digest.hexdigest())
    assert len(digests) == 1


# --- the caller's tensors and wrong inputs --------------------------------------------------------


@every_dtype
def test_callers_tensors_are_unchanged(dtype):
    module, inputs = _feed_forward("audio", "cpu", dtype), _sublayer_inputs("audio", "cpu", dtype)
    x, *values = inputs
    params, before = ModulationParams(*values), [x.clone() for x in inputs]
    with torch.no_grad():
        for call in (
            lambda: feed_forward_residual(x, params, module),
            lambda: modulated_norm(x, params),
            lambda: apply_gate_sum(x, x, params.gate),
        ):
            result = call().untyped_storage().data_ptr()
            assert all(map(_same_bits, inputs, before))
            assert result not in {x.untyped_storage().data_ptr() for x in inputs}


def test_wrong_inputs_are_rejected():
    layer = FeedForward(8, 16).to(BF16)
    module = mock.Mock(wraps=layer)
    x, value = torch.ones(2, 3, 8, dtype=BF16), torch.ones(2, 8, dtype=BF16)
    good = ModulationParams(value, value, value)
    assert feed_forward_residual(x, good, module).shape == x.shape and module.call_count == 1

    for state in (None, x[0], x[None], x[:, :0], x.int()):
        for call in (
            lambda state: modulated_norm(state, good),
            lambda state: apply_gate_sum(state, state, value),
            lambda state: feed_forward_residual(state, good, module),
        ):
            with pytest.raises(TimeModulationError, match="^x must be"):
                call(state)
    # Some would broadcast. FP32 values belong to an output head, not to a block.
    wrong = [value[:1], value[:, :1], value[0], value[:, None], value.float(), value.int()]
    for bad in [*wrong, value.to("meta"), None]:
        for name in ("shift", "scale", "gate"):
            params = good._replace(**{name: bad})
            with pytest.raises(TimeModulationError, match=f"^{name} must be"):
                feed_forward_residual(x, params, module)
            if name == "gate":  # an exchange gate has the width of the other stream
                assert modulated_norm(x, params).shape == x.shape
                with pytest.raises(TimeModulationError, match="^gate must be"):
                    apply_gate_sum(x, x, bad)
            else:
                with pytest.raises(TimeModulationError, match=f"^{name} must be"):
                    modulated_norm(x, params)
    for out in (x[:, :1], x[:1], x[..., :1], x[0], x.float(), x.to("meta"), None):
        with pytest.raises(TimeModulationError, match="^out must be"):
            apply_gate_sum(x, out, value)
    assert module.call_count == 1

    for hidden in (None, x[0], x[..., :4], x[:, :0], x.float(), x.int(), x.to("meta")):
        with pytest.raises(TimeModulationError, match="^hidden must be"):
            layer(hidden)
    # A weight that was not loaded, or that has another dtype.
    for name in ("net.0.proj.weight", "net.2.weight"):
        for change in (lambda w: w.to("meta"), lambda w: w.float()):
            broken = FeedForward(8, 16).to(BF16)
            weights = {**broken.state_dict(), name: change(broken.get_parameter(name))}
            broken.load_state_dict(weights, assign=True)
            with pytest.raises(TimeModulationError, match="^hidden must be"):
                broken(x)
    for sizes in ((0, 16), (8, -1), (8.0, 16), (True, 16), (8, None)):
        with pytest.raises(TimeModulationError, match="must be a positive integer"):
            FeedForward(*sizes)
