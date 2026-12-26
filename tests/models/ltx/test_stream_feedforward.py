# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the LTX-2.5 feed-forward sublayer (RFC #1208 row 17).

An FP64 oracle, with the GELU written out, grades each linear and the GELU on the tensors that they
received, and the whole feed-forward and sublayer from their inputs, for the value and every
gradient. The negative controls run the code under test. Set ``LTX2_REF`` to also compare with the
pinned code, as for row 05's tests. The GPU tests need row 07's approved card; ``-s`` shows the
ratios. Random inputs are drawn on the CPU, so every device gets the same ones.
"""

from __future__ import annotations

import math
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.ltx import feed_forward
from rl_engine.models.ltx.adaln import (
    AdaLNInputError,
    ShiftScaleGate,
    StreamModulation,
    block_values,
)
from rl_engine.models.ltx.checkpoint_identity import COMPONENTS
from rl_engine.models.ltx.feed_forward import FEED_FORWARD_BIAS, FeedForward, feed_forward_residual
from rl_engine.models.ltx.strict_probe import run_probe
from rl_engine.models.ltx.strict_profile import check_strict_run, record_routes
from tests.models.ltx import test_attention_qk_gate as row11
from tests.models.ltx import test_strict_cuda_profile as row07
from tests.models.ltx import test_timestep_adaln as row10
from tests.models.ltx.test_guidance_branch_plan import ltx_ref  # noqa: F401
from tests.models.ltx.test_multimodal_guidance_combine import _same_bits, _tier_ratio
from tests.models.ltx.test_timestep_adaln import (
    BF16,
    EPS,
    FP32,
    SIZES,
    every_dtype,
    every_stream,
    on_cuda,
)

device = row10.device  # its fixture
# Written out by hand, so that a wrong entry in the module fails.
BIAS = {"video": False, "audio": True}
WEIGHTS = {"video": ["net.0.proj.weight", "net.2.weight"]}
WEIGHTS["audio"] = [
    f"net.{layer}.{kind}" for layer in ("0.proj", "2") for kind in ("weight", "bias")
]


def _normal(shape, seed, device, dtype=BF16, scale=1.0):
    """Normal BF16 values, also for an FP32 run."""
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    return (noise * scale).bfloat16().to(device, dtype)


def _module(stream, device, dtype=BF16, bias=None):
    """Weights that keep the output of each linear near an RMS of 1, and biases of about 0.1."""
    width = SIZES[device][stream][0]
    with torch.device("meta"):
        module = FeedForward(width, bias=BIAS[stream] if bias is None else bias)
    # The mean square of the GELU of a normal value is about 0.42.
    scales = {"net.0.proj.weight": width**-0.5, "net.2.weight": (4 * width * 0.42) ** -0.5}
    weights = {}
    for name, x in module.named_parameters():
        seed = 100 + WEIGHTS["audio"].index(name)  # the same weights with and without a bias
        weights[name] = _normal(x.shape, seed, device, dtype, scales.get(name, 0.1))
    module.load_state_dict(weights, assign=True)
    return module.requires_grad_()


def _hidden(stream, device, dtype=BF16, tokens=None, batch=1):
    """A hidden state and a cotangent."""
    width, count = SIZES[device][stream]
    return (_normal((batch, tokens or count, width), seed, device, dtype) for seed in (1, 2))


def _oracle_linear(x, weight, bias=0):
    return x @ weight.mT + bias


def _oracle_gelu(x):
    """The tanh approximation of the GELU, which the header calls ``gelu-approximate``."""
    return x / 2 * (1 + torch.tanh((2 / math.pi) ** 0.5 * (x + 0.044715 * x * x * x)))


def _oracle_feed_forward(hidden, *weights):
    first, second = weights[: len(weights) // 2], weights[len(weights) // 2 :]
    return _oracle_linear(_oracle_gelu(_oracle_linear(hidden, *first)), *second)


def _judge(label, actual, expected, op_class="reduction", held=True):
    """Compare the value and each gradient with the tier. With ``held=False``, only print them.
    Zeros, half and 110 % of each reference, and a NaN, must miss the tier in both cases.
    """
    tier = (op_class,) * len(expected)
    ratios = row11._ratios(actual, expected, tier)
    print(f"\n{label}{'' if held else ', only printed'}: {[f'{x:.4g}' for x in ratios]}", end="")
    row11._assert_tier_rejects_wrong_results(expected, actual[0].dtype, tier)
    assert not held or not row11._missed(ratios), (label, ratios)
    return ratios


def _judge_wrong(label, wrong, held=True):
    print(f"\n{label}, wrong:", {name: f"{ratio:.4g}" for name, ratio in wrong.items()}, end="")
    assert not held or all(ratio > 1 for ratio in wrong.values()), (label, wrong)


def _steps(module, hidden, cotangent):
    """One run of the module. For each operation and for the whole, return the value and the
    gradients, and the oracle, the inputs and the cotangent that they belong to.
    """
    first, second, seen = module.net[0].proj, module.net[2], []
    hooks = [
        linear.register_forward_hook(lambda _, args, y: seen.extend([args[0], y]))
        for linear in (first, second)
    ]
    hidden = hidden.detach().requires_grad_()
    value = module(hidden)
    for hook in hooks:
        hook.remove()
    x, projected, activated, last = seen
    leaves = [hidden, x, projected, activated, last, *module.parameters()]
    of_hidden, of_x, of_projected, of_activated, of_last, *of_weights = torch.autograd.grad(
        value, leaves, cotangent
    )
    half = len(of_weights) // 2
    steps = {
        "linear 1": [projected, of_x, *of_weights[:half]],
        "GELU": [activated, of_projected],
        "linear 2": [last, of_activated, *of_weights[half:]],
        "whole": [value, of_hidden, *of_weights],
    }
    sources = {
        "linear 1": (_oracle_linear, [x, *first.parameters()], of_projected),
        "GELU": (_oracle_gelu, [projected], of_activated),
        "linear 2": (_oracle_linear, [activated, *second.parameters()], of_last),
        "whole": (_oracle_feed_forward, [hidden, *module.parameters()], cotangent),
    }
    return {name: ([x.detach() for x in steps[name]], sources[name]) for name in steps}


def _judge_steps(label, module, hidden, cotangent, whole=True):
    for name, (actual, source) in _steps(module, hidden, cotangent).items():
        op_class = "elementwise" if name == "GELU" else "reduction"
        held = name != "whole" or whole
        _judge(f"{label} {name}", actual, row11._widened(*source), op_class, held)


# --- the feed-forward ---------------------------------------------------------------------------


@every_dtype
@every_stream
def test_feed_forward_meets_its_tier(device, stream, dtype):
    """For independent random tokens. Other inputs can miss it in BF16, as the next test prints."""
    label = f"feed-forward {device} {stream} {dtype}"
    _judge_steps(label, _module(stream, device, dtype), *_hidden(stream, device, dtype))


@pytest.mark.parametrize("tokens", [None, 3], ids=["all-tokens", "three-tokens"])
@every_stream
def test_cancelling_gradients(device, stream, tokens):
    """The tokens share a vector, and their cotangents add up to about zero. Each operation meets
    its tier. The whole BF16 feed-forward can miss it with correct code, in the pinned code too,
    because a small sum keeps the rounding errors of its large terms. With two tokens the gradient
    of the last bias would be zero, which has no ratio.
    """
    hidden, cotangent = _hidden(stream, device, FP32, tokens)
    hidden = hidden + 5 * _normal((1, 1, hidden.shape[-1]), 3, device, FP32)
    hidden = (hidden / hidden.square().mean().sqrt()).bfloat16()
    cotangent = (cotangent - cotangent.mean(1, keepdim=True)).bfloat16()
    label = f"cancelling {device} {stream}, {hidden.shape[1]} tokens"
    _judge_steps(label, _module(stream, device), hidden, cotangent, whole=False)


@every_dtype
@every_stream
def test_other_numbers_of_tokens_stay_in_the_tier(device, stream, dtype):
    """The bits of a token can depend on the number of tokens and samples in the call. The card
    decides, so the number of values that differ is only printed.
    """
    module, tokens = _module(stream, device, dtype), SIZES[device][stream][1]
    hidden, cotangent = _hidden(stream, device, dtype, batch=3)
    weights = [x.detach().double() for x in module.parameters()]
    first = [hidden[:1]], cotangent[:1]
    full = row11._run(module, *first)
    expected = row11._widened(lambda x: _oracle_feed_forward(x, *weights), *first)
    for samples, count in ((1, 1), (1, tokens // 2), (3, tokens)):
        part = row11._run(module, [hidden[:samples, :count]], cotangent[:samples, :count])
        part, whole = [x[:1] for x in part], [x[:, :count] for x in full]
        differing = [int((x != y).sum()) for x, y in zip(part, whole, strict=True)]
        label = f"{device} {stream} {dtype}, {samples} x {count}, {differing} values differ"
        _judge(label, part, [x[:, :count] for x in expected])


@every_stream
def test_exact_gelu_fails_in_fp32(device, monkeypatch, stream):
    """The two forms of the GELU differ by less than 5e-4. The BF16 tiers hide that on these inputs,
    so the BF16 ratios are printed and FP32 is asserted.
    """
    gelu, calls = F.gelu, []
    monkeypatch.setattr(
        F, "gelu", lambda x, approximate="none": calls.append(approximate) or gelu(x)
    )
    for dtype in (FP32, BF16):
        steps = _steps(_module(stream, device, dtype), *_hidden(stream, device, dtype))
        wrong = {}
        for name, op_class in (("GELU", "elementwise"), ("whole", "reduction")):
            actual, source = steps[name]
            ratios = row11._ratios(actual, row11._widened(*source), (op_class,) * len(actual))
            wrong |= {f"{name} {i}": ratio for i, ratio in enumerate(ratios)}
        if BIAS[stream]:  # the gradient of the last bias is a sum of the cotangent only
            assert wrong.pop(f"whole {len(actual) - 1}") <= 1
        _judge_wrong(f"exact GELU {device} {stream} {dtype}", wrong, held=dtype == FP32)
    assert calls == ["tanh"] * 2


# --- the bias -----------------------------------------------------------------------------------


def test_bias_comes_from_the_pinned_config():
    assert FEED_FORWARD_BIAS == BIAS
    config = COMPONENTS["transformer"]["metadata"]["config"]["transformer"]
    assert config["activation_fn"] == "gelu-approximate"
    for stream, width in (("video", 4096), ("audio", 2048)):
        with torch.device("meta"):
            module = FeedForward(width, bias=FEED_FORWARD_BIAS[stream])
        shapes = {name: tuple(x.shape) for name, x in module.state_dict().items()}
        expected = {"net.0.proj.weight": (4 * width, width), "net.2.weight": (width, 4 * width)}
        if stream == "audio":
            expected |= {"net.0.proj.bias": (4 * width,), "net.2.bias": (width,)}
        assert shapes == expected


@every_stream
def test_undeclared_bias_fails(device, stream):
    """By value: the module with the other setting, and with only one bias wrong. By name: strict
    loading rejects each extra or missing bias, also one of zeros, which no tier shows.
    """
    hidden, _ = _hidden(stream, device)
    without, biased = (_module(stream, device, bias=x) for x in (False, True))
    declared, other = (biased, without) if BIAS[stream] else (without, biased)
    exact = _oracle_feed_forward(hidden.double(), *(x.double() for x in declared.parameters()))
    names, full, wrong = ("net.0.proj.bias", "net.2.bias"), biased.state_dict(), {}
    with torch.no_grad():
        assert _tier_ratio(declared(hidden), exact, "reduction") <= 1
        wrong["both"] = _tier_ratio(other(hidden), exact, "reduction")
        for name in names:
            zeros = {x: full[x] * 0 for x in names if (x == name) == BIAS[stream]}
            value = torch.func.functional_call(biased, {**full, **zeros}, (hidden,))
            wrong[name] = _tier_ratio(value, exact, "reduction")
    _judge_wrong(f"undeclared bias {device} {stream}", wrong)

    for name in names:
        for value in (full[name], full[name] * 0):
            with pytest.raises(RuntimeError, match=f'Unexpected key.*"{name}"'):
                without.load_state_dict({**without.state_dict(), name: value})
        with pytest.raises(RuntimeError, match=f'Missing key.*"{name}"'):
            biased.load_state_dict({key: x for key, x in full.items() if key != name})


# --- the sublayer -------------------------------------------------------------------------------


def _sublayer_inputs(stream, device, dtype, state_rms=1.0, batch=1):
    """The state, shift, scale and gate, with their own values for each token and sample."""
    width, tokens = SIZES[device][stream]
    sizes = {11: state_rms, 12: 0.5, 13: 0.3, 14: 1.0}
    return [_normal((batch, tokens, width), i, device, dtype, x) for i, x in sizes.items()]


def _sublayer(module, eps=EPS):
    def call(state, shift, scale, gate, *weights):
        names = [name for name, _ in module.named_parameters()]

        def feed_forward(hidden):
            return torch.func.functional_call(module, dict(zip(names, weights)), (hidden,))

        return feed_forward_residual(
            state, ShiftScaleGate(shift, scale, gate), feed_forward, eps=eps
        )

    return call


def _oracle_sublayer(state, shift, scale, gate, *weights):
    rms = (state.square().sum(-1, keepdim=True) / state.shape[-1] + EPS).sqrt()
    return state + gate * _oracle_feed_forward(state / rms * (1 + scale) + shift, *weights)


def _pinned_steps(state, shift, scale, gate, *weights):
    """The operators of the pinned block and layers at c3a7efb, with their order and dtypes."""
    first, second = weights[: len(weights) // 2], weights[len(weights) // 2 :]
    hidden = F.rms_norm(state, (state.shape[-1],), None, EPS) * (1 + scale) + shift
    hidden = F.linear(F.gelu(F.linear(hidden, *first), approximate="tanh"), *second)
    return state + hidden * gate


@every_dtype
@every_stream
@pytest.mark.parametrize("state_rms", [1.0, 2.0**-10], ids=["rms1", "low"])
def test_sublayer_meets_the_fp32_tier(device, stream, state_rms, dtype):
    """The roundings of five steps add up, so there is no verdict on the whole sublayer in BF16.
    There, the bits of the pinned operators stand for it. A wrong ``eps`` shows only in a state of
    low energy, and a missing norm shows best there.
    """
    module = _module(stream, device, dtype)
    tensors = _sublayer_inputs(stream, device, dtype, state_rms, batch=2 if device == "cpu" else 1)
    cotangent, call = _normal(tensors[0].shape, 15, device, dtype), _sublayer(module)
    inputs = [*tensors, *module.parameters()]
    actual = row11._run(call, inputs, cotangent)
    expected = row11._widened(_oracle_sublayer, inputs, cotangent)
    label = f"sublayer {device} {stream} {dtype}, state RMS {state_rms:.2g}"
    _judge(label, actual, expected, held=dtype == FP32)
    same = list(map(_same_bits, actual, row11._run(_pinned_steps, inputs, cotangent)))
    assert all(same), (label, same)

    state, shift, scale, gate, *weights = [x.detach() for x in inputs]
    with torch.no_grad():
        if state_rms == 1:
            wrong = {
                "shift and scale swapped": call(state, scale, shift, gate, *weights),
                "shift as gate": call(state, shift, scale, shift, *weights),
                "no gate": call(state, shift, scale, torch.ones_like(gate), *weights),
                "gate of the first token": call(
                    state, shift, scale, gate[:, :1].expand_as(gate), *weights
                ),
                "no residual": actual[0] - state,
                "sublayer skipped": state,
            }
            if len(state) > 1:
                first = [x[:1].expand_as(x) for x in (shift, scale, gate)]
                wrong["values of the first sample"] = call(state, *first, *weights)
        else:
            others = (1e-5, 1e-8)
            wrong = {f"eps {x}": _sublayer(module, x)(*tensors, *weights) for x in others}
            with mock.patch.object(feed_forward, "state_rms_norm", lambda x, eps: x):
                wrong["no norm"] = call(*tensors, *weights)
        wrong = {name: _tier_ratio(x, expected[0], "reduction") for name, x in wrong.items()}
    _judge_wrong(label, wrong)


@every_stream
def test_callers_tensors_are_unchanged(device, stream):
    module, tensors = _module(stream, device), _sublayer_inputs(stream, device, BF16)
    inputs = {**dict(zip(("state", "shift", "scale", "gate"), tensors)), **module.state_dict()}

    def changed_or_shared(call):
        """The inputs that a call changes, and those whose memory the result uses."""
        before = {name: x.clone() for name, x in inputs.items()}
        with torch.no_grad():
            storage = call(*tensors).untyped_storage().data_ptr()
        changed = {name for name, x in inputs.items() if not _same_bits(x, before[name])}
        return changed, {n for n, x in inputs.items() if x.untyped_storage().data_ptr() == storage}

    def sublayer(state, *values):
        return feed_forward_residual(state, ShiftScaleGate(*values), module, eps=EPS)

    assert changed_or_shared(sublayer) == (set(), set())
    assert changed_or_shared(lambda x, *_: module(x)) == (set(), set())
    in_place = changed_or_shared(lambda state, *values: state.add_(sublayer(state, *values)))
    assert in_place == ({"state"}, {"state"})


# --- the pinned code ----------------------------------------------------------------------------


def _pinned_block(stream, module, table):
    """The pinned block of one stream, with the weights of ``module`` in its own feed-forward. Its
    two attention layers return zeros, so the state reaches the feed-forward sublayer unchanged.
    """
    from ltx_core.model.transformer.transformer import BasicAVTransformerBlock, TransformerConfig

    width, prefix = table.shape[1], "" if stream == "video" else "audio_"
    config = TransformerConfig(width, 32, width // 32, width, True, True, BIAS[stream])
    with torch.device("meta"):
        block = BasicAVTransformerBlock(**{stream: config}, norm_eps=EPS)
    for name in ("attn1", "attn2"):
        delattr(block, prefix + name)
        setattr(block, prefix + name, lambda x, **_: torch.zeros_like(x))
    for name, rows in (("scale_shift_table", table), ("prompt_scale_shift_table", table[:2])):
        setattr(block, prefix + name, torch.nn.Parameter(rows, requires_grad=False))
    layer = getattr(block, prefix + "ff")
    layer.load_state_dict(module.state_dict(), assign=True)
    return block, layer.requires_grad_()


@every_dtype
@every_stream
def test_live_reference_matches_bits(ltx_ref, device, stream, dtype):  # noqa: F811
    """The state after the pinned block, and the gradients of the state and the weights. A sample
    has two timesteps. The transposed state has the memory layout that ``pack_video`` returns.
    """
    from ltx_core.model.transformer.transformer_args import AdaLNTimestepEmbedding, TransformerArgs

    module, (width, tokens) = _module(stream, device, dtype), SIZES[device][stream]
    samples = 2 if device == "cpu" else 1
    table = _normal((9, width), 20, device, dtype, 0.5)
    rows = _normal((samples, 2, 9 * width), 21, device, dtype, 0.5)
    embedding = _normal((samples, 2, width), 22, device, dtype)
    index = (torch.arange(samples * tokens, device=device) % 2).view(samples, tokens)
    index = index + 2 * torch.arange(samples, device=device)[:, None]
    modulation = StreamModulation(
        rows.flatten(0, 1), embedding.flatten(0, 1), None, None, None, index
    )
    block, layer = _pinned_block(stream, module, table)

    def native(state, site="feed_forward"):
        return feed_forward_residual(state, block_values(table, modulation, site), module, eps=EPS)

    def pinned(state):
        arguments = TransformerArgs(
            x=state,
            context=embedding,
            context_mask=None,
            timestep_embedding=AdaLNTimestepEmbedding(rows, embedding, index),
            positional_embeddings=None,
            cross_positional_embeddings=None,
            cross_scale_shift_timestep=None,
            cross_gate_timestep=None,
            enabled=True,
        )
        results = block(**{"video": None, "audio": None, stream: arguments})
        return results[["video", "audio"].index(stream)].x

    state = _normal((samples, tokens, width), 11, device, dtype)
    cotangent = _normal(state.shape, 15, device, dtype)
    for x in (state, state.mT.contiguous().mT):
        results = []
        for call, parameters in ((native, module.parameters()), (pinned, layer.parameters())):
            leaves = [x.detach().requires_grad_(), *parameters]
            value = call(leaves[0])
            results.append([value.detach(), *torch.autograd.grad(value, leaves, cotangent)])
        same = list(map(_same_bits, *results))
        assert all(same), same
    with torch.no_grad():
        wrong = (native(state, "self_attention") != pinned(state)).double().mean().item()
    print(
        f"\n{device} {stream} {dtype}: {wrong:.4f} of the values differ with another site", end=""
    )
    assert wrong > 0.5


def test_pinned_model_has_these_parameters(ltx_ref):  # noqa: F811
    from ltx_core.model.transformer.model_configurator import LTXModelConfigurator

    with torch.device("meta"):
        model = LTXModelConfigurator.from_metadata(COMPONENTS["transformer"]["metadata"])
        widths = {"video": 4096, "audio": 2048}
        ours = {s: FeedForward(x, bias=FEED_FORWARD_BIAS[s]) for s, x in widths.items()}
    shapes = {s: {k: x.shape for k, x in layer.state_dict().items()} for s, layer in ours.items()}
    assert len(model.transformer_blocks) == 48 and shapes["video"].keys() != shapes["audio"].keys()
    for block in model.transformer_blocks:
        assert block.norm_eps == EPS
        for stream, layer in (("video", block.ff), ("audio", block.audio_ff)):
            assert {k: x.shape for k, x in layer.state_dict().items()} == shapes[stream]


# --- the approved GPU ---------------------------------------------------------------------------


@on_cuda
@every_dtype
@every_stream
def test_cuda_run_records_its_kernels_and_repeats(device, stream, dtype):
    """The record does not name the GELU. The feed-forward is recorded alone first, so the norm in
    the record of the sublayer is the one of the state.
    """
    module, tensors = _module(stream, device, dtype), _sublayer_inputs(stream, device, dtype)
    weights, cotangent = list(module.parameters()), _normal(tensors[0].shape, 15, device, dtype)
    names = [name for name, _ in module.named_parameters()]
    linear, other = ("linear_bias", "linear") if BIAS[stream] else ("linear", "linear_bias")

    def layer(hidden, *weights):
        return torch.func.functional_call(module, dict(zip(names, weights)), (hidden,))

    runs = ((layer, tensors[:1], [linear]), (_sublayer(module), tensors, [linear, "rms_norm"]))
    for call, inputs, operators in runs:
        inputs = [*inputs, *weights]
        layouts = [{3: "BTD", 2: "OI", 1: "O"}[x.ndim] for x in inputs]
        with record_routes() as recorder:
            run_probe("feed_forward", call, inputs, layouts, cotangent, "BTD")
        runtime = recorder.runtime(**row07.DECLARED)
        routes = [route for name in operators for route in (name, f"{name}.backward")]
        found = {key for key in runtime if key.startswith("route.")}
        assert found == {f"route.{name}" for name in routes}
        if dtype == FP32:
            row07.rejected(runtime, f"dtype.{linear}", "float32", routes)
            continue
        check_strict_run(row07.manifest(runtime), routes)
        row07.rejected(runtime, f"route.{other}", "is missing", [other])


# --- unsupported inputs -------------------------------------------------------------------------


def test_wrong_modules_and_hidden_states_are_rejected():
    with pytest.raises(TypeError, match="bias"):
        FeedForward(8)
    for bias in (None, 0, 1, "false"):
        with pytest.raises(AdaLNInputError, match="^bias must be a bool"):
            FeedForward(8, bias=bias)
    module, hidden = FeedForward(8, bias=True).to(BF16), torch.ones(2, 3, 8, dtype=BF16)
    assert module(hidden).shape == hidden.shape
    bad = [None, hidden[0], hidden[..., :4], hidden[:, :0], hidden.float(), hidden.int()]
    for x in [*bad, hidden.to("meta")]:
        with pytest.raises(AdaLNInputError, match="^hidden must be torch.bfloat16 .* on cpu"):
            module(x)


def test_wrong_states_and_values_are_rejected_before_the_feed_forward():
    layer = FeedForward(8, bias=False).to(BF16)
    module, x = mock.Mock(wraps=layer), torch.ones(2, 3, 8, dtype=BF16)

    def call(state=x, eps=EPS, **values):
        values = ShiftScaleGate(**{"shift": x, "scale": x, "gate": x, **values})
        return feed_forward_residual(state, values, module, eps=eps)

    assert call().shape == x.shape and module.call_count == 1
    # Values of one sample or one channel would broadcast. ``prompt_values`` gives no gate.
    bad = [x[:, :1], x[..., :1], x[:1], x[0], x.float(), x.int(), x.to("meta"), None]
    for name in ("shift", "scale", "gate"):
        for value in bad:
            with pytest.raises(AdaLNInputError, match=f"^{name} must be"):
                call(**{name: value})
    for state in (None, x[0], x[:, :0], x.int()):
        with pytest.raises(AdaLNInputError, match="^x must be"):
            call(state)
    for eps in (None, 0.0, 1.0, 1):
        with pytest.raises(AdaLNInputError, match="^eps must be"):
            call(eps=eps)
    # The audio-video tables hold the scale first, so a plain tuple may have another order.
    with pytest.raises(AttributeError, match="shift"):
        feed_forward_residual(x, (x, x, x), module, eps=EPS)
    assert module.call_count == 1
    with pytest.raises(AdaLNInputError, match="^hidden must be"):  # FP32 state, BF16 weights
        feed_forward_residual(x.float(), ShiftScaleGate(*[x.float()] * 3), layer, eps=EPS)
