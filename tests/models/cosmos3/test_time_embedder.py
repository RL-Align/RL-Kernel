# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""``time_embedder``: its features and its MLP against Diffusers' formula and an FP64 path, and
equal FP32 values, before the one rounding to BF16, for every number of rows and TF32 setting."""

import math
from importlib.util import find_spec

import pytest
import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm.fp32_linear import fp32_linear
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.cosmos3 import time_embedder as module
from rl_engine.models.cosmos3.time_embedder import time_embedder, time_embedding_mlp
from rl_engine.validation.common.batch_invariance import (
    RowwiseCase,
    bits_equal,
    differing_after_chunk_reorder_pad,
    differing_after_restride,
    differing_in_batch,
    differing_with_special_values,
)

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8
    or find_spec("triton") is None,
    reason="time_embedder needs Triton and a CUDA GPU from SM80",
)
both_widths = pytest.mark.parametrize("width", [2048, 4096], ids=["Edge", "Nano"])

# Steps and flow shift of the three fixtures of RFC #1476.
FIXTURES = {"edge-t2i": (12, 3.0), "edge-i2v": (12, 12.0), "nano-t2i": (16, 3.0)}
# GEN tokens of edge-t2i and nano-t2i, noisy tokens of edge-i2v, and a guidance pair of the last.
ROWS = (256, 390, 2340, 4680)
WEIGHTS = ("weight_in", "bias_in", "weight_out", "bias_out")


def fixture_timesteps(name):
    """``build_cosmos3_flow_schedule`` of VeRL-Omni 6b9b6c27."""
    steps, shift = FIXTURES[name]
    base = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)[:-1]
    return ((shift * base) / (1.0 + (shift - 1.0) * base)).float() * 1000.0


def make_weights(width, seed=0):
    """The four weights. Their scales give the output an RMS near 1."""
    generator = torch.Generator().manual_seed(seed)
    shapes = ((width, 256), (width,), (width, width), (width,))
    scales = (1 / 11.3, 0.5, 1.4 / width**0.5, 0.5)
    return [(torch.randn(s, generator=generator) * c).cuda() for s, c in zip(shapes, scales)]


def make_rows(rows, width, seed=1, distinct=None):
    """Timesteps ``[rows]`` with ``distinct`` values, and the gradient of the output."""
    generator = torch.Generator().manual_seed(seed)
    values = (torch.rand(distinct or rows, generator=generator) * 1000.0).cuda()
    index = torch.arange(rows, device="cuda") % len(values)
    timesteps = values.expand(rows) if distinct == 1 else values[index]
    return timesteps, torch.randn(rows, width, generator=generator).cuda()


def diffusers_features(timesteps):
    """``time_proj(timesteps * timestep_scale)`` of Diffusers 423ab905: ``get_timestep_embedding``
    with ``flip_sin_to_cos=True`` and ``downscale_freq_shift=0``."""
    timesteps = timesteps * 0.001
    half_dim = 256 // 2
    exponent = -math.log(10000) * torch.arange(
        start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
    )
    exponent = exponent / (half_dim - 0)
    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    return torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)


def fp64_features(timesteps):
    k = torch.arange(128, dtype=torch.float64, device=timesteps.device)
    angles = timesteps.double()[:, None] / 1000 * 10000 ** (-k / 128)
    return torch.cat([angles.cos(), angles.sin()], dim=-1)


def fp64_linear(x, weight, bias, dy):
    """Output and gradients of input, weight and bias."""
    x, weight, bias, dy = (t.double() for t in (x, weight, bias, dy))
    return [x @ weight.t() + bias, dy @ weight, dy.t() @ x, dy.sum(0)]


def fp64_silu(x, dy):
    x, dy = x.double(), dy.double()
    gate = 1 / (1 + (-x).exp())
    return [x * gate, dy * gate * (1 + x * (1 - gate))]


def reference(timesteps, weights, g):
    """The FP64 output, the gradient of the 256 features, and those of the four weights."""
    features = fp64_features(timesteps)
    weight_in, bias_in, weight_out, bias_out = weights
    hidden = fp64_linear(features, weight_in, bias_in, g.new_zeros(len(g), len(weight_in)))[0]
    active = fp64_silu(hidden, hidden)[0]
    output, d_active, d_weight_out, d_bias_out = fp64_linear(active, weight_out, bias_out, g)
    _, d_features, d_weight_in, d_bias_in = fp64_linear(
        features, weight_in, bias_in, fp64_silu(hidden, d_active)[1]
    )
    gradients = (d_weight_in, d_bias_in, d_weight_out, d_bias_out)
    return {"output": output, "features": d_features, **dict(zip(WEIGHTS, gradients))}


def run(timesteps, weights, g):
    """The same tensors from the code under test, in FP32. The features come from the copy above."""
    weights = [w.detach().requires_grad_() for w in weights]
    output = time_embedder(timesteps, *weights, out_dtype=torch.float32)
    gradients = torch.autograd.grad(output, weights, g)
    features = diffusers_features(timesteps).requires_grad_()
    (d_features,) = torch.autograd.grad(time_embedding_mlp(features, *weights), features, g)
    return {"output": output.detach(), "features": d_features, **dict(zip(WEIGHTS, gradients))}


def error(name, actual, expected, op_class="reduction", dtype=torch.float32):
    """The largest error divided by the WS1 limit of its element. NaN on either side is infinite.

    A gradient and its reference are first multiplied by the power of two that brings the RMS of
    the reference near 1."""
    assert actual.shape == expected.shape
    actual, expected = actual.double(), expected.double()
    is_output = name == "output"
    if not is_output:
        scale = torch.exp2(-expected.square().mean().sqrt().log2().round())
        actual, expected = actual * scale, expected * scale
    limit = resolve_tolerance(
        load_contract(),
        judgment="forward_accuracy" if is_output else "gradient_accuracy",
        op_class=op_class,
        dtype=dtype,
    )
    ratio = (actual - expected).abs() / (limit.atol + limit.rtol * expected.abs())
    return ratio.nan_to_num(torch.inf, torch.inf).max().item()


def assert_in_tier(label, name, actual, expected, op_class="reduction"):
    """In the FP32 tier, which rejects zeros, half, 10 % too much, and one NaN on either side."""
    assert actual.dtype == torch.float32
    largest = error(name, actual, expected, op_class)
    print(f"{label} {name}: x {largest:.4f}")
    assert largest <= 1, (label, name, largest)
    for factor in (0, 0.5, 1.1):
        assert error(name, factor * actual, expected, op_class) > 1, (label, name, factor)
    for side in (0, 1):
        pair = [actual, expected]
        pair[side] = pair[side].clone()
        pair[side].view(-1)[-1] = torch.nan
        assert error(name, *pair, op_class) == torch.inf


@needs_gpu
@pytest.mark.parametrize("fixture", FIXTURES)
def test_feature_bytes(fixture, monkeypatch):
    timesteps = fixture_timesteps(fixture).cuda()
    seen, tables, original = [], [], module.timestep_features

    def features(values, *, table_device, **options):
        tables.append(torch.device(table_device))
        return original(values, table_device=table_device, **options)

    def linear(x, weight, bias):
        seen.append(x)
        return fp32_linear(x, weight, bias)

    monkeypatch.setattr(module, "timestep_features", features)
    monkeypatch.setattr(module, "fp32_linear", linear)
    weights = make_weights(2048)
    time_embedder(timesteps, *weights)
    actual, expected = seen[0], fp64_features(timesteps)
    assert bits_equal(actual, diffusers_features(timesteps))
    assert tables == [timesteps.device]
    assert_in_tier(fixture, "output", actual, expected, "elementwise")

    def features_of(timesteps, **options):
        seen.clear()
        time_embedder(timesteps, *weights, **options)
        return seen[0]

    wrong = {
        "sine first": actual.roll(128, -1),
        "no scale": features_of(timesteps, timestep_scale=1.0),
        "timestep in BF16": features_of(timesteps.bfloat16().float()),
        "scaled timestep in BF16": features_of(
            (timesteps * 0.001).bfloat16().float(), timestep_scale=1.0
        ),
    }
    for name, value in wrong.items():
        largest = error("output", value, expected, "elementwise")
        print(f"{fixture} wrong, {name}: x {largest:.4g}")
        assert largest > 1, name
    cpu_table = original(timesteps * 0.001, table_device="cpu")
    print(f"{fixture} table from the CPU: {(cpu_table != actual).sum()} features change")


@needs_gpu
@both_widths
@pytest.mark.parametrize("rows", [2340, 4680])
@pytest.mark.parametrize("distinct", [1, 8, None], ids=["one", "eight", "all different"])
def test_reference_and_gradients(width, rows, distinct):
    weights = make_weights(width)
    timesteps, g = make_rows(rows, width, distinct=distinct)
    actual, expected = run(timesteps, weights, g), reference(timesteps, weights, g)
    for name in expected:
        assert_in_tier(f"{width} {rows} {distinct}", name, actual[name], expected[name])


@needs_gpu
@both_widths
def test_each_operation_alone(width, monkeypatch):
    """Both linear layers and the SiLU, each on the inputs that it got in the MLP."""
    calls = []

    def linear(x, weight, bias):
        y = fp32_linear(x, weight, bias)
        call = {"x": x.detach().clone(), "y": y.detach().clone()}
        x.register_hook(lambda grad: call.update(dx=grad.clone()))
        y.register_hook(lambda grad: call.update(dy=grad.clone()))
        calls.append(call)
        return y

    monkeypatch.setattr(module, "fp32_linear", linear)
    timesteps, g = make_rows(2340, width)
    leaves = [t.requires_grad_() for t in (diffusers_features(timesteps), *make_weights(width))]
    time_embedding_mlp(*leaves).backward(g)
    first, second = calls
    for label, call, (weight, bias) in (
        ("first linear", first, leaves[1:3]),
        ("second linear", second, leaves[3:]),
    ):
        actual = [call["y"], call["dx"], weight.grad, bias.grad]
        expected = fp64_linear(call["x"], weight.detach(), bias.detach(), call["dy"])
        for name, a, e in zip(("output", "input", "weight", "bias"), actual, expected):
            assert_in_tier(f"{width} {label}", name, a, e)
    expected = fp64_silu(first["y"], second["dx"])
    for name, a, e in zip(("output", "input"), (second["x"], first["dy"]), expected):
        assert_in_tier(f"{width} SiLU", name, a, e, "elementwise")


def bf16_linear(x, weight, bias):
    return F.linear(x.bfloat16(), weight.bfloat16(), bias.bfloat16())


def in_layer(wanted, change):
    """``fp32_linear`` that is changed in the first or in the second layer only."""

    def linear(x, weight, bias):
        layer = 1 if x.shape[-1] == 256 else 2
        return (change if layer == wanted else fp32_linear)(x, weight, bias)

    return linear


def round_input(x, weight, bias):
    return fp32_linear(x.bfloat16().float(), weight, bias)


def drop_bias(x, weight, bias):
    return fp32_linear(x, weight)


WRONG_LINEARS = {
    "MLP in BF16": bf16_linear,
    "no first bias": in_layer(1, drop_bias),
    "no second bias": in_layer(2, drop_bias),
    "SiLU after the last layer": in_layer(2, lambda *inputs: F.silu(fp32_linear(*inputs))),
    "sine first": in_layer(1, lambda x, *weights: fp32_linear(x.roll(128, -1), *weights)),
    "features in BF16": in_layer(1, round_input),
    "hidden values in BF16": in_layer(2, round_input),
}


@needs_gpu
@both_widths
@pytest.mark.parametrize("weight_values", [torch.float32, torch.bfloat16], ids=["FP32", "BF16"])
def test_wrong_variants_miss_the_tier(width, weight_values, monkeypatch):
    """Each wrong path runs through the code under test and misses the FP32 tier. The checkpoint
    holds BF16 values, so the weights are drawn with FP32 and with BF16 values."""
    weights = [w.to(weight_values).float() for w in make_weights(width)]
    timesteps, g = make_rows(256, width)
    expected = reference(timesteps, weights, g)["output"]

    def output(timesteps=timesteps, **options):
        return time_embedder(timesteps, *weights, out_dtype=torch.float32, **options)

    assert error("output", output(), expected) <= 1
    wrong = {
        "no scale": output(timestep_scale=1.0),
        "timestep in BF16": output(timesteps.bfloat16().float()),
    }
    for name, linear in WRONG_LINEARS.items():
        with monkeypatch.context() as patch:
            patch.setattr(module, "fp32_linear", linear)
            wrong[name] = output()
    with monkeypatch.context() as patch:
        patch.setattr(F, "silu", F.gelu)
        wrong["GELU"] = output()
    for name, value in wrong.items():
        before = error("output", value, expected)
        after = error("output", value.bfloat16(), expected, dtype=torch.bfloat16)
        print(f"{width} {weight_values} {name}: x {before:.4g}, BF16 tier x {after:.4g}")
        assert before > 1, name


@needs_gpu
@both_widths
def test_one_rounding(width, monkeypatch):
    weights = [w.bfloat16().float().requires_grad_() for w in make_weights(width)]
    timesteps, g = make_rows(390, width)
    g = g.bfloat16()
    full = time_embedder(timesteps, *weights, out_dtype=torch.float32)
    rounded = time_embedder(timesteps, *weights)
    assert full.dtype == torch.float32 and rounded.dtype == torch.bfloat16
    assert not bits_equal(full, rounded.float())
    assert bits_equal(rounded, full.bfloat16())
    assert bits_equal(rounded, time_embedder(timesteps, *weights, out_dtype=torch.bfloat16))
    expected = torch.autograd.grad(full, weights, g.float())
    for name, a, e in zip(WEIGHTS, torch.autograd.grad(rounded, weights, g), expected):
        assert bits_equal(a, e), name
    monkeypatch.setattr(module, "fp32_linear", bf16_linear)
    wrong = time_embedder(timesteps, *weights)
    assert wrong.dtype == torch.bfloat16 and not bits_equal(wrong, rounded)
    print(f"{width} MLP in BF16: {(wrong != rounded).double().mean():.2%} of the values change")


@needs_gpu
@both_widths
def test_both_entries(width):
    """A hook that gets the 256 features gives the bytes of ``time_embedder``."""
    weights = make_weights(width)
    for fixture in FIXTURES:
        timesteps = fixture_timesteps(fixture).cuda()
        features = diffusers_features(timesteps)
        expected = time_embedder(timesteps, *weights, out_dtype=torch.float32)
        assert bits_equal(time_embedding_mlp(features, *weights), expected)
        by_sample = time_embedding_mlp(features.unflatten(0, (2, -1)), *weights)
        assert bits_equal(by_sample.flatten(0, 1), expected)


@pytest.fixture
def set_precision():
    before = torch.get_float32_matmul_precision()
    yield torch.set_float32_matmul_precision
    torch.set_float32_matmul_precision(before)


def split_by_rows(x, weight, bias):
    """A wrong layer: the order of its sums depends on the number of rows."""
    if len(x) == 1:
        return fp32_linear(x, weight, bias)
    k = weight.shape[1] // 2
    return fp32_linear(x[:, :k], weight[:, :k]) + fp32_linear(x[:, k:], weight[:, k:], bias)


@needs_gpu
@both_widths
@pytest.mark.parametrize("precision", ["highest", "high"])
def test_row_count(width, precision, set_precision, monkeypatch):
    """FP32 output and input gradient of every row, against the row alone under ``highest``."""
    weights = make_weights(width)

    def one_call(rows, alone="highest"):
        timesteps, g = rows
        set_precision(alone if len(timesteps) == 1 else precision)
        output = time_embedder(timesteps, *weights, out_dtype=torch.float32)
        features = diffusers_features(timesteps).requires_grad_()
        (gradient,) = torch.autograd.grad(time_embedding_mlp(features, *weights), features, g)
        return [output, gradient]

    names = ["output", "input gradient"]
    case = RowwiseCase("embedder", names, one_call, lambda m, seed: make_rows(m, width, seed))
    row = make_rows(1, width)
    alone = one_call(row)
    for name, a, e in zip(names, one_call(row, alone=precision), alone):
        assert bits_equal(a, e), name
    for rows in (12, *ROWS):
        assert differing_in_batch(case, rows, distinct_rows=12) == [], rows
        for name, a, e in zip(names, one_call([t.expand(rows, *t.shape[1:]) for t in row]), alone):
            assert bits_equal(a, e.expand_as(a)), (rows, name)
    assert differing_after_chunk_reorder_pad(case, 17) == []
    assert differing_after_restride(case, 17) == []
    assert differing_with_special_values(case, 17, inputs=(0, 1)) == []

    monkeypatch.setattr(module, "fp32_linear", split_by_rows)
    for rows in (12, *ROWS):
        assert differing_in_batch(case, rows, distinct_rows=12) == names, rows
    monkeypatch.setattr(module, "fp32_linear", lambda x, *w: fp32_linear(x[:1].expand_as(x), *w))
    assert "output" in differing_in_batch(case, 12)
    monkeypatch.setattr(module, "fp32_linear", lambda x, *w: fp32_linear(x, *w) + 0 * x.sum())
    assert "other rows output" in differing_with_special_values(case, 17)

    # What the native layer changes, and whether it uses TF32, depends on the card: no assertion.
    monkeypatch.setattr(module, "fp32_linear", F.linear)
    print(f"{width} {precision} F.linear:", differing_in_batch(case, 256, distinct_rows=12))
    if precision == "high":
        for rows in (12, *ROWS):
            timesteps, g = make_rows(rows, width)
            native = one_call([timesteps, g])[0]
            largest = error("output", native, reference(timesteps, weights, g)["output"])
            differing = differing_in_batch(case, rows, distinct_rows=12)
            print(f"{width} high F.linear {rows} rows: x {largest:.4g}, differing: {differing}")


@needs_gpu
@both_widths
@pytest.mark.parametrize("setting", ["autocast", "TF32"])
def test_global_settings(width, setting, set_precision):
    """The output and all gradients of one call have the bits of the call without the setting."""
    weights = make_weights(width)
    timesteps, g = make_rows(390, width)
    set_precision("highest")
    expected, rounded = run(timesteps, weights, g), time_embedder(timesteps, *weights)
    set_precision("high" if setting == "TF32" else "highest")
    with torch.autocast("cuda", torch.bfloat16, enabled=setting == "autocast"):
        actual = run(timesteps, weights, g)
        assert bits_equal(time_embedder(timesteps, *weights), rounded)
        native = F.linear(diffusers_features(timesteps), *weights[:2])
    for name in expected:
        assert bits_equal(actual[name], expected[name]), name
    if setting == "autocast":
        assert native.dtype == torch.bfloat16


@needs_gpu
@both_widths
def test_compiled_bits(width):
    """The default ``torch.compile`` has another FP32 SiLU than the eager run."""
    weights = [w.requires_grad_() for w in make_weights(width)]
    timesteps, g = make_rows(390, width)

    def embed(timesteps, *weights):
        return time_embedder(timesteps, *weights, out_dtype=torch.float32)

    def bits(call, timesteps):
        output = call(timesteps, *weights)
        return [output.detach(), *torch.autograd.grad(output, weights, g)]

    compiled = torch.compile(embed)
    for t in (timesteps, timesteps[:1].expand(390)):
        for name, a, e in zip(("output", *WEIGHTS), bits(compiled, t), bits(embed, t)):
            assert bits_equal(a, e), name
        with torch.no_grad():  # one row for the expanded timestep
            assert bits_equal(compiled(t, *weights), embed(t, *weights))
    features = diffusers_features(timesteps)
    direct = torch.compile(time_embedding_mlp)(features, *weights)
    assert bits_equal(direct.detach(), time_embedding_mlp(features, *weights).detach())
    torch.compiler.reset()  # an earlier compiled version would be used again
    with pytest.raises(torch._dynamo.exc.TorchDynamoException):
        torch.compile(time_embedding_mlp, fullgraph=True)(features, *weights)


@needs_gpu
@both_widths
@pytest.mark.parametrize("rows", [2, 390, 2340])
def test_expanded_timesteps(width, rows, monkeypatch):
    """``t.expand(rows)``, as the trainer passes it, computes one row unless a gradient is needed,
    and has the bits of separate equal timesteps."""
    weights = make_weights(width)
    expanded, g = make_rows(rows, width, distinct=1)
    separate = expanded.clone()
    assert expanded.stride(0) == 0 and separate.stride(0) == 1
    computed = []

    def linear(x, weight, bias):
        computed.append(len(x))
        return fp32_linear(x, weight, bias)

    monkeypatch.setattr(module, "fp32_linear", linear)
    for dtype in (torch.float32, torch.bfloat16):
        computed.clear()
        actual = time_embedder(expanded, *weights, out_dtype=dtype)
        expected = time_embedder(separate, *weights, out_dtype=dtype)
        assert computed == [1, 1, rows, rows] and actual.is_contiguous()
        assert bits_equal(actual, expected)
        for i in range(4):
            inputs = [w.clone().requires_grad_(i == j).clone() for j, w in enumerate(weights)]
            gradients = []
            for timesteps in (expanded, separate):
                output = time_embedder(timesteps, *inputs, out_dtype=dtype)
                assert bits_equal(output.detach(), expected)
                gradients += torch.autograd.grad(output, inputs[i], g.to(dtype))
            assert bits_equal(*gradients)
            computed.clear()
            with torch.no_grad():
                time_embedder(expanded, *inputs, out_dtype=dtype)
            assert computed == [1, 1]


@needs_gpu
def test_gradient_into_an_expanded_timestep():
    """Each row gets its own gradient, not the first row that of all."""
    weights = make_weights(2048)
    timesteps, g = make_rows(12, 2048, distinct=1)
    gradients = []
    for t in (timesteps.detach(), timesteps.clone()):
        output = time_embedder(t.requires_grad_(), *weights, out_dtype=torch.float32)
        gradients += torch.autograd.grad(output, t, g)
    assert gradients[0].count_nonzero() == 12 and bits_equal(*gradients)


@needs_gpu
def test_only_the_requested_gradients():
    timesteps, g = make_rows(12, 2048)
    arguments = [diffusers_features(timesteps), *make_weights(2048)]

    def gradients(wanted):
        leaves = [t.clone().requires_grad_(i in wanted) for i, t in enumerate(arguments)]
        output = time_embedding_mlp(*leaves)
        assert output.requires_grad == bool(wanted)
        if wanted:
            output.backward(g)
        return [leaf.grad for leaf in leaves]

    everything = set(range(5))
    expected = gradients(everything)
    for wanted in [set(), *({i} for i in everything), *(everything - {i} for i in everything)]:
        for i, gradient in enumerate(gradients(wanted)):
            assert bits_equal(gradient, expected[i]) if i in wanted else gradient is None


def replaced(index, change):
    return lambda inputs: [change(t) if i == index else t for i, t in enumerate(inputs)]


REJECTED = {
    **{
        f"timesteps in {dtype}": (TypeError, replaced(0, lambda t, dtype=dtype: t.to(dtype)))
        for dtype in (torch.bfloat16, torch.float16, torch.float64, torch.int64)
    },
    **{
        f"{name} in {dtype}": (TypeError, replaced(i, lambda t, dtype=dtype: t.to(dtype)))
        for i, name in enumerate(WEIGHTS, 1)
        for dtype in (torch.bfloat16, torch.float64)
    },
    **{
        f"no {name}": (TypeError, replaced(i, lambda t: None))
        for i, name in enumerate(WEIGHTS, 1)
        if name.startswith("bias")
    },
    **{
        f"{name} on the CPU": (ValueError, replaced(i, torch.Tensor.cpu))
        for i, name in enumerate(("timesteps", *WEIGHTS))
    },
    "timesteps of rank 0": (ValueError, replaced(0, lambda t: t[0])),
    "timesteps of rank 2": (ValueError, replaced(0, lambda t: t[:, None])),
    "no timesteps": (ValueError, replaced(0, lambda t: t[:0])),
    "weight_in with 255 inputs": (ValueError, replaced(1, lambda w: w[:, 1:])),
    "weight_out with another K": (ValueError, replaced(3, lambda w: w[:, 1:])),
    "bias_in of one number": (ValueError, replaced(2, lambda b: b[:1])),
    "bias_out of one number": (ValueError, replaced(4, lambda b: b[:1])),
}


@needs_gpu
@pytest.mark.parametrize("change", REJECTED)
def test_rejects(change):
    kind, change = REJECTED[change]
    for distinct in (None, 1):
        inputs = [make_rows(4, 2048, distinct=distinct)[0], *make_weights(2048)]
        assert time_embedder(*inputs).shape == (4, 2048)
        with pytest.raises(kind, match="time_embed"):
            time_embedder(*change(inputs))


@needs_gpu
@pytest.mark.parametrize(
    "kind, option, value",
    [(TypeError, "out_dtype", d) for d in (torch.float16, torch.float64, torch.int32, None)]
    + [(ValueError, "timestep_scale", s) for s in (0.0, -0.001, math.inf, -math.inf, math.nan)],
)
def test_rejects_options(kind, option, value):
    with pytest.raises(kind, match=f"time_embed.*{option}"):
        time_embedder(make_rows(4, 2048)[0], *make_weights(2048), **{option: value})


@needs_gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
def test_mlp_rejects_other_features(dtype):
    features = diffusers_features(make_rows(4, 2048)[0]).to(dtype)
    with pytest.raises(TypeError, match="time_embed"):
        time_embedding_mlp(features, *make_weights(2048))


def test_rejects_the_cpu():
    """There is no fallback without a GPU."""
    weights = [torch.ones(8, 256), torch.ones(8), torch.ones(8, 8), torch.ones(8)]
    with pytest.raises(ValueError, match="time_embed"):
        time_embedder(torch.ones(2), *weights)
